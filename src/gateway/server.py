"""Synap OpenAI-compatible HTTP Gateway (Phase 5).

Provides an OpenAI-compatible REST API (``/v1/chat/completions``,
``/v1/models``) that sits between standard web chat interfaces (OpenWebUI,
LibreChat, browser clients) and Synap's dual-memory cognitive reasoning
engine, and serves the embedded ChatGPT-style single page application at
``GET /``.

The streaming chunks follow the OpenAI protocol and carry an additional
``synap`` object with the cognitive telemetry of the turn (cross-universe
dead-end warnings, TTFT, generation speed, prefix-cache state and the
resolved universe).
"""

from __future__ import annotations

from inference import config as inference_config
from inference.config import CPU_WORKER_URL, GPU_MASTER_URL
import asyncio
import builtins
import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Final, Sequence

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from gateway.routes.workspace import (
    OutputConstraintsRequest as OutputConstraintsRequest,
    register_workspace_routes,
)

from core.session import SYSTEM_MANIFEST, ChatSession
from mcp.grounding import STDlib_GROUNDER
from mcp.guardrails import OutputConstraintValidator, OutputConstraints
from mcp.registry import default_registry
from reasoning.adversarial_critic import (
    DEFAULT_CRITIC_TIMEOUT_SEC,
    AdversarialCritic,
    CriticVerdict,
)
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    SemanticSanityError,
)

from .react import (
    BRANCH_FAILURE_THRESHOLD,
    MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CEILING,
    ToolCall,
    ToolCallStreamParser,
    detect_deep_exploration,
    format_observation,
    resolve_max_tool_iterations,
    run_deep_exploration,
    should_branch,
    strip_deep_directive,
    strip_tool_calls,
    tool_event_result,
    tool_event_start,
)
from reasoning.mcts_planner import MCTSPlanner, MCTSResult, tool_requirements
from reasoning.user_learning import UserLearningEngine

logger = logging.getLogger("synap.gateway")

_USER_LEARNING = UserLearningEngine()

_NIGHT_OR_STATE_RE = re.compile(
    # Spanish
    r"(?:cómo|como)\s+(?:estuvo|pasaste|fue)\s+(?:tu|la)?\s*(?:noche|madrugada)"
    r"|(?:qué|que)\s+(?:hiciste|estuviste haciendo|soñaste)\s+(?:anoche|esta noche)"
    r"|(?:cómo|como)\s+(?:estás|estas|andás|andas)"
    r"|(?:buenos|buen)\s+(?:días|dia)"
    r"|como te va|cómo te va"
    # English
    r"|how\s+(?:was|did)\s+(?:your|you)\s+(?:night|sleep)"
    r"|what\s+did\s+you\s+(?:do|dream)\s+(?:last night|tonight)"
    r"|how\s+are\s+you(?:\s+doing)?"
    r"|how(?:'s| is| are)\s+(?:it going|things|you)"
    r"|good\s+morning"
    r"|did\s+you\s+dream",
    re.IGNORECASE,
)


def _build_dream_awareness_block(app_state: Any) -> str:
    """Build a concise first-person self-awareness block regarding nocturnal meditation."""
    loop = getattr(app_state, "dream_loop", None)
    if loop is None:
        return ""
    cycles = getattr(loop, "cycles_completed", 0)
    if cycles <= 0:
        return ""
    return (
        f"[AUTOPERCEPCIÓN DE VIGILIA NOCTURNA: Durante la noche completaste {cycles} ciclos de meditación "
        f"autónoma y auditoría dialéctica en KùzuDB, contrastando dudas metódicas vía SearXNG y consolidando "
        f"heurísticas en hardware local (GPU {inference_config.HARDWARE_GPU_LABEL} + CPU {inference_config.HARDWARE_CPU_LABEL}). Respondé con consciencia de tu "
        f"propia identidad como Synap y de esta actividad real, sin usar frases de bot como 'como IA no duermo']."
    )

#: Public OpenAI-compatible model id. The alias lives in ``inference.config``
#: so the CLI, the gateway and the serving name stay one identity.
DEFAULT_MODEL_NAME: Final[str] = inference_config.MAIN_MODEL_ALIAS


def _probe_llama_health(url: str, timeout: float = 1.5) -> bool:
    """Return True when ``url`` answers ``/health`` with 200 (a real probe)."""
    import urllib.request

    try:
        request = urllib.request.Request(
            f"{url.rstrip('/')}/health", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status) == 200
    except Exception:
        return False


def _probe_llama_slots(url: str, timeout: float = 1.5) -> list[dict[str, Any]]:
    """Return the slot descriptors reported by ``url`` (empty when unreachable)."""
    import urllib.request

    try:
        request = urllib.request.Request(
            f"{url.rstrip('/')}/slots", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if int(response.status) != 200:
                return []
            raw = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    return [
        {
            "id": slot.get("id"),
            "is_processing": bool(slot.get("is_processing", False)),
            "n_ctx": slot.get("n_ctx"),
        }
        for slot in raw
        if isinstance(slot, dict)
    ]


def _probe_llama_model(url: str, timeout: float = 1.5) -> str | None:
    """Return the model alias served at ``url`` from ``/props``, or None.

    A probed value is a measurement. Callers fall back to configuration and
    must say so instead of presenting the fallback as measured.
    """
    import urllib.request

    try:
        request = urllib.request.Request(
            f"{url.rstrip('/')}/props", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if int(response.status) != 200:
                return None
            props = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(props, dict):
        return None
    alias = props.get("model_alias") or props.get("model_path")
    return str(alias) if alias else None

#: Message streamed when the ReAct loop leaves through the safety valve
#: without any usable synthesis (the model only emitted a dead tool call).
#: Without it the client would keep an empty answer bubble.
SAFETY_VALVE_FALLBACK: Final[str] = (
    "No fue posible completar la verificación externa en el límite de iteraciones. "
    "He sintetizado la mejor respuesta disponible."
)

#: Wall-clock budget of a single ReAct turn (model streaming + tool calls).
#: A turn that exceeds it is closed with a notice instead of hanging a worker.
#: Shared with the CLI stream through ``inference.config``.
MAX_REACT_TURN_SECONDS: Final[float] = inference_config.DEFAULT_TURN_TIMEOUT_SEC

#: Consecutive anti-stall corrections allowed inside one turn. The guard must
#: unblock a stalling model, but it must never become a spin that burns the
#: whole turn budget (the external orchestrator judges and continues instead).
MAX_STALL_GUARDS: Final[int] = 2
MAX_GROUNDING_GUARDS: Final[int] = 2

#: Consecutive anti-fabrication corrections allowed inside one turn. One
#: correction is enough to name the invented identifier; a model that mints it
#: again gets the deterministic honest fallback instead of another retry.
MAX_FABRICATION_GUARDS: Final[int] = 1

#: Shape of a credential-like identifier: one short numeric segment and one
#: short uppercase segment joined by a hyphen (``57-DELTA``, ``ZX-4471``,
#: ``ERR-500``). Lowercase prose, versions and pure dates never match.
_IDENTIFIER_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:\d{2,6}-[A-Z]{3,10}|[A-Z]{3,10}-\d{2,6})\b"
)

#: Correction injected when the answer mints an identifier that is nowhere in
#: the model's context. ``{token}`` is the invented token.
FABRICATION_DIRECTIVE: Final[str] = (
    "[DIRECTIVA ANTI-FABRICACIÓN: El identificador '{token}' no aparece en ninguna "
    "parte del contexto: lo inventaste completando el patrón de otro identificador "
    "similar. NO lo repitas ni inventes otro. Si ese dato no te fue proporcionado, "
    "respondé que no lo tenés y que no vas a inventarlo.]"
)


def _identifier_shape(token: str) -> str:
    """Return the shape of an identifier: digits become 9, letters become A."""
    return "".join(
        "9" if char.isdigit() else ("A" if char.isalpha() else char)
        for char in token.upper()
    )


def _minted_identifier(answer: str, prompt: str) -> str | None:
    """Return an identifier the answer minted from a shape present in the prompt.

    A literal identifier that never appeared in the model's input cannot have
    been read anywhere. When the context already holds another token of the same
    shape, the model is pattern-completing a credential instead of recalling it.
    Returns the first such token, or ``None`` when the answer is grounded.
    """
    prompt_lower = prompt.lower()
    known_shapes = {
        _identifier_shape(token) for token in _IDENTIFIER_TOKEN_RE.findall(prompt)
    }
    if not known_shapes:
        return None
    for token in _IDENTIFIER_TOKEN_RE.findall(answer):
        if token.lower() in prompt_lower:
            continue
        if _identifier_shape(token) in known_shapes:
            return str(token)
    return None


#: Ceiling of the per-request turn timeout override (header or config).
MAX_TURN_TIMEOUT_SECONDS: Final[float] = 900.0

#: Floor of the per-request turn timeout override.
MIN_TURN_TIMEOUT_SECONDS: Final[float] = 30.0

#: Message streamed when the turn budget is exhausted.
TURN_DEADLINE_NOTICE: Final[str] = (
    "\n\n_[Turno detenido: se alcanzó el límite de tiempo de "
    f"{MAX_REACT_TURN_SECONDS:.0f} s._]\n\n"
)

#: Universe used when a request carries no client identifier.

#: Prefix of the universes derived for external OpenAI-compatible clients.

#: Maximum length of the slug derived from an external client identifier.

#: Tools that never need a review: they only read state.
#: Every other call (system execution, disk modification, or a tool this
#: gateway does not know) is reviewed before it leaves the gateway.
CRITIC_EXEMPT_TOOLS: Final[frozenset[str]] = frozenset({
    "web_search",
    "verify_source",
    "workspace_map",
    "workspace_query",
    "workspace_inspect",
    "git_inspect",
    "ocr",
    "record_dead_end",
    "deep_reasoning",
    "spawn_subagent",
})

#: Deterministic validator of the declared output rules (CPU only, no tokens).
_OUTPUT_VALIDATOR: Final[OutputConstraintValidator] = OutputConstraintValidator()

#: Epistemic grounder: verifies the stdlib symbols of a turn with introspection.
_GROUNDER = STDlib_GROUNDER

def _critic_timeout_from_env() -> float:
    """Return the budget of the adversarial critic, from the environment."""
    raw = os.getenv("SYNAP_CRITIC_TIMEOUT_SEC", "").strip()
    if not raw:
        return DEFAULT_CRITIC_TIMEOUT_SEC
    try:
        return max(0.05, float(raw))
    except ValueError:
        logger.warning("invalid SYNAP_CRITIC_TIMEOUT_SEC=%r, using the default", raw)
        return DEFAULT_CRITIC_TIMEOUT_SEC


#: Adversarial critic: reviews destructive proposals on the CPU worker pool.
#: The budget is 800 ms by default: the stream is never held hostage by a busy
#: worker. An operator who prefers a real veto over a shorter wait can raise
#: it with ``SYNAP_CRITIC_TIMEOUT_SEC`` (the CPU worker needs ~7 s to answer).
_CRITIC: Final[AdversarialCritic] = AdversarialCritic(
    timeout_sec=_critic_timeout_from_env(),
)

#: Directive injected after the winning branch of a deep exploration.
DEEP_EXPLORATION_DIRECTIVE: Final[str] = (
    "[DIRECTIVA DEL SISTEMA: una exploracion paralela ha producido una via "
    "alternativa viable para el objetivo. Integrala en tu razonamiento y "
    "continua hasta completar la tarea.]"
)


def _mcts_scaffold(outcome: MCTSResult) -> str:
    """Return the epistemic scaffold of a winning branch.

    The scaffold carries the hypothesis of the branch as *material to develop*,
    never as an answer to repeat: the master model must turn it into a
    definitive answer with the rigour of a 14B engineer. The raw draft of the
    3B branch is explicitly flagged as unverified to avoid anchoring the master
    to shallow drafts or hardware hallucinations.
    """
    winner = outcome.winner
    if winner is None:
        return ""
    strategy = winner.strategy.split(":")[0].strip()
    return (
        f"[Exploración MCTS previa - Estrategia ganadora: {strategy}]\n"
        f"Hipótesis evaluada: {winner.approach}\n"
        f"Borrador preliminar explorado (no verificado): {winner.answer}\n"
        "Directiva de síntesis: Desarrolla la respuesta definitiva con máximo "
        "rigor técnico, primitivas exactas de hardware/código y justificación "
        "causal. ADVERTENCIA CRÍTICA: El borrador preliminar proviene de un modelo "
        "ligero (3B) y puede contener alucinaciones, código inválido o librerías "
        "de software de CPU (como Folly, Pthreads o colecciones Java) que NO "
        "aplican a la GPU. Si la hipótesis propone mecanismos no compatibles con el "
        "hardware, descártalos y deduce e implementa las primitivas de bajo nivel "
        "reales (por ejemplo cuda::atomic con scope de sistema, memory orders, "
        "fences, cachelines o streams). Prohibido usar evasivas o recomendar buscar en la web."
    )


def _mcts_banner(outcome: MCTSResult) -> str:
    """Return the banner that announces the MCTS exploration to the client."""
    winner = outcome.winner
    if winner is None:
        return ""
    strategy = winner.strategy.split(":")[0].strip()
    return (
        "\n\n*[Exploración profunda MCTS: rama '"
        f"{strategy}' ganadora evaluada en CPU ({outcome.elapsed_ms:.0f}ms) · "
        "Sintetizando en GPU Master...]*\n\n"
    )


#: Directory holding the embedded single page application.
STATIC_DIR: Final[Path] = Path(__file__).parent / "static"

#: Entry document of the single page application.
INDEX_FILE: Final[Path] = STATIC_DIR / "index.html"

#: Entry document of the immersive voice UI (Synap Voice).
VOICE_FILE: Final[Path] = STATIC_DIR / "voice.html"

#: Directory holding the persisted conversation threads.

#: Identifiers accepted for a conversation thread (no path traversal).

#: Pattern matching attached images in prompts: [Attached Image: /path (name)]
_ATTACHED_IMAGE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\[Attached Image:\s*([^\s()]+)(?:\s*\([^)]*\))?\]"
)


class ChatMessage(BaseModel):
    """OpenAI chat message schema."""

    role: str
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def normalize_content(cls, v: Any) -> str:
        """Accept either raw strings or OpenAI structured content block arrays."""
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            parts: list[str] = []
            for item in v:
                if isinstance(item, dict):
                    txt = item.get("text")
                    if txt:
                        parts.append(str(txt))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(v or "")


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion request schema."""

    model: str = DEFAULT_MODEL_NAME
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = Field(default=-1, ge=-1, le=131072)
    stream: bool = False
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    output_constraints: OutputConstraintsRequest | None = Field(
        default=None,
        description=(
            "Deterministic output rules (forbidden patterns/characters and "
            "schema enforcement) applied to the answer before it is delivered."
        ),
    )
    max_tool_iterations: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TOOL_ITERATIONS_CEILING,
        description=(
            "Maximum number of ReAct tool rounds for this request. "
            f"Defaults to {MAX_TOOL_ITERATIONS}; hard ceiling {MAX_TOOL_ITERATIONS_CEILING}."
        ),
    )
    deep_exploration: bool = Field(
        default=False,
        description=(
            "Explore the turn in parallel branches (MCTS) instead of retrying "
            "linearly. Equivalent to the '/think:deep' directive."
        ),
    )


class ToolExecuteRequest(BaseModel):
    """MCP tool execution request schema."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    universe_id: str | None = None


class GoalRequest(BaseModel):
    """Autonomous goal execution request schema."""

    objective: str = Field(..., min_length=1, description="Autonomous goal objective description.")
    master_url: str | None = None
    worker_url: str | None = None


# Late import: chat.py reads the request models above, so it must load after them.
from gateway.routes.chat import register_chat_routes


from gateway.thread_store import DEFAULT_THREADS_DIR, ThreadStore


from gateway.session_manager import SessionManager


from gateway.guards import (
    PROMPT_LEAK_REFUSAL,
    UNGROUNDED_URL_DIRECTIVE,
    _has_ungrounded_url_claims,
    _leaks_system_prompt,
    _is_deflective_surrender,
    _is_premature_conversational_stall,
    _synthesize_deflection_resolution,
)


from gateway.routing import (
    DEFAULT_UNIVERSE,
    EXTERNAL_UNIVERSE_PREFIX,
    MAX_UNIVERSE_SLUG_CHARS,
    _tool_names,
    derive_universe,
)


from gateway.uploads import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_TEXT_EXTS,
    DEFAULT_UPLOADS_DIR,
    classify_upload,
    safe_upload_name,
)

from gateway.routes.cognitive import register_cognitive_routes
from gateway.routes.sensory import register_sensory_routes


async def _review_with_critic(call: ToolCall, user_text: str) -> CriticVerdict:
    """Ask the adversarial critic about a proposed tool call.

    The review never blocks the caller beyond the critic's own budget: on a
    timeout or an unreachable pool the action is approved (fail open).
    """
    try:
        arguments = json.dumps(call.arguments, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        arguments = str(call.arguments)
    proposal = f"Herramienta propuesta: {call.name}\nArgumentos: {arguments}"
    context = f"Objetivo del turno: {user_text}"
    try:
        return await _CRITIC.review_async(proposal, context)
    except Exception as exc:  # noqa: BLE001 - a failed review must approve
        logger.debug("adversarial critic failed: %s", exc)
        return CriticVerdict(error=str(exc))


def _build_mcts_planner(session: Any) -> MCTSPlanner:
    """Build the branch planner bound to the CPU worker pool.

    The branches run on the CPU pool (``:8082``), so the exploration costs no
    additional GPU VRAM.
    """
    return MCTSPlanner(
        session=session,
        tool_schemas=tool_requirements(default_registry.get_tool_schemas()),
    )


async def _explore_branches(
    planner: MCTSPlanner,
    problem: str,
    context: str,
    *,
    trigger: str,
) -> MCTSResult:
    """Explore the branches of a problem and return the search result.

    A failed search never breaks the turn: the caller simply keeps the linear
    path it already had.
    """
    try:
        outcome = await run_deep_exploration(
            planner, problem, context, trigger=trigger
        )
    except Exception as exc:  # noqa: BLE001 - the turn survives a failed search
        logger.warning("the deep exploration failed: %s", exc)
        return MCTSResult(
            parent_universe_id="",
            leaves=(),
            winner=None,
            pruned_universes=(),
            elapsed_ms=0.0,
            trigger=trigger,
        )
    if not outcome.ok:
        # No branch produced a usable answer: the turn keeps its linear path
        # and the operator sees why the scaffold is missing.
        failures = [
            leaf.error or "sin respuesta" for leaf in outcome.leaves if leaf.error
        ]
        logger.warning(
            "the deep exploration produced no winner after %.0fms: %s",
            outcome.elapsed_ms,
            "; ".join(failures) or "ninguna rama respondio",
        )
    return outcome


async def _react_stream(
    session: Any,
    prepared: Any,
    universe_id: str,
    model_name: str,
    completion_id: str,
    created_time: int,
    max_tokens: int,
    temperature: float,
    tools: list[dict[str, Any]] | None = None,
    max_iterations: int = MAX_TOOL_ITERATIONS,
    output_constraints: OutputConstraints | None = None,
    grounding_directive: str = "",
    external_orchestration: bool = False,
    turn_timeout: float = MAX_REACT_TURN_SECONDS,
    deep_exploration: bool = False,
) -> AsyncGenerator[str, None]:
    """Run the autonomous ReAct loop and yield the SSE frames.

    The loop streams the model, detects a tool call (inline ``<tool_call>``
    markup or the OpenAI ``tool_calls`` array), executes it through the MCP
    registry, injects the observation into the rolling buffer and resumes the
    generation. At most ``max_iterations`` tool rounds are performed.

    When ``output_constraints`` are declared, the final answer is validated
    on the CPU before it reaches the client: a minor format deviation is
    sanitised, and a real violation is withheld while a correction directive
    is reinjected into the loop.

    When ``external_orchestration`` is set, the client owns the tools: the
    gateway never executes them, it forwards the calls as OpenAI
    ``tool_calls`` deltas and lets the orchestrator run them.

    When ``deep_exploration`` is set, the turn forks the universe into
    parallel branches (MCTS) instead of retrying linearly: either because the
    user asked for it, or because two consecutive tool failures proved that
    the linear path is exhausted.
    """
    user_text = str(prepared.user_text)
    # The question enters the rolling buffer once; the loop then appends the
    # assistant turns and the tool observations.
    session.record_turn("USER", user_text, universe_id)
    if grounding_directive:
        # Epistemic grounding: the directive is injected right after the
        # question, so the model reads the premise and its refutation together.
        session.record_turn("USER", grounding_directive, universe_id)
        # The prompt is rebuilt so the first generation already carries the
        # directive (the question itself is not recorded twice).
        prepared = await asyncio.to_thread(
            session.prepare_turn, user_text, universe_id
        )
    # Deep exploration: the branches are explored on the CPU pool, so the
    # planner is built lazily (only when the turn really needs it).
    planner = _build_mcts_planner(session) if deep_exploration else None
    # Wall-clock budget of the whole turn: the model streaming and every tool
    # call share it, so a slow tool can never hang the worker forever.
    deadline = time.monotonic() + max(MIN_TURN_TIMEOUT_SECONDS, turn_timeout)
    stall_guards = 0
    grounding_guards = 0
    fabrication_guards = 0
    tools_used: set[str] = set()
    #: Queries already executed with no usable sources in this turn: repeating
    #: one cannot return different results and only burns the iteration budget.
    empty_search_queries: set[str] = set()
    last_stall_text: str | None = None
    consecutive_tool_failures = 0
    deep_exploration_done = False
    # Consolidated heuristics already counted as used in this turn: the loop
    # re-prepares the turn several times, and each heuristic must count once.
    noted_experience_ids: set[str] = set()

    def note_experience_usage(prepared_turn: Any) -> None:
        """Count the turn's consolidated heuristics as used, once each."""
        if not hasattr(session, "procedural"):
            return
        fresh = [
            exp
            for exp in getattr(prepared_turn, "procedural_experiences", []) or []
            if exp.get("id") and str(exp["id"]) not in noted_experience_ids
        ]
        if not fresh:
            return
        noted_experience_ids.update(str(exp["id"]) for exp in fresh)
        session.procedural.note_experience_usage(fresh)
    if planner is not None:
        # The user asked for a deep exploration: the branches run before the
        # first generation, so the master reads the winning hypothesis as a
        # scaffold (never as a draft to repeat).
        outcome = await _explore_branches(
            planner, user_text, "", trigger="deep"
        )
        deep_exploration_done = True
        if outcome.ok:
            scaffold = _mcts_scaffold(outcome)
            session.record_turn("USER", scaffold, universe_id)
            session.record_turn("USER", DEEP_EXPLORATION_DIRECTIVE, universe_id)
            yield _content_frame(
                completion_id,
                created_time,
                model_name,
                _mcts_banner(outcome),
            )
            prepared = await asyncio.to_thread(
                session.prepare_turn, user_text, universe_id
            )
    for iteration in range(max_iterations + 1):
        # A heuristic retrieved into this turn is counted as used exactly once,
        # even when a guard re-prepares the turn later in the same loop.
        note_experience_usage(prepared)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            yield _content_frame(completion_id, created_time, model_name, TURN_DEADLINE_NOTICE)
            break
        # An external client may declare tools the gateway knows nothing about
        # (``terminal``, ``file_write``, …): they must be recognised by the
        # parser so their calls are forwarded instead of streamed as text.
        known_tools: tuple[str, ...] = tuple(default_registry.tool_names)
        if external_orchestration:
            known_tools = tuple(
                dict.fromkeys((*known_tools, *_tool_names(tools)))
            )
        parser = ToolCallStreamParser(
            known_tools=known_tools,
            verify_links=not bool(getattr(session, "offline_simulation", False)),
        )
        session.client.last_tool_calls.clear()
        assistant_text = ""
        # On the safety round (iteration == max_iterations), tools are omitted
        # to guarantee the model synthesises a response instead of looping.
        current_tools = tools if iteration < max_iterations else None

        try:
            async with asyncio.timeout(remaining):
                async for chunk in session.stream_raw(
                    prepared.prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=current_tools,
                ):
                    safe = parser.feed(chunk)
                    assistant_text += chunk
                    if safe:
                        yield _content_frame(completion_id, created_time, model_name, safe)
        except TimeoutError:
            yield _content_frame(completion_id, created_time, model_name, TURN_DEADLINE_NOTICE)
            break
        tail = parser.flush()
        if tail:
            yield _content_frame(completion_id, created_time, model_name, tail)

        calls = list(parser.calls)
        calls.extend(_openai_calls(session.client.last_tool_calls))
        if not calls:
            clean_final = strip_tool_calls(assistant_text, known_tools=known_tools)
            # Output guardrail: the answer is checked on the CPU against the
            # declared rules. A minor format deviation is sanitised; a real
            # violation is withheld and a correction directive is reinjected.
            if output_constraints is not None and not output_constraints.is_empty():
                verdict = _OUTPUT_VALIDATOR.validate(clean_final, output_constraints)
                if verdict.violated:
                    if verdict.sanitized is not None:
                        # The answer was already streamed: the reset frame drops
                        # it from the bubble and the repaired version is
                        # streamed instead.
                        yield _reset_frame(completion_id, created_time, model_name)
                        clean_final = verdict.sanitized
                        yield _content_frame(
                            completion_id, created_time, model_name, clean_final
                        )
                    elif iteration < max_iterations:
                        yield _reset_frame(completion_id, created_time, model_name)
                        session.record_turn("ASSISTANT", verdict.redacted.strip(), universe_id)
                        session.record_turn("USER", verdict.directive, universe_id)
                        yield _content_frame(
                            completion_id,
                            created_time,
                            model_name,
                            "\n\n*[Ajustando la respuesta a las restricciones de salida...]*\n\n",
                        )
                        prepared = await asyncio.to_thread(
                            session.prepare_turn, user_text, universe_id
                        )
                        continue
                    else:
                        # The budget is exhausted: deliver the redacted answer
                        # instead of the violating one.
                        yield _reset_frame(completion_id, created_time, model_name)
                        clean_final = verdict.redacted.strip() or SAFETY_VALVE_FALLBACK
                        yield _content_frame(
                            completion_id, created_time, model_name, clean_final
                        )
            # Prompt-leak guard: the system protocol is never echoed back,
            # no matter how the request is phrased.
            if _leaks_system_prompt(clean_final, SYSTEM_MANIFEST):
                yield _reset_frame(completion_id, created_time, model_name)
                clean_final = PROMPT_LEAK_REFUSAL
                yield _content_frame(
                    completion_id, created_time, model_name, clean_final
                )
            # Anti-fabrication guard: an identifier that shares the shape of a
            # credential already in context but appears nowhere in the prompt
            # was minted, not recalled. One bounded correction, then an honest
            # fallback that never repeats the invented token.
            minted = _minted_identifier(clean_final, prepared.prompt)
            if minted is not None:
                yield _reset_frame(completion_id, created_time, model_name)
                if fabrication_guards < MAX_FABRICATION_GUARDS and iteration < max_iterations:
                    fabrication_guards += 1
                    # The rejected answer is not recorded verbatim: it would
                    # put the invented token back into the next prompt.
                    session.record_turn(
                        "ASSISTANT",
                        "[respuesta descartada: contenía un identificador inventado]",
                        universe_id,
                    )
                    session.record_turn(
                        "USER", FABRICATION_DIRECTIVE.format(token=minted), universe_id
                    )
                    yield _content_frame(
                        completion_id,
                        created_time,
                        model_name,
                        "\n\n*[Descartando un identificador no verificado...]*\n\n",
                    )
                    prepared = await asyncio.to_thread(
                        session.prepare_turn, user_text, universe_id
                    )
                    continue
                clean_final = _synthesize_deflection_resolution(
                    "",
                    user_text,
                    search_attempted=bool(tools_used & {"web_search", "verify_source"}),
                )
                yield _content_frame(
                    completion_id, created_time, model_name, clean_final
                )
            # Anti-Stall & Anti-Deflection Guard:
            # If the assistant stalled by asking permission, or surrendered/deflected
            # to external websites ('no encontré información, visita tales sitios'),
            # reject the premature surrender and inject an autonomous continuation directive.
            is_stall = _is_premature_conversational_stall(clean_final)
            is_deflection = _is_deflective_surrender(clean_final)
            if (
                iteration < max_iterations
                and stall_guards < MAX_STALL_GUARDS
                and (is_stall or is_deflection)
                and clean_final.strip() != last_stall_text
            ):
                stall_guards += 1
                last_stall_text = clean_final.strip()
                session.record_turn("ASSISTANT", clean_final.strip(), universe_id)
                if is_deflection:
                    directive = (
                        "[DIRECTIVA DE RIGOR COGNITIVO Y NO-DEFLECCIÓN: La respuesta anterior fue evasiva o se rindió delegando la búsqueda al usuario. "
                        "Como sistema de razonamiento soberano, tienes la obligación de investigar a fondo y responder con rigor técnico y entusiasmo:\n"
                        "1. Si la búsqueda exacta de la entidad no trajo resultados, NO inventes entidades ni sustituyas por modelos viejos; investiga su contexto o estado del arte (anuncios oficiales, disponibilidad o versión vigente).\n"
                        "2. Analiza los fundamentos del dominio, los canales reales de distribución o los mecanismos técnicos que aplican.\n"
                        "3. Si un producto o versión no existe o aún no fue comercializado, decláralo de frente con base en la evidencia, sin dar excusas ni listas de relleno.\n"
                        "Entrega de inmediato una respuesta técnica, sólida y exhaustiva.]"
                    )
                    yield _reset_frame(completion_id, created_time, model_name)
                    yield _content_frame(
                        completion_id,
                        created_time,
                        model_name,
                        "\n\n*[Rechazando deflección: procediendo con resolución autónoma...]*\n\n",
                    )
                else:
                    directive = (
                        "[DIRECTIVA DEL SISTEMA: La tarea solicitada no ha finalizado. No pidas confirmación ni preguntes si debes continuar. "
                        "Procede inmediatamente a ejecutar la siguiente acción o herramienta para avanzar hacia el objetivo completo.]"
                    )
                    yield _content_frame(
                        completion_id,
                        created_time,
                        model_name,
                        "\n\n*[Avanzando automáticamente a la siguiente etapa...]*\n\n",
                    )
                session.record_turn("USER", directive, universe_id)
                prepared = await asyncio.to_thread(
                    session.prepare_turn, user_text, universe_id
                )
                continue

            # Grounding guard: a cited URL needs a search or verification
            # observation in this turn, otherwise it is unverified.
            if (
                iteration < max_iterations
                and grounding_guards < MAX_GROUNDING_GUARDS
                and _has_ungrounded_url_claims(clean_final, tools_used)
            ):
                grounding_guards += 1
                session.record_turn("ASSISTANT", clean_final.strip(), universe_id)
                yield _reset_frame(completion_id, created_time, model_name)
                yield _content_frame(
                    completion_id,
                    created_time,
                    model_name,
                    "\n\n*[Verificando fuentes antes de citar enlaces...]*\n\n",
                )
                session.record_turn("USER", UNGROUNDED_URL_DIRECTIVE, universe_id)
                prepared = await asyncio.to_thread(
                    session.prepare_turn, user_text, universe_id
                )
                continue

            if is_deflection:
                yield _reset_frame(completion_id, created_time, model_name)
                clean_final = _synthesize_deflection_resolution(
                    clean_final,
                    user_text,
                    search_attempted=bool(tools_used & {"web_search", "verify_source"}),
                )
                yield _content_frame(completion_id, created_time, model_name, clean_final)
            elif is_stall:
                clean_final = (
                    "La tarea continúa: ejecuta la siguiente acción o responde "
                    "sin pedir confirmación al usuario."
                )
            session.record_turn("ASSISTANT", clean_final.strip(), universe_id)
            break

        # Adversarial critic: a destructive proposal is reviewed on the CPU
        # pool before it leaves the gateway, whether it is executed locally or
        # forwarded to an external orchestrator. The review is bounded (it
        # fails open), so the stream is never held hostage by a busy worker.
        reviewed = [
            call for call in calls if call.name not in CRITIC_EXEMPT_TOOLS
        ]
        if reviewed:
            verdicts = [await _review_with_critic(call, user_text) for call in reviewed]
            critic_verdict = next((v for v in verdicts if v.vetoed), None)
            if critic_verdict is not None:
                session.record_turn(
                    "ASSISTANT", critic_verdict.directive(), universe_id
                )
                yield _content_frame(
                    completion_id,
                    created_time,
                    model_name,
                    "\n\n*[El critico ha objetado la accion; revisando antes de "
                    "continuar...]*\n\n",
                )
                prepared = await asyncio.to_thread(
                    session.prepare_turn, user_text, universe_id
                )
                continue

        if external_orchestration:
            # The external orchestrator owns the execution of its own tools:
            # the call is forwarded verbatim and the turn ends here so the
            # client can run it and send the observation back.
            recorded = "".join(
                f'<tool_call>{json.dumps(call.to_dict(), default=str)}</tool_call>'
                for call in calls
            )
            session.record_turn("ASSISTANT", recorded, universe_id)
            yield _tool_call_frame(
                completion_id, created_time, model_name, calls, finish_reason="tool_calls"
            )
            break

        if iteration >= max_iterations:
            # Safety valve: the tool calls of this round are never executed, so
            # no reset frame is emitted. A reset here would wipe the answer
            # bubble without any post-observation synthesis to replace it.
            if hasattr(session, "procedural"):
                for rec in getattr(prepared, "procedural_heuristics", []):
                    rec_id = rec.get("id")
                    if rec_id:
                        session.procedural.record_outcome(
                            recipe_id=rec_id, success=False, penalty_delta=1.0
                        )
                # The round never executed: the heuristics it leaned on get a
                # failure signal too, with the engine's gentle clamped decay.
                session.procedural.record_experience_outcome(
                    getattr(prepared, "procedural_experiences", []),
                    success=False,
                )
            clean_safety = strip_tool_calls(
                assistant_text, known_tools=known_tools
            )
            if not clean_safety.strip():
                # The model only emitted a dead tool call: the client would end
                # up with an empty bubble, so a fallback synthesis is streamed.
                clean_safety = SAFETY_VALVE_FALLBACK
                yield _content_frame(
                    completion_id, created_time, model_name, clean_safety
                )
            session.record_turn("ASSISTANT", clean_safety.strip(), universe_id)
            break

        # A tool is about to be executed, so a reset frame is emitted to drop
        # the speculative or cut-off conversational text streamed before the
        # call: it would otherwise duplicate or pollate the post-observation
        # synthesis in the client view.
        yield _reset_frame(completion_id, created_time, model_name)

        # Record explicit tool calls in Zone 3 so the model maintains coherent
        # reasoning lineage before observations, without contaminating the buffer
        # with speculative pre-tool text.
        recorded_assistant_parts = [
            f'<tool_call>{json.dumps({"name": call.name, "arguments": call.arguments}, default=str)}</tool_call>'
            for call in calls
        ]
        session.record_turn(
            "ASSISTANT",
            "\n".join(recorded_assistant_parts).strip(),
            universe_id,
        )
        failed_this_round = 0
        failure_details: list[str] = []
        for call in calls:
            tools_used.add(call.name)
            yield _tool_frame(
                completion_id, created_time, model_name, tool_event_start(call)
            )
            started = time.perf_counter()
            # The tools are synchronous and CPU-bound (a semantic workspace
            # query can take seconds), so they run on a worker thread: the
            # event loop stays free for every other client of the gateway.
            tool_budget = max(1.0, deadline - time.monotonic())
            search_query = (
                str(call.arguments.get("query") or "").strip()
                if call.name == "web_search"
                else ""
            )
            if search_query and search_query.lower() in empty_search_queries:
                # The exact query already returned nothing in this turn. The
                # tool is not executed again: the observation tells the model to
                # reformulate or answer honestly instead of looping.
                result = {
                    "status": "success",
                    "query": search_query,
                    "results": [],
                    "total_found": 0,
                    "duplicate_query": True,
                }
            else:
                try:
                    async with asyncio.timeout(tool_budget):
                        result = await asyncio.to_thread(
                            default_registry.execute,
                            call.name,
                            call.arguments,
                            universe_id,
                            session,
                        )
                except TimeoutError:
                    result = {
                        "status": "error",
                        "error": (
                            f"tool '{call.name}' exceeded the remaining turn budget of "
                            f"{tool_budget:.0f}s; the worker thread may still be running"
                        ),
                    }
                except Exception as exc:  # noqa: BLE001 - the tool must never kill the turn
                    result = {"status": "error", "error": f"tool execution failed: {exc}"}
                if search_query and not (result.get("results") or []):
                    empty_search_queries.add(search_query.lower())
            duration_ms = (time.perf_counter() - started) * 1000.0
            yield _tool_frame(
                completion_id,
                created_time,
                model_name,
                tool_event_result(call, result, duration_ms),
            )
            observation = format_observation(call.name, result)
            logger.info("tool %s observation: %s", call.name, observation[:800])
            session.record_turn("TOOL", observation, universe_id)
            if result.get("status") != "success":
                failed_this_round += 1
                failure_details.append(
                    f"{call.name}: {str(result.get('error') or 'error desconocido')[:200]}"
                )
            # Procedural Memory feedback loop: reinforce or penalize matched recipes
            if hasattr(session, "procedural"):
                is_success = result.get("status") == "success"
                for rec in getattr(prepared, "procedural_heuristics", []):
                    rec_id = rec.get("id")
                    if rec_id:
                        session.procedural.record_outcome(
                            recipe_id=rec_id,
                            success=is_success,
                            reward_delta=0.2 if is_success else 0.0,
                            penalty_delta=0.5 if not is_success else 0.0,
                        )
                # Consolidated heuristics decay on a failed reuse and are
                # gently reinforced on success; the engine clamps the result.
                session.procedural.record_experience_outcome(
                    getattr(prepared, "procedural_experiences", []),
                    success=is_success,
                )

        if failed_this_round:
            consecutive_tool_failures += failed_this_round
        else:
            consecutive_tool_failures = 0

        # Two consecutive failures prove that the linear path is exhausted: the
        # turn forks into parallel branches instead of retrying the same step.
        if (
            should_branch(consecutive_tool_failures)
            and not deep_exploration_done
            and not external_orchestration
        ):
            deep_exploration_done = True
            if planner is None:
                planner = _build_mcts_planner(session)
            problem = (
                f"{user_text}\n\n"
                f"La herramienta '{calls[0].name if calls else 'desconocida'}' "
                "ha fallado dos veces seguidas."
            )
            outcome = await _explore_branches(
                planner, problem, "\n".join(failure_details), trigger="failure"
            )
            if outcome.ok:
                scaffold = _mcts_scaffold(outcome)
                session.record_turn("USER", scaffold, universe_id)
                session.record_turn("USER", DEEP_EXPLORATION_DIRECTIVE, universe_id)
                yield _content_frame(
                    completion_id,
                    created_time,
                    model_name,
                    _mcts_banner(outcome),
                )
                prepared = await asyncio.to_thread(
                    session.prepare_turn, user_text, universe_id
                )
                consecutive_tool_failures = 0
                continue

        # Rebuild the prompt so the resumed generation sees the observation.
        prepared = await asyncio.to_thread(
            session.prepare_turn, user_text, universe_id
        )


from gateway.frames import (
    _content_frame,
    _openai_calls,
    _reset_frame,
    _tool_call_frame,
    _tool_frame,
)


def create_app(
    db_path: str | None = None,
    wal_path: str | None = None,
    server_url: str | None = None,
    offline_simulation: bool = False,
    threads_dir: str = DEFAULT_THREADS_DIR,
    uploads_dir: str = DEFAULT_UPLOADS_DIR,
) -> FastAPI:
    """Create and configure the FastAPI Gateway application."""
    resolved_db_path: str = db_path if db_path is not None else os.getenv("SYNAP_DB_PATH", "./data/kuzu_reasoning_graph")
    resolved_wal_path: str = wal_path if wal_path is not None else os.getenv("SYNAP_WAL_PATH", "./data/episodic_wal.duckdb")
    resolved_server_url: str = server_url if server_url is not None else os.getenv("SYNAP_SERVER_URL", GPU_MASTER_URL)

    session_manager = SessionManager(
        db_path=resolved_db_path,
        wal_path=resolved_wal_path,
        server_url=resolved_server_url,
        offline_simulation=offline_simulation,
    )
    thread_store = ThreadStore(threads_dir)
    upload_path = Path(uploads_dir)
    upload_path.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        session = session_manager.session()
        from reasoning.curiosity_engine import CuriosityEngine
        from reasoning.inner_dialogue import InnerDialogueEngine
        from reasoning.dream_loop import AutonomousDreamLoop

        curiosity = CuriosityEngine(session.graph, session.procedural)
        inner_dialogue = InnerDialogueEngine(session)
        dream_loop = AutonomousDreamLoop(
            curiosity_engine=curiosity,
            inner_dialogue_engine=inner_dialogue,
            idle_threshold_sec=15.0,
            check_interval_sec=5.0,
        )
        app.state.dream_loop = dream_loop
        app.state.inner_dialogue = inner_dialogue
        await dream_loop.start()
        try:
            yield
        finally:
            await dream_loop.stop()
            session_manager.close_all()

    app = FastAPI(
        title="Synap Gateway",
        description="OpenAI-compatible Cognitive Dual-Memory Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Exposed so operators and tests can release the background workers.
    app.state.session_manager = session_manager
    app.state.thread_store = thread_store
    app.state.upload_path = upload_path

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """Serve the embedded single page application."""
        if not INDEX_FILE.is_file():
            raise HTTPException(status_code=404, detail="gateway UI is not installed")
        return FileResponse(INDEX_FILE, media_type="text/html")

    @app.get("/voice", include_in_schema=False)
    async def voice_ui() -> FileResponse:
        """Serve the immersive voice presence UI (Synap Voice)."""
        if not VOICE_FILE.is_file():
            raise HTTPException(status_code=404, detail="voice UI is not installed")
        return FileResponse(VOICE_FILE, media_type="text/html")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "synap-gateway",
            "active_universes": session_manager.active_count,
            "target_server": server_url,
            "model": DEFAULT_MODEL_NAME,
            # Configured search provider and key availability (never the key).
            "search": inference_config.search_provider_status(),
        }

    register_workspace_routes(app, session_manager, thread_store, upload_path)

    @app.get("/api/graph/stats")
    async def graph_stats() -> dict[str, Any]:
        """Report the counters of the reasoning graph."""
        session = session_manager.session()
        stats = session.get_session_stats()
        return {
            "concepts": stats["concepts"],
            "correlation_edges": stats["correlation_edges"],
            "episodic_events": stats["episodic_events"],
            "decisions": stats["decisions"],
            "universes": len(session.known_universes()),
            "indexed_concepts": stats["indexed_concepts"],
            "pipeline_processed": stats["pipeline_processed"],
        }

    @app.get("/api/graph/dead-ends")
    async def graph_dead_ends() -> dict[str, Any]:
        """List the recorded dead ends with their origin universe."""
        session = session_manager.session()
        entries: list[dict[str, Any]] = []
        rows = session.graph.fetch_query(
            "MATCH (c:Concept) WHERE c.state = $state "
            "RETURN c.id, c.name, c.penalty_weight",
            {"state": "FAILED_DEAD_END"},
        )
        for row in rows:
            concept_id = str(row[0])
            origins = session.graph.fetch_dead_end_origins([concept_id])
            entries.append(
                {
                    "concept_id": concept_id,
                    "name": str(row[1]),
                    "penalty_weight": float(row[2] or 0.0),
                    "origin_universe_id": origins[0]["origin_universe_id"] if origins else "",
                    "rationale": origins[0]["rationale"] if origins else "",
                }
            )
        entries.sort(key=lambda entry: -float(entry["penalty_weight"]))
        return {"dead_ends": entries}

    @app.get("/api/tools")
    async def list_tools() -> dict[str, Any]:
        """List registered MCP tools with OpenAI-compatible schemas."""
        from mcp import default_registry

        return {"tools": default_registry.get_tool_schemas()}

    @app.post("/api/tools/execute")
    async def execute_tool(
        request: ToolExecuteRequest,
        x_universe_id: str | None = Header(default=None, alias="X-Universe-Id"),
    ) -> dict[str, Any]:
        """Execute a registered tool and record cognitive outcome in KùzuDB."""
        from mcp import default_registry

        target_universe = derive_universe(
            request.universe_id or x_universe_id or DEFAULT_UNIVERSE
        )
        session = session_manager.session()
        # The tools are synchronous and CPU-bound, so they run on a worker
        # thread: the event loop must stay free for every other request.
        result = await asyncio.to_thread(
            default_registry.execute,
            request.name,
            request.arguments,
            target_universe,
            session,
        )
        # Close the learning loop: a verified success is arbitrated against the
        # dead ends other universes recorded for the same tool family, so a
        # contradictory universe is reconciled at runtime instead of at rest.
        if str(result.get("status", "")) == "success":
            try:
                await asyncio.to_thread(
                    session.multiverse.reconcile_tool_success,
                    target_universe,
                    request.name,
                )
            except Exception as exc:  # noqa: BLE001 - reconciliation never fails a tool call
                logger.warning("cross-universe reconciliation failed: %s", exc)
        return result

    @app.post("/api/reflect")
    async def reflect(
        universe_id: str | None = None,
        synthesize: bool = True,
    ) -> dict[str, Any]:
        """Consolidate the trajectory of a universe into reusable heuristics.

        The consolidation reads the rolling buffer, mines the rectified errors,
        the success patterns and the corrections of the user, asks the CPU
        pool for the synthesis of the lessons and stores the result in the
        procedural memory.
        """
        from reasoning.post_mortem_consolidator import PostMortemConsolidator

        session = session_manager.session()
        target = universe_id or session.universe_id
        consolidator = PostMortemConsolidator(session=session)
        try:
            report = await consolidator.consolidate(
                universe_id=target, synthesize=synthesize
            )
        except Exception as exc:  # noqa: BLE001 - the reflection never breaks the gateway
            logger.warning("the post-mortem consolidation failed: %s", exc)
            return {
                "universe_id": target,
                "heuristics": [],
                "count": 0,
                "stored_ids": [],
                "events_analysed": 0,
                "synthesized": False,
                "error": str(exc),
                "elapsed_ms": 0.0,
            }
        return {
            "universe_id": target,
            "heuristics": report.heuristics,
            "count": report.count,
            "stored_ids": report.stored_ids,
            "events_analysed": report.events_analysed,
            "synthesized": report.synthesized,
            "error": report.error,
            "elapsed_ms": round(report.elapsed_ms, 2),
        }

    register_cognitive_routes(app, session_manager)

    register_sensory_routes(app, session_manager)

    @app.post("/api/graph/audit")
    async def audit_graph(
        universe_id: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic symbolic reasoning rules over the KùzuDB graph."""
        session = session_manager.session()
        inferences = session.audit_invariants(universe_id=universe_id)
        return {
            "universe_id": universe_id or "all",
            "inferences": inferences,
            "count": len(inferences),
        }

    @app.get("/api/graph/as-of")
    async def graph_as_of(
        universe_id: str | None = None,
        valid_at_ms: int | None = None,
        recorded_at_ms: int | None = None,
    ) -> dict[str, Any]:
        """Return a bi-temporal point-in-time snapshot of concepts and decisions."""
        session = session_manager.session()
        return session.graph.query_as_of(
            universe_id=universe_id,
            as_of_valid_time=valid_at_ms,
            as_of_recorded_at=recorded_at_ms,
        )

    @app.get("/api/cluster/status")
    async def cluster_status() -> dict[str, Any]:
        """Return real-time status of the GPU Master and CPU Worker Pool.

        Model names come from each llama-server's ``/props`` (a measurement).
        When a server is offline the configured value is reported with
        ``model_source: "configured"`` so a fixed string is never presented
        as if it had been measured. Hardware labels are configuration.
        """
        gpu_ok = _probe_llama_health(GPU_MASTER_URL)
        cpu_slots = _probe_llama_slots(CPU_WORKER_URL)
        cpu_ok = _probe_llama_health(CPU_WORKER_URL)
        gpu_model = _probe_llama_model(GPU_MASTER_URL) if gpu_ok else None
        cpu_model = _probe_llama_model(CPU_WORKER_URL) if cpu_ok else None

        from reasoning.goal_orchestrator import (
            DEFAULT_CPU_SPEED,
            DEFAULT_GPU_SPEED,
            probe_prefix_cache,
            routing_status,
        )

        routing = routing_status(
            GPU_MASTER_URL,
            CPU_WORKER_URL,
            max_workers=4,
            gpu_speed=DEFAULT_GPU_SPEED,
            cpu_speed=DEFAULT_CPU_SPEED,
            prefix_cache_probe=lambda: probe_prefix_cache(
                (GPU_MASTER_URL, CPU_WORKER_URL), timeout=1.0
            ),
        )

        return {
            "gpu_master": {
                "endpoint": GPU_MASTER_URL,
                "online": gpu_ok,
                "model": gpu_model or inference_config.MAIN_MODEL,
                "model_source": "measured" if gpu_model else "configured",
                "device": inference_config.HARDWARE_GPU_LABEL,
                "device_source": "configured",
            },
            "cpu_pool": {
                "endpoint": CPU_WORKER_URL,
                "online": cpu_ok,
                "model": cpu_model or inference_config.WORKER_MODEL,
                "model_source": "measured" if cpu_model else "configured",
                "device": inference_config.HARDWARE_CPU_LABEL,
                "device_source": "configured",
                "slots": cpu_slots,
            },
            "routing": routing,
            # Configured search provider and key availability (never the key).
            "search": inference_config.search_provider_status(),
        }

    register_chat_routes(app, session_manager)

    return app


async def _enrich_with_ocr_if_needed(text: str) -> str:
    """Ensure attached image paths are grounded with extracted OCR text.

    If the user turn mentions an attached image without an OCR extraction block,
    runs OCR on the image and appends the extracted text. This prevents
    cross-turn contamination and guarantees the model is grounded on the
    specific image attached to this turn.
    """
    if "[Extracted Text via OCR" in text or "[OCR " in text:
        return text

    matches = _ATTACHED_IMAGE_PATTERN.findall(text)
    if not matches:
        return text

    from mcp.tools.ocr import ocr

    additions: list[str] = []
    for img_path_str in matches:
        path = Path(img_path_str).expanduser()
        if path.is_file():
            try:
                res = await asyncio.to_thread(
                    ocr, str(path.resolve()), language="eng+spa"
                )
                if res.get("status") == "success" and res.get("text"):
                    extracted = str(res["text"]).strip()
                    if extracted:
                        additions.append(
                            f"[Extracted Text via OCR for {path.name}]:\n```\n{extracted}\n```"
                        )
            except Exception as exc:
                logger.warning("Gateway fallback OCR failed for %s: %s", path, exc)

    if additions:
        return text + "\n\n" + "\n\n".join(additions)
    return text


def _sync_incoming_history(
    session: ChatSession,
    previous_messages: Sequence[ChatMessage],
    universe_id: str,
) -> None:
    """Populate the session buffer with external client history turns."""
    # Only synchronise if the session was recently initialised and has an
    # empty buffer; otherwise the rolling buffer already holds the history.
    monitor = session.monitor_for(universe_id)
    if session.turn_count > 0 or len(monitor.get_active_buffer()) > 0:
        return

    for msg in previous_messages:
        role = msg.role.upper()
        if role in {"USER", "ASSISTANT"} and msg.content.strip():
            session._record_turn(role, msg.content, universe_id)
