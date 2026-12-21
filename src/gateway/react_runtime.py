"""The ReAct turn runtime: streaming loop, guards, critic and MCTS helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, AsyncGenerator, Final

from inference import config as inference_config
from mcp.guardrails import OutputConstraintValidator, OutputConstraints
from mcp.registry import default_registry
from reasoning.adversarial_critic import (
    DEFAULT_CRITIC_TIMEOUT_SEC,
    AdversarialCritic,
    CriticVerdict,
)
from reasoning.mcts_planner import MCTSPlanner, MCTSResult, tool_requirements

from core.session import SYSTEM_MANIFEST

from gateway.frames import (
    _content_frame,
    _openai_calls,
    _reset_frame,
    _tool_call_frame,
    _tool_frame,
)
from gateway.guards import (
    PROMPT_LEAK_REFUSAL,
    UNGROUNDED_URL_DIRECTIVE,
    _has_ungrounded_url_claims,
    _is_deflective_surrender,
    _is_premature_conversational_stall,
    _leaks_system_prompt,
    _synthesize_deflection_resolution,
)
from gateway.react import (
    MAX_TOOL_ITERATIONS,
    ToolCall,
    ToolCallStreamParser,
    format_observation,
    run_deep_exploration,
    should_branch,
    strip_tool_calls,
    tool_event_result,
    tool_event_start,
)
from gateway.routing import _tool_names

logger = logging.getLogger("synap.gateway")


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
_OUTPUT_VALIDATOR: Final[OutputConstraintValidator] = OutputConstraintValidator()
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
    planner = _planner_for(session) if deep_exploration else None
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
                planner = _planner_for(session)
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


def _planner_for(session: Any) -> MCTSPlanner:
    """Build a planner through ``gateway.server`` so monkeypatches keep working."""
    from gateway import server

    return server._build_mcts_planner(session)
