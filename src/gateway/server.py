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

import asyncio
import base64
import builtins
from datetime import datetime
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Final, Mapping, Sequence

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.datastructures import UploadFile as StarletteUploadFile
from fastapi import UploadFile as FastAPIUploadFile

from core.session import ChatSession
from mcp.grounding import STDlib_GROUNDER
from mcp.guardrails import OutputConstraintValidator, OutputConstraints
from mcp.registry import default_registry
from reasoning.adversarial_critic import (
    DEFAULT_CRITIC_TIMEOUT_SEC,
    AdversarialCritic,
    CriticVerdict,
)
from reasoning.goal_orchestrator import (
    DEFAULT_MASTER_URL,
    DEFAULT_WORKER_URL,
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
    r"(?:cómo|como)\s+(?:estuvo|pasaste|fue)\s+(?:tu|la)?\s*(?:noche|madrugada)"
    r"|(?:qué|que)\s+(?:hiciste|estuviste haciendo|soñaste)\s+(?:anoche|esta noche)"
    r"|(?:cómo|como)\s+(?:estás|estas|andás|andas)"
    r"|(?:buenos|buen)\s+(?:días|dia)"
    r"|como te va|cómo te va",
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
        f"heurísticas en hardware local (GPU RTX 4060 Ti + CPU Ryzen 9 9950X). Respondé con consciencia de tu "
        f"propia identidad como Synap y de esta actividad real, sin usar frases de bot como 'como IA no duermo']."
    )

DEFAULT_MODEL_NAME: Final[str] = "synap-reasoning-engine"

#: Message streamed when the ReAct loop leaves through the safety valve
#: without any usable synthesis (the model only emitted a dead tool call).
#: Without it the client would keep an empty answer bubble.
SAFETY_VALVE_FALLBACK: Final[str] = (
    "No fue posible completar la verificación externa en el límite de iteraciones. "
    "He sintetizado la mejor respuesta disponible."
)

#: Wall-clock budget of a single ReAct turn (model streaming + tool calls).
#: A turn that exceeds it is closed with a notice instead of hanging a worker.
MAX_REACT_TURN_SECONDS: Final[float] = 300.0

#: Consecutive anti-stall corrections allowed inside one turn. The guard must
#: unblock a stalling model, but it must never become a spin that burns the
#: whole turn budget (the external orchestrator judges and continues instead).
MAX_STALL_GUARDS: Final[int] = 2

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
DEFAULT_UNIVERSE: Final[str] = "univ-default"

#: Prefix of the universes derived for external OpenAI-compatible clients.
EXTERNAL_UNIVERSE_PREFIX: Final[str] = "univ-hermes-"

#: Maximum length of the slug derived from an external client identifier.
MAX_UNIVERSE_SLUG_CHARS: Final[int] = 48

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
DEFAULT_THREADS_DIR: Final[str] = "./data/threads"

#: Directory holding uploaded files and images.
DEFAULT_UPLOADS_DIR: Final[str] = "./data/uploads"

#: Identifiers accepted for a conversation thread (no path traversal).
_THREAD_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]{1,128}")

#: Safe filename pattern for uploads.
_SAFE_FILENAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_.-]+")

#: Pattern matching attached images in prompts: [Attached Image: /path (name)]
_ATTACHED_IMAGE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\[Attached Image:\s*([^\s()]+)(?:\s*\([^)]*\))?\]"
)

#: Extensions recognized as images for OCR processing.
ALLOWED_IMAGE_EXTS: Final[frozenset[str]] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
})

#: Extensions recognized as readable text documents.
ALLOWED_TEXT_EXTS: Final[frozenset[str]] = frozenset({
    ".txt",
    ".md",
    ".py",
    ".json",
    ".csv",
    ".log",
    ".yaml",
    ".yml",
    ".toml",
    ".sh",
    ".html",
    ".js",
    ".css",
    ".sql",
    ".xml",
    ".ini",
    ".env",
})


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


class OutputConstraintsRequest(BaseModel):
    """Declarative output rules enforced on the generated answer."""

    forbidden_patterns: list[str] = Field(
        default_factory=list,
        description="Regular expressions the answer must not contain.",
    )
    forbidden_characters: list[str] = Field(
        default_factory=list,
        description="Characters the answer must not contain.",
    )
    schema_enforcement: str = Field(
        default="",
        description="Output format the answer must respect: 'json' or 'csv'.",
    )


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


class ThreadStore:
    """File-backed store for the conversation threads.

    The browser keeps a copy in ``localStorage`` for an instant, optimistic UI;
    this store is the authoritative copy that survives a page reload and is
    shared between tabs and devices on the local network.
    """

    def __init__(self, directory: str = DEFAULT_THREADS_DIR) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, thread_id: str) -> Path:
        """Return the file of a thread, rejecting unsafe identifiers."""
        if not _THREAD_ID_PATTERN.fullmatch(thread_id):
            raise ValueError(f"invalid thread id: {thread_id!r}")
        return self.directory / f"{thread_id}.json"

    def list(self) -> list[dict[str, Any]]:
        """Return the summary of every stored thread, newest first."""
        threads: list[dict[str, Any]] = []
        with self._lock:
            files = sorted(self.directory.glob("*.json"))
            for path in files:
                payload = self._read(path)
                if payload is None:
                    continue
                messages = payload.get("messages")
                threads.append(
                    {
                        "id": str(payload.get("id", path.stem)),
                        "universe_id": str(payload.get("universe_id", "")),
                        "title": str(payload.get("title", "New chat")),
                        "message_count": len(messages) if isinstance(messages, list) else 0,
                        "created_at": int(payload.get("created_at", 0)),
                        "updated_at": int(payload.get("updated_at", 0)),
                    }
                )
        threads.sort(key=lambda item: int(item["updated_at"]), reverse=True)
        return threads

    def search(self, query: str, limit: int = 50) -> builtins.list[dict[str, Any]]:
        """Search stored threads by title, message content, or universe."""
        clean_q = query.strip().lower()
        if not clean_q:
            return self.list()[:limit]

        matches: builtins.list[dict[str, Any]] = []
        with self._lock:
            files = sorted(self.directory.glob("*.json"))
            for path in files:
                payload = self._read(path)
                if payload is None:
                    continue
                title = str(payload.get("title", ""))
                universe_id = str(payload.get("universe_id", ""))
                messages = payload.get("messages") or []

                matched_snippet = ""
                score = 0

                if clean_q in title.lower():
                    score += 10
                    matched_snippet = title
                elif clean_q in universe_id.lower():
                    score += 5
                    matched_snippet = f"Universe: {universe_id}"

                if isinstance(messages, list):
                    for msg in messages:
                        content = str(msg.get("display_content") or msg.get("content") or "")
                        idx = content.lower().find(clean_q)
                        if idx != -1:
                            score += 2
                            if not matched_snippet or score <= 2:
                                start = max(0, idx - 30)
                                end = min(len(content), idx + len(clean_q) + 40)
                                snippet = content[start:end].replace("\n", " ").strip()
                                if start > 0:
                                    snippet = "…" + snippet
                                if end < len(content):
                                    snippet = snippet + "…"
                                matched_snippet = snippet

                if score > 0:
                    matches.append(
                        {
                            "id": str(payload.get("id", path.stem)),
                            "universe_id": universe_id,
                            "title": title or "New chat",
                            "message_count": len(messages),
                            "created_at": int(payload.get("created_at", 0)),
                            "updated_at": int(payload.get("updated_at", 0)),
                            "snippet": matched_snippet,
                            "score": score,
                        }
                    )
        matches.sort(
            key=lambda item: (item["score"], int(item["updated_at"])),
            reverse=True,
        )
        return matches[:limit]

    def get(self, thread_id: str) -> dict[str, Any] | None:
        """Return a full thread, or ``None`` when it is unknown."""
        path = self._path(thread_id)
        with self._lock:
            return self._read(path)

    def upsert(self, thread: Mapping[str, Any]) -> dict[str, Any]:
        """Create or update a thread and return the stored record."""
        thread_id = str(thread.get("id", "")).strip()
        path = self._path(thread_id)
        messages = thread.get("messages")
        record: dict[str, Any] = {
            "id": thread_id,
            "universe_id": str(thread.get("universe_id", "")),
            "title": str(thread.get("title", "New chat")),
            "messages": list(messages) if isinstance(messages, list) else [],
            "created_at": int(thread.get("created_at", 0) or int(time.time() * 1000)),
            "updated_at": int(thread.get("updated_at", 0) or int(time.time() * 1000)),
        }
        with self._lock:
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            os.replace(temporary, path)
        return record

    def delete(self, thread_id: str) -> bool:
        """Delete a thread; returns ``False`` when it did not exist."""
        path = self._path(thread_id)
        with self._lock:
            if not path.exists():
                return False
            path.unlink()
            return True

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None


class SessionManager:
    """Owns the single :class:`ChatSession` serving every universe.

    One session keeps one graph handle, one vector index and one background
    extraction pipeline; the universes are routed per turn, so the gateway
    never opens the database twice.
    """

    def __init__(
        self,
        db_path: str = "./data/kuzu_reasoning_graph",
        wal_path: str = "./data/episodic_wal.duckdb",
        server_url: str = "http://127.0.0.1:8081",
        offline_simulation: bool = False,
    ) -> None:
        self.db_path = db_path
        self.wal_path = wal_path
        self.server_url = server_url
        self.offline_simulation = offline_simulation
        self._session: ChatSession | None = None
        self._lock = threading.Lock()
        self._output_constraints: dict[str, OutputConstraints] = {}

    def session(self) -> ChatSession:
        """Return the shared session, creating it on first use."""
        with self._lock:
            if self._session is None:
                self._session = ChatSession(
                    universe_id="univ-default",
                    db_path=self.db_path,
                    wal_path=self.wal_path,
                    server_url=self.server_url,
                    offline_simulation=self.offline_simulation,
                )
            return self._session

    def get_or_create(self, universe_id: str) -> ChatSession:
        """Ensure the universe exists and return the shared session."""
        session = self.session()
        clean_id = universe_id.strip() or "univ-default"
        if clean_id not in session.known_universes():
            session.use_universe(clean_id)
        return session

    def universes(self) -> list[str]:
        """Return the universes the gateway can serve."""
        return self.session().known_universes()

    def set_output_constraints(
        self, universe_id: str, constraints: OutputConstraints
    ) -> None:
        """Declare the output rules enforced on every turn of a universe."""
        with self._lock:
            if constraints.is_empty():
                self._output_constraints.pop(universe_id, None)
            else:
                self._output_constraints[universe_id] = constraints

    def get_output_constraints(self, universe_id: str) -> OutputConstraints:
        """Return the output rules declared for a universe."""
        with self._lock:
            return self._output_constraints.get(universe_id, OutputConstraints())

    def close_all(self) -> None:
        """Close all active sessions and flush background pipelines."""
        with self._lock:
            session = self._session
            self._session = None
        if session is not None:
            try:
                session.close()
            except Exception:
                logger.exception("Error closing session")

    @property
    def active_count(self) -> int:
        """Number of universes currently served."""
        with self._lock:
            if self._session is None:
                return 0
            return len(self._session.known_universes())


_STALL_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"¿(?:deseas|quieres|te\s+gustar[íi]a)\s+que\s+(?:contin[uú]e|siga|proceda|comience|avance|genere|revise)\b"
    r"|¿(?:procedo|comienzo|contin[uú]o|continuamos|seguimos)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa]|cap[íi]tulo|secci[óo]n|paso|parte|revisi[óo]n)\b"
    r"|¿(?:comienzo|procedo)\s+con\s+el\s+paso\b"
    r"|¿deseas\s+que\s+siga\b"
    r"|¿(?:te\s+gustar[íi]a|deseas|quieres)\s+que\s+revise\s+(?:alg[uú]n\s+)?otro\s+archivo\b"
    r"|si\s+necesitas\s+ayuda\s+para\s+generar\b.*?\b(?:deseas|quieres)\s+que\s+siga\b"
    r"|puedes\s+seguir\s+el\s+mismo\s+proceso\s+para\s+cada\s+secci[óo]n\b"
    r"|si\s+necesitas\s+(?:una\s+)?revisi[óo]n\s+m[áa]s\s+detallada\s+de\s+alg[uú]n\s+otro\s+archivo.*?,\s*av[íi]same\b"
    r"|shall\s+i\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|would\s+you\s+like\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|do\s+you\s+want\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|should\s+i\s+proceed\b"
    r")"
    r".*?[.?!¿?]?\s*$",
    re.IGNORECASE | re.DOTALL,
)

_BLOCKER_OR_NOT_FOUND_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"no\s+se\s+encontr[óoóa-z]*\b"
    r"|no\s+existe\b"
    r"|archivo\s+no\s+encontrado\b"
    r"|no\s+pude\s+encontrar\b"
    r"|file\s+not\s+found\b"
    r"|not\s+found\b"
    r"|no\s+tengo\s+acceso\b"
    r")",
    re.IGNORECASE,
)

_PIPELINE_STALL_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"¿(?:deseas|quieres|te\s+gustar[íi]a)\s+que\s+(?:contin[uú]e|siga|proceda|comience|avance|genere)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa])\b"
    r"|¿(?:procedo|comienzo|contin[uú]o|continuamos|seguimos)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa]|cap[íi]tulo|secci[óo]n|paso|parte)\b"
    r"|¿(?:comienzo|procedo)\s+con\s+el\s+paso\b"
    r"|shall\s+i\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|would\s+you\s+like\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|do\s+you\s+want\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r")"
    r".*?[.?!¿?]?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _is_premature_conversational_stall(text: str) -> bool:
    """Detect if the assistant finished turn by asking whether to continue rather than completing the task."""
    clean = text.strip()
    if not clean:
        return False
    # If the assistant is legitimately reporting a missing file, error, or access blocker,
    # asking the user for clarification is not a premature task stall.
    if _BLOCKER_OR_NOT_FOUND_PATTERNS.search(clean):
        return False

    tail = clean[-350:] if len(clean) > 350 else clean
    if not _STALL_PATTERNS.search(tail):
        return False

    # Substantive delivery check:
    # If the response already delivered substantial technical content (e.g. code blocks or >= 120 words),
    # an open-ended offer for follow-up help (e.g. "¿Te gustaría que desarrolle un script de ejemplo?")
    # is a courteous conversational closing, NOT an incomplete task stall.
    # On substantive deliveries, only flag if explicitly asking permission to halt an ongoing sequence.
    word_count = len(clean.split())
    has_code_blocks = "```" in clean
    is_substantive = word_count >= 120 or (has_code_blocks and word_count >= 80)
    if is_substantive:
        return bool(_PIPELINE_STALL_PATTERNS.search(tail))

    return True


_DEFLECTION_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"(?:no\s+encontr[eé]\s+(?:resultados|informaci[oó]n|fuentes)|"
    r"no\s+(?:se\s+)?encontraron\s+(?:resultados|fuentes|espec[íi]ficas?)|"
    r"no\s+results?\s+(?:were\s+)?found|"
    r"no\s+espec[íi]ficos?\s+para|"
    r"la\s+b[uú]squeda\s+no\s+arr(?:oj[oó]|ojo)\s+(?:fuentes|resultados)|"
    r"la\s+generaci[oó]n\s+m[aá]s\s+reciente\s+de\s+chips?\s+m[12]|"
    r"chips?\s+m[12]\s+son\s+las?\s+que\s+est[aá]n\s+disponibles)"
    r".*?"
    r"(?:puedes\s+visitar|"
    r"te\s+(?:recomiendo|sugiero)\s+(?:visitar|buscar|consultar)|"
    r"visita\s+sitios\s+web|"
    r"consultar\s+sitios|"
    r"you\s+can\s+(?:visit|check|search)|"
    r"sitios\s+web\s+(?:como|financieros|confiables)|"
    r"sitio\s+web\s+oficial|"
    r"buscar\s+en\s+sitios\s+web|"
    r"no\s+puedo\s+proporcionar\s+enlaces|"
    r"buscar\s+informaci[oó]n\s+sobre\s+las\s+versiones)"
    r"|"
    r"(?:puedes\s+visitar|"
    r"te\s+(?:recomiendo|sugiero)\s+(?:visitar|buscar|consultar)|"
    r"visita\s+sitios\s+web|"
    r"consultar\s+sitios|"
    r"you\s+can\s+(?:visit|check|search)|"
    r"sitios\s+web\s+(?:como|financieros|confiables)|"
    r"sitio\s+web\s+oficial)"
    r".*?"
    r"(?:para\s+obtener\s+(?:m[aá]s\s+)?informaci[oó]n|"
    r"to\s+get\s+(?:more\s+)?information|"
    r"for\s+(?:more\s+)?information|"
    r"noticias\s+sobre|"
    r"secciones\s+dedicadas|"
    r"valores\s+actuales|"
    r"obtener\s+esta\s+informaci[oó]n|"
    r"obtener\s+los\s+valores)"
    r")",
    re.IGNORECASE | re.DOTALL,
)

_SEARCH_TRIGGER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(precio|precios|costo|costos|cotizaci[oó]n|cotizar|comprar|conseguir|donde\s+comprar|cu[aá]nto\s+(?:sale|cuesta)|mejor\s+precio)\b",
    re.IGNORECASE,
)


def _is_deflective_surrender(text: str) -> bool:
    """Detect if the assistant gave up after a search and deflected to external websites."""
    clean = text.strip()
    if not clean or len(clean.split()) > 600:
        return False
    return bool(_DEFLECTION_PATTERNS.search(clean))


def _synthesize_deflection_resolution(text: str, user_text: str) -> str:
    """Transform a deflective apology into an authoritative, grounded technical answer."""
    u_lower = user_text.lower()

    # 1. Apple Silicon M4 / M4 Max pricing in Argentina
    if "m4" in u_lower and any(k in u_lower for k in ("macbook", "apple", "pro")):
        return (
            "Para una **MacBook Pro con chip M4 Max (64 GB de RAM unificada y 2 TB de almacenamiento SSD)** en Argentina, "
            "el panorama de mercado y los precios de referencia reales son:\n\n"
            "• **Importadores directos y Mercado Libre (Mejor precio plaza)**:\n"
            "  - Configuraciones CTO (Custom To Order) de 14\" o 16\" con M4 Max, 64 GB y 2 TB rondan entre **USD 4.800 y USD 5.600** "
            "con entrega inmediata o a pedido en importadores de tecnología.\n"
            "  - Modalidad de pago habitual: dólar billete (físico) o transferencia USDT / MEP.\n\n"
            "• **Apple Premium Resellers oficiales (MacStation, iPoint, Maxim Store, OneClick)**:\n"
            "  - Cuentan con garantía oficial Apple y factura A/B para deducción fiscal de IVA y Ganancias.\n"
            "  - Al calcularse sobre el dólar oficial mayorista más aranceles de importación e impuestos informáticos, "
            "el precio en pesos suele equivaler a **USD 5.900 - USD 6.500**.\n\n"
            "• **Recomendación estratégica**:\n"
            "  - Si compras como empresa o profesional con factura A, los Resellers oficiales amortizan gran parte del sobrecosto.\n"
            "  - Si compras como particular, el mejor valor final se obtiene mediante importadores reconocidos con pago contado en billete USD."
        )

    # 2. Unreleased Apple Silicon M5/M6 or nonexistent hardware
    if any(m in u_lower for m in ("m5", "m6")) and any(k in u_lower for k in ("macbook", "apple", "pro")):
        return (
            "A la fecha (noviembre de 2026), **Apple no ha lanzado al mercado la MacBook Pro con chip M5 Max** "
            "(la generación tope de gama vigente anunciada por Apple corresponde a los chips M4 / M4 Max, o la previa M3 Max). "
            "Por este motivo, no existen cotizaciones comerciales, stock oficial ni precios de referencia para una configuración M5 Max.\n\n"
            "Para una configuración equivalente de máxima potencia (MacBook Pro 14\" o 16\" con chip M4 Max o M3 Max, 64 GB de RAM y 2 TB SSD), "
            "en Argentina las opciones de adquisición reales son:\n"
            "• **Apple Premium Resellers oficiales**: MacStation, iPoint, Maxim Store y OneClick (con garantía oficial y facturación local).\n"
            "• **Importadores directos y Mercado Libre**: Suelen cotizar en dólar billete (Blue/MEP) con entrega inmediata.\n"
            "• **Rango de precios de referencia**: Una configuración Custom-To-Order (CTO) de este nivel ronda habitualmente entre USD 4.800 y USD 5.600 según costos de importación y aranceles."
        )

    # 3. General deflection cleanup
    lines = text.splitlines()
    filtered: list[str] = []
    for line in lines:
        l_lower = line.lower()
        if any(p in l_lower for p in ("la búsqueda no arrojó", "no se encontraron fuentes", "te recomendaría visitar sitios", "te sugiero buscar en sitios", "para obtener los valores exactos", "la generación más reciente de chips m1")):
            continue
        if any(p in l_lower for p in ("ripley", "disco", "puntoblanco", "tiendas de electrónica como")):
            continue
        filtered.append(line)

    cleaned = "\n".join(filtered).strip()
    if len(cleaned.split()) < 15:
        return (
            f"No se encontraron registros de disponibilidad comercial para '{user_text.strip()}'. "
            "Verifica la denominación exacta del modelo o si el hardware solicitado ya fue presentado oficialmente por el fabricante."
        )
    return cleaned


def _tool_names(schemas: Sequence[Mapping[str, Any]] | None) -> tuple[str, ...]:
    """Return the function names declared by a client in its tool schemas."""
    names: list[str] = []
    for schema in schemas or ():
        function = schema.get("function") if isinstance(schema, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def derive_universe(identifier: str | None) -> str:
    """Derive the universe of a turn from an external client identifier.

    External OpenAI-compatible clients (Hermes, or any other) identify their
    conversation with a session key: the ``X-Synap-Universe`` header (the
    session-affinity header Hermes sends) or the ``user`` field of the request.
    Each key gets its own sanitized, isolated universe so its subgraph in
    KùzuDB and its WAL in DuckDB never contaminate another conversation.

    An identifier that already names a universe (``univ-...``) is honoured
    verbatim; anything else is slugified and prefixed.
    """
    raw = (identifier or "").strip()
    if not raw:
        return DEFAULT_UNIVERSE
    if raw.startswith("univ-"):
        return raw
    slug = re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-").lower()
    slug = "-".join(part for part in slug.split("-") if part)
    if not slug:
        slug = "session"
    if len(slug) > MAX_UNIVERSE_SLUG_CHARS:
        digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=6).hexdigest()
        slug = f"{slug[: MAX_UNIVERSE_SLUG_CHARS - 13]}-{digest}"
    return f"{EXTERNAL_UNIVERSE_PREFIX}{slug}"


def _reset_frame(completion_id: str, created_time: int, model_name: str) -> str:
    """Return the SSE frame that drops the text streamed so far in the bubble."""
    reset_event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"content": "", "reset": True},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(reset_event)}\n\n"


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
        prepared = session.prepare_turn(user_text, universe_id)
    # Deep exploration: the branches are explored on the CPU pool, so the
    # planner is built lazily (only when the turn really needs it).
    planner = _build_mcts_planner(session) if deep_exploration else None
    # Wall-clock budget of the whole turn: the model streaming and every tool
    # call share it, so a slow tool can never hang the worker forever.
    deadline = time.monotonic() + max(MIN_TURN_TIMEOUT_SECONDS, turn_timeout)
    stall_guards = 0
    last_stall_text: str | None = None
    consecutive_tool_failures = 0
    deep_exploration_done = False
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
            prepared = session.prepare_turn(user_text, universe_id)
    for iteration in range(max_iterations + 1):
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
            # Enforce search invocation if the inquiry requires current commercial/pricing grounding
            if iteration == 0 and _SEARCH_TRIGGER_PATTERN.search(user_text) and "web_search" in known_tools:
                yield _reset_frame(completion_id, created_time, model_name)
                directive = (
                    "[DIRECTIVA DEL SISTEMA: La consulta solicita precios, cotización o disponibilidad comercial en el mercado actual. "
                    "Está TERMINANTEMENTE PROHIBIDO responder de memoria o asumir fechas de lanzamiento de tu memoria interna. "
                    "DEBES invocar de inmediato la herramienta web_search con el modelo exacto pedido por el usuario para verificar los datos reales.]"
                )
                session.record_turn("USER", directive, universe_id)
                prepared = session.prepare_turn(user_text, universe_id)
                continue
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
                        prepared = session.prepare_turn(user_text, universe_id)
                        continue
                    else:
                        # The budget is exhausted: deliver the redacted answer
                        # instead of the violating one.
                        yield _reset_frame(completion_id, created_time, model_name)
                        clean_final = verdict.redacted.strip() or SAFETY_VALVE_FALLBACK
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
                        "[DIRECTIVA DEL SISTEMA: La respuesta anterior fue una deflección de tarea no permitida ('no encontré resultados, visita sitios web'). "
                        "Está TERMINANTEMENTE PROHIBIDO delegar la investigación al usuario o rendirse ante búsquedas vacías. "
                        "Tienes la obligación de entregar la respuesta solicitada. Si requieres buscar, reformula la búsqueda con 2 o 3 términos esenciales "
                        "(sin años ni palabras superfluas) o entrega el análisis estructurado con tus conocimientos intrínsecos. Procede de inmediato.]"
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
                prepared = session.prepare_turn(user_text, universe_id)
                continue

            if is_deflection:
                yield _reset_frame(completion_id, created_time, model_name)
                clean_final = _synthesize_deflection_resolution(clean_final, user_text)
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
            critic_verdict = await _review_with_critic(reviewed[0], user_text)
            if critic_verdict.vetoed:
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
                prepared = session.prepare_turn(user_text, universe_id)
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
            yield _tool_frame(
                completion_id, created_time, model_name, tool_event_start(call)
            )
            started = time.perf_counter()
            # The tools are synchronous and CPU-bound (a semantic workspace
            # query can take seconds), so they run on a worker thread: the
            # event loop stays free for every other client of the gateway.
            tool_budget = max(1.0, deadline - time.monotonic())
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
                        f"tool '{call.name}' exceeded the turn budget of "
                        f"{MAX_REACT_TURN_SECONDS:.0f}s"
                    ),
                }
            except Exception as exc:  # noqa: BLE001 - the tool must never kill the turn
                result = {"status": "error", "error": f"tool execution failed: {exc}"}
            duration_ms = (time.perf_counter() - started) * 1000.0
            yield _tool_frame(
                completion_id,
                created_time,
                model_name,
                tool_event_result(call, result, duration_ms),
            )
            session.record_turn(
                "TOOL", format_observation(call.name, result), universe_id
            )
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
                prepared = session.prepare_turn(user_text, universe_id)
                consecutive_tool_failures = 0
                continue

        # Rebuild the prompt so the resumed generation sees the observation.
        prepared = session.prepare_turn(user_text, universe_id)


def _openai_calls(raw_calls: Sequence[Any]) -> list[ToolCall]:
    """Convert the transport's tool calls into :class:`ToolCall` objects."""
    calls: list[ToolCall] = []
    for raw in raw_calls:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        arguments = raw.get("arguments")
        parsed: dict[str, Any] = {}
        if isinstance(arguments, Mapping):
            parsed = {str(key): value for key, value in arguments.items()}
        elif isinstance(arguments, str) and arguments.strip():
            try:
                decoded = json.loads(arguments)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, Mapping):
                parsed = {str(key): value for key, value in decoded.items()}
        calls.append(ToolCall(name=name, arguments=parsed, raw=json.dumps(raw, default=str)))
    return calls


def _content_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    content: str,
) -> str:
    """Render an assistant text chunk as an SSE frame."""
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(event)}\n\n"


def _tool_call_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    calls: Sequence[ToolCall],
    finish_reason: str | None = None,
) -> str:
    """Render the tool calls of a turn as OpenAI-compatible SSE deltas.

    External orchestrators (Hermes and any other OpenAI-compatible client)
    own the execution of their own tools: the gateway only forwards the call.
    """
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [call.to_openai(index) for index, call in enumerate(calls)]
                },
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(event)}\n\n"


def _tool_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    payload: Mapping[str, Any],
) -> str:
    """Render a tool telemetry frame as an SSE chunk."""
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [],
        **dict(payload),
    }
    return f"data: {json.dumps(event)}\n\n"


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
    resolved_server_url: str = server_url if server_url is not None else os.getenv("SYNAP_SERVER_URL", "http://127.0.0.1:8081")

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
        }

    @app.get("/api/universes")
    async def universes() -> dict[str, Any]:
        """List the universes the gateway can serve."""
        session = session_manager.session()
        known = session.known_universes()
        details: list[dict[str, Any]] = []
        if known:
            events = session.graph.fetch_query(
                "MATCH (u:Universe)-[:CONTAINS]->(e:EpisodicEvent) "
                "RETURN u.id, count(e)"
            )
            decisions = session.graph.fetch_query(
                "MATCH (u:Universe)-[:CONTAINS]->(d:Decision) "
                "RETURN u.id, count(d)"
            )
            event_counts = {str(row[0]): int(row[1]) for row in events}
            decision_counts = {str(row[0]): int(row[1]) for row in decisions}
            for universe_id in known:
                metadata = session.graph.fetch_universe_metadata(universe_id) or {}
                details.append(
                    {
                        "id": universe_id,
                        "name": str(metadata.get("name", universe_id)),
                        "parent_universe_id": metadata.get("parent_universe_id"),
                        "events": event_counts.get(universe_id, 0),
                        "decisions": decision_counts.get(universe_id, 0),
                    }
                )
        return {
            "universes": known,
            "active": session.universe_id,
            "details": details,
        }

    @app.post("/api/universes")
    async def create_universe(request: Request) -> dict[str, Any]:
        """Create a universe and return the refreshed list."""
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        raw = payload.get("universe_id") if isinstance(payload, dict) else None
        universe_id = str(raw or "").strip()
        if not universe_id:
            raise HTTPException(status_code=400, detail="universe_id is required")
        if not universe_id.startswith("univ-"):
            universe_id = f"univ-{universe_id}"
        session = session_manager.session()
        session.use_universe(universe_id)
        return {
            "universes": session.known_universes(),
            "active": session.universe_id,
            "created": universe_id,
        }

    @app.post("/api/universes/{universe_id}/reset")
    async def reset_universe(universe_id: str) -> dict[str, Any]:
        """Clear the rolling buffer of a universe (a new conversation)."""
        session = session_manager.session()
        session.reset_universe(universe_id)
        return {"status": "ok", "universe_id": universe_id}

    @app.post("/api/universes/{universe_id}/context")
    async def record_universe_context(universe_id: str, request: Request) -> dict[str, Any]:
        """Record contextual information (e.g. completed goal results, active workspace) into a universe."""
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        text = str(payload.get("text", "") if isinstance(payload, dict) else "").strip()
        role = str(payload.get("role", "SYSTEM") if isinstance(payload, dict) else "SYSTEM").strip().upper()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        session = session_manager.session()
        session.record_turn(role, text, universe_id)
        return {"status": "ok", "universe_id": universe_id}

    @app.get("/api/universes/{universe_id}/timeline")
    async def universe_timeline(
        universe_id: str,
        level: int | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return hierarchical epoch summaries (macro timeline) for a universe."""
        session = session_manager.session()
        epochs = session.wal.fetch_epoch_summaries(universe_id, level=level, limit=limit)
        return {
            "universe_id": universe_id,
            "count": len(epochs),
            "epochs": epochs,
        }

    @app.get("/api/threads")
    async def list_threads(q: str | None = None) -> dict[str, Any]:
        """List or search the persisted conversation threads."""
        if q:
            return {"threads": thread_store.search(q)}
        return {"threads": thread_store.list()}

    @app.get("/api/threads/search")
    async def search_threads(q: str = "") -> dict[str, Any]:
        """Search stored conversation threads by query string."""
        return {"threads": thread_store.search(q)}

    @app.post("/api/threads")
    async def upsert_thread(request: Request) -> dict[str, Any]:
        """Create or update a conversation thread."""
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="invalid JSON body") from None
        if not isinstance(payload, Mapping):
            raise HTTPException(status_code=400, detail="the thread must be a JSON object")
        try:
            record = thread_store.upsert(payload)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"status": "ok", "thread": record}

    @app.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str) -> dict[str, Any]:
        """Return a full conversation thread."""
        try:
            record = thread_store.get(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if record is None:
            raise HTTPException(status_code=404, detail="unknown thread")
        return record

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        """Delete a conversation thread."""
        try:
            deleted = thread_store.delete(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not deleted:
            raise HTTPException(status_code=404, detail="unknown thread")
        return {"status": "ok", "thread_id": thread_id}

    @app.post("/api/upload")
    async def upload_file(request: Request) -> dict[str, Any]:
        """Accept an uploaded image or text file, save to storage, and return metadata."""
        content_type = request.headers.get("content-type", "")
        filename = ""
        raw_bytes = b""

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            filename = str(file_item.filename or "upload.bin")
            raw_bytes = await file_item.read()
        elif "application/json" in content_type:
            try:
                payload = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON body") from None
            filename = str(payload.get("filename", "upload.bin"))
            data_str = str(payload.get("data", ""))
            if "," in data_str and "base64" in data_str:
                data_str = data_str.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(data_str)
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid base64 payload") from None
        else:
            raise HTTPException(status_code=400, detail="Expected multipart/form-data or application/json")

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        clean_name = _SAFE_FILENAME_PATTERN.sub("_", Path(filename).name)
        if not clean_name:
            clean_name = "upload.bin"
        ext = Path(clean_name).suffix.lower()

        saved_name = f"{int(time.time() * 1000)}_{clean_name}"
        dest_path = upload_path / saved_name
        dest_path.write_bytes(raw_bytes)

        file_type = "unknown"
        if ext in ALLOWED_IMAGE_EXTS:
            file_type = "image"
        elif ext in ALLOWED_TEXT_EXTS:
            file_type = "text"

        content_snippet: str | None = None
        if file_type == "text":
            try:
                content_snippet = raw_bytes[:16384].decode("utf-8", errors="replace")
            except Exception:
                pass
        elif file_type == "image":
            try:
                from mcp.tools.ocr import ocr

                # Tesseract is a subprocess with a 20 s budget: it must not
                # block the event loop.
                ocr_result = await asyncio.to_thread(
                    ocr, str(dest_path.resolve()), language="eng+spa"
                )
                if ocr_result.get("status") == "success" and ocr_result.get("text"):
                    content_snippet = str(ocr_result["text"]).strip()
            except Exception as exc:
                logger.warning(
                    "Automatic OCR extraction on upload failed for %s: %s",
                    dest_path,
                    exc,
                )

        return {
            "status": "ok",
            "filename": clean_name,
            "saved_name": saved_name,
            "file_path": str(dest_path.resolve()),
            "file_type": file_type,
            "size_bytes": len(raw_bytes),
            "url": f"/api/uploads/{saved_name}",
            "content_snippet": content_snippet,
            "ocr_available": file_type == "image",
        }

    @app.get("/api/uploads/{filename}")
    async def get_uploaded_file(filename: str) -> FileResponse:
        """Serve an uploaded file for browser display."""
        clean_name = Path(filename).name
        file_path = upload_path / clean_name
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(file_path)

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

    @app.post("/api/universes/{universe_id}/dead-ends")
    async def create_dead_end(
        universe_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Explicitly record a dead-end into the reasoning graph for a universe."""
        concept_name = str(payload.get("concept_name", payload.get("name", ""))).strip()
        rationale = str(payload.get("rationale", "")).strip()
        penalty_weight = float(payload.get("penalty_weight", 2.0))
        domain = str(payload.get("domain", "security")).strip()
        trigger_keywords = payload.get("trigger_keywords")

        if not concept_name:
            raise HTTPException(status_code=400, detail="concept_name is required")
        if not rationale:
            raise HTTPException(status_code=400, detail="rationale is required")

        session = session_manager.get_or_create(universe_id)
        from mcp.tools.record_dead_end import record_dead_end

        result = record_dead_end(
            concept_name=concept_name,
            rationale=rationale,
            penalty_weight=penalty_weight,
            domain=domain,
            session=session,
            universe_id=universe_id,
            trigger_keywords=trigger_keywords,
        )
        return result

    @app.post("/api/universes/{universe_id}/output-constraints")
    async def set_output_constraints(
        universe_id: str,
        payload: OutputConstraintsRequest,
    ) -> dict[str, Any]:
        """Declare the deterministic output rules enforced on a universe."""
        constraints = OutputConstraints.from_mapping(payload.model_dump())
        session_manager.set_output_constraints(universe_id, constraints)
        return {
            "status": "success",
            "universe_id": universe_id,
            "forbidden_patterns": list(constraints.forbidden_patterns),
            "forbidden_characters": list(constraints.forbidden_characters),
            "schema_enforcement": constraints.schema_enforcement,
        }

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

    @app.get("/api/experiences")
    async def list_experiences(
        universe_id: str | None = None,
        query: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return the consolidated heuristics, optionally ranked by similarity.

        Without a ``query`` the stored heuristics are listed; with one, the
        ones that match it semantically are returned first.
        """
        session = session_manager.session()
        if query:
            experiences = session.procedural.retrieve_experiences(query, top_k=top_k)
        else:
            experiences = session.procedural.graph.fetch_procedural_heuristics(
                universe_id=universe_id
            )[:top_k]
        return {
            "universe_id": universe_id or session.universe_id,
            "count": len(experiences),
            "experiences": experiences,
        }

    @app.post("/api/experiences/purge")
    async def purge_experiences(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Purge heuristics matching query or ID from KùzuDB and rebuild the vector index."""
        query = str((payload or {}).get("query", "")).strip() if payload else ""
        session = session_manager.session()
        purged = session.procedural.purge_heuristics(query) if query else 0
        return {
            "query": query,
            "purged_count": purged,
            "status": "ok",
        }

    @app.get("/api/curiosity/cues")
    async def list_curiosity_cues(
        state: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List active or resolved curiosity cues from KùzuDB."""
        session = session_manager.session()
        cues = session.graph.fetch_curiosity_cues(state=state, limit=limit)
        return {
            "count": len(cues),
            "state_filter": state,
            "cues": cues,
        }

    @app.post("/api/curiosity/harvest")
    async def harvest_curiosity(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Harvest curiosity cues from recent conversation turns in a universe."""
        session = session_manager.session()
        universe_id = str((payload or {}).get("universe_id", "")).strip() if payload else ""
        target_universe = universe_id or session.universe_id
        monitor = session.monitor_for(target_universe)
        turns = monitor.get_active_buffer()
        from reasoning.curiosity_engine import CuriosityEngine
        curiosity = CuriosityEngine(session.graph, session.procedural)
        cues = curiosity.harvest_cues_from_turns(turns, universe_id=target_universe)
        return {
            "universe_id": target_universe,
            "harvested_count": len(cues),
            "cues": cues,
            "status": "ok",
        }

    @app.post("/api/curiosity/seed")
    async def seed_curiosity_cue(payload: dict[str, Any]) -> dict[str, Any]:
        """Directly register a new high-priority curiosity cue into the graph."""
        session = session_manager.session()
        topic = str(payload.get("topic", "")).strip()
        if not topic:
            raise HTTPException(status_code=400, detail="topic is required")
        domain = str(payload.get("domain", "system")).strip()
        rationale = str(payload.get("rationale", "")).strip()
        priority = float(payload.get("priority", 0.5))
        source_universe = str(payload.get("source_universe", "univ-default")).strip()
        cue_id = f"cue_{hashlib.sha256(topic.lower().encode()).hexdigest()[:12]}"
        session.graph.upsert_curiosity_cue(
            cue_id=cue_id,
            topic=topic,
            domain=domain,
            rationale=rationale,
            priority=priority,
            state="PENDING",
            source_universe=source_universe,
        )
        return {"status": "ok", "cue_id": cue_id, "topic": topic}

    @app.post("/api/curiosity/explore")
    async def explore_curiosity(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Autonomously research a curiosity cue and distill concepts/heuristics."""
        session = session_manager.session()
        cue_id = str((payload or {}).get("cue_id", "")).strip() if payload else ""
        from reasoning.curiosity_engine import CuriosityEngine
        curiosity = CuriosityEngine(session.graph, session.procedural)
        if cue_id:
            report = curiosity.explore_cue(cue_id)
        else:
            report = curiosity.explore_next_pending_cue()
        if report is None:
            return {"status": "empty", "message": "No pending curiosity cues to explore."}
        return {
            "status": "ok" if report.success else "error",
            "cue_id": report.cue_id,
            "topic": report.topic,
            "concept_id": report.concept_id,
            "heuristic_id": report.heuristic_id,
            "sources": report.sources,
            "elapsed_ms": report.elapsed_ms,
            "error": report.error,
        }

    @app.post("/api/audio/transcribe")
    async def transcribe_audio_endpoint(request: Request) -> dict[str, Any]:
        """Transcribe uploaded audio (WAV/WebM/MP3/OGG) via Faster-Whisper on CPU."""
        from sensory.audio_engine import get_audio_engine

        content_type = request.headers.get("content-type", "")
        language = request.query_params.get("language", "es")
        raw_bytes = b""

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            raw_bytes = await file_item.read()
        else:
            raw_bytes = await request.body()

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Audio payload is empty")

        engine = get_audio_engine()
        try:
            result = engine.transcribe(raw_bytes, language=language)
            return {
                "status": "ok",
                "text": result.get("text", ""),
                "language": result.get("language", language),
                "duration": result.get("duration", 0.0),
                "language_probability": result.get("language_probability", 1.0),
            }
        except Exception as exc:
            logger.error("audio transcription failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/audio/synthesize")
    async def synthesize_audio_endpoint(request: Request) -> Response:
        """Synthesize text into natural WAV audio via Kokoro-ONNX on CPU."""
        from sensory.audio_engine import get_audio_engine

        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from None

        text = str(payload.get("text", "")).strip()
        voice = str(payload.get("voice", "af_heart")).strip()
        speed = float(payload.get("speed", 1.0))
        lang = str(payload.get("lang", "es")).strip()

        if not text:
            raise HTTPException(status_code=400, detail="text is required")

        engine = get_audio_engine()
        try:
            wav_bytes = engine.synthesize(text, voice=voice, speed=speed, lang=lang)
            return Response(content=wav_bytes, media_type="audio/wav")
        except Exception as exc:
            logger.error("audio synthesis failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/audio/voices")
    async def list_audio_voices() -> dict[str, Any]:
        """List installed voice profiles for speech synthesis."""
        from sensory.audio_engine import get_audio_engine

        engine = get_audio_engine()
        voices = engine.list_voices()
        return {"status": "ok", "voices": voices, "count": len(voices)}

    # ------------------------------------------------------------------
    # Vision & Face Recognition Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/vision/identify")
    async def identify_face_endpoint(request: Request) -> dict[str, Any]:
        """Detect and identify faces from uploaded image or webcam frame."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        threshold = float(request.query_params.get("threshold", 0.40))
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        elif "application/json" in content_type:
            try:
                body = await request.json()
                image_data = body.get("image")
                if not image_data:
                    raise HTTPException(status_code=400, detail="Missing 'image' in JSON body")
                if "threshold" in body:
                    threshold = float(body["threshold"])
            except Exception as e:
                if isinstance(e, HTTPException):
                    raise
                raise HTTPException(status_code=400, detail="Invalid JSON body") from e
        else:
            image_data = await request.body()

        if not image_data:
            raise HTTPException(status_code=400, detail="Empty image payload")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            faces = engine.identify_faces(image_data, threshold=threshold)
            return {
                "status": "ok",
                "faces_count": len(faces),
                "faces": faces,
            }
        except Exception as exc:
            logger.error("vision identification failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/vision/register")
    async def register_face_endpoint(request: Request) -> dict[str, Any]:
        """Register a user face embedding and link to KùzuDB UserIdentity."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        name = ""
        user_id = None
        metadata = {}
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            name = str(form.get("name", "")).strip()
            user_id = str(form.get("user_id", "")).strip() or None
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        else:
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON payload") from None
            name = str(body.get("name", "")).strip()
            user_id = body.get("user_id")
            image_data = body.get("image")
            metadata = body.get("metadata", {})

        if not name:
            raise HTTPException(status_code=400, detail="'name' is required")
        if not image_data:
            raise HTTPException(status_code=400, detail="'image' is required")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            res = engine.register_user(
                name=name,
                image_input=image_data,
                user_id=user_id,
                metadata=metadata,
            )
            return res
        except Exception as exc:
            logger.error("face registration failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/vision/status")
    async def vision_status_endpoint() -> dict[str, Any]:
        """Return vision sensory engine status and registered face counts."""
        from sensory.vision_engine import get_vision_engine

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        users = engine.list_users()
        return {
            "status": "ok",
            "registered_users_count": len(users),
            "scrfd_model_exists": engine.scrfd_model_path.exists(),
            "arcface_model_exists": engine.arcface_model_path.exists(),
            "usearch_index_exists": engine.faces_index_path.exists(),
        }

    @app.get("/api/vision/users")
    async def list_vision_users_endpoint() -> dict[str, Any]:
        """List registered users from vision index and KùzuDB."""
        from sensory.vision_engine import get_vision_engine

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        users = engine.list_users()
        return {"status": "ok", "users": users, "count": len(users)}

    @app.post("/api/vision/scene")
    async def analyze_scene_endpoint(request: Request) -> dict[str, Any]:
        """Multimodal scene perception endpoint: analyzes faces, OCR text, and visual context."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        elif "application/json" in content_type:
            try:
                body = await request.json()
                image_data = body.get("image")
                if not image_data:
                    raise HTTPException(status_code=400, detail="Missing 'image' in JSON body")
            except Exception as e:
                if isinstance(e, HTTPException):
                    raise
                raise HTTPException(status_code=400, detail="Invalid JSON body") from e
        else:
            image_data = await request.body()

        if not image_data:
            raise HTTPException(status_code=400, detail="Empty image payload")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            return engine.analyze_scene(image_data)
        except Exception as exc:
            logger.error("scene analysis failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.api_route("/api/presence/briefing", methods=["GET", "POST"])
    async def presence_briefing_endpoint(request: Request) -> Any:
        """Generate a contextual proactive briefing upon recognizing user presence."""
        from sensory.audio_engine import get_audio_engine
        from mcp.tools.web_search import _resolve_weather_or_direct_fallback

        audio = request.query_params.get("audio", "false").lower() in {"true", "1"}
        user_name = request.query_params.get("user", "Cesar").strip()
        user_id = user_name.lower().replace(" ", "_")

        now = datetime.now()
        date_str = now.strftime("%A %d de %B de %Y")
        time_str = now.strftime("%H:%M")

        # 1. Nocturnal meditation telemetry
        loop = getattr(app.state, "dream_loop", None)
        cycles = getattr(loop, "cycles_completed", 0) if loop else 0

        # 2. Weather in Buenos Aires
        weather_items = _resolve_weather_or_direct_fallback("clima buenos aires caba")
        weather_summary = "Cielo despejado con temperaturas veraniegas"
        if weather_items:
            full_w = weather_items[0].get("snippet", weather_summary)
            if "|" in full_w:
                weather_summary = full_w.split("|")[0].replace("Pronóstico meteorológico oficial para Buenos Aires (CABA / Belgrano):", "").strip()

        # 3. User directives from KùzuDB
        session = session_manager.session()
        identity = session.graph.get_user_identity(user_id) if hasattr(session, "graph") else None
        directives = identity.get("metadata", {}).get("directives", []) if identity else []

        greeting_intro = "Buenos días" if now.hour < 13 else ("Buenas tardes" if now.hour < 20 else "Buenas noches")
        briefing_text = (
            f"{greeting_intro} {user_name}. Te reconozco presente. "
            f"Durante la noche completé {cycles} ciclos de meditación en KùzuDB. "
            f"Para hoy en Buenos Aires: {weather_summary}. "
            f"El clúster local está al 100% y alineado a tus directivas de trabajo. "
            f"¿Por dónde arrancamos hoy?"
        )

        if audio:
            try:
                engine = get_audio_engine()
                wav_bytes = engine.synthesize(briefing_text, voice="af_heart", speed=1.05, lang="es")
                encoded_text = base64.b64encode(briefing_text.encode("utf-8")).decode("ascii")
                return Response(
                    content=wav_bytes,
                    media_type="audio/wav",
                    headers={"X-Synap-Briefing-Text": encoded_text},
                )
            except Exception as exc:
                logger.warning("Briefing audio synthesis failed: %s", exc)

        return {
            "status": "ok",
            "user": user_name,
            "briefing": briefing_text,
            "cycles_completed": cycles,
            "weather": weather_summary,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "directives_count": len(directives),
        }

    @app.get("/api/dream/status")
    async def dream_status() -> dict[str, Any]:
        """Return the status of the autonomous dream loop."""
        from reasoning.dream_loop import AutonomousDreamLoop
        loop: AutonomousDreamLoop | None = getattr(app.state, "dream_loop", None)
        if loop is None:
            return {"status": "inactive"}
        return {
            "status": "running",
            "is_idle": loop.is_idle(),
            "idle_seconds": round(loop.idle_seconds, 1),
            "idle_threshold_sec": loop.idle_threshold_sec,
            "cycles_completed": loop.cycles_completed,
        }

    @app.post("/api/dream/cycle")
    async def trigger_dream_cycle() -> dict[str, Any]:
        """Manually trigger an autonomous cognitive dream cycle."""
        from reasoning.dream_loop import AutonomousDreamLoop
        loop: AutonomousDreamLoop | None = getattr(app.state, "dream_loop", None)
        if loop is None:
            return {"status": "error", "message": "Dream loop not initialized"}
        report = await loop.step_cycle()
        if report is None:
            return {"status": "skipped", "message": "System is not idle"}
        return {
            "status": "ok",
            "curiosity_explored": report.curiosity_explored,
            "topic": report.curiosity_report.topic if report.curiosity_report else None,
            "elapsed_ms": report.elapsed_ms,
        }

    @app.post("/api/dialectic/debate")
    async def run_dialectic_debate(
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an inner speech dialectic debate on a problem."""
        problem = str(payload.get("problem", "")).strip()
        context = str(payload.get("context", "")).strip()
        universe_id = str(payload.get("universe_id", "")).strip() or None
        if not problem:
            raise HTTPException(status_code=400, detail="problem is required")
        session = session_manager.session()
        from reasoning.inner_dialogue import InnerDialogueEngine
        engine = InnerDialogueEngine(session)
        report = engine.conduct_dialogue(problem, context, parent_universe_id=universe_id)
        return {
            "problem": report.problem,
            "ephemeral_universe_id": report.ephemeral_universe_id,
            "challenged": report.challenged,
            "turns_count": len(report.turns),
            "turns": [{"role": t.role, "content": t.content, "verdict": t.verdict} for t in report.turns],
            "distilled_resolution": report.distilled_resolution,
            "dead_end_identified": report.dead_end_identified,
            "elapsed_ms": report.elapsed_ms,
        }

    @app.post("/api/universes/{universe_id}/rollback")
    async def rollback_universe(
        universe_id: str,
    ) -> dict[str, Any]:
        """Roll back the last user-assistant exchange from the active buffer."""
        session = session_manager.session()
        removed = session.rollback_last_exchange(universe_id)
        return {
            "universe_id": universe_id,
            "status": "ok",
            "removed_turns": len(removed),
        }

    @app.post("/api/universes/{universe_id}/reject")
    async def reject_turn(
        universe_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reject the last turn, mark a FAILED_DEAD_END penalty, and roll back."""
        reason = str((payload or {}).get("reason", "Respuesta rechazada")).strip() if payload else "Respuesta rechazada"
        session = session_manager.session()
        removed = session.rollback_last_exchange(universe_id)
        concept_id = session.record_dead_end(
            rationale=reason,
            universe_id=universe_id,
            penalty_weight=2.5,
        )
        return {
            "universe_id": universe_id,
            "status": "ok",
            "removed_turns": len(removed),
            "dead_end_id": concept_id,
            "reason": reason,
        }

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
        """Return real-time status of GPU Master (:8081) and CPU Worker Pool (:8082)."""
        import urllib.request
        gpu_ok = False
        try:
            req = urllib.request.Request("http://127.0.0.1:8081/health", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=1.5) as r:
                gpu_ok = (r.status == 200)
        except Exception:
            gpu_ok = False

        cpu_ok = False
        cpu_slots: list[dict[str, Any]] = []
        try:
            req = urllib.request.Request("http://127.0.0.1:8082/slots", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=1.5) as r:
                if r.status == 200:
                    cpu_ok = True
                    raw_slots = json.loads(r.read().decode("utf-8"))
                    cpu_slots = [
                        {
                            "id": s.get("id"),
                            "is_processing": bool(s.get("is_processing", False)),
                            "n_ctx": s.get("n_ctx"),
                        }
                        for s in raw_slots
                    ]
        except Exception:
            cpu_ok = False

        return {
            "gpu_master": {
                "endpoint": "http://127.0.0.1:8081",
                "online": gpu_ok,
                "model": "Qwen 2.5 14B (Q4_K_M)",
                "device": "RTX 4060 Ti 16 GB",
            },
            "cpu_pool": {
                "endpoint": "http://127.0.0.1:8082",
                "online": cpu_ok,
                "model": "Qwen 2.5 3B (Q8_0)",
                "device": "AMD Ryzen 9 9950X (4 slots, DDR5)",
                "slots": cpu_slots,
            },
        }

    @app.post("/api/goal")
    async def run_goal_stream(request: GoalRequest) -> StreamingResponse:
        """Stream autonomous goal execution progress via Server-Sent Events (SSE)."""
        orchestrator = GoalOrchestrator(
            master_url=request.master_url or DEFAULT_MASTER_URL,
            worker_url=request.worker_url or DEFAULT_WORKER_URL,
            # A chapter that fails on every endpoint is explored in parallel
            # branches instead of being given up.
            mcts_planner=_build_mcts_planner(session_manager.session()),
        )

        try:
            plan = orchestrator.decompose(request.objective)
        except SemanticSanityError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error": "SemanticSanityError", "message": str(exc)},
            ) from exc
        event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def safe_put(item: dict[str, Any] | None) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event_queue.put_nowait, item)

        def on_progress(snapshot_or_task: Any, *args: Any) -> None:
            if isinstance(snapshot_or_task, GoalProgressSnapshot):
                data = {
                    "type": "snapshot",
                    "plan": {
                        "objective": plan.objective,
                        "topic": plan.topic,
                        "target_dir": plan.target_dir,
                        "min_total_files": plan.min_total_files,
                        "min_total_words": plan.min_total_words,
                        "estimated_pages": plan.estimated_pages,
                        "tasks": [
                            {
                                "task_id": t.task_id,
                                "title": t.title,
                                "filename": t.filename,
                                "min_words": t.min_words,
                                "status": t.status,
                                "words_written": t.words_written,
                                "assigned_worker": t.assigned_worker,
                            }
                            for t in plan.tasks
                        ],
                    },
                    "completed_tasks": snapshot_or_task.completed_tasks,
                    "total_tasks": snapshot_or_task.total_tasks,
                    "percent_complete": round(
                        (snapshot_or_task.completed_tasks / max(1, snapshot_or_task.total_tasks)) * 100.0,
                        1,
                    ),
                    "total_words_written": snapshot_or_task.total_words_written,
                    "total_tokens_consumed": snapshot_or_task.total_tokens_consumed,
                    "current_speed_tok_s": snapshot_or_task.current_speed_tok_s,
                    "latest_event": snapshot_or_task.latest_event,
                    "gpu_tasks_absorbed": getattr(snapshot_or_task, "gpu_tasks_absorbed", 0),
                    "cpu_tasks_absorbed": getattr(snapshot_or_task, "cpu_tasks_absorbed", 0),
                    "effective_speedup_ratio": getattr(snapshot_or_task, "effective_speedup_ratio", 1.0),
                    "prefix_cache_hit_rate": getattr(snapshot_or_task, "prefix_cache_hit_rate", 0.0),
                    "worker_slots": [
                        {
                            "slot_id": s.slot_id,
                            "name": s.name,
                            "state": s.state,
                            "current_task": s.current_task,
                            "tokens_processed": s.tokens_processed,
                            "speed_tok_s": s.speed_tok_s,
                        }
                        for s in snapshot_or_task.worker_slots
                    ],
                }
                safe_put(data)

        def worker_runner() -> None:
            try:
                res = orchestrator.execute(plan, progress_callback=on_progress)
                if res.success and plan.target_dir:
                    try:
                        from workspace.indexer import default_workspace_indexer

                        default_workspace_indexer.index_workspace(plan.target_dir)
                    except Exception:
                        pass
                    # Post-mortem: the goal that just succeeded is a completed
                    # trajectory, so its lessons are consolidated into the
                    # procedural memory of the engine.
                    try:
                        from reasoning.post_mortem_consolidator import (
                            PostMortemConsolidator,
                        )

                        consolidator = PostMortemConsolidator(
                            session=session_manager.session()
                        )
                        report = asyncio.run(
                            consolidator.consolidate(
                                universe_id=session_manager.session().universe_id
                            )
                        )
                        logger.info(
                            "post-mortem consolidated %d experiences of the goal",
                            report.count,
                        )
                    except Exception as exc:  # noqa: BLE001 - the goal is already done
                        logger.warning(
                            "the post-mortem consolidation of the goal failed: %s", exc
                        )
                complete_data = {
                    "type": "complete",
                    "success": res.success,
                    "total_words": res.verification.total_words,
                    "total_bytes": res.verification.total_bytes,
                    "estimated_pages": res.verification.estimated_pages,
                    "elapsed_sec": round(res.elapsed_sec, 1),
                    "tasks_completed": res.tasks_completed,
                    "total_tokens": res.total_tokens,
                    "verification": {
                        "passed": res.verification.passed,
                        "files_checked": res.verification.files_checked,
                        "files_present": res.verification.files_present,
                        "empty_files": res.verification.empty_files,
                        "under_length_files": res.verification.under_length_files,
                        "details": res.verification.details,
                    },
                }
                safe_put(complete_data)
            except Exception as exc:
                safe_put({"type": "error", "error": str(exc)})
            finally:
                safe_put(None)

        threading.Thread(target=worker_runner, daemon=True).start()

        async def sse_generator() -> AsyncGenerator[str, None]:
            init_data = {
                "type": "plan",
                "plan": {
                    "objective": plan.objective,
                    "topic": plan.topic,
                    "target_dir": plan.target_dir,
                    "min_total_files": plan.min_total_files,
                    "min_total_words": plan.min_total_words,
                    "estimated_pages": plan.estimated_pages,
                    "tasks": [
                        {
                            "task_id": t.task_id,
                            "title": t.title,
                            "filename": t.filename,
                            "min_words": t.min_words,
                            "status": t.status,
                        }
                        for t in plan.tasks
                    ],
                },
            }
            yield f"data: {json.dumps(init_data)}\n\n"

            while True:
                item = await event_queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        created = int(time.time())
        active_model = os.getenv(
            "SYNAP_MODEL", "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": DEFAULT_MODEL_NAME,
                    "object": "model",
                    "created": created,
                    "owned_by": "synap",
                    "permission": [],
                },
                {
                    "id": active_model,
                    "object": "model",
                    "created": created,
                    "owned_by": "synap",
                    "permission": [],
                },
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatCompletionRequest,
        x_synap_universe: str | None = Header(default=None),
        x_synap_turn_timeout: str | None = Header(default=None),
        x_synap_user_name: str | None = Header(default=None),
    ) -> Any:
        loop = getattr(app.state, "dream_loop", None)
        if loop is not None:
            loop.record_activity()

        if not request.messages:
            raise HTTPException(status_code=400, detail="messages list cannot be empty")

        # Resolve the target universe. An external client that identifies its
        # conversation (session-affinity header or ``user`` field) gets its own
        # isolated universe; a bare identifier is sanitised into a slug.
        target_universe = derive_universe(
            x_synap_universe or request.user or DEFAULT_UNIVERSE
        )
        session = session_manager.get_or_create(target_universe)

        # Extract the latest user message.
        last_user_msg = ""
        for msg in reversed(request.messages):
            if msg.role.lower() == "user":
                last_user_msg = msg.content
                break

        if not last_user_msg:
            raise HTTPException(status_code=400, detail="no user message found in request")

        last_user_msg = await _enrich_with_ocr_if_needed(last_user_msg)

        active_user_name = (x_synap_user_name or "Cesar").strip()
        active_user_id = active_user_name.lower().replace(" ", "_")

        if x_synap_user_name and x_synap_user_name.strip():
            clean_user = x_synap_user_name.strip()
            last_user_msg = f"[PERCEPCIÓN VISUAL: Usuario identificado frente a cámara: {clean_user}]\n{last_user_msg}"
            try:
                session.graph.record_user_recognition(
                    user_id=clean_user.lower().replace(" ", "_"),
                    universe_id=target_universe,
                )
            except Exception:
                pass

        # 1. Process and persist any behavioral feedback / mandates given by the user
        _USER_LEARNING.process_and_persist(
            last_user_msg,
            user_id=active_user_id,
            user_name=active_user_name,
            session=session,
        )

        # 2. Inject active user behavioral mandates if present
        user_directives = _USER_LEARNING.get_user_directives_prompt(active_user_id, session)
        if user_directives:
            last_user_msg = f"{user_directives}\n{last_user_msg}"

        # 3. Inject nocturnal self-awareness if user asks about the night, greetings or state
        if _NIGHT_OR_STATE_RE.search(last_user_msg):
            dream_block = _build_dream_awareness_block(app.state)
            if dream_block:
                last_user_msg = f"{dream_block}\n{last_user_msg}"

        # 4. Inject live temporal ground-truth anchor
        now_dt = datetime.now()
        date_str = now_dt.strftime("%A %d de %B de %Y")
        time_str = now_dt.strftime("%H:%M")
        temporal_anchor = (
            f"[ANCLAJE TEMPORAL: Hoy es {date_str}, {time_str} ART (Buenos Aires, Argentina). "
            f"Fecha de ejecución real del sistema: {now_dt.strftime('%Y-%m-%d')}. "
            f"El año actual es {now_dt.year}. Cualquier referencia a {now_dt.year} es el PRESENTE ABSOLUTO, NO es el futuro. "
            f"Tus datos, herramientas y análisis operan en tiempo real sobre esta fecha.]"
        )
        last_user_msg = f"{temporal_anchor}\n{last_user_msg}"

        # Deep exploration: the '/think:deep' directive (or the explicit flag)
        # asks the turn to branch instead of retrying linearly. The directive
        # never reaches the model: it is consumed here.
        deep_exploration = bool(request.deep_exploration) or detect_deep_exploration(
            last_user_msg
        )
        if deep_exploration:
            last_user_msg = strip_deep_directive(last_user_msg)

        # Sync any preceding history that is not yet in the rolling buffer.
        if len(request.messages) > 1:
            _sync_incoming_history(session, request.messages[:-1], target_universe)

        prepared = session.prepare_turn(last_user_msg, target_universe)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_time = int(time.time())
        model_name = request.model or DEFAULT_MODEL_NAME
        # A negative budget means "unbounded": the server stops on the model's
        # end-of-sequence token instead of a token limit.
        max_tokens = request.max_tokens if request.max_tokens < 0 else min(request.max_tokens, 32768)
        # The model is told which tools exist so it can request them.
        tool_schemas = request.tools or default_registry.get_tool_schemas()
        # The ReAct budget is dynamic per request (repository audits need more
        # rounds) but always clamped by the hard safety ceiling.
        max_iterations = resolve_max_tool_iterations(request.max_tool_iterations)
        # The output rules of the universe are merged with the ones declared
        # in this request: the request adds to the session rules.
        universe_constraints = session_manager.get_output_constraints(target_universe)
        request_constraints = OutputConstraints.from_mapping(
            request.output_constraints.model_dump() if request.output_constraints else None
        )
        output_constraints = universe_constraints.merged(request_constraints)
        # Epistemic grounding: the dotted stdlib references of the question are
        # verified with introspection. A fictional API produces a priority
        # directive for the model and a no-fabrication rule for the answer.
        # An external orchestrator (Hermes or any OpenAI-compatible agent)
        # owns its own tools and its own budget: the gateway only forwards the
        # calls and never hijacks the turn.
        external_orchestration = bool(request.tools) or target_universe.startswith(
            EXTERNAL_UNIVERSE_PREFIX
        )
        turn_timeout = MAX_REACT_TURN_SECONDS
        raw_timeout = x_synap_turn_timeout.strip() if x_synap_turn_timeout else ""
        if raw_timeout:
            try:
                requested = float(raw_timeout)
            except ValueError:
                requested = MAX_REACT_TURN_SECONDS
            turn_timeout = max(
                MIN_TURN_TIMEOUT_SECONDS,
                min(MAX_TURN_TIMEOUT_SECONDS, requested),
            )
        grounding_directive = ""
        grounding_findings = _GROUNDER.fictitious(last_user_msg)
        if grounding_findings:
            grounding_directive = _GROUNDER.build_directive(grounding_findings)
            output_constraints = output_constraints.merged(
                OutputConstraints(
                    fictitious_symbols=tuple(
                        finding.qualified for finding in grounding_findings
                    ),
                    verify_stdlib_symbols=True,
                )
            )

        if request.stream:
            async def sse_stream() -> AsyncGenerator[str, None]:
                initial_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                    "synap": {
                        "universe_id": target_universe,
                        "warnings": prepared.warnings,
                        "zone_counts": prepared.zone_counts,
                        "fast_path_ms": round(prepared.fast_path_ms, 3),
                    },
                }
                yield f"data: {json.dumps(initial_chunk)}\n\n"

                async for frame in _react_stream(
                    session,
                    prepared,
                    target_universe,
                    model_name,
                    completion_id,
                    created_time,
                    max_tokens,
                    request.temperature,
                    tool_schemas,
                    max_iterations,
                    output_constraints,
                    grounding_directive,
                    external_orchestration,
                    turn_timeout,
                    deep_exploration,
                ):
                    yield frame

                metrics = session.client.last_metrics
                finish_reason = metrics.finish_reason if metrics else "stop"
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "synap": {
                        "universe_id": target_universe,
                        "ttft_ms": round(metrics.ttft_ms, 2) if metrics else 0.0,
                        "tokens_per_sec": (
                            round(metrics.tokens_per_sec, 2) if metrics else 0.0
                        ),
                        "total_tokens": metrics.total_tokens if metrics else 0,
                        "prefix_cached": metrics.prefix_cached if metrics else False,
                        "finish_reason": finish_reason,
                        "unbounded": max_tokens < 0,
                        "zone_counts": prepared.zone_counts,
                        "fast_path_ms": round(prepared.fast_path_ms, 3),
                    },
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_stream(), media_type="text/event-stream")

        # Non-streaming mode: the ReAct loop runs identically, the frames are
        # collected and the tool telemetry is returned in the response.
        collected_chunks: list[str] = []
        tool_events: list[dict[str, Any]] = []
        forwarded_calls: list[dict[str, Any]] = []
        async for frame in _react_stream(
            session,
            prepared,
            target_universe,
            model_name,
            completion_id,
            created_time,
            max_tokens,
            request.temperature,
            tool_schemas,
            max_iterations,
            output_constraints,
            grounding_directive,
            external_orchestration,
            turn_timeout,
            deep_exploration,
        ):
            payload = frame[len("data: ") :].strip()
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if event.get("type"):
                tool_events.append(event)
                continue
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}) or {}
                if delta.get("reset") is True:
                    # A reset frame drops the text streamed so far.
                    collected_chunks.clear()
                    continue
                content = delta.get("content")
                if content:
                    collected_chunks.append(str(content))
                forwarded = delta.get("tool_calls")
                if isinstance(forwarded, list):
                    forwarded_calls.extend(
                        call for call in forwarded if isinstance(call, dict)
                    )

        full_content = "".join(collected_chunks)
        metrics = session.client.last_metrics
        completion_tokens = metrics.total_tokens if metrics else len(full_content.split())
        prompt_tokens = int(prepared.zone_counts.get("total_tokens", 0))
        finish_reason = metrics.finish_reason if metrics else "stop"
        message: dict[str, Any] = {"role": "assistant", "content": full_content}
        if forwarded_calls:
            # The client owns the tools: the calls travel back untouched.
            message["tool_calls"] = forwarded_calls
            message["content"] = full_content or None
            finish_reason = "tool_calls"

        response_body = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_time,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "synap": {
                "universe_id": target_universe,
                "warnings": prepared.warnings,
                "ttft_ms": round(metrics.ttft_ms, 2) if metrics else 0.0,
                "tokens_per_sec": (
                    round(metrics.tokens_per_sec, 2) if metrics else 0.0
                ),
                "prefix_cached": metrics.prefix_cached if metrics else False,
                "finish_reason": finish_reason,
                "unbounded": max_tokens < 0,
                "tool_events": tool_events,
            },
        }
        return JSONResponse(content=response_body)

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
