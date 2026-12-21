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
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Final, Sequence

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from gateway.routes.workspace import (
    OutputConstraintsRequest as OutputConstraintsRequest,
    register_workspace_routes,
)

from core.session import ChatSession
from mcp.grounding import STDlib_GROUNDER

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



# -- re-exports: the split modules keep every historical import path --------

from .probes import (
    _build_dream_awareness_block as _build_dream_awareness_block,
    _probe_llama_health as _probe_llama_health,
    _probe_llama_model as _probe_llama_model,
    _probe_llama_slots as _probe_llama_slots,
)
from .schemas import (
    DEFAULT_MODEL_NAME as DEFAULT_MODEL_NAME,
    ChatCompletionRequest as ChatCompletionRequest,
    ChatMessage as ChatMessage,
    GoalRequest as GoalRequest,
    ToolExecuteRequest as ToolExecuteRequest,
)
from .react_runtime import (
    MAX_REACT_TURN_SECONDS as MAX_REACT_TURN_SECONDS,
    MAX_STALL_GUARDS as MAX_STALL_GUARDS,
    MAX_TURN_TIMEOUT_SECONDS as MAX_TURN_TIMEOUT_SECONDS,
    MIN_TURN_TIMEOUT_SECONDS as MIN_TURN_TIMEOUT_SECONDS,
    SAFETY_VALVE_FALLBACK as SAFETY_VALVE_FALLBACK,
    TURN_DEADLINE_NOTICE as TURN_DEADLINE_NOTICE,
    _build_mcts_planner as _build_mcts_planner,
    _mcts_banner as _mcts_banner,
    _mcts_scaffold as _mcts_scaffold,
    _minted_identifier as _minted_identifier,
    _react_stream as _react_stream,
)


#: Epistemic grounder: verifies the stdlib symbols of a turn with introspection.
_GROUNDER = STDlib_GROUNDER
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


# Late import: chat.py reads the request models above, so it must load after them.
from gateway.routes.chat import register_chat_routes


from gateway.thread_store import DEFAULT_THREADS_DIR, ThreadStore


from gateway.session_manager import SessionManager




from gateway.routing import (
    DEFAULT_UNIVERSE,
    derive_universe,
)


from gateway.uploads import (
    DEFAULT_UPLOADS_DIR,
)

from gateway.routes.cognitive import register_cognitive_routes
from gateway.routes.sensory import register_sensory_routes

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
