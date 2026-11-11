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

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Final, Sequence

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cli.chat_session import ChatSession

logger = logging.getLogger("synap.gateway")

DEFAULT_MODEL_NAME: Final[str] = "synap-reasoning-engine"

#: Directory holding the embedded single page application.
STATIC_DIR: Final[Path] = Path(__file__).parent / "static"

#: Entry document of the single page application.
INDEX_FILE: Final[Path] = STATIC_DIR / "index.html"


class ChatMessage(BaseModel):
    """OpenAI chat message schema."""

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion request schema."""

    model: str = DEFAULT_MODEL_NAME
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = Field(default=2048, ge=-1, le=131072)
    stream: bool = False
    user: str | None = None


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


def create_app(
    db_path: str = "./data/kuzu_reasoning_graph",
    wal_path: str = "./data/episodic_wal.duckdb",
    server_url: str = "http://127.0.0.1:8081",
    offline_simulation: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI Gateway application."""
    session_manager = SessionManager(
        db_path=db_path,
        wal_path=wal_path,
        server_url=server_url,
        offline_simulation=offline_simulation,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        yield
        session_manager.close_all()

    app = FastAPI(
        title="Synap Gateway",
        description="OpenAI-compatible Cognitive Dual-Memory Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Exposed so operators and tests can release the background workers.
    app.state.session_manager = session_manager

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
        return {
            "universes": session.known_universes(),
            "active": session.universe_id,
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
            "universes": stats["universes"] if "universes" in stats else 0,
            "indexed_concepts": stats["indexed_concepts"],
            "pipeline_processed": stats["pipeline_processed"],
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        created = int(time.time())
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
                    "id": "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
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
    ) -> Any:
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages list cannot be empty")

        # Resolve the target universe.
        target_universe = (
            x_synap_universe
            or (request.user if request.user and request.user.startswith("univ-") else None)
            or "univ-default"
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

                async for chunk in session.stream_prepared(
                    prepared,
                    max_tokens=max_tokens,
                    temperature=request.temperature,
                ):
                    event = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(event)}\n\n"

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

        # Non-streaming mode.
        collected_chunks: list[str] = []
        async for chunk in session.stream_prepared(
            prepared,
            max_tokens=max_tokens,
            temperature=request.temperature,
        ):
            collected_chunks.append(chunk)

        full_content = "".join(collected_chunks)
        metrics = session.client.last_metrics
        completion_tokens = metrics.total_tokens if metrics else len(full_content.split())
        prompt_tokens = int(prepared.zone_counts.get("total_tokens", 0))
        finish_reason = metrics.finish_reason if metrics else "stop"

        response_body = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_time,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": full_content,
                    },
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
            },
        }
        return JSONResponse(content=response_body)

    return app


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
