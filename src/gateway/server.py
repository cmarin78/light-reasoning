"""Synap OpenAI-compatible HTTP Gateway (Phase 5).

Provides an OpenAI-compatible REST API (/v1/chat/completions, /v1/models)
that sits between standard web chat interfaces (OpenWebUI, LibreChat,
browser clients) and Synap's dual-memory cognitive reasoning engine.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Final, Sequence

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from cli.chat_session import ChatSession

logger = logging.getLogger("synap.gateway")

DEFAULT_MODEL_NAME: Final[str] = "synap-reasoning-engine"


class ChatMessage(BaseModel):
    """OpenAI chat message schema."""

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion request schema."""

    model: str = DEFAULT_MODEL_NAME
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = Field(default=2048, le=8192)
    stream: bool = False
    user: str | None = None


class SessionManager:
    """Manages active ChatSessions keyed by universe_id."""

    def __init__(
        self,
        db_path: str = "./data/kuzu_reasoning_graph",
        wal_path: str = "./data/episodic_wal.duckdb",
        server_url: str = "http://127.0.0.1:8081",
    ) -> None:
        self.db_path = db_path
        self.wal_path = wal_path
        self.server_url = server_url
        self._sessions: dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def get_or_create(self, universe_id: str) -> ChatSession:
        """Retrieve or initialize a ChatSession for a given universe."""
        clean_id = universe_id.strip() or "univ-default"
        with self._lock:
            session = self._sessions.get(clean_id)
            if session is None:
                session = ChatSession(
                    universe_id=clean_id,
                    db_path=self.db_path,
                    wal_path=self.wal_path,
                    server_url=self.server_url,
                )
                self._sessions[clean_id] = session
            return session

    def close_all(self) -> None:
        """Close all active sessions and flush background pipelines."""
        with self._lock:
            for session in self._sessions.values():
                try:
                    session.close()
                except Exception:
                    logger.exception("Error closing session")
            self._sessions.clear()

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


def create_app(
    db_path: str = "./data/kuzu_reasoning_graph",
    wal_path: str = "./data/episodic_wal.duckdb",
    server_url: str = "http://127.0.0.1:8081",
) -> FastAPI:
    """Create and configure the FastAPI Gateway application."""
    session_manager = SessionManager(
        db_path=db_path,
        wal_path=wal_path,
        server_url=server_url,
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

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "synap-gateway",
            "active_universes": session_manager.active_count,
            "target_server": server_url,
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

        # Resolve target universe
        target_universe = (
            x_synap_universe
            or (request.user if request.user and request.user.startswith("univ-") else None)
            or "univ-default"
        )
        session = session_manager.get_or_create(target_universe)

        # Extract latest user message
        last_user_msg = ""
        for msg in reversed(request.messages):
            if msg.role.lower() == "user":
                last_user_msg = msg.content
                break

        if not last_user_msg:
            raise HTTPException(status_code=400, detail="no user message found in request")

        # Sync any preceding history not yet in the rolling buffer
        if len(request.messages) > 1:
            _sync_incoming_history(session, request.messages[:-1])

        prepared = session.prepare_turn(last_user_msg)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_time = int(time.time())
        model_name = request.model or DEFAULT_MODEL_NAME

        if request.stream:
            async def sse_stream() -> AsyncGenerator[str, None]:
                # Initial role chunk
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
                }
                yield f"data: {json.dumps(initial_chunk)}\n\n"

                # Stream token deltas
                async for chunk in session.stream_prepared(prepared):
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

                # Final termination chunk
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_stream(), media_type="text/event-stream")

        # Non-streaming mode
        collected_chunks: list[str] = []
        async for chunk in session.stream_prepared(prepared):
            collected_chunks.append(chunk)

        full_content = "".join(collected_chunks)
        metrics = session.client.last_metrics
        completion_tokens = metrics.total_tokens if metrics else len(full_content.split())
        prompt_tokens = int(prepared.zone_counts.get("total_tokens", 0))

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
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return JSONResponse(content=response_body)

    return app


def _sync_incoming_history(session: ChatSession, previous_messages: Sequence[ChatMessage]) -> None:
    """Populate session buffer with external client history turns if needed."""
    # Only synchronize if the session was recently initialized and has empty buffer
    if session.turn_count > 0 or len(session.eviction.get_active_buffer()) > 0:
        return

    for msg in previous_messages:
        role = msg.role.upper()
        if role in {"USER", "ASSISTANT"} and msg.content.strip():
            session._record_turn(role, msg.content)
