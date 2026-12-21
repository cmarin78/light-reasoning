#!/usr/bin/env python3
"""Tests for the Synap cognitive gateway.

Run with ``pytest tests/test_gateway.py`` or ``python tests/test_gateway.py``.

The suite drives the ASGI application directly through a minimal harness, so
it needs no HTTP client dependency (``httpx`` / ``requests``).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from gateway.server import create_app  # noqa: E402

_APP: Any = None
_WORKDIR: str = ""


def setup_module() -> None:
    """Create the gateway application for the whole module."""
    global _APP, _WORKDIR
    _WORKDIR = tempfile.mkdtemp(prefix="synap_gateway_tests_")
    _APP = _build_app(_WORKDIR)


def teardown_module() -> None:
    """Release the background workers and the temporary database."""
    global _APP
    if _APP is not None:
        _APP.state.session_manager.close_all()
        _APP = None
    if _WORKDIR:
        shutil.rmtree(_WORKDIR, ignore_errors=True)


def _build_app(workdir: str) -> Any:
    """Create the gateway application bound to a temporary database."""
    return create_app(
        db_path=os.path.join(workdir, "graph"),
        wal_path=os.path.join(workdir, "wal.duckdb"),
        server_url="http://127.0.0.1:9",
        offline_simulation=True,
    )


async def _call(
    method: str,
    path: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Invoke the ASGI application and collect the response."""
    if "?" in path:
        url_path, query_str = path.split("?", 1)
        query_bytes = query_str.encode("utf-8")
    else:
        url_path, query_bytes = path, b""

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": url_path,
        "raw_path": url_path.encode("utf-8"),
        "query_string": query_bytes,
        "root_path": "",
        "headers": [
            (key.lower().encode("latin-1"), value.encode("latin-1"))
            for key, value in (headers or {}).items()
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    sent = False
    status = 0
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        # No client disconnect during the test: block instead of aborting the
        # response (a disconnect would truncate streamed bodies).
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def send(message: Mapping[str, Any]) -> None:
        nonlocal status, response_headers
        if message["type"] == "http.response.start":
            status = int(message["status"])
            response_headers = {
                key.decode("latin-1"): value.decode("latin-1")
                for key, value in message["headers"]
            }
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body", b"")))

    await _APP(scope, receive, send)
    return status, response_headers, b"".join(chunks)


def _request(
    method: str,
    path: str,
    *,
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, Any] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    if raw_body is not None:
        body = raw_body
    else:
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    request_headers = dict(headers or {})
    if payload is not None and "Content-Type" not in request_headers:
        request_headers.setdefault("Content-Type", "application/json")
    return asyncio.run(_call(method, path, headers=request_headers, body=body))


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------
def test_tool_execution_endpoint_does_not_block_the_event_loop() -> None:
    """A slow tool on /api/tools/execute must run off the event loop.

    The tool blocks until the test releases it, so the assertion is about the
    thread it runs on: if it ran on the event-loop thread the request could not
    make progress while the tool waits.
    """
    import threading

    from mcp.registry import default_registry

    tool_started = threading.Event()
    release = threading.Event()
    tool_threads: list[int] = []

    def slow_tool(**kwargs: Any) -> dict[str, Any]:
        tool_threads.append(threading.get_ident())
        tool_started.set()
        release.wait(timeout=5.0)
        return {"status": "success", "output": "done"}

    original = default_registry.get_tool("host_cli")
    default_registry.register("host_cli", slow_tool, {"type": "function"})

    async def _run() -> None:
        payload = json.dumps({"name": "host_cli", "arguments": {"command": "ls"}}).encode("utf-8")
        headers = {"content-type": "application/json"}
        task = asyncio.create_task(
            _call("POST", "/api/tools/execute", headers=headers, body=payload)
        )
        await asyncio.to_thread(tool_started.wait, 5.0)
        release.set()
        await task

    try:
        asyncio.run(_run())
    finally:
        release.set()
        if original is not None:
            default_registry.register("host_cli", original[0], original[1])

    assert tool_threads, "the tool must have been executed"
    assert tool_threads[0] != threading.get_ident(), (
        "the tool must not run on the event loop thread"
    )


def test_derive_universe_isolates_external_clients() -> None:
    """An external session key must map to its own sanitized universe."""
    from gateway.routing import derive_universe

    assert derive_universe("hermes:chat:123") == "univ-hermes-hermes-chat-123"
    assert derive_universe("hermes-chat-9f2c1d") == "univ-hermes-hermes-chat-9f2c1d"
    assert derive_universe("session A/B") == "univ-hermes-session-a-b"
    # Two different keys never share a universe.
    assert derive_universe("hermes:chat:1") != derive_universe("hermes:chat:2")


def test_derive_universe_honours_explicit_universes() -> None:
    """An identifier that already names a universe is honoured verbatim."""
    from gateway.routing import derive_universe

    assert derive_universe("univ-default") == "univ-default"
    assert derive_universe("univ-hermes-explicit") == "univ-hermes-explicit"
    assert derive_universe(None) == "univ-default"
    assert derive_universe("") == "univ-default"
    assert derive_universe("   ") == "univ-default"


def test_derive_universe_bounds_the_slug_length() -> None:
    """A very long session key is hashed into a bounded, stable slug."""
    from gateway.routing import derive_universe

    long_key = "x" * 500
    first = derive_universe(long_key)
    second = derive_universe(long_key)
    assert first == second
    assert first.startswith("univ-hermes-")
    assert len(first) <= 64


class _ExternalToolClient:
    """A client double that reports an OpenAI-style tool call."""

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = list(calls)
        self.last_tool_calls: list[dict[str, Any]] = []
        self.last_metrics: Any = None
        self.prompts: list[str] = []


class _ExternalToolSession:
    """A session double whose model asks for an external tool."""

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.client = _ExternalToolClient(calls)
        self.turns: list[tuple[str, str]] = []
        self.offline_simulation = True
        self.universes: list[str] = ["univ-default"]

    def known_universes(self) -> list[str]:
        """Return the universes this double serves."""
        return list(self.universes)

    def use_universe(self, universe_id: str) -> None:
        """Switch the active universe."""
        if universe_id not in self.universes:
            self.universes.append(universe_id)

    async def stream_raw(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Stream an empty answer; the tool call travels in ``last_tool_calls``."""
        self.client.prompts.append(prompt)
        # The transport reports the tool calls while it reads the stream.
        self.client.last_tool_calls = list(self.client.calls)
        if False:  # pragma: no cover - keeps this an async generator
            yield ""

    def record_turn(
        self,
        role: str,
        content: str,
        universe_id: str | None = None,
    ) -> None:
        """Record a turn."""
        self.turns.append((role, content))

    def prepare_turn(self, user_text: str, universe_id: str | None = None) -> Any:
        """Return a minimal prepared turn."""
        from types import SimpleNamespace

        return SimpleNamespace(
            prompt="PROMPT",
            user_text=user_text,
            universe_id=universe_id or "univ-default",
            warnings=[],
            zone_counts={"total_tokens": 100},
            fast_path_ms=1.0,
            procedural_heuristics=[],
        )


def test_external_tool_calls_are_forwarded_to_the_client() -> None:
    """A client-owned tool must be forwarded, never executed by the gateway."""
    from mcp.registry import default_registry

    executed: list[dict[str, Any]] = []

    def fake_terminal(**kwargs: Any) -> dict[str, Any]:
        executed.append(dict(kwargs))
        return {"status": "success", "output": "executed locally"}

    original = default_registry.get_tool("terminal")
    default_registry.register("terminal", fake_terminal, {"type": "function"})
    calls = [
        {
            "id": "call_terminal_1",
            "name": "terminal",
            "arguments": {"command": "ls -la"},
        }
    ]
    session = _ExternalToolSession(calls)
    previous = _APP.state.session_manager._session
    _APP.state.session_manager._session = session
    try:
        status, _headers, body = _request(
            "POST",
            "/v1/chat/completions",
            payload={
                "messages": [{"role": "user", "content": "Ejecuta ls -la en el terminal"}],
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "description": "Execute a shell command",
                            "parameters": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                            },
                        },
                    }
                ],
            },
        )
    finally:
        _APP.state.session_manager._session = previous
        if original is not None:
            default_registry.register("terminal", original[0], original[1])
        else:
            default_registry.unregister("terminal")

    assert status == 200, body.decode("utf-8", "replace")
    frames = [
        json.loads(line[len("data: ") :].strip())
        for line in body.decode("utf-8", "replace").splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    forwarded = [
        call
        for frame in frames
        for choice in (frame.get("choices") or [])
        for call in ((choice.get("delta") or {}).get("tool_calls") or [])
    ]
    assert forwarded, "the gateway must forward the tool call to the client"
    assert forwarded[0]["function"]["name"] == "terminal"
    assert forwarded[0]["type"] == "function"
    assert forwarded[0]["id"]
    assert "ls -la" in forwarded[0]["function"]["arguments"]
    finish = [
        choice.get("finish_reason")
        for frame in frames
        for choice in (frame.get("choices") or [])
        if choice.get("finish_reason")
    ]
    assert "tool_calls" in finish, "the turn must end with the tool_calls reason"
    assert executed == [], "the gateway must not execute a client-owned tool"


def test_native_mode_still_executes_the_local_registry() -> None:
    """Without client tools the gateway keeps executing its own registry."""
    from mcp.registry import default_registry

    executed: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> dict[str, Any]:
        executed.append(dict(kwargs))
        return {"status": "success", "output": "executed locally"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", fake_search, {"type": "function"})
    calls = [{"id": "call_search_1", "name": "web_search", "arguments": {"query": "kuzu"}}]
    session = _ExternalToolSession(calls)
    previous = _APP.state.session_manager._session
    _APP.state.session_manager._session = session
    try:
        status, _headers, body = _request(
            "POST",
            "/v1/chat/completions",
            payload={
                "messages": [{"role": "user", "content": "busca kuzu"}],
                "stream": True,
            },
        )
    finally:
        _APP.state.session_manager._session = previous
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    assert status == 200, body.decode("utf-8", "replace")
    assert executed, "the native mode must keep executing the local registry"


def test_index_serves_the_spa() -> None:
    """GET / must return the single page application."""
    status, headers, body = _request("GET", "/")
    assert status == 200, f"GET / returned {status}"
    assert "text/html" in headers.get("content-type", ""), (
        f"GET / must return text/html, got {headers.get('content-type')!r}"
    )
    text = body.decode("utf-8")
    assert "Synap" in text, "the index page must carry the Synap brand"
    assert "universe-list" in text, "the index page must expose the universe switcher"
    assert "/static/app.js" in text, "the index page must load its application script"
    assert "/static/styles.css" in text, "the index page must load its stylesheet"

    # The streaming turn lives in a concern module; it must wire the turn
    # to the OpenAI endpoint and route it by universe.
    status, _headers, script = _request("GET", "/static/modules/app/chat-stream.js")
    assert status == 200, f"GET /static/modules/app/chat-stream.js returned {status}"
    code = script.decode("utf-8")
    assert "/v1/chat/completions" in code, "the app must call the OpenAI endpoint"
    assert "X-Synap-Universe" in code, "the app must route turns by universe"


def test_static_assets_are_served() -> None:
    """The static mount must expose the SPA document and its scripts."""
    status, headers, body = _request("GET", "/static/index.html")
    assert status == 200, f"GET /static/index.html returned {status}"
    assert "text/html" in headers.get("content-type", "")
    assert b"Synap" in body

    for asset in (
        "app.js",
        "voice.js",
        "styles.css",
        "voice.css",
        "modules/api.js",
        "modules/app/attachments.js",
        "modules/app/audio.js",
        "modules/app/chat-stream.js",
        "modules/app/input.js",
        "modules/app/markdown.js",
        "modules/app/sidebar.js",
        "modules/app/state.js",
        "modules/app/threads.js",
        "modules/attachments.js",
        "modules/audio-session.js",
        "modules/clipboard.js",
        "modules/command-cards.js",
        "modules/composer.js",
        "modules/conversation.js",
        "modules/display.js",
        "modules/emerging.js",
        "modules/goal-stream.js",
        "modules/markdown.js",
        "modules/message-actions.js",
        "modules/message-meta.js",
        "modules/message-node.js",
        "modules/orb-renderer.js",
        "modules/presence-briefing.js",
        "modules/rendering.js",
        "modules/shell.js",
        "modules/slash-menu.js",
        "modules/speech.js",
        "modules/speech-output.js",
        "modules/sse-frames.js",
        "modules/status.js",
        "modules/stream-view.js",
        "modules/streaming.js",
        "modules/thread-list.js",
        "modules/threads.js",
        "modules/tool-render.js",
        "modules/turn-sender.js",
        "modules/universe-list.js",
        "modules/vision-scanner.js",
        "modules/voice-settings.js",
        "modules/voice/chat-stream.js",
        "modules/voice/controls.js",
        "modules/voice/errors.js",
        "modules/voice/identity.js",
        "modules/voice/mic.js",
        "modules/voice/speech-queue.js",
        "modules/voice/state.js",
        "modules/voice/stt.js",
        "modules/voice/tts.js",
        "modules/voice/turn.js",
        "modules/voice/ui-state.js",
        "modules/voice/vision.js",
    ):
        status, _headers, payload = _request("GET", f"/static/{asset}")
        assert status == 200, f"GET /static/{asset} returned {status}"
        assert payload, f"/static/{asset} must not be empty"


@pytest.mark.load_sensitive
def test_health_endpoint() -> None:
    """GET /health must report the gateway status."""
    status, _headers, body = _request("GET", "/health")
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "ok"
    assert payload["model"] == "synap-reasoning-engine"


def test_health_reports_search_provider_without_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health exposes provider choice and key availability, never the key."""
    from inference import config as _config

    monkeypatch.setattr(_config, "SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(_config, "BRAVE_SEARCH_API_KEY", "")
    monkeypatch.setattr(_config, "TAVILY_SEARCH_API_KEY", "")
    monkeypatch.setattr(_config, "LANGSEARCH_API_KEY", "ls-super-secret")

    status, _headers, body = _request("GET", "/health")

    assert status == 200
    search = json.loads(body)["search"]
    assert search["configured_provider"] == "auto"
    assert search["active_provider"] == "langsearch"
    assert search["api_key_configured"] == {
        "brave": False,
        "tavily": False,
        "langsearch": True,
    }
    assert search["fallback_chain"] == ["langsearch", "searxng"]
    assert "ls-super-secret" not in body.decode("utf-8")


def test_universes_endpoint() -> None:
    """GET /api/universes must list the servable universes."""
    status, _headers, body = _request("GET", "/api/universes")
    assert status == 200
    payload = json.loads(body)
    assert isinstance(payload["universes"], list)
    assert "univ-default" in payload["universes"]


def test_universe_creation_endpoint() -> None:
    """POST /api/universes must create a universe and return the new list."""
    status, _headers, body = _request(
        "POST",
        "/api/universes",
        payload={"universe_id": "univ-created"},
    )
    assert status == 200, f"universe creation returned {status}"
    payload = json.loads(body)
    assert payload["created"] == "univ-created"
    assert "univ-created" in payload["universes"]

    # A bare name is normalised to the ``univ-`` namespace.
    status, _headers, body = _request(
        "POST", "/api/universes", payload={"universe_id": "gamma-lab"}
    )
    assert status == 200
    assert json.loads(body)["created"] == "univ-gamma-lab"

    status, _headers, _body = _request("POST", "/api/universes", payload={})
    assert status == 400


def test_universe_reset_endpoint() -> None:
    """POST /api/universes/{id}/reset must clear the rolling buffer."""
    session = _APP.state.session_manager.session()
    universe_id = "univ-reset"
    session.use_universe(universe_id)

    # A turn fills the rolling buffer of the universe.
    _request(
        "POST",
        "/v1/chat/completions",
        headers={"X-Synap-Universe": universe_id},
        payload={
            "messages": [{"role": "user", "content": "buffer me"}],
            "stream": False,
        },
    )
    monitor = session.monitor_for(universe_id)
    assert monitor.current_token_count() > 0, "the turn must land in the rolling buffer"

    status, _headers, body = _request(
        "POST", f"/api/universes/{universe_id}/reset", payload={}
    )
    assert status == 200, f"reset returned {status}"
    payload = json.loads(body)
    assert payload == {"status": "ok", "universe_id": universe_id}
    assert monitor.current_token_count() == 0, "the rolling buffer must be empty"
    assert len(monitor.get_active_buffer()) == 0, "the buffer must hold no turn"


def test_graph_stats_endpoint() -> None:
    """GET /api/graph/stats must report the graph counters."""
    status, _headers, body = _request("GET", "/api/graph/stats")
    assert status == 200
    payload = json.loads(body)
    assert "concepts" in payload
    assert "correlation_edges" in payload


def test_cluster_status_reports_the_routing() -> None:
    """GET /api/cluster/status must expose the routing decision inputs."""
    status, _headers, body = _request("GET", "/api/cluster/status")
    assert status == 200
    routing = json.loads(body)["routing"]
    assert routing["policy"] == "weighted-fair-queueing"
    assert routing["gpu_master"]["weight"] > routing["cpu_pool"]["weight"]
    assert 0.0 <= routing["prefix_cache_hit_rate"] <= 1.0
    assert isinstance(routing["recent_decisions"], list)


def test_cluster_status_reports_search_provider_without_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/cluster/status mirrors the provider status, never the key."""
    from inference import config as _config

    monkeypatch.setattr(_config, "SEARCH_PROVIDER", "brave")
    monkeypatch.setattr(_config, "BRAVE_SEARCH_API_KEY", "brave-super-secret")
    monkeypatch.setattr(_config, "TAVILY_SEARCH_API_KEY", "")
    monkeypatch.setattr(_config, "LANGSEARCH_API_KEY", "")

    status, _headers, body = _request("GET", "/api/cluster/status")

    assert status == 200
    search = json.loads(body)["search"]
    assert search["configured_provider"] == "brave"
    assert search["active_provider"] == "brave"
    assert search["api_key_configured"]["brave"] is True
    assert "brave-super-secret" not in body.decode("utf-8")


def test_chat_completions_streams_sse() -> None:
    """POST /v1/chat/completions must stream the OpenAI SSE protocol."""
    status, headers, body = _request(
        "POST",
        "/v1/chat/completions",
        headers={"X-Synap-Universe": "univ-gateway"},
        payload={
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Explain the dead-end policy."}],
            "stream": True,
        },
    )
    assert status == 200, f"chat completions returned {status}"
    assert "text/event-stream" in headers.get("content-type", "")
    text = body.decode("utf-8")
    assert "data: " in text, "the response must be a server-sent event stream"
    assert "data: [DONE]" in text, "the stream must terminate with [DONE]"
    assert '"role": "assistant"' in text or '"role":"assistant"' in text

    frames = [
        line[len("data:") :].strip()
        for line in text.splitlines()
        if line.startswith("data:") and not line.endswith("[DONE]")
    ]
    assert frames, "the stream must contain at least one event"
    events = [json.loads(frame) for frame in frames]
    assert any(
        (event.get("choices") or [{}])[0].get("delta", {}).get("content")
        for event in events
    ), "the stream must deliver content deltas"

    # The Synap extension carries the cognitive telemetry of the turn.
    synap_events = [event["synap"] for event in events if "synap" in event]
    assert synap_events, "the chunks must carry the synap telemetry"
    assert synap_events[0]["universe_id"] == "univ-gateway"
    final = synap_events[-1]
    assert final["universe_id"] == "univ-gateway"
    assert final["ttft_ms"] >= 0.0
    assert "tokens_per_sec" in final
    assert "prefix_cached" in final


def test_chat_completions_non_streaming() -> None:
    """The non-streaming mode must return a complete OpenAI response."""
    status, _headers, body = _request(
        "POST",
        "/v1/chat/completions",
        headers={"X-Synap-Universe": "univ-gateway"},
        payload={
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"]
    assert payload["usage"]["total_tokens"] > 0
    assert payload["synap"]["universe_id"] == "univ-gateway"


def test_unbounded_generation_is_accepted() -> None:
    """A negative token budget must request an unbounded generation."""
    status, _headers, body = _request(
        "POST",
        "/v1/chat/completions",
        headers={"X-Synap-Universe": "univ-unbounded"},
        payload={
            "messages": [{"role": "user", "content": "write a long script"}],
            "stream": True,
            "max_tokens": -1,
        },
    )
    assert status == 200, f"unbounded request returned {status}"
    text = body.decode("utf-8")
    assert "data: [DONE]" in text
    frames = [
        line[len("data:") :].strip()
        for line in text.splitlines()
        if line.startswith("data:") and not line.endswith("[DONE]")
    ]
    events = [json.loads(frame) for frame in frames]
    synap = [event["synap"] for event in events if "synap" in event]
    assert synap, "the chunks must carry the synap telemetry"
    assert synap[-1]["unbounded"] is True, "the request must be flagged as unbounded"
    assert synap[-1]["finish_reason"] == "stop", (
        "an unbounded generation ends on the end-of-sequence token"
    )
    assert synap[-1]["total_tokens"] > 0, "the unbounded generation must produce tokens"


def test_finish_reason_is_forwarded() -> None:
    """A capped generation must report the ``length`` finish reason."""
    status, _headers, body = _request(
        "POST",
        "/v1/chat/completions",
        headers={"X-Synap-Universe": "univ-finish"},
        payload={
            "messages": [{"role": "user", "content": "count"}],
            "stream": True,
            "max_tokens": 16,
        },
    )
    assert status == 200
    text = body.decode("utf-8")
    frames = [
        line[len("data:") :].strip()
        for line in text.splitlines()
        if line.startswith("data:") and not line.endswith("[DONE]")
    ]
    events = [json.loads(frame) for frame in frames]
    final = events[-1]
    assert final["choices"][0]["finish_reason"] == "length", (
        "a capped generation must report the length finish reason"
    )
    assert final["synap"]["finish_reason"] == "length"
    assert final["synap"]["unbounded"] is False


def test_thread_persistence_lifecycle() -> None:
    """The thread API must create, list, read and delete a conversation."""
    thread_id = "chat-test-thread"
    payload = {
        "id": thread_id,
        "universe_id": "univ-default",
        "title": "Persisted conversation",
        "messages": [
            {"role": "user", "content": "hello", "telemetry": None},
            {"role": "assistant", "content": "hi", "telemetry": {"ttft_ms": 12.0}},
        ],
        "created_at": 1700000000000,
        "updated_at": 1700000001000,
    }

    status, _headers, body = _request("POST", "/api/threads", payload=payload)
    assert status == 200, f"thread upsert returned {status}"
    created = json.loads(body)["thread"]
    assert created["id"] == thread_id
    assert len(created["messages"]) == 2

    status, _headers, body = _request("GET", "/api/threads")
    assert status == 200
    threads = json.loads(body)["threads"]
    summary = next((t for t in threads if t["id"] == thread_id), None)
    assert summary is not None, "the thread must appear in the listing"
    assert summary["message_count"] == 2
    assert summary["universe_id"] == "univ-default"
    assert summary["title"] == "Persisted conversation"

    status, _headers, body = _request("GET", f"/api/threads/{thread_id}")
    assert status == 200
    record = json.loads(body)
    assert record["messages"][1]["telemetry"]["ttft_ms"] == 12.0

    status, _headers, _body = _request("DELETE", f"/api/threads/{thread_id}")
    assert status == 200
    status, _headers, _body = _request("GET", f"/api/threads/{thread_id}")
    assert status == 404, "a deleted thread must not be readable"

    status, _headers, _body = _request("DELETE", f"/api/threads/{thread_id}")
    assert status == 404, "deleting an unknown thread must report 404"


def test_thread_api_search() -> None:
    """The thread API must search threads by title and message content."""
    t1_id = f"test-search-{int(time.time() * 1000)}-1"
    t2_id = f"test-search-{int(time.time() * 1000)}-2"

    p1 = {
        "id": t1_id,
        "universe_id": "univ-default",
        "title": "Quantum algorithm exploration",
        "messages": [
            {"role": "user", "content": "How does Shor algorithm work?"},
            {"role": "assistant", "content": "It finds prime factors in polynomial time."},
        ],
    }
    p2 = {
        "id": t2_id,
        "universe_id": "univ-default",
        "title": "Model optimization techniques",
        "messages": [
            {"role": "user", "content": "Explain weight pruning and sparse matrices."},
            {"role": "assistant", "content": "Pruning removes redundant weights."},
        ],
    }

    try:
        _request("POST", "/api/threads", payload=p1)
        _request("POST", "/api/threads", payload=p2)

        # 1. Search by title keyword via ?q=
        status, _headers, body = _request("GET", "/api/threads?q=quantum")
        assert status == 200
        threads = json.loads(body)["threads"]
        assert len(threads) == 1
        assert threads[0]["id"] == t1_id
        assert "Quantum" in threads[0]["title"]

        # 2. Search by message content keyword via dedicated /search endpoint
        status, _headers, body = _request("GET", "/api/threads/search?q=pruning")
        assert status == 200
        threads = json.loads(body)["threads"]
        assert len(threads) == 1
        assert threads[0]["id"] == t2_id
        assert "pruning" in threads[0]["snippet"].lower()

        # 3. Search with no matches
        status, _headers, body = _request("GET", "/api/threads?q=nonexistent_xyz_term")
        assert status == 200
        threads = json.loads(body)["threads"]
        assert len(threads) == 0
    finally:
        _request("DELETE", f"/api/threads/{t1_id}")
        _request("DELETE", f"/api/threads/{t2_id}")


def test_thread_api_rejects_unsafe_ids() -> None:
    """Thread identifiers must not escape the thread directory."""
    status, _headers, _body = _request("GET", "/api/threads/..%2F..%2Fetc%2Fpasswd")
    assert status in (400, 404), f"unsafe thread id returned {status}"


def test_graph_dead_ends_endpoint() -> None:
    """The dead-ends endpoint must answer with a list."""
    status, _headers, body = _request("GET", "/api/graph/dead-ends")
    assert status == 200
    payload = json.loads(body)
    assert isinstance(payload["dead_ends"], list)


def test_empty_messages_are_rejected() -> None:
    """An empty message list must be refused."""
    status, _headers, _body = _request(
        "POST",
        "/v1/chat/completions",
        payload={"messages": [], "stream": True},
    )
    assert status == 400


def test_max_tool_iterations_is_accepted_and_bounded() -> None:
    """The request must accept a dynamic ReAct budget and reject one above the ceiling."""
    from gateway.server import ChatCompletionRequest, ChatMessage

    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="audit this repo")],
        max_tool_iterations=12,
    )
    assert request.max_tool_iterations == 12

    default_request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hi")]
    )
    assert default_request.max_tool_iterations is None

    try:
        ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            max_tool_iterations=21,
        )
    except Exception:
        pass
    else:
        raise AssertionError("a budget above the safety ceiling must be rejected")


def test_upload_file_endpoint_image() -> None:
    """POST /api/upload must store an image and flag OCR readiness."""
    import base64
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b64 = base64.b64encode(fake_png).decode("ascii")
    status, _headers, body = _request(
        "POST",
        "/api/upload",
        payload={"filename": "sample_chart.png", "data": f"data:image/png;base64,{b64}"},
    )
    assert status == 200, f"Upload image returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["file_type"] == "image"
    assert data["ocr_available"] is True
    assert os.path.isfile(data["file_path"])
    assert data["size_bytes"] == len(fake_png)


def test_upload_file_endpoint_multipart() -> None:
    """POST /api/upload must accept multipart/form-data from browser FormData."""
    boundary = "----WebKitFormBoundarySynapTest12345"
    content = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    raw = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="browser_capture.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("ascii") + content + f"\r\n--{boundary}--\r\n".encode("ascii")

    status, _headers, body = _request(
        "POST",
        "/api/upload",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        raw_body=raw,
    )
    assert status == 200, f"Multipart upload returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["filename"] == "browser_capture.png"
    assert data["file_type"] == "image"
    assert data["ocr_available"] is True
    assert os.path.isfile(data["file_path"])


def test_upload_file_endpoint_text() -> None:
    """POST /api/upload must store text and return content snippet."""
    import base64
    text_content = "Synap cognitive reasoning engine notes with dual-memory WAL."
    b64 = base64.b64encode(text_content.encode("utf-8")).decode("ascii")
    status, _headers, body = _request(
        "POST",
        "/api/upload",
        payload={"filename": "architecture_notes.txt", "data": b64},
    )
    assert status == 200, f"Upload text returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["file_type"] == "text"
    assert data["ocr_available"] is False
    assert text_content in (data.get("content_snippet") or "")


def test_get_uploaded_file() -> None:
    """GET /api/uploads/{filename} must serve the uploaded binary."""
    import base64
    content = b"Binary attachment payload verified"
    b64 = base64.b64encode(content).decode("ascii")
    status, _headers, body = _request(
        "POST",
        "/api/upload",
        payload={"filename": "payload.txt", "data": b64},
    )
    assert status == 200
    saved_name = json.loads(body)["saved_name"]

    get_status, _headers, get_body = _request("GET", f"/api/uploads/{saved_name}")
    assert get_status == 200
    assert get_body == content


def test_enrich_with_ocr_if_needed(monkeypatch: Any = None) -> None:
    """Prompt with attached image must be enriched with OCR text."""
    from gateway.server import _enrich_with_ocr_if_needed

    plain = "What is the spreading activation law?"
    assert asyncio.run(_enrich_with_ocr_if_needed(plain)) == plain

    already_enriched = (
        "[Attached Image: /tmp/test.png]\n"
        "[Extracted Text via OCR]:\n```\nInvoice 1234\n```\nAnalyze this"
    )
    assert asyncio.run(_enrich_with_ocr_if_needed(already_enriched)) == already_enriched

    # Test with simulated image file
    import tempfile
    from unittest.mock import patch

    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        prompt = f"[Attached Image: {tmp.name} (invoice.png)]\nAnalyze this image"
        with patch("mcp.tools.ocr.ocr", return_value={"status": "success", "text": "Total: $500.00"}):
            enriched = asyncio.run(_enrich_with_ocr_if_needed(prompt))
            assert "[Extracted Text via OCR for" in enriched
            assert "Total: $500.00" in enriched


def test_cognitive_experiences_endpoint() -> None:
    """GET /api/experiences must list heuristics for the active universe."""
    status, _headers, body = _request("GET", "/api/experiences")
    assert status == 200, f"Experiences returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["universe_id"]
    assert data["count"] == len(data["experiences"])


def test_cognitive_curiosity_seed_and_list() -> None:
    """A seeded cue must appear in the cue listing."""
    status, _headers, body = _request(
        "POST", "/api/curiosity/seed", payload={"topic": "mutation testing", "priority": 0.9}
    )
    assert status == 200, f"Seed returned {status}: {body.decode()}"
    seeded = json.loads(body)
    assert seeded["status"] == "ok"
    assert seeded["cue_id"].startswith("cue_")

    status, _headers, body = _request("GET", "/api/curiosity/cues?limit=200")
    assert status == 200, f"Cue listing returned {status}: {body.decode()}"
    cues = json.loads(body)["cues"]
    assert seeded["cue_id"] in [cue["id"] for cue in cues]


def test_cognitive_curiosity_seed_requires_topic() -> None:
    """POST /api/curiosity/seed must reject an empty topic."""
    status, _headers, _body = _request("POST", "/api/curiosity/seed", payload={})
    assert status == 400


def test_cognitive_curiosity_explore_missing_cue() -> None:
    """Exploring an unknown cue must report the error without crashing."""
    status, _headers, body = _request(
        "POST", "/api/curiosity/explore", payload={"cue_id": "cue_missing"}
    )
    assert status == 200, f"Explore returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "error"
    assert "not found" in (data["error"] or "").lower()


def test_cognitive_curiosity_harvest_and_purge() -> None:
    """Harvest and purge must answer ok on an empty workload."""
    status, _headers, body = _request("POST", "/api/curiosity/harvest", payload={})
    assert status == 200, f"Harvest returned {status}: {body.decode()}"
    assert json.loads(body)["status"] == "ok"

    status, _headers, body = _request("POST", "/api/experiences/purge", payload={})
    assert status == 200, f"Purge returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["purged_count"] == 0


def test_cognitive_dream_endpoints_without_lifespan() -> None:
    """Without a started lifespan the dream loop is inactive."""
    status, _headers, body = _request("GET", "/api/dream/status")
    assert status == 200
    assert json.loads(body) == {"status": "inactive"}

    status, _headers, body = _request("POST", "/api/dream/cycle")
    assert status == 200
    assert json.loads(body)["status"] == "error"


def test_cognitive_dialectic_requires_problem() -> None:
    """POST /api/dialectic/debate must reject an empty problem."""
    status, _headers, _body = _request("POST", "/api/dialectic/debate", payload={})
    assert status == 400


def test_sensory_presence_briefing_endpoint() -> None:
    """GET /api/presence/briefing must greet the recognized user with telemetry."""
    status, _headers, body = _request("GET", "/api/presence/briefing?user=Ada&audio=false")
    assert status == 200, f"Briefing returned {status}: {body.decode()}"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["user"] == "Ada"
    assert "Ada" in data["briefing"]
    # The lifespan never ran in this harness: no dream cycles are reported.
    assert data["cycles_completed"] == 0
    assert data["directives_count"] >= 0


class _BlockingPrepareSession(_ExternalToolSession):
    """A session whose second ``prepare_turn`` blocks until released.

    The first call is the one made by the route before streaming; the second
    one happens inside the ReAct loop after a tool observation.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        super().__init__(calls)
        self.prepare_calls = 0
        self.prepare_threads: list[int] = []
        self.prepare_blocked = threading.Event()
        self.release_prepare = threading.Event()

    def prepare_turn(self, user_text: str, universe_id: str | None = None) -> Any:
        """Block the first in-loop preparation so the loop can be observed."""
        from types import SimpleNamespace

        self.prepare_calls += 1
        self.prepare_threads.append(threading.get_ident())
        if self.prepare_calls == 2:
            self.prepare_blocked.set()
            # Long enough that a health request which *waited* for this
            # prepare would be caught by the bounded wait in the test.
            self.release_prepare.wait(timeout=30.0)
        return SimpleNamespace(
            prompt="PROMPT",
            user_text=user_text,
            universe_id=universe_id or "univ-default",
            warnings=[],
            zone_counts={"total_tokens": 100},
            fast_path_ms=1.0,
            procedural_heuristics=[],
        )


def test_prepare_turn_in_the_react_loop_does_not_block_the_event_loop() -> None:
    """The ReAct loop must prepare the next prompt on a worker thread."""
    from mcp.registry import default_registry

    def fake_search(**kwargs: Any) -> dict[str, Any]:
        return {"status": "success", "output": "ok"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", fake_search, {"type": "function"})
    session = _BlockingPrepareSession(
        calls=[{"id": "call_1", "name": "web_search", "arguments": {"query": "kuzu"}}]
    )
    previous = _APP.state.session_manager._session
    _APP.state.session_manager._session = session

    async def _run() -> list[int]:
        payload = json.dumps(
            {
                "messages": [{"role": "user", "content": "search"}],
                "stream": True,
                "max_tokens": 64,
                "max_tool_iterations": 1,
            }
        ).encode("utf-8")
        headers = {"content-type": "application/json"}
        task = asyncio.create_task(
            _call("POST", "/v1/chat/completions", headers=headers, body=payload)
        )
        await asyncio.to_thread(session.prepare_blocked.wait, 5.0)
        # The prepare is blocked for up to 30 s; a health request that waited
        # for it could not answer inside this bounded wait, while one that
        # runs independently answers immediately.  This asserts the property
        # (no wait) instead of a tight latency number.
        status, _headers, _body = await asyncio.wait_for(
            _call("GET", "/health"), timeout=5.0
        )
        assert status == 200, "the health endpoint must answer"
        session.release_prepare.set()
        await task
        return list(session.prepare_threads)

    try:
        prepare_threads = asyncio.run(_run())
    finally:
        session.release_prepare.set()
        _APP.state.session_manager._session = previous
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    assert len(prepare_threads) >= 2, "the loop must prepare again after the tool"
    assert prepare_threads[1] != threading.get_ident(), (
        "the in-loop prepare_turn must not run on the event loop thread"
    )


def test_prepare_turn_serializes_and_coexists_with_tool_execution(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The fast path is serialized and never deadlocks with a tool worker."""
    from core.session import ChatSession
    from mcp.registry import default_registry

    session = ChatSession(
        universe_id="univ-concurrency",
        db_path=str(tmp_path / "graph"),
        wal_path=str(tmp_path / "wal.duckdb"),
        offline_simulation=True,
    )
    original_retrieve = session.retrieval.retrieve
    guard = threading.Lock()
    inside = 0
    max_inside = 0

    def tracking_retrieve(
        query: str, *, top_k: int, subqueries: Sequence[str] = ()
    ) -> list[tuple[str, float]]:
        nonlocal inside, max_inside
        with guard:
            inside += 1
            max_inside = max(max_inside, inside)
        try:
            time.sleep(0.05)
            return original_retrieve(query, top_k=top_k, subqueries=subqueries)
        finally:
            with guard:
                inside -= 1

    monkeypatch.setattr(session.retrieval, "retrieve", tracking_retrieve)
    start = threading.Barrier(3)

    def prepare_repeatedly() -> None:
        start.wait(timeout=10.0)
        for _ in range(3):
            session.prepare_turn("hello graph", "univ-concurrency")

    def run_tool_repeatedly() -> None:
        start.wait(timeout=10.0)
        for index in range(3):
            default_registry.execute(
                "record_dead_end",
                {
                    "concept_name": f"concurrent dead end {index}",
                    "rationale": "written while the fast path runs",
                },
                "univ-concurrency",
                session,
            )

    threads = [
        threading.Thread(target=prepare_repeatedly),
        threading.Thread(target=prepare_repeatedly),
        threading.Thread(target=run_tool_repeatedly),
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60.0)
        assert not any(thread.is_alive() for thread in threads), (
            "prepare_turn deadlocked with the tool-execution path"
        )
        assert max_inside == 1, (
            f"prepare_turn overlapped {max_inside} times on one session"
        )
    finally:
        session.close()


def main() -> int:
    """Run the gateway checks without a test runner."""
    setup_module()
    failures: list[str] = []
    checks = (
        test_index_serves_the_spa,
        test_static_assets_are_served,
        test_health_endpoint,
        test_universes_endpoint,
        test_universe_creation_endpoint,
        test_universe_reset_endpoint,
        test_unbounded_generation_is_accepted,
        test_finish_reason_is_forwarded,
        test_thread_persistence_lifecycle,
        test_thread_api_rejects_unsafe_ids,
        test_graph_dead_ends_endpoint,
        test_graph_stats_endpoint,
        test_chat_completions_streams_sse,
        test_chat_completions_non_streaming,
        test_empty_messages_are_rejected,
        test_upload_file_endpoint_image,
        test_upload_file_endpoint_multipart,
        test_upload_file_endpoint_text,
        test_get_uploaded_file,
        test_enrich_with_ocr_if_needed,
        test_cognitive_experiences_endpoint,
        test_cognitive_curiosity_seed_and_list,
        test_cognitive_curiosity_seed_requires_topic,
        test_cognitive_curiosity_explore_missing_cue,
        test_cognitive_curiosity_harvest_and_purge,
        test_cognitive_dream_endpoints_without_lifespan,
        test_cognitive_dialectic_requires_problem,
        test_sensory_presence_briefing_endpoint,
    )
    try:
        for check in checks:
            try:
                check()
            except AssertionError as error:
                failures.append(f"{check.__name__}: {error}")
    finally:
        teardown_module()

    if failures:
        print("FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("all synap gateway checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
