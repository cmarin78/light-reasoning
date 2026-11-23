#!/usr/bin/env python3
"""Tests for the ephemeral CPU sub-agent delegation tool.

Covers:
1. Argument validation (an empty task is refused).
2. Role resolution and the specialised system prompts.
3. The dispatch payload (system prompt, task, context, budget).
4. The structured result and the error handling (unreachable pool, timeout).
5. The live integration against the CPU worker pool on :8082.
6. The registry exposure of the tool.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Generator

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp.guardrails import validate_code_arguments  # noqa: E402
from mcp.registry import MCPRegistry  # noqa: E402
from mcp.tools.spawn_subagent import (  # noqa: E402
    DEFAULT_ROLE,
    ROLES,
    ROLE_PROMPTS,
    spawn_subagent,
)

WORKER_URL = "http://127.0.0.1:8082"


class _WorkerHandler(BaseHTTPRequestHandler):
    """A fake CPU worker that records the request it receives."""

    received: list[dict[str, Any]] = []
    reply: dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": "resultado del sub-agente"}}]
    }
    delay_seconds: float = 0.0
    status_code: int = 200

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        """Silence the default stderr logging."""

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        """Serve the model list."""
        if self.path.endswith("/v1/models"):
            payload = {"data": [{"id": "qwen2.5-3b-instruct-q8_0"}]}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        """Serve a chat completion."""
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}
        type(self).received.append(payload)
        if type(self).delay_seconds:
            time.sleep(type(self).delay_seconds)
        body = json.dumps(type(self).reply).encode("utf-8")
        self.send_response(type(self).status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_worker() -> Generator[str, None, None]:
    """Run a fake CPU worker pool and yield its base URL."""
    _WorkerHandler.received = []
    _WorkerHandler.delay_seconds = 0.0
    _WorkerHandler.status_code = 200
    server = HTTPServer(("127.0.0.1", 0), _WorkerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------
# 1. Argument validation
# --------------------------------------------------------------------------
def test_empty_task_is_refused() -> None:
    """A delegation without a task must be refused before any dispatch."""
    result = spawn_subagent("   ", role="general_worker")
    assert result["status"] == "error"
    assert "non-empty" in result["error"]


def test_unknown_role_is_refused() -> None:
    """An unknown specialisation must be refused with the valid roles."""
    result = spawn_subagent("auditar esto", role="astrófago")
    assert result["status"] == "error"
    assert "unknown role" in result["error"]
    for role in ROLES:
        assert role in result["error"]


# --------------------------------------------------------------------------
# 2. Role resolution and system prompts
# --------------------------------------------------------------------------
def test_every_role_resolves_to_its_system_prompt() -> None:
    """Each role must map to a distinct, specialised system prompt."""
    from mcp.tools.spawn_subagent import resolve_role_prompt

    for role in ROLES:
        prompt = resolve_role_prompt(role)
        assert prompt == ROLE_PROMPTS[role]
        assert len(prompt) > 40
    assert len({ROLE_PROMPTS[role] for role in ROLES}) == len(ROLES)


def test_role_prompts_mention_their_specialisation() -> None:
    """The prompts must carry the intent of their role."""
    assert "auditor" in ROLE_PROMPTS["code_auditor"]
    assert "sintetizador" in ROLE_PROMPTS["summarizer"]
    assert "premisas" in ROLE_PROMPTS["fact_checker"]
    assert "JSON" in ROLE_PROMPTS["formatter"]
    assert "tecnico general" in ROLE_PROMPTS["general_worker"]


def test_default_role_is_the_general_worker() -> None:
    """The default specialisation is the general worker."""
    assert DEFAULT_ROLE == "general_worker"
    assert "general_worker" in ROLES


# --------------------------------------------------------------------------
# 3. Dispatch payload
# --------------------------------------------------------------------------
def test_dispatch_carries_the_system_prompt_and_the_task(fake_worker: str) -> None:
    """The worker receives the specialised prompt, the task and the context."""
    result = spawn_subagent(
        "Detecta el off-by-one del bucle",
        role="code_auditor",
        context="def f(xs):\n    for i in range(len(xs)):\n        print(xs[i+1])",
        max_tokens=321,
        temperature=0.35,
        base_url=fake_worker,
    )
    assert result["status"] == "success"
    assert _WorkerHandler.received, "the worker must have received a request"

    payload = _WorkerHandler.received[-1]
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == ROLE_PROMPTS["code_auditor"]
    assert payload["messages"][1]["role"] == "user"
    assert "Detecta el off-by-one del bucle" in payload["messages"][1]["content"]
    assert "--- CONTEXTO ---" in payload["messages"][1]["content"]
    assert payload["max_tokens"] == 321
    assert payload["temperature"] == 0.35
    assert payload["stream"] is False


def test_result_is_structured(fake_worker: str) -> None:
    """The tool returns the structured payload of the delegation."""
    result = spawn_subagent("resume esto", base_url=fake_worker)
    assert result["status"] == "success"
    assert result["role"] == "general_worker"
    assert result["result"] == "resultado del sub-agente"
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0.0
    assert result["worker_model"] == "qwen2.5-3b-instruct-q8_0"


# --------------------------------------------------------------------------
# 4. Error handling
# --------------------------------------------------------------------------
def test_unreachable_pool_returns_an_error() -> None:
    """A dead worker pool must not crash the ReAct loop."""
    result = spawn_subagent("tarea", base_url="http://127.0.0.1:9")
    assert result["status"] == "error"
    assert "unreachable" in result["error"]


def test_http_error_is_reported(fake_worker: str) -> None:
    """An HTTP failure of the worker is reported as an error."""
    _WorkerHandler.status_code = 503
    try:
        result = spawn_subagent("tarea", base_url=fake_worker)
    finally:
        _WorkerHandler.status_code = 200
    assert result["status"] == "error"
    assert "503" in result["error"]


def test_timeout_is_reported(fake_worker: str) -> None:
    """A slow worker must hit the timeout without killing the caller."""
    _WorkerHandler.delay_seconds = 2.0
    try:
        result = spawn_subagent("tarea", timeout=0.25, base_url=fake_worker)
    finally:
        _WorkerHandler.delay_seconds = 0.0
    assert result["status"] == "error"
    assert "did not answer" in result["error"]


def test_worker_url_resolution(monkeypatch: Any) -> None:
    """The pool URL comes from the argument, the environment or the default."""
    from mcp.tools.spawn_subagent import _cpu_server_url

    assert _cpu_server_url("http://host:1234/") == "http://host:1234"
    monkeypatch.delenv("SYNAP_CPU_SERVER_URL", raising=False)
    monkeypatch.delenv("SYNAP_WORKER_URL", raising=False)
    assert _cpu_server_url(None) == "http://127.0.0.1:8082"
    monkeypatch.setenv("SYNAP_CPU_SERVER_URL", "http://cpu:9000")
    assert _cpu_server_url(None) == "http://cpu:9000"
    monkeypatch.delenv("SYNAP_CPU_SERVER_URL")
    monkeypatch.setenv("SYNAP_WORKER_URL", "http://fallback:9001")
    assert _cpu_server_url(None) == "http://fallback:9001"


# --------------------------------------------------------------------------
# 5. Registry exposure
# --------------------------------------------------------------------------
def test_tool_is_registered() -> None:
    """The tool must be exposed through the MCP registry."""
    registry = MCPRegistry()
    assert "spawn_subagent" in registry.tool_names
    handler, schema = registry.get_tool("spawn_subagent")  # type: ignore[misc]
    assert callable(handler)
    assert schema["function"]["name"] == "spawn_subagent"
    properties = schema["function"]["parameters"]["properties"]
    assert properties["role"]["default"] == "general_worker"
    assert properties["max_tokens"]["default"] == 1500
    assert properties["temperature"]["default"] == 0.2
    assert schema["function"]["parameters"]["required"] == ["task"]


def test_registry_dispatches_the_tool() -> None:
    """The registry executes the delegation and returns its payload."""
    registry = MCPRegistry()
    result = registry.execute("spawn_subagent", {"task": ""})
    assert result["status"] == "error"


# --------------------------------------------------------------------------
# 6. Live integration against the CPU worker pool
# --------------------------------------------------------------------------
def _worker_is_up(url: str = WORKER_URL, timeout: float = 2.0) -> bool:
    """Return True when the CPU worker pool answers."""
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=timeout) as response:
            return int(response.status) == 200
    except Exception:  # noqa: BLE001 - the probe must never raise
        return False


@pytest.mark.skipif(
    not _worker_is_up(), reason="the CPU worker pool is not running on :8082"
)
def test_live_delegation_to_the_cpu_worker() -> None:
    """A real delegation must answer from the CPU pool."""
    result = spawn_subagent(
        "Responde con el numero de filas que tiene una tabla de 7 filas.",
        role="general_worker",
        max_tokens=64,
        timeout=90.0,
    )
    assert result["status"] == "success", result
    assert result["result"]
    assert result["worker_model"]
    assert result["latency_ms"] > 0.0
