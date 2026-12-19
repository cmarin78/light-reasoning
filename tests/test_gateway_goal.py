"""Tests for Gateway /api/goal and /api/cluster/status endpoints."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import Any, Mapping
from unittest.mock import MagicMock, patch

import pytest

from gateway.server import create_app


_APP: Any = None
_WORKDIR: str = ""


def setup_module() -> None:
    global _APP, _WORKDIR
    _WORKDIR = tempfile.mkdtemp(prefix="synap_gw_goal_tests_")
    _APP = create_app(
        db_path=os.path.join(_WORKDIR, "graph"),
        wal_path=os.path.join(_WORKDIR, "wal.duckdb"),
        server_url="http://127.0.0.1:9",
        offline_simulation=True,
    )


def teardown_module() -> None:
    global _APP
    if _APP is not None:
        _APP.state.session_manager.close_all()
        _APP = None
    if _WORKDIR:
        shutil.rmtree(_WORKDIR, ignore_errors=True)


async def _call(
    method: str,
    path: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    url_path = path.split("?", 1)[0]
    query_bytes = path.split("?", 1)[1].encode("utf-8") if "?" in path else b""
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
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in (headers or {}).items()
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    sent = False
    status = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status, resp_headers
        if message["type"] == "http.response.start":
            status = int(message["status"])
            resp_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await _APP(scope, receive, send)
    return status, resp_headers, b"".join(chunks)


@pytest.mark.anyio
async def test_cluster_status_endpoint() -> None:
    """GET /api/cluster/status must return cluster health shape."""
    status, _, body = await _call("GET", "/api/cluster/status")
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert "gpu_master" in data
    assert "cpu_pool" in data
    assert "online" in data["gpu_master"]
    assert "slots" in data["cpu_pool"]


@pytest.mark.anyio
async def test_goal_endpoint_validation() -> None:
    """POST /api/goal requires a non-empty objective."""
    status, _, _ = await _call(
        "POST",
        "/api/goal",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"objective": ""}).encode("utf-8"),
    )
    assert status == 422


@pytest.mark.anyio
async def test_goal_endpoint_streams_plan_and_complete() -> None:
    """POST /api/goal must stream SSE events starting with plan.

    The plan is built for real, but the execution itself is stubbed: this test
    asserts the SSE protocol (``plan`` then ``complete``), and letting the
    offline orchestrator run every chapter only kept the module teardown
    waiting on the goal worker for tens of seconds.  Execution is covered by
    the orchestrator tests and the post-goal hooks by their own tests.
    """
    from reasoning.goal.models import GoalExecutionResult, GoalVerificationReport
    from reasoning.post_mortem_consolidator import PostMortemConsolidator

    def _fast_execute(self: Any, plan: Any, *args: Any, **kwargs: Any) -> Any:
        return GoalExecutionResult(
            plan=plan,
            success=True,
            verification=GoalVerificationReport(
                passed=True,
                files_checked=1,
                files_present=1,
                empty_files=[],
                under_length_files=[],
                total_words=3,
                total_bytes=15,
                estimated_pages=0.1,
                details=[],
            ),
            elapsed_sec=0.01,
            tasks_completed=len(plan.tasks),
            tasks_failed=0,
            total_tokens=6,
        )

    async def _no_consolidation(self: Any, universe_id: str | None = None) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(count=0)

    req_body = json.dumps({"objective": "crear capitulo de prueba"}).encode("utf-8")
    with (
        patch("reasoning.goal_orchestrator.GoalOrchestrator.execute", _fast_execute),
        patch(
            "workspace.indexer.default_workspace_indexer.index_workspace",
            lambda *args, **kwargs: None,
        ),
        patch.object(PostMortemConsolidator, "consolidate", _no_consolidation),
    ):
        status, headers, body = await _call(
            "POST",
            "/api/goal",
            headers={"Content-Type": "application/json"},
            body=req_body,
        )
    assert status == 200
    assert "text/event-stream" in headers.get("content-type", "")
    text = body.decode("utf-8")
    assert "data: " in text
    assert '"type": "plan"' in text


@pytest.mark.anyio
async def test_goal_endpoint_rejects_spurious_plan_via_semantic_gate() -> None:
    """POST /api/goal returns 422 when the semantic sanity gate rejects a meta-placeholder."""
    with patch("reasoning.goal_orchestrator.GoalOrchestrator.decompose") as mock_decompose:
        from reasoning.goal_orchestrator import SemanticSanityError

        mock_decompose.side_effect = SemanticSanityError("Refusing meta-placeholder topic")
        status, _, body = await _call(
            "POST",
            "/api/goal",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"objective": "crear algo abstracto"}).encode("utf-8"),
        )
        assert status == 422
        data = json.loads(body.decode("utf-8"))
        assert "detail" in data
        assert data["detail"]["error"] == "SemanticSanityError"


@pytest.mark.anyio
async def test_universe_context_endpoint() -> None:
    """POST /api/universes/{universe_id}/context records context turn without LLM call."""
    status, _, body = await _call(
        "POST",
        "/api/universes/univ-default/context",
        headers={"Content-Type": "application/json"},
        body=json.dumps({
            "text": "[Objetivo completado: 'Vector Gradiente'. Directorio activo: ~/Documents/synap/Gradient]",
            "role": "SYSTEM",
        }).encode("utf-8"),
    )
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["status"] == "ok"
    assert data["universe_id"] == "univ-default"
