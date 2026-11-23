#!/usr/bin/env python3
"""Procedural UX/latency benchmark for Synap.

Measures the user-visible hot paths with a real (temporary) graph, not with
guesses: prompt preparation, the gateway round trip, MCP tool latency, and the
failure paths a user hits when the inference server or a tool is down.

Usage:
    python3 scripts/staff_audit_metrics.py [repo_root] [output_json]
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cli.chat_session import ChatSession  # noqa: E402
from mcp import default_registry  # noqa: E402


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[index], 3)


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "min_ms": round(min(values), 3) if values else 0.0,
        "p50_ms": _pct(values, 50),
        "p95_ms": _pct(values, 95),
        "max_ms": round(max(values), 3) if values else 0.0,
        "mean_ms": round(statistics.fmean(values), 3) if values else 0.0,
    }


def measure_prepare_turn(turns: int = 20) -> dict[str, Any]:
    """Measure the synchronous fast path of a turn on a live session."""
    tmp = tempfile.mkdtemp(prefix="synap_audit_metrics_")
    session = ChatSession(
        universe_id="univ-audit",
        db_path=os.path.join(tmp, "kuzu"),
        wal_path=os.path.join(tmp, "wal.duckdb"),
        offline_simulation=True,
    )
    try:
        questions = [
            "How does the workspace indexer chunk PDF documents?",
            "Explícame el protocolo de dead-ends y el grafo de concepto",
            "¿Cómo se reindexa el workspace tras clonar un repositorio?",
            "What is the ReAct iteration budget and its ceiling?",
            "Resume la arquitectura de memoria dual del sistema",
        ]
        fast_path: list[float] = []
        retrieval: list[float] = []
        prompt_tokens: list[int] = []
        zone_totals: list[int] = []
        for index in range(turns):
            question = questions[index % len(questions)]
            prepared = session.prepare_turn(question)
            fast_path.append(prepared.fast_path_ms)
            retrieval.append(prepared.retrieval_ms)
            zone_totals.append(int(prepared.zone_counts.get("total_tokens", 0)))
            prompt_tokens.append(len(prepared.prompt.split()))
        stats = session.get_session_stats()
        return {
            "fast_path": _stats(fast_path),
            "retrieval": _stats(retrieval),
            "prompt_whitespace_tokens": _stats([float(t) for t in prompt_tokens]),
            "zone_total_tokens": _stats([float(t) for t in zone_totals]),
            "fast_path_budget_ms": 50.0,
            "fast_path_budget_violations": sum(1 for v in fast_path if v > 50.0),
            "session_stats": {k: v for k, v in stats.items() if isinstance(v, (int, float, str))},
        }
    finally:
        session.close()


def measure_gateway() -> dict[str, Any]:
    """Measure the gateway chat-completions round trip (non-streaming)."""
    from gateway.server import create_app

    tmp = tempfile.mkdtemp(prefix="synap_audit_gateway_")
    app = create_app(
        db_path=os.path.join(tmp, "kuzu"),
        wal_path=os.path.join(tmp, "wal.duckdb"),
        server_url="http://127.0.0.1:9",
        offline_simulation=True,
    )
    try:
        from starlette.testclient import TestClient

        client = TestClient(app)
        latencies: list[float] = []
        ttfb: list[float] = []
        payload = {
            "messages": [{"role": "user", "content": "Audita el repositorio de Synap"}],
            "stream": False,
        }
        for _ in range(5):
            started = time.perf_counter()
            response = client.post("/v1/chat/completions", json=payload)
            latencies.append((time.perf_counter() - started) * 1000.0)
            assert response.status_code == 200, response.text
        # Streaming: time to the first content frame.
        started = time.perf_counter()
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={**payload, "stream": True},
        ) as response:
            first = None
            for line in response.iter_lines():
                if line.startswith("data:") and '"content"' in line:
                    first = (time.perf_counter() - started) * 1000.0
                    break
            if first is not None:
                ttfb.append(first)
        tools_response = client.get("/api/tools")
        tool_names = [
            tool["function"]["name"] for tool in tools_response.json()["tools"]
        ]
        return {
            "non_streaming_round_trip": _stats(latencies),
            "stream_first_frame": _stats(ttfb),
            "registered_tools": tool_names,
            "registered_tool_count": len(tool_names),
        }
    finally:
        app.state.session_manager.close_all()


def measure_tools(repo_root: Path) -> dict[str, Any]:
    """Measure MCP tool latency, including a failing external endpoint."""
    results: dict[str, Any] = {}

    def timed(name: str, fn: Any) -> None:
        started = time.perf_counter()
        try:
            payload = fn()
            status = str(payload.get("status", "unknown")) if isinstance(payload, dict) else "unknown"
        except Exception as exc:  # noqa: BLE001 - the tool itself may explode
            payload = {"error": str(exc)}
            status = "exception"
        results[name] = {
            "latency": _stats([(time.perf_counter() - started) * 1000.0]),
            "status": status,
        }

    timed("workspace_map_repo", lambda: default_registry.execute("workspace_map", {"path": str(repo_root)}))
    timed(
        "workspace_query_semantic",
        lambda: default_registry.execute(
            "workspace_query",
            {"query": "how are PDF documents chunked?", "path": str(repo_root), "mode": "semantic"},
        ),
    )
    timed(
        "web_search_dead_endpoint",
        lambda: default_registry.execute(
            "web_search",
            {"query": "synap architecture", "base_url": "http://127.0.0.1:9"},
        ),
    )
    timed(
        "git_inspect_repo",
        lambda: default_registry.execute("git_inspect", {"repo_path": str(repo_root), "max_commits": 5}),
    )
    timed(
        "host_cli_blocked",
        lambda: default_registry.execute("host_cli", {"command": "rm -rf /"}),
    )
    return results


def measure_failure_paths() -> dict[str, Any]:
    """Measure how fast a broken dependency surfaces to the user."""
    from inference.client import InferenceClient

    results: dict[str, Any] = {}

    client = InferenceClient(base_url="http://127.0.0.1:9", timeout_sec=120.0)
    started = time.perf_counter()
    try:
        async def run() -> None:
            async for _chunk in client.stream_completion("hola", max_tokens=16):
                pass

        asyncio.run(run())
        outcome = "no_error"
    except Exception as exc:  # noqa: BLE001
        outcome = f"{type(exc).__name__}: {exc}"[:160]
    results["dead_inference_server"] = {
        "surface_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "configured_timeout_sec": client.timeout_sec,
        "outcome": outcome,
    }

    # Dead-end propagation / procedural retrieval must not raise.
    from storage.kuzu_graph import KuzuGraphEngine
    from storage.procedural_memory import ProceduralMemoryEngine

    tmp = tempfile.mkdtemp(prefix="synap_audit_failure_")
    graph = KuzuGraphEngine(os.path.join(tmp, "kuzu"), buffer_pool_gb=1, num_threads=1)
    engine = ProceduralMemoryEngine(graph)
    started = time.perf_counter()
    heuristics = engine.retrieve_heuristics(
        "Genera una tabla en formato CSV de 5000 filas", top_k=4
    )
    results["procedural_retrieval"] = {
        "surface_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "heuristics": [h["id"] for h in heuristics],
    }
    graph.close()
    return results


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "prepare_turn": measure_prepare_turn(),
        "gateway": measure_gateway(),
        "tools": measure_tools(root),
        "failure_paths": measure_failure_paths(),
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
