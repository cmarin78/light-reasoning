#!/usr/bin/env python3
"""Prove whether a slow MCP tool blocks the gateway event loop.

Starts the real gateway with uvicorn, fires a heavy ``workspace_query`` in one
request, and measures the latency of a trivial concurrent request. If the event
loop is blocked, the trivial request waits as long as the heavy one.

Usage:
    python3 scripts/staff_audit_eventloop_probe.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PORT = 8096
GATEWAY_PORT = 8095

RUNNER = '''
import os, sys
sys.path.insert(0, {src!r})
from gateway.server import create_app
app = create_app(
    db_path={db!r},
    wal_path={wal!r},
    server_url="http://127.0.0.1:9",
    offline_simulation=True,
)
import uvicorn
uvicorn.run(app, host="127.0.0.1", port={port}, log_level="warning")
'''


def _post(url: str, payload: dict[str, Any], timeout: float = 300.0) -> tuple[int, float, str]:
    started = time.perf_counter()
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            return int(response.status), (time.perf_counter() - started) * 1000.0, body
    except urllib.error.HTTPError as error:
        return int(error.code), (time.perf_counter() - started) * 1000.0, error.read().decode("utf-8", "replace")


def _get(url: str, timeout: float = 300.0) -> tuple[int, float]:
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            response.read()
            return int(response.status), (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as error:
        return int(error.code), (time.perf_counter() - started) * 1000.0


def _percentile(values: list[float], pct: float) -> float:
    """Return the requested percentile of a sample (nearest-rank)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * len(ordered))) - 1))
    return ordered[index]


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_eventloop_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples_target = int(sys.argv[3]) if len(sys.argv) > 3 else 100

    tmp = tempfile.mkdtemp(prefix="synap_audit_probe_")
    runner = Path(tmp) / "runner.py"
    runner.write_text(
        RUNNER.format(
            src=str(root / "src"),
            db=os.path.join(tmp, "kuzu"),
            wal=os.path.join(tmp, "wal.duckdb"),
            port=GATEWAY_PORT,
        ),
        encoding="utf-8",
    )
    log = (out_path.parent / "gateway_probe.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(root / ".venv" / "bin" / "python"), str(runner)],
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=str(root),
    )
    report: dict[str, Any] = {"gateway_url": f"http://127.0.0.1:{GATEWAY_PORT}"}
    try:
        # Wait for the gateway.
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{report['gateway_url']}/health", timeout=1.0) as response:
                    if int(response.status) == 200:
                        break
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.5)

        # 1. Baseline: latency of a trivial request.
        status, baseline_ms = _get(f"{report['gateway_url']}/api/tools")
        report["baseline_trivial_request"] = {"status": status, "latency_ms": round(baseline_ms, 2)}

        # 2. Fire the heavy tool call in a background thread.
        heavy: dict[str, Any] = {}

        def run_heavy() -> None:
            started = time.perf_counter()
            status, latency_ms, body = _post(
                f"{report['gateway_url']}/api/tools/execute",
                {
                    "name": "workspace_query",
                    "arguments": {
                        "query": "how are PDF documents chunked?",
                        "path": str(root),
                        "mode": "semantic",
                        "top_k": 5,
                    },
                },
            )
            heavy.update({
                "status": status,
                "latency_ms": round(latency_ms, 2),
                "wall_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "body_preview": body[:200],
            })

        worker = threading.Thread(target=run_heavy, daemon=True)
        worker.start()
        # Sample immediately: the bounded retrieval finishes in well under a
        # second, so a long head start would miss the whole window.
        time.sleep(0.05)

        # 3. While the heavy call runs, measure a trivial concurrent request.
        status, concurrent_ms = _get(f"{report['gateway_url']}/api/tools")
        report["concurrent_trivial_request"] = {
            "status": status,
            "latency_ms": round(concurrent_ms, 2),
            "baseline_latency_ms": round(baseline_ms, 2),
            "slowdown_x": round(concurrent_ms / baseline_ms, 1) if baseline_ms else None,
        }

        # 3b. Sample the concurrent latency distribution while the tool runs:
        #     the acceptance criterion is the p99 of those samples.
        samples: list[float] = []
        statuses: set[int] = set()
        while worker.is_alive() and len(samples) < samples_target:
            code, latency_ms = _get(f"{report['gateway_url']}/api/tools")
            statuses.add(code)
            samples.append(latency_ms)
            time.sleep(0.02)
        worker.join(timeout=600)
        report["heavy_tool_call"] = heavy
        report["concurrent_latency_distribution"] = {
            "samples": len(samples),
            "statuses": sorted(statuses),
            "p50_ms": round(_percentile(samples, 50), 2),
            "p95_ms": round(_percentile(samples, 95), 2),
            "p99_ms": round(_percentile(samples, 99), 2),
            "max_ms": round(max(samples), 2) if samples else 0.0,
            "mean_ms": round(sum(samples) / len(samples), 2) if samples else 0.0,
            "budget_ms": 200.0,
            "within_budget": bool(samples) and _percentile(samples, 99) < 200.0,
        }

        # 4. p99 during a LONG synchronous tool call. ``host_cli`` is
        #    allowlisted and ``sleep`` is permitted, so this exercises the real
        #    registry path with a tool that blocks its thread for 6 seconds.
        long_tool: dict[str, Any] = {}

        def run_long_tool() -> None:
            started = time.perf_counter()
            status, latency_ms, body = _post(
                f"{report['gateway_url']}/api/tools/execute",
                {"name": "host_cli", "arguments": {"command": "sleep 6"}},
            )
            long_tool.update({
                "status": status,
                "latency_ms": round(latency_ms, 2),
                "wall_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "body_preview": body[:160],
            })

        long_worker = threading.Thread(target=run_long_tool, daemon=True)
        long_worker.start()
        time.sleep(0.4)
        long_samples: list[float] = []
        long_statuses: set[int] = set()
        while long_worker.is_alive() and len(long_samples) < samples_target:
            code, latency_ms = _get(f"{report['gateway_url']}/api/tools")
            long_statuses.add(code)
            long_samples.append(latency_ms)
            time.sleep(0.02)
        long_worker.join(timeout=120)
        report["long_tool_call"] = long_tool
        report["p99_during_long_tool"] = {
            "tool": "host_cli sleep 6",
            "samples": len(long_samples),
            "statuses": sorted(long_statuses),
            "p50_ms": round(_percentile(long_samples, 50), 2),
            "p95_ms": round(_percentile(long_samples, 95), 2),
            "p99_ms": round(_percentile(long_samples, 99), 2),
            "max_ms": round(max(long_samples), 2) if long_samples else 0.0,
            "mean_ms": round(sum(long_samples) / len(long_samples), 2) if long_samples else 0.0,
            "budget_ms": 200.0,
            "within_budget": bool(long_samples) and _percentile(long_samples, 99) < 200.0,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
