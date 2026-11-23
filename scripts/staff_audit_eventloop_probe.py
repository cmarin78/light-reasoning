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


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_eventloop_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
        time.sleep(1.0)

        # 3. While the heavy call runs, measure a trivial concurrent request.
        status, concurrent_ms = _get(f"{report['gateway_url']}/api/tools")
        report["concurrent_trivial_request"] = {
            "status": status,
            "latency_ms": round(concurrent_ms, 2),
            "baseline_latency_ms": round(baseline_ms, 2),
            "slowdown_x": round(concurrent_ms / baseline_ms, 1) if baseline_ms else None,
        }

        worker.join(timeout=600)
        report["heavy_tool_call"] = heavy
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
