#!/usr/bin/env python3
"""End-to-end latency benchmark against the real local inference server.

Boots llama-server with a real GGUF model, drives Synap's own inference client
and gateway against it, and records the user-visible metrics: time to first
token, tokens per second, full ReAct turn latency and prompt-prefix reuse.

Usage:
    python3 scripts/staff_audit_e2e_latency.py [repo_root] [output_json]
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.session import ChatSession  # noqa: E402
from inference.client import InferenceClient  # noqa: E402

MODEL_CANDIDATES = (
    "models/qwen2.5-3b-instruct-q8_0.gguf",
    "models/qwen2.5-0.5b-instruct-q8_0.gguf",
)
PORT = 8099
CTX = 32768


def _wait_for_health(base_url: str, timeout: float = 180.0) -> float:
    """Block until llama-server answers /health; return the boot time."""
    import urllib.error
    import urllib.request

    started = time.perf_counter()
    deadline = started + timeout
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as response:
                if int(response.status) == 200:
                    return time.perf_counter() - started
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout:.0f}s")


def _measure_stream(client: InferenceClient, prompt: str, max_tokens: int) -> dict[str, Any]:
    """Stream one completion and measure TTFT / throughput."""
    first_token_at: float | None = None
    chunks = 0
    chars = 0
    started = time.perf_counter()
    text: list[str] = []

    async def run() -> None:
        nonlocal first_token_at, chunks, chars
        async for chunk in client.stream_completion(prompt, max_tokens=max_tokens):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            chunks += 1
            chars += len(chunk)
            text.append(chunk)

    asyncio.run(run())
    total = time.perf_counter() - started
    metrics = client.last_metrics
    elapsed = (first_token_at - started) if first_token_at else total
    return {
        "ttft_ms": round(elapsed * 1000.0, 2),
        "total_ms": round(total * 1000.0, 2),
        "stream_chunks": chunks,
        "generated_chars": chars,
        "tokens_per_sec": round(metrics.tokens_per_sec, 2) if metrics else None,
        "total_tokens": metrics.total_tokens if metrics else None,
        "prefix_cached": metrics.prefix_cached if metrics else None,
        "text_preview": "".join(text)[:160].replace("\n", " "),
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_e2e_latency.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = next((root / c for c in MODEL_CANDIDATES if (root / c).is_file()), None)
    if model is None:
        print("no local model available; skipping the live latency benchmark")
        return 2

    server = root / "bin" / "llama-server"
    cmd = [
        str(server),
        "--model", str(model),
        "--ctx-size", str(CTX),
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--cont-batching",
        "--threads", "8",
        "--n-gpu-layers", "99",
        "--parallel", "1",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--metrics",
    ]
    base_url = f"http://127.0.0.1:{PORT}"
    log_path = out_path.parent / "llama_server_audit.log"
    log_file = log_path.open("w", encoding="utf-8")

    report: dict[str, Any] = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "model": str(model.relative_to(root)),
        "ctx_size": CTX,
        "port": PORT,
    }

    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(root))
    try:
        report["server_boot_seconds"] = round(_wait_for_health(base_url), 2)

        client = InferenceClient(base_url=base_url, timeout_sec=120.0)

        # 1. Raw completion latency.
        report["raw_completion"] = _measure_stream(
            client, "Explica en tres frases qué es un grafo de conocimiento.", 256
        )

        # 2. A real Synap prompt (Zone 1-4) through the same client.
        tmp = tempfile.mkdtemp(prefix="synap_audit_e2e_")
        session = ChatSession(
            universe_id="univ-audit-e2e",
            db_path=os.path.join(tmp, "kuzu"),
            wal_path=os.path.join(tmp, "wal.duckdb"),
            server_url=base_url,
        )
        try:
            prepared = session.prepare_turn("¿Qué es el protocolo de dead-ends de Synap?")
            report["synap_prompt"] = {
                "prompt_chars": len(prepared.prompt),
                "zone_tokens": prepared.zone_counts,
                "fast_path_ms": round(prepared.fast_path_ms, 3),
            }
            report["synap_completion"] = _measure_stream(client, prepared.prompt, 256)

            # 3. Prefix-cache behaviour: identical prompt twice.
            first = _measure_stream(client, prepared.prompt, 128)
            second = _measure_stream(client, prepared.prompt, 128)
            report["prefix_reuse"] = {
                "first_ttft_ms": first["ttft_ms"],
                "second_ttft_ms": second["ttft_ms"],
                "first_prefix_cached": first["prefix_cached"],
                "second_prefix_cached": second["prefix_cached"],
            }
        finally:
            session.close()

        # 4. Full gateway turn (ReAct loop) against the live server.
        from gateway.server import create_app

        app = create_app(
            db_path=os.path.join(tempfile.mkdtemp(prefix="synap_audit_e2e_gw_"), "kuzu"),
            wal_path=os.path.join(tempfile.mkdtemp(prefix="synap_audit_e2e_wal_"), "wal.duckdb"),
            server_url=base_url,
        )
        try:
            from starlette.testclient import TestClient

            client_http = TestClient(app)
            payload = {
                "messages": [{"role": "user", "content": "Resume el protocolo operativo en dos frases."}],
                "stream": False,
            }
            started = time.perf_counter()
            response = client_http.post("/v1/chat/completions", json=payload)
            gateway_ms = (time.perf_counter() - started) * 1000.0
            body = response.json() if response.status_code == 200 else {}
            report["gateway_live_turn"] = {
                "status": response.status_code,
                "total_ms": round(gateway_ms, 2),
                "content_preview": str(body.get("choices", [{}])[0].get("message", {}).get("content", ""))[:200],
                "synap_metrics": body.get("synap", {}),
            }
        finally:
            app.state.session_manager.close_all()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
