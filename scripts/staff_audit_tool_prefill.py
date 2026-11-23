#!/usr/bin/env python3
"""Measure the prompt cost of the injected tool catalogue.

The raw /v1/completions endpoint ignores the OpenAI ``tools`` field, so
Synap injects the whole catalogue into the prompt. This script measures the
prefill/TTFT delta that the catalogue produces on the real local server.

Usage:
    python3 scripts/staff_audit_tool_prefill.py [repo_root] [output_json]
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inference.client import InferenceClient  # noqa: E402
from mcp import default_registry  # noqa: E402

MODEL = "models/qwen2.5-3b-instruct-q8_0.gguf"
PORT = 8098


def _wait_health(base_url: str, timeout: float = 180.0) -> float:
    import urllib.error
    import urllib.request

    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as response:
                if int(response.status) == 200:
                    return time.perf_counter() - started
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.5)
    raise TimeoutError("llama-server did not start")


def _stream(client: InferenceClient, prompt: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    first_at: float | None = None
    started = time.perf_counter()

    async def run() -> None:
        nonlocal first_at
        async for _chunk in client.stream_completion(prompt, max_tokens=64, tools=tools):
            if first_at is None:
                first_at = time.perf_counter()

    asyncio.run(run())
    metrics = client.last_metrics
    return {
        "ttft_ms": round(((first_at or time.perf_counter()) - started) * 1000.0, 2),
        "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "tokens_per_sec": round(metrics.tokens_per_sec, 2) if metrics else None,
        "total_tokens": metrics.total_tokens if metrics else None,
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_tool_prefill.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_url = f"http://127.0.0.1:{PORT}"
    log = (out_path.parent / "llama_server_prefill.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(root / "bin" / "llama-server"),
            "--model", str(root / MODEL),
            "--ctx-size", "32768",
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--threads", "8",
            "--n-gpu-layers", "99",
            "--host", "127.0.0.1",
            "--port", str(PORT),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=str(root),
    )
    report: dict[str, Any] = {}
    try:
        report["server_boot_seconds"] = round(_wait_health(base_url), 2)
        client = InferenceClient(base_url=base_url, timeout_sec=120.0)
        schemas = default_registry.get_tool_schemas()

        from cli.chat_session import ChatSession

        tmp = tempfile.mkdtemp(prefix="synap_audit_prefill_")
        session = ChatSession(
            universe_id="univ-audit-prefill",
            db_path=str(Path(tmp) / "kuzu"),
            wal_path=str(Path(tmp) / "wal.duckdb"),
            server_url=base_url,
        )
        try:
            prepared = session.prepare_turn("¿Qué es el protocolo de dead-ends de Synap?")
            prompt = prepared.prompt
        finally:
            session.close()

        report["prompt_chars"] = len(prompt)
        report["tool_schema_chars"] = len(json.dumps(schemas, ensure_ascii=False))
        report["without_tools"] = _stream(client, prompt, None)
        report["with_all_tools"] = _stream(client, prompt, schemas)
        report["with_three_tools"] = _stream(
            client,
            prompt,
            [s for s in schemas if s["function"]["name"] in ("web_search", "workspace_map", "workspace_query")],
        )
        report["ttft_delta_ms"] = round(
            report["with_all_tools"]["ttft_ms"] - report["without_tools"]["ttft_ms"], 2
        )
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
