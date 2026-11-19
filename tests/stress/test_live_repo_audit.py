#!/usr/bin/env python3
"""End-to-End Live Repository Audit Benchmark using Synap Gateway.

Audits a public, production-grade GitHub repository from scratch:
1. `git_clone`: shallow clones `https://github.com/pallets/flask.git`.
2. `git_inspect`: extracts recent commits, contributors, and churn metrics.
3. `workspace_index`: tri-modal indexer across Python code and documentation.
4. `workspace_map`: Tier-0 structural overview & symbol catalog.
5. `workspace_query` / `workspace_inspect`: deep-dive on WSGI dispatch and Context stack.
6. Generates a structured architectural audit report.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

GATEWAY_URL = os.environ.get("SYNAP_GATEWAY_URL", "http://127.0.0.1:8000")
TARGET_DIR = REPO_ROOT / "data" / "audit_targets" / "flask"
REPO_URL = "https://github.com/pallets/flask.git"


def _clean_target() -> None:
    if TARGET_DIR.exists():
        shutil.rmtree(TARGET_DIR, ignore_errors=True)
    TARGET_DIR.parent.mkdir(parents=True, exist_ok=True)


def _call_gateway_audit(prompt: str, universe_id: str, max_iterations: int = 15) -> dict[str, Any]:
    payload = json.dumps({
        "model": "synap-reasoning-engine",
        "stream": True,
        "temperature": 0.1,
        "max_tokens": 3000,
        "max_tool_iterations": max_iterations,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{GATEWAY_URL}/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Universe-Id": universe_id,
        },
        method="POST",
    )

    content_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    started = time.perf_counter()

    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                frame = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Capture tool events emitted by the gateway
            if frame.get("type") in {"tool_call_start", "tool_call_result"}:
                tool_events.append(frame)
                continue

            choices = frame.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reset"):
                content_parts.clear()
            if delta.get("content"):
                content_parts.append(str(delta["content"]))

    return {
        "content": "".join(content_parts).strip(),
        "tool_events": tool_events,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


def main() -> int:
    print("=" * 78)
    print("SYNAP FULL REPOSITORY AUDIT: PALLETS/FLASK (LIVE CLONE & REASONING)")
    print("=" * 78)

    _clean_target()
    universe_id = f"univ-audit-flask-{int(time.time())}"

    prompt = (
        f"Tu misión es auditar desde cero el repositorio público de GitHub `{REPO_URL}`.\n\n"
        f"PASOS OBLIGATORIOS:\n"
        f"1. Clona el repositorio en `{TARGET_DIR}` usando la herramienta `git_clone` con depth 1.\n"
        f"2. Inspecciona el historial reciente de commits y colaboradores usando `git_inspect` con `repo_path='{TARGET_DIR}'.\n"
        f"3. Indexa el proyecto con `workspace_index` (`path='{TARGET_DIR}'`) para procesar código y documentación.\n"
        f"4. Obtén el mapa estructural de alto nivel usando `workspace_map` (`path='{TARGET_DIR}'`).\n"
        f"5. Profundiza usando `workspace_query` (modo 'graph' o 'semantic') o `workspace_inspect` para analizar "
        f"la implementación del contexto (`AppContext` / `RequestContext`) y la gestión de la pila en `src/flask/ctx.py` o `app.py`.\n"
        f"6. Concluye con un reporte de auditoría técnica que resuma:\n"
        f"   - Arquitectura general y distribución de archivos.\n"
        f"   - Historial reciente y actividad de mantenimiento.\n"
        f"   - Análisis técnico de la gestión del contexto y concurrencia (thread-locals / ContextVar).\n"
        f"   - Veredicto de calidad de código y diseño."
    )

    print(f"Sending multi-step audit prompt to Synap Gateway (max_tool_iterations=15)...")
    t0 = time.perf_counter()
    res = _call_gateway_audit(prompt, universe_id=universe_id, max_iterations=15)
    total_s = time.perf_counter() - t0

    tools_called = [
        ev.get("tool") for ev in res["tool_events"] if ev.get("type") == "tool_call_start"
    ]
    tool_results = [
        ev for ev in res["tool_events"] if ev.get("type") == "tool_call_result"
    ]

    print(f"\n--- AUDIT TELEMETRY ---")
    print(f"Total time:       {total_s:.1f}s")
    print(f"Tools invoked:    {tools_called}")
    print(f"Tool results:     {len(tool_results)}")

    print(f"\n--- FINAL MODEL AUDIT SYNTHESIS ---")
    print(res["content"][:2000] if res["content"] else "[No content generated]")
    if len(res["content"]) > 2000:
        print(f"\n... [truncated {len(res['content']) - 2000} chars]")

    # Validations
    success = True
    if "git_clone" not in tools_called:
        print("FAIL: git_clone was not invoked")
        success = False
    if "workspace_index" not in tools_called and "workspace_map" not in tools_called:
        print("FAIL: workspace tools were not invoked")
        success = False
    if not res["content"]:
        print("FAIL: Empty final synthesis")
        success = False

    # Save artifact
    artifact_path = REPO_ROOT / "data" / "flask_audit_report.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull audit payload saved to: {artifact_path}")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
