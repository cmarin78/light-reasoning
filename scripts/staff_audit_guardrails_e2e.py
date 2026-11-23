#!/usr/bin/env python3
"""End-to-end validation of the symbolic guardrails against the live gateway.

Proves three things on the running stack:
1. A broken Python payload never reaches Docker (the container is not created)
   and the structured error observation comes back in microseconds.
2. A request with output constraints delivers a compliant answer.
3. The latency of the guardrails themselves.

Usage:
    python3 scripts/staff_audit_guardrails_e2e.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcp.registry import default_registry  # noqa: E402

GATEWAY = "http://127.0.0.1:8000"
BROKEN_CODE = "def broken(:\n    return 1\n"
VALID_CODE = "print(sum(i * i for i in range(1, 11)))\n"


def _docker_containers() -> int:
    """Return the number of running Docker containers."""
    try:
        output = subprocess.run(
            ["docker", "ps", "--format", "{{.ID}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout.strip()
        return len([line for line in output.splitlines() if line.strip()])
    except Exception:  # noqa: BLE001
        return -1


def _post(path: str, payload: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any], float]:
    """POST to the gateway and return the decoded body."""
    request = urllib.request.Request(
        f"{GATEWAY}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
        return int(response.status), body, (time.perf_counter() - started) * 1000.0


def _chat(messages: list[dict[str, str]], constraints: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send one chat completion and return the answer with its telemetry."""
    payload: dict[str, Any] = {"messages": messages, "stream": False, "max_tokens": 512}
    if constraints:
        payload["output_constraints"] = constraints
    status, body, elapsed = _post("/v1/chat/completions", payload)
    choices = body.get("choices") or []
    content = str((choices[0].get("message", {}) if choices else {}).get("content", ""))
    return {
        "status": status,
        "content": content,
        "elapsed_ms": round(elapsed, 2),
        "synap": body.get("synap", {}),
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_guardrails_e2e.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # 1. The pre-validator intercepts a broken payload before Docker.
    before = _docker_containers()
    started = time.perf_counter()
    broken = default_registry.execute(
        "docker_sandbox", {"code": BROKEN_CODE, "language": "python"}
    )
    broken_ms = (time.perf_counter() - started) * 1000.0
    after = _docker_containers()
    report["broken_payload"] = {
        "status": broken.get("status"),
        "error_type": broken.get("error_type"),
        "details": broken.get("details"),
        "suggestion": broken.get("suggestion"),
        "guardrail": broken.get("guardrail"),
        "elapsed_ms": round(broken_ms, 3),
        "docker_containers_before": before,
        "docker_containers_after": after,
        "container_created": after > before if before >= 0 and after >= 0 else None,
        "guardrail_us": broken.get("guardrail_us"),
    }

    # 2. A valid payload still reaches the sandbox.
    started = time.perf_counter()
    valid = default_registry.execute(
        "docker_sandbox", {"code": VALID_CODE, "language": "python"}
    )
    report["valid_payload"] = {
        "status": valid.get("status"),
        "output": str(valid.get("output", valid.get("stdout", "")))[:120],
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }

    # 3. The output guardrail on a live turn: CSV enforcement.
    csv_answer = _chat(
        [{"role": "user", "content": "Dame tres reglas de validacion de datasets como tabla."}],
        {"schema_enforcement": "csv"},
    )
    csv_text = csv_answer["content"].strip()
    csv_lines = [line for line in csv_text.splitlines() if line.strip()]
    report["output_guardrail_csv"] = {
        "status": csv_answer["status"],
        "elapsed_ms": csv_answer["elapsed_ms"],
        "lines": len(csv_lines),
        "uniform_width": len({line.count(",") for line in csv_lines}) == 1 if csv_lines else False,
        "content_preview": csv_text[:300],
    }

    # 4. The output guardrail with a forbidden character.
    forbidden = _chat(
        [{"role": "user", "content": "Explica que es un indice invertido en una frase."}],
        {"forbidden_characters": ["x"]},
    )
    forbidden_text = forbidden["content"]
    report["output_guardrail_forbidden_char"] = {
        "status": forbidden["status"],
        "elapsed_ms": forbidden["elapsed_ms"],
        "contains_forbidden": "x" in forbidden_text.lower(),
        "content_preview": forbidden_text[:300],
    }

    # 5. Latency of the guardrails alone (no model, no container).
    samples: list[float] = []
    for _ in range(200):
        started = time.perf_counter()
        default_registry.execute("docker_sandbox", {"code": BROKEN_CODE, "language": "python"})
        samples.append((time.perf_counter() - started) * 1_000_000.0)
    report["guardrail_latency_us"] = {
        "samples": len(samples),
        "mean": round(statistics.fmean(samples), 2),
        "p95": round(sorted(samples)[int(len(samples) * 0.95) - 1], 2),
        "max": round(max(samples), 2),
        "budget_us": 2000.0,
    }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
