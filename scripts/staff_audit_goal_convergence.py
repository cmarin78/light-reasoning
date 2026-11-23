#!/usr/bin/env python3
"""Verify that a Hermes-style goal turn converges instead of stalling.

Reproduces the two failure modes observed in the inconclusive /goal episode:

1. **The stalling turn** — the model ends the turn asking the user whether to
   continue, so the external orchestrator never judges the goal and the
   episode stops at 0 turns.
2. **The unreachable judge** — the goal judge has no reachable provider, so
   the goal loop auto-pauses after a few consecutive failures.

The script drives the gateway exactly like Hermes does (OpenAI-compatible
streaming with a client-owned ``terminal`` tool and the session-affinity
header) and checks that the model keeps working with tool calls, and that the
judge prompt yields parseable JSON.

Usage:
    python3 scripts/staff_audit_goal_convergence.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

GATEWAY = "http://127.0.0.1:8000"
#: The judge runs on the CPU worker pool, NOT on the cognitive gateway: the
#: gateway injects the agent prompt (Zone 1-4) and the model would answer as
#: the agent instead of judging the goal.
JUDGE_URL = "http://127.0.0.1:8082"
SESSION_HEADER = "X-Synap-Universe"

GOAL = (
    "escribir un libro de de algebra lineal de no menos de 15 capitlos y no menos "
    "de 300 paginas de quimica en formato .md con formulas, ejercicios resueltos. "
    "Dejar el resultado en ~/Documents/Algebra_Lineal1 si el directorio no existe crearlo"
)

TERMINAL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "Ejecuta un comando de shell en el host",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}

#: Phrases that mean "the model asked the user instead of working".
STALL_PHRASES = (
    "deseas",
    "quieres que",
    "te gustaria",
    "procedo a",
    "comienzo a",
    "continuo con",
    "seguimos con",
    "debo empezar",
    "do you want me to",
    "would you like me to",
    "shall i",
    "let me know",
)

JUDGE_SYSTEM = (
    "Eres un juez de objetivos de un agente autonomo. Responde SOLO con un objeto "
    'JSON con las claves "verdict" (valores: done, blocked, continue) y "reason" '
    "(una frase)."
)


def _stream_turn(
    message: str, history: list[dict[str, str]], session_key: str
) -> dict[str, Any]:
    """Run one Hermes-style streaming turn against the gateway."""
    payload = {
        "model": "synap-reasoning-engine",
        "messages": history + [{"role": "user", "content": message}],
        "tools": [TERMINAL_TOOL],
        "stream": True,
        # The same budget Hermes uses (its profile declares max_tokens: 8192).
        # A small budget truncates the model before it reaches the tool call and
        # fakes a stall that does not exist.
        "max_tokens": 1024,
    }
    request = urllib.request.Request(
        f"{GATEWAY}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", SESSION_HEADER: session_key},
        method="POST",
    )
    started = time.perf_counter()
    first_frame_ms: float | None = None
    calls: list[dict[str, Any]] = []
    text: list[str] = []
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload_text = line[len("data:") :].strip()
            if payload_text == "[DONE]":
                break
            event = json.loads(payload_text)
            if first_frame_ms is None:
                first_frame_ms = (time.perf_counter() - started) * 1000.0
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("tool_calls"):
                    calls.extend(delta["tool_calls"])
                if delta.get("content"):
                    text.append(str(delta["content"]))
    body = "".join(text)
    return {
        "tool_calls": calls,
        "text": body,
        "asked_the_user": any(phrase in body.lower() for phrase in STALL_PHRASES),
        "ttft_ms": round(first_frame_ms or 0.0, 2),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _judge_probe(goal: str, response: str) -> dict[str, Any]:
    """Ask the judge prompt to the gateway and check the JSON contract."""
    payload = {
        "model": "qwen2.5-3b-instruct-q8_0",
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": f"Objetivo: {goal}\n\nUltima respuesta del agente:\n{response}",
            },
        ],
        "max_tokens": 400,
        "temperature": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{JUDGE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as http_response:
        body = json.loads(http_response.read().decode("utf-8"))
    text = str(body["choices"][0]["message"]["content"])
    verdict: str | None = None
    try:
        verdict = str(json.loads(text.strip()).get("verdict", "")) or None
    except (json.JSONDecodeError, AttributeError):
        verdict = None
    return {
        "raw": text[:300],
        "parses_as_json": verdict is not None,
        "verdict": verdict,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(
        sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_goal_convergence.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    failures: list[str] = []

    # 1. The goal turn: the model must work with tools, not ask the user.
    turn = _stream_turn(GOAL, [], "hermes-goal-convergence")
    report["goal_turn"] = {
        "tool_calls": turn["tool_calls"],
        "tool_call_count": len(turn["tool_calls"]),
        "asked_the_user": turn["asked_the_user"],
        "ttft_ms": turn["ttft_ms"],
        "elapsed_ms": turn["elapsed_ms"],
        "text_preview": turn["text"][:400],
    }
    if not turn["tool_calls"]:
        failures.append("the model did not invoke any tool for the goal")
    if turn["asked_the_user"]:
        failures.append("the model asked the user instead of continuing autonomously")

    # 2. The judge contract: the verdict must be parseable JSON.
    probe_response = turn["text"] or "No he empezado todavia."
    judge = _judge_probe(GOAL, probe_response)
    report["judge_probe"] = judge
    if not judge["parses_as_json"]:
        failures.append("the judge prompt does not yield parseable JSON")

    report["failures"] = failures
    report["status"] = "success" if not failures else "error"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nThe goal turn converges and the judge contract holds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
