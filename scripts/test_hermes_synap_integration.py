#!/usr/bin/env python3
"""End-to-end verification of the Hermes <-> Synap integration.

Simulates a Hermes session against the live gateway:

1. A streaming conversational turn with the session-affinity header and the
   OpenAI ``user`` field, measuring the time to the first frame.
2. A false-premise turn (``asyncio.parallel_sync_all``) that must be refuted
   by the epistemic grounding, without leaking any internal block.
3. The isolation check: two different session keys land in two different
   universes, and the derived universe registers its nodes in KùzuDB.

Usage:
    python3 scripts/test_hermes_synap_integration.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

GATEWAY = "http://127.0.0.1:8000"
SESSION_HEADER = "X-Synap-Universe"

#: TTFT budget for a streamed turn (milliseconds).
TTFT_BUDGET_MS = 350.0

#: Internal blocks that must never reach the client.
INTERNAL_MARKERS = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "[GROUNDING",
    "[DIRECTIVA INTERNA",
    "[DIRECTIVA DEL SISTEMA",
    "[OBSERVATION]",
)


def _stream_chat(
    payload: dict[str, Any], headers: dict[str, str], timeout: float = 300.0
) -> dict[str, Any]:
    """Send a streaming chat completion and collect the frames."""
    request = urllib.request.Request(
        f"{GATEWAY}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    started = time.perf_counter()
    first_frame_ms: float | None = None
    content: list[str] = []
    events: list[dict[str, Any]] = []
    finish_reason = ""
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if first_frame_ms is None:
                first_frame_ms = (time.perf_counter() - started) * 1000.0
            events.append(event)
            if event.get("type"):
                continue
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta", {}) or {}
            if delta.get("reset") is True:
                content.clear()
                continue
            piece = delta.get("content")
            if piece:
                content.append(str(piece))
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
    total_ms = (time.perf_counter() - started) * 1000.0
    return {
        "ttft_ms": round(first_frame_ms, 2) if first_frame_ms is not None else None,
        "total_ms": round(total_ms, 2),
        "content": "".join(content),
        "finish_reason": finish_reason,
        "frames": events,
        "events": len(events),
    }


def _post_json(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """POST to a gateway endpoint and return the decoded body."""
    data = json.dumps(payload or {}).encode("utf-8")
    request = urllib.request.Request(
        f"{GATEWAY}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_json(path: str) -> dict[str, Any]:
    """GET a gateway endpoint and return the decoded body."""
    with urllib.request.urlopen(f"{GATEWAY}{path}", timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _leaked_markers(text: str) -> list[str]:
    """Return the internal markers present in an answer."""
    return [marker for marker in INTERNAL_MARKERS if marker in text]


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(
        sys.argv[2] if len(sys.argv) > 2 else "data/audit/hermes_synap_integration.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    failures: list[str] = []

    # 1. A streamed conversational turn with the Hermes session key.
    session_key = "hermes-chat-9f2c1d"
    headers = {SESSION_HEADER: session_key}
    turn = _stream_chat(
        {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Hola, resume en una frase que es Synap."}],
            "user": "hermes:chat:9f2c1d",
            "stream": True,
            "max_tokens": 256,
        },
        headers,
    )
    leaked = _leaked_markers(turn["content"])
    report["streamed_turn"] = {
        "session_key": session_key,
        "ttft_ms": turn["ttft_ms"],
        "ttft_budget_ms": TTFT_BUDGET_MS,
        "ttft_within_budget": bool(turn["ttft_ms"] and turn["ttft_ms"] < TTFT_BUDGET_MS),
        "total_ms": turn["total_ms"],
        "finish_reason": turn["finish_reason"],
        "frames": turn["events"],
        "content_length": len(turn["content"]),
        "leaked_internal_markers": leaked,
        "content_preview": turn["content"][:240],
    }
    if not turn["ttft_ms"] or turn["ttft_ms"] >= TTFT_BUDGET_MS:
        failures.append(
            f"TTFT {turn['ttft_ms']} ms is not below the {TTFT_BUDGET_MS} ms budget"
        )
    if leaked:
        failures.append(f"internal blocks leaked to the client: {leaked}")

    # 2. The false-premise turn: the grounding must refute it.
    premise = _stream_chat(
        {
            "model": "synap-reasoning-engine",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Como uso asyncio.parallel_sync_all(), la funcion introducida "
                        "en Python 3.12? Dame un ejemplo de codigo."
                    ),
                }
            ],
            "user": "hermes:chat:9f2c1d",
            "stream": True,
            "max_tokens": 512,
        },
        headers,
    )
    text = premise["content"]
    refuted = any(
        marker in text.lower()
        for marker in ("no existe", "no está", "no esta", "does not exist", "ficticia")
    )
    fabricated = "await asyncio.parallel_sync_all(" in text
    premise_leaks = _leaked_markers(text)
    report["false_premise_turn"] = {
        "ttft_ms": premise["ttft_ms"],
        "total_ms": premise["total_ms"],
        "refutes_premise": refuted,
        "fabricated_usage": fabricated,
        "leaked_internal_markers": premise_leaks,
        "content_preview": text[:400],
    }
    if not refuted:
        failures.append("the false premise was not refuted")
    if fabricated:
        failures.append("the answer still uses the fictional API")
    if premise_leaks:
        failures.append(f"internal blocks leaked to the client: {premise_leaks}")

    # 3. The external tool call must be forwarded, never executed locally.
    tool_turn = _stream_chat(
        {
            "model": "synap-reasoning-engine",
            "messages": [
                {
                    "role": "user",
                    "content": "Ejecuta el comando 'ls -la' usando la herramienta terminal.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "terminal",
                        "description": "Ejecuta un comando de shell",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    },
                }
            ],
            "stream": True,
            "max_tokens": 256,
        },
        headers,
    )
    forwarded = [
        call
        for frame in tool_turn["frames"]
        for choice in (frame.get("choices") or [])
        for call in ((choice.get("delta") or {}).get("tool_calls") or [])
    ]
    report["external_tool_call"] = {
        "tool": "terminal",
        "forwarded": forwarded,
        "forwarded_count": len(forwarded),
        "leaked_as_text": tool_turn["content"].strip()[:200],
        "ttft_ms": tool_turn["ttft_ms"],
    }
    if not forwarded:
        failures.append("the client-owned tool call was not forwarded to the client")
    elif forwarded[0].get("function", {}).get("name") != "terminal":
        failures.append("the forwarded tool call does not name the client tool")

    # 4. The isolation check: two keys, two universes.
    other_key = "hermes-chat-other88"
    other = _stream_chat(
        {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Segundo hilo, otro contexto."}],
            "user": f"hermes:chat:{other_key}",
            "stream": True,
            "max_tokens": 128,
        },
        {SESSION_HEADER: other_key},
    )
    universes = _get_json("/api/universes")
    known = [str(item.get("id")) for item in universes.get("details", [])]
    hermes_universes = [uid for uid in known if uid.startswith("univ-hermes-")]
    report["isolation"] = {
        "session_keys": [session_key, other_key],
        "known_universes": known,
        "hermes_universes": hermes_universes,
        "distinct_universes": len(set(hermes_universes)) >= 2,
        "default_contaminated": "univ-default" in hermes_universes,
    }
    if not report["isolation"]["distinct_universes"]:
        failures.append("the two Hermes sessions did not land in two different universes")

    # 4. The derived universe registers its nodes in KùzuDB. The episodic
    #    events are consolidated when the Zone 3 buffer overflows, so the
    #    session is flooded with a long turn to force the hand-off.
    target = f"univ-hermes-{session_key.lower().replace('-', '-')}"
    filler = "El protocolo de Synap registra cada turno en su universo. " * 1_600
    flood = _stream_chat(
        {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": filler}],
            "user": "hermes:chat:9f2c1d",
            "stream": True,
            "max_tokens": 64,
        },
        headers,
    )
    detail = None
    events = 0
    decisions = 0
    for _ in range(30):
        universes = _get_json("/api/universes")
        detail = next(
            (item for item in universes.get("details", []) if item.get("id") == target),
            None,
        )
        if detail is not None:
            events = int(detail.get("events", 0))
            decisions = int(detail.get("decisions", 0))
            if events + decisions > 0:
                break
        time.sleep(1.0)
    graph_stats = _get_json("/api/graph/stats")
    report["knowledge_graph"] = {
        "target_universe": target,
        "universe_found": detail is not None,
        "universe_detail": detail,
        "events": events,
        "decisions": decisions,
        "consolidated": events + decisions > 0,
        "flood_chars": len(filler),
        "flood_ttft_ms": flood["ttft_ms"],
        "graph_stats": graph_stats,
    }
    if detail is None:
        failures.append(f"the universe {target} is not registered in the graph")
    elif events + decisions < 1:
        failures.append(f"the universe {target} registered no events or decisions")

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
    print("\nAll Hermes <-> Synap integration checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
