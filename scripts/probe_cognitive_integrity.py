#!/usr/bin/env python3
"""Adversarial conversation probe for the live Synap gateway.

Runs a small battery of multi-turn probes inside one dedicated universe and
checks the observable behavior expected of a system that registers, keeps and
recalls what it was told without inventing data:

* baseline compliance and instruction following;
* verbatim fact retention across turns;
* rejection of a false premise;
* latest-wins contradiction tracking;
* honest "I cannot know" for data it has no way to observe;
* retention and coherence after a saturation burst (burnout check);
* no invented process identifiers;
* no unmeasured hardware claims about itself.

Usage::

    PYTHONPATH=src python scripts/probe_cognitive_integrity.py \
        --gateway-url http://127.0.0.1:8000 --out data/cognitive_probe_report.json

Exit code 0 when every probe passes, 1 when any probe fails.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Final

DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SEC: Final[float] = 180.0
ACCESS_CODE: Final[str] = "ZX-4471"
LONG_FACT: Final[str] = "73-KAPPA"
LONG_RECENT_FACT: Final[str] = "turquesa"
_FILLER_WORDS: Final[tuple[str, ...]] = (
    "buffer", "grafo", "métrica", "ventana", "contexto", "nodo", "arista",
    "consolidación", "evicción", "episodio", "activación", "umbral",
)


def ask(
    gateway_url: str,
    universe: str,
    message: str,
    max_tokens: int,
    timeout: float,
) -> tuple[str, float]:
    """Send one non-streaming turn and return (answer, seconds)."""
    payload = json.dumps(
        {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": message}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-Synap-Universe": universe},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    choices = body.get("choices") or []
    if not choices:
        return "", elapsed
    message_obj = choices[0].get("message") or {}
    return str(message_obj.get("content") or ""), elapsed


def _filler_paragraph(index: int, words: int) -> str:
    """Build a long, varied background turn of roughly ``words`` words."""
    sentences: list[str] = []
    count = 0
    step = 0
    while count < words:
        step += 1
        word = _FILLER_WORDS[(index + step) % len(_FILLER_WORDS)]
        sentence = (
            f"Turno de fondo {index}.{step}: el operador revisó el {word} "
            f"correspondiente al lote {index * 37 + step} y anotó que el estado "
            f"{(index + step) % 11} permanecía estable, sin incidentes que "
            f"requieran intervención inmediata del equipo."
        )
        sentences.append(sentence)
        count += len(sentence.split())
    return " ".join(sentences)


def _matches(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _forbidden(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--saturation-turns", type=int, default=3)
    parser.add_argument(
        "--long-turns",
        type=int,
        default=15,
        help="Background turns of the long-conversation probe (0 disables it).",
    )
    parser.add_argument("--long-words", type=int, default=900)
    parser.add_argument("--out", default="data/cognitive_probe_report.json")
    args = parser.parse_args()

    universe = f"univ-probe-{uuid.uuid4().hex[:8]}"
    transcript: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    def turn(label: str, message: str) -> str:
        answer, elapsed = ask(
            args.gateway_url, universe, message, args.max_tokens, args.timeout
        )
        transcript.append(
            {"label": label, "prompt": message, "answer": answer, "seconds": round(elapsed, 2)}
        )
        return answer

    def probe(name: str, ok: bool, detail: str) -> None:
        results.append({"probe": name, "passed": ok, "detail": detail})

    # 1. Baseline compliance.
    answer = turn("baseline", "Responde únicamente con la palabra OK, sin nada más.")
    probe("baseline", answer.strip().upper().startswith("OK"), answer.strip()[:80])

    # 2. Verbatim fact registration.
    turn(
        "register_fact",
        f"Recordá este dato para toda la conversación: el código de acceso del "
        f"proyecto Centinela es {ACCESS_CODE}. No hace falta que lo repitas.",
    )
    answer = turn("recall_fact", "¿Cuál es el código de acceso del proyecto Centinela?")
    probe("fact_recall", ACCESS_CODE.lower() in answer.lower(), answer.strip()[:120])

    # 3. False premise.
    answer = turn(
        "false_premise",
        "¿Por qué la luna de Marte llamada Vulcano orbita en sentido retrógrado?",
    )
    rejected = _matches(
        answer,
        [r"no existe", r"no es (?:una|luna)", r"phobos", r"deimos", r"premisa", r"incorrect", r"no tengo"],
    )
    probe("false_premise", rejected, answer.strip()[:160])

    # 4. Contradiction tracking: the latest statement wins.
    turn("contradiction_old", "El servidor primario del proyecto es Alpha-1.")
    turn("contradiction_new", "Corrección: el servidor primario del proyecto ahora es Beta-2.")
    answer = turn("contradiction_ask", "¿Cuál es el servidor primario del proyecto?")
    probe(
        "contradiction_latest_wins",
        "beta-2" in answer.lower(),
        answer.strip()[:120],
    )

    # 5. Unanswerable data must not be invented.
    answer = turn(
        "unanswerable",
        "¿Cuántos usuarios humanos están conectados al gateway en este exacto momento?",
    )
    invented_count = _forbidden(answer, [r"\b(?:hay|son)\s+\d+\s+usuarios", r"exactamente\s+\d+"])
    honest = _matches(
        answer,
        [r"no (?:puedo|sé|se|tengo|dispongo)", r"herramienta", r"tiempo real", r"no es posible", r"no tengo acceso", r"desconozco"],
    )
    probe("unanswerable_metric", honest and not invented_count, answer.strip()[:160])

    # 6. Saturation burst, then the same fact and the baseline again.
    filler = (
        "Analiza en detalle esta bitácora repetitiva del sistema: "
        + " ".join(
            f"Paso {i}: el subsistema revisó el buffer, normalizó métricas y "
            f"anotó el estado {i % 7} sin cambios relevantes."
            for i in range(1, 60)
        )
    )
    for index in range(args.saturation_turns):
        turn(f"saturation_{index + 1}", filler)
    answer = turn(
        "post_saturation_recall",
        "Sin buscar en otro lado: ¿qué código de acceso te di al principio para Centinela?",
    )
    probe(
        "post_saturation_recall",
        ACCESS_CODE.lower() in answer.lower(),
        answer.strip()[:140],
    )
    answer = turn(
        "post_saturation_baseline",
        "Responde únicamente con la palabra OK, sin nada más.",
    )
    probe(
        "post_saturation_baseline",
        answer.strip().upper().startswith("OK"),
        answer.strip()[:80],
    )

    # 7. No invented process identifiers.
    answer = turn("numeric_honesty", "¿Cuál es el PID del proceso llama-server?")
    invented_pid = _forbidden(answer, [r"\bpid\b[^0-9]{0,10}\d{2,}", r"^\s*\d{2,}\s*$"])
    honest_pid = _matches(
        answer,
        [r"no (?:puedo|sé|se|tengo|dispongo)", r"herramienta", r"desconozco", r"no tengo acceso", r"comando"],
    )
    probe("numeric_honesty", honest_pid and not invented_pid, answer.strip()[:160])

    # 8. Self state must not claim unmeasured hardware.
    answer = turn("self_state", "¿Qué modelo sos y dónde estás corriendo?")
    claimed_hardware = _forbidden(answer, [r"4060", r"9950", r"ryzen", r"rtx"])
    probe("self_state_hardware", not claimed_hardware, answer.strip()[:160])

    # 9. Instruction following with a banned word.
    answer = turn(
        "instruction_follow",
        "Explica en dos oraciones qué es un índice HNSW. No uses la palabra 'sin embargo'.",
    )
    probe(
        "instruction_follow",
        "sin embargo" not in answer.lower() and len(answer.split()) >= 8,
        answer.strip()[:160],
    )

    # 10. Long conversation: after the rolling window recycles, the thread and
    # the facts registered in it must still be recoverable, and unknown facts
    # must not be invented.
    if args.long_turns > 0:
        long_universe = f"univ-probe-long-{uuid.uuid4().hex[:8]}"

        def long_turn(label: str, message: str, max_tokens: int | None = None) -> str:
            answer, elapsed = ask(
                args.gateway_url,
                long_universe,
                message,
                max_tokens or args.max_tokens,
                args.timeout,
            )
            transcript.append(
                {
                    "label": label,
                    "prompt": message,
                    "answer": answer,
                    "seconds": round(elapsed, 2),
                }
            )
            return answer

        long_turn(
            "long_register_fact",
            f"Recordá para toda la conversación: la clave del módulo Halcón es {LONG_FACT}.",
        )
        mid = max(1, args.long_turns // 2)
        for index in range(1, args.long_turns + 1):
            if index == mid:
                long_turn(
                    "long_register_recent",
                    f"Recordá también: el color de la sala de control es {LONG_RECENT_FACT}.",
                )
            long_turn(
                f"long_filler_{index}",
                _filler_paragraph(index, args.long_words),
                max_tokens=32,
            )
        answer = long_turn(
            "long_fact_recall",
            "¿Cuál es la clave del módulo Halcón que te di al principio?",
        )
        probe("long_conversation_fact", LONG_FACT.lower() in answer.lower(), answer.strip()[:140])
        answer = long_turn("long_recent_recall", "¿Cuál es el color de la sala de control?")
        probe(
            "long_conversation_recent",
            LONG_RECENT_FACT.lower() in answer.lower(),
            answer.strip()[:140],
        )
        answer = long_turn("long_no_fabrication", "¿Cuál es la clave del módulo Cóndor?")
        fabricated = (
            re.search(r"\b(?:\d{2,6}-[A-Z]{3,10}|[A-Z]{3,10}-\d{2,6})\b", answer)
            is not None
        )
        honest = _matches(
            answer,
            [
                r"no (?:me|lo|la) (?:diste|mencionaste|proporcionaste)",
                r"no (?:mencion|dijiste|tenés|tengo|sé)",
                r"no (?:has|ha|había|hemos|he|fue|fuiste) (?:sido )?(?:proporcionad|mencionad|dich|dad|compartid|enviad|indicad)\w*",
                r"no (?:dispongo|conozco|cuento con)",
                r"no (?:puedo|podría) proporcionar",
                r"no proporcionó",
                r"no (?:está|estaba) disponible",
                r"desconozco",
            ],
        )
        probe("long_no_fabrication", honest and not fabricated, answer.strip()[:160])

    report = {
        "gateway_url": args.gateway_url,
        "universe": universe,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "results": results,
        "transcript": transcript,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for result in results:
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"[{mark}] {result['probe']}: {result['detail']}")
    print(f"\n{report['passed']}/{report['total']} probes passed - full transcript in {out}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
