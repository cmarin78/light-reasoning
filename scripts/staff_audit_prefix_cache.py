#!/usr/bin/env python3
"""A/B measurement of the prefix-cache hit rate for the goal task prompts.

Compares the two prompt shapes against the live llama-server endpoints:

* ``legacy``  — the variable chapter specification first, the shared rules
  last (the shape the orchestrator used before the optimisation),
* ``shared``  — the shared author/LaTeX/formatting block first, the variable
  chapter specification last (the current shape).

Only the prompt is prefilled (``max_tokens=1``), so the measurement isolates
the prefix-cache behaviour from the generation cost.

Usage:
    python3 scripts/staff_audit_prefix_cache.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasoning.goal_orchestrator import SHARED_AUTHOR_PREFIX  # noqa: E402

ENDPOINTS = (
    ("gpu", "http://127.0.0.1:8081", "qwen2.5-14b-instruct-q4_k_m"),
    ("cpu", "http://127.0.0.1:8082", "qwen2.5-3b-instruct-q8_0"),
)

CHAPTERS = (
    ("Vectores y espacios vectoriales", "espacios vectoriales, subspaces"),
    ("Transformaciones lineales", "nucleo, imagen, rango"),
    ("Determinantes y matrices", "determinantes, inversas"),
    ("Valores propios y diagonalizacion", "espectro, vectores propios"),
    ("Formas cuadraticas", "formas bilineales, canonica"),
    ("Espacios euclidianos", "producto interno, ortogonalidad"),
)


def _counters(base_url: str) -> tuple[float, float]:
    """Return (cached, processed) prompt token counters of an endpoint."""
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as response:
            body = response.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return 0.0, 0.0
    cached = 0.0
    processed = 0.0
    for line in body.splitlines():
        if line.startswith("llamacpp:prompt_tokens_cached_total "):
            cached = float(line.rsplit(" ", 1)[1])
        elif line.startswith("llamacpp:prompt_tokens_total "):
            processed = float(line.rsplit(" ", 1)[1])
    return cached, processed


def _legacy_prompt(title: str, focus: str) -> str:
    """The prompt shape used before the prefix-cache optimisation."""
    return (
        "Eres un profesor universitario y autor académico senior especializado en "
        "algebra lineal.\n"
        f"Escribe el contenido COMPLETO, riguroso y exhaustivo de:\n## {title}\n"
        f"Eje temático principal: {focus}\n\n"
        "Requisitos de formato y contenido:\n"
        "- Notación matemática formal y rigurosa en LaTeX ($...$ para inline, "
        "$$...$$ para bloques).\n"
        "- Definiciones formales, teoremas, propiedades y demostraciones paso a paso.\n"
        "- Explicación conceptual profunda de las interpretaciones geométricas y "
        "algebraicas.\n"
        "- Al menos 5 ejercicios prácticos y teóricos resueltos de forma exhaustiva.\n"
        "- Aplicaciones computacionales o prácticas en ingeniería y ciencia de datos.\n"
        "- Longitud mínima requerida: no menos de 1200 palabras. No resumas ni uses "
        "placeholders."
    )


def _shared_prompt(title: str, focus: str) -> str:
    """The current prompt shape: shared prefix first, chapter specification last."""
    return (
        f"{SHARED_AUTHOR_PREFIX}"
        "Tema de la obra: algebra lineal\n"
        "Longitud mínima requerida: no menos de 1200 palabras. No resumas ni uses "
        "placeholders.\n"
        f"## Capítulo: {title}\n"
        f"Eje temático principal: {focus}\n"
    )


def _prefill(base_url: str, model: str, prompt: str) -> float:
    """Prefill a prompt and return the time to the first token."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        response.read()
    return (time.perf_counter() - started) * 1000.0


def _measure(base_url: str, model: str, builder: Any, nonce: str) -> dict[str, Any]:
    """Measure the cache behaviour of one prompt shape.

    Every batch uses unique chapter titles (the nonce) so the two shapes never
    share cache entries: the measured hit rate is the reuse *inside* the shape,
    which is what the production plan experiences.
    """
    cached_before, processed_before = _counters(base_url)
    ttfts: list[float] = []
    for index, (title, focus) in enumerate(CHAPTERS):
        unique = f"{title} [{nonce}-{index}]"
        ttfts.append(_prefill(base_url, model, builder(unique, focus)))
    cached_after, processed_after = _counters(base_url)
    cached_delta = cached_after - cached_before
    processed_delta = processed_after - processed_before
    denominator = cached_delta + processed_delta
    # The first request of a shape always misses; the steady state is what the
    # subsequent chapters of a plan experience.
    steady = ttfts[1:] if len(ttfts) > 1 else ttfts
    return {
        "cached_tokens": round(cached_delta, 1),
        "processed_tokens": round(processed_delta, 1),
        "hit_rate": round(cached_delta / denominator, 4) if denominator > 0 else 0.0,
        "ttft_mean_ms": round(statistics.fmean(ttfts), 1) if ttfts else 0.0,
        "ttft_first_ms": round(ttfts[0], 1) if ttfts else 0.0,
        "ttft_steady_mean_ms": round(statistics.fmean(steady), 1) if steady else 0.0,
        "ttft_steady_max_ms": round(max(steady), 1) if steady else 0.0,
        "ttft_max_ms": round(max(ttfts), 1) if ttfts else 0.0,
        "requests": len(ttfts),
        "ttfts_ms": [round(value, 1) for value in ttfts],
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(
        sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_prefix_cache.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}

    for name, base_url, model in ENDPOINTS:
        # Legacy first, then the shared prefix: the shared run benefits from
        # the tokens the legacy run already cached, which is exactly the
        # production sequence.
        # A unique nonce per run keeps both batches out of the cache state
        # left by the previous run, so the A/B is reproducible.
        run_id = os.urandom(4).hex()
        legacy = _measure(base_url, model, _legacy_prompt, f"legacy-{run_id}")
        shared = _measure(base_url, model, _shared_prompt, f"shared-{run_id}")
        report[name] = {"legacy": legacy, "shared": shared}
        print(f"[{name}] legacy  hit={legacy['hit_rate']*100:.1f}% "
              f"ttft_mean={legacy['ttft_mean_ms']:.0f} ms "
              f"steady={legacy['ttft_steady_mean_ms']:.0f} ms "
              f"first={legacy['ttft_first_ms']:.0f} ms")
        print(f"[{name}] shared  hit={shared['hit_rate']*100:.1f}% "
              f"ttft_mean={shared['ttft_mean_ms']:.0f} ms "
              f"steady={shared['ttft_steady_mean_ms']:.0f} ms "
              f"first={shared['ttft_first_ms']:.0f} ms")

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
