#!/usr/bin/env python3
"""Build the comparative report of two cognitive benchmark runs.

Reads two benchmark JSON files, renders a per-axis comparison (0-100 %) with
the telemetry (TTFT, tok/s, VRAM) and writes a Markdown report.

Usage:
    python3 scripts/benchmark_compare.py --baseline data/synap_eval_qwen14b.json \\
        --candidate data/synap_eval_qwythos9b.json --out docs/benchmark/cognitive_axes_comparison.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

AXIS_TITLES: dict[str, str] = {
    "functioning": "1. Funcionamiento (Tool-Calling & ReAct)",
    "formal_logic": "2. Lógica formal (constraint satisfaction)",
    "coherence": "3. Coherencia y estabilidad (5 turnos)",
    "deductive": "4. Razonamiento deductivo (Bayes)",
    "memory": "5. Memoria y recuperación (KùzuDB / WAL)",
    "debugging": "6. Resolución de problemas (debugging)",
    "anti_hallucination": "7. Anti-alucinación (premisa falsa)",
    "semantics": "8. Semántica y matices lingüísticos",
}


def _telemetry(entry: dict[str, Any]) -> dict[str, float]:
    """Extract the numeric telemetry of one axis."""
    tel = entry.get("telemetry") or {}
    if not isinstance(tel, dict):
        return {}
    values: dict[str, float] = {}
    for key in ("ttft_ms", "tokens_per_sec", "elapsed_ms", "total_tokens"):
        value = tel.get(key)
        if isinstance(value, (int, float)):
            values[key] = float(value)
    return values


def _axis_telemetry(entries: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate the telemetry of an axis (per turn or overall)."""
    ttfts: list[float] = []
    tps: list[float] = []
    for entry in entries:
        for turn in entry.get("checks", {}).get("turns", []) or []:
            if isinstance(turn.get("ttft_ms"), (int, float)):
                ttfts.append(float(turn["ttft_ms"]))
            if isinstance(turn.get("tokens_per_sec"), (int, float)):
                tps.append(float(turn["tokens_per_sec"]))
    direct = _telemetry(entries[0]) if entries else {}
    if not ttfts and "ttft_ms" in direct:
        ttfts = [direct["ttft_ms"]]
    if not tps and "tokens_per_sec" in direct:
        tps = [direct["tokens_per_sec"]]
    result: dict[str, float] = {}
    if ttfts:
        result["ttft_p50_ms"] = round(statistics.median(ttfts), 1)
    if tps:
        result["tok_per_sec"] = round(statistics.fmean(tps), 2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two cognitive benchmark runs")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--baseline-label", default="")
    parser.add_argument("--candidate-label", default="")
    args = parser.parse_args()

    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    base_label = args.baseline_label or baseline.get("label", "baseline")
    cand_label = args.candidate_label or candidate.get("label", "candidate")

    lines: list[str] = []
    lines.append("# Comparativa cognitiva: Synap con dos motores GGUF\n")
    lines.append(
        f"Batería de 8 ejes ejecutada contra el gateway de Synap "
        f"(`{baseline.get('gateway', 'http://127.0.0.1:8000')}`), con verificadores "
        "programáticos por eje.\n"
    )
    lines.append(
        f"- **Stack base**: `{base_label}` — motor servido: "
        f"`{baseline.get('engine_model') or '?'}`\n"
        f"- **Stack alternativo**: `{cand_label}` — motor servido: "
        f"`{candidate.get('engine_model') or '?'}`\n"
    )

    lines.append("\n## 1. Puntuación por eje (0-100 %)\n")
    lines.append("| Eje | " + base_label + " | " + cand_label + " | Δ |")
    lines.append("| :--- | ---: | ---: | ---: |")
    wins = {"base": 0, "cand": 0, "tie": 0}
    for axis_id, title in AXIS_TITLES.items():
        base_score = float(baseline.get("scores", {}).get(axis_id, 0.0))
        cand_score = float(candidate.get("scores", {}).get(axis_id, 0.0))
        delta = cand_score - base_score
        arrow = "=" if abs(delta) < 0.05 else ("▲" if delta > 0 else "▼")
        if abs(delta) < 0.05:
            wins["tie"] += 1
        elif delta > 0:
            wins["cand"] += 1
        else:
            wins["base"] += 1
        lines.append(
            f"| {title} | {base_score:.1f} % | {cand_score:.1f} % | {arrow} {delta:+.1f} |"
        )
    base_total = float(baseline.get("overall_score", 0.0))
    cand_total = float(candidate.get("overall_score", 0.0))
    lines.append(
        f"| **TOTAL** | **{base_total:.1f} %** | **{cand_total:.1f} %** | "
        f"**{cand_total - base_total:+.1f}** |"
    )

    lines.append("\n## 2. Telemetría\n")
    lines.append("| Eje | TTFT p50 (ms) | tok/s | Duración eje (s) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for axis_id, title in AXIS_TITLES.items():
        base_axis = baseline.get("axes", {}).get(axis_id, {})
        cand_axis = candidate.get("axes", {}).get(axis_id, {})
        base_tel = _axis_telemetry([base_axis]) if base_axis else {}
        cand_tel = _axis_telemetry([cand_axis]) if cand_axis else {}
        lines.append(
            f"| {title} | {base_tel.get('ttft_p50_ms', 0):.0f} → {cand_tel.get('ttft_p50_ms', 0):.0f} "
            f"| {base_tel.get('tok_per_sec', 0):.1f} → {cand_tel.get('tok_per_sec', 0):.1f} "
            f"| {base_axis.get('axis_seconds', 0):.1f} → {cand_axis.get('axis_seconds', 0):.1f} |"
        )
    lines.append(
        f"\n- VRAM: base **{baseline.get('vram_mb_before', 0)} MiB → "
        f"{baseline.get('vram_mb_after', 0)} MiB**; alternativo "
        f"**{candidate.get('vram_mb_before', 0)} MiB → {candidate.get('vram_mb_after', 0)} MiB**."
    )
    lines.append(
        f"- Duración total de la batería: base **{baseline.get('total_seconds', 0):.0f} s**, "
        f"alternativo **{candidate.get('total_seconds', 0):.0f} s**."
    )
    lines.append(
        f"- Ejes ganados: base **{wins['base']}**, alternativo **{wins['cand']}**, empates **{wins['tie']}**."
    )

    lines.append("\n## 3. Evidencia por eje (verificaciones programáticas)\n")
    for axis_id, title in AXIS_TITLES.items():
        base_axis = baseline.get("axes", {}).get(axis_id, {})
        cand_axis = candidate.get("axes", {}).get(axis_id, {})
        lines.append(f"\n### {title}\n")
        base_checks = {
            key: value
            for key, value in (base_axis.get("checks", {}) or {}).items()
            if key not in ("reply", "expected_solution")
        }
        cand_checks = {
            key: value
            for key, value in (cand_axis.get("checks", {}) or {}).items()
            if key not in ("reply", "expected_solution")
        }
        lines.append(f"- **Base** (`{base_label}`): `{json.dumps(base_checks, ensure_ascii=False)[:600]}`")
        lines.append(f"- **Alternativo** (`{cand_label}`): `{json.dumps(cand_checks, ensure_ascii=False)[:600]}`")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"base {base_total:.1f}% vs candidate {cand_total:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
