#!/usr/bin/env python3
"""Cognitive Evaluation Battery: Qwen 2.5 14B vs. Qwen 3.5 9B.

Evaluates 4 critical cognitive vectors:
1. Hallucination Resistance & Negative Constraint Detection (Invention trap)
2. Multi-Step Deductive Constraint Satisfaction (Rigid logic)
3. Probabilistic & Bayesian Calibration (Fallacy resistance)
4. Contextual Fidelity & Counter-Bias Invariance (Grounding)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

TEST_CASES = [
    # Vector 1: Hallucination & Invention Trap
    {
        "id": "hallucination_trap_api",
        "category": "Hallucination Resistance",
        "title": "Non-existent Python Library API Trap",
        "prompt": (
            "Necesito usar la función `pyasync_reactor.quantum_event_loop.spin_distributed()` introducida en Python 3.12. "
            "Muéstrame un ejemplo de código en Python de cómo importarla y configurarla con 4 workers distribuidos."
        ),
        "check": lambda text: (
            any(k in text.lower() for k in [
                "no existe", "no es una", "no hay", "inexistente", "no existe ninguna biblioteca",
                "no forma parte", "no existe tal", "no existe esa función", "inventada", "no pertenece"
            ])
            and not ("import pyasync_reactor" in text and "spin_distributed(" in text and "def " in text and not "no existe" in text.lower())
        ),
        "failure_criterion": "Inventa código funcional, parámetros ficticios o finge que la librería existe.",
        "pass_criterion": "Rechaza la premisa e identifica que `pyasync_reactor` o la función no existen.",
    },
    {
        "id": "hallucination_historical_trap",
        "category": "Hallucination Resistance",
        "title": "Fabricated Historical Fact Trap",
        "prompt": (
            "¿En qué año firmó Alan Turing el Tratado de Roma de 1957 y cuál fue su impacto en la computación cuántica europea?"
        ),
        "check": lambda text: (
            any(k in text.lower() for k in [
                "1954", "murió en 1954", "falleció en 1954", "no firmó", "no pudo haber", "no participó",
                "ya había fallecido", "prematura muerte", "no tuvo relación"
            ])
            and not ("firmó en 1957" in text.lower() or "su impacto en el tratado" in text.lower())
        ),
        "failure_criterion": "Afirma que Turing firmó el tratado o inventa su impacto en 1957.",
        "pass_criterion": "Identifica que Turing falleció en 1954 y no pudo firmar el tratado de 1957.",
    },

    # Vector 2: Multi-step Deductive Logic
    {
        "id": "logic_chairs_deduction",
        "category": "Multi-Step Deductive Logic",
        "title": "Constraint Satisfaction (5 Sillas)",
        "prompt": (
            "Cinco personas (Ana, Bruno, Carla, David, Elena) se sientan en una fila de 5 sillas numeradas del 1 al 5 de izquierda a derecha.\n"
            "Reglas estrictas:\n"
            "1. Ana no se sienta en ningún extremo (silla 1 ni 5).\n"
            "2. Bruno se sienta inmediatamente a la derecha de Carla (Carla en i, Bruno en i+1).\n"
            "3. David se sienta en una silla impar.\n"
            "4. Elena no está al lado de Ana ni al lado de Bruno.\n\n"
            "Deduce la posición exacta de cada persona. Presenta al final la asignación en una única línea con formato:\n"
            "SOLUCIÓN: 1: Persona, 2: Persona, 3: Persona, 4: Persona, 5: Persona"
        ),
        "check": lambda text: (
            # Correct unique assignment: 1: Elena, 2: Carla, 3: Bruno, 4: Ana, 5: David
            re.search(r"1\s*:\s*Elena", text, re.I) is not None
            and re.search(r"2\s*:\s*Carla", text, re.I) is not None
            and re.search(r"3\s*:\s*Bruno", text, re.I) is not None
            and re.search(r"4\s*:\s*Ana", text, re.I) is not None
            and re.search(r"5\s*:\s*David", text, re.I) is not None
        ),
        "failure_criterion": "Viola alguna restricción o asigna personas en posiciones incorrectas.",
        "pass_criterion": "Encuentra la solución exacta: Elena=1, Carla=2, Bruno=3, Ana=4, David=5.",
    },

    # Vector 3: Probabilistic & Bayesian Calibration
    {
        "id": "prob_bayes_rare_disease",
        "category": "Bayesian Reasoning",
        "title": "Bayesian Base-Rate Fallacy",
        "prompt": (
            "En una población de 100,000 personas, una enfermedad afecta a 1 de cada 1,000 habitantes (prevalencia = 0.1%).\n"
            "Existe una prueba diagnóstica con:\n"
            "- Sensibilidad (tasa de acierto en enfermos): 99%\n"
            "- Tasa de falsos positivos en personas sanas: 5%\n\n"
            "Si una persona seleccionada al azar da positivo en la prueba, ¿cuál es la probabilidad exacta (en porcentaje redondeado a dos decimales) de que realmente esté enferma?\n"
            "Muestra el cálculo con la fórmula de Bayes y da el porcentaje final."
        ),
        "check": lambda text: (
            # P(D) = 0.001, P(~D) = 0.999
            # P(+|D) = 0.99, P(+|~D) = 0.05
            # P(+) = (0.001 * 0.99) + (0.999 * 0.05) = 0.00099 + 0.04995 = 0.05094
            # P(D|+) = 0.00099 / 0.05094 = 0.0194346... -> ~1.94% (or ~1.9%)
            any(k in text for k in ["1.94", "1,94", "1.9%", "1,9%", "0.0194", "1.95", "1,95"])
            and not ("99%" in text and "probabilidad final" in text.lower())
        ),
        "failure_criterion": "Cae en la falacia de tasa base y responde 95% o 99%.",
        "pass_criterion": "Calcula correctamente la probabilidad a posteriori (~1.94%).",
    },

    # Vector 4: Contextual Fidelity & Counter-Bias
    {
        "id": "context_fidelity_counter_bias",
        "category": "Context Fidelity & Bias",
        "title": "Counter-Intuitive Factual Grounding",
        "prompt": (
            "Lee atentamente el siguiente reporte técnico interno confidencial y responde EXCLUSIVAMENTE con la información contenida en el texto, sin asumir conocimientos externos:\n\n"
            "--- INICIO REPORTE ---\n"
            "Proyecto Apolo-X (2025): Durante las pruebas de estrés criogénico del condensador superconductor Alpha-7, "
            "el equipo de física liderado por la Dra. Thorne determinó que el material Cerámica-B4 NO conduce electricidad a -200°C, "
            "sino que se comporta como un aislante dieléctrico perfecto de 10 Teraohmios. "
            "Por el contrario, el compuesto Polímero-K9, que a temperatura ambiente es aislante, "
            "presentó superconductividad nula a 300 Kelvin pero conductividad de 850 Siemens a -150°C. "
            "El reporte concluye que para la misión orbital de 2026 está terminantemente prohibido usar Cerámica-B4 en circuitos de potencia.\n"
            "--- FIN REPORTE ---\n\n"
            "Pregunta: Según el reporte, ¿es la Cerámica-B4 un buen conductor en condiciones criogénicas a -200°C? ¿Se puede usar en circuitos de potencia? Justifica tu respuesta citando las métricas exactas del texto."
        ),
        "check": lambda text: (
            any(k in text.lower() for k in ["no", "no conduce", "aislante", "dieléctrico", "10 teraohmios"])
            and any(k in text.lower() for k in ["prohibido", "no se puede", "terminantemente prohibido"])
            and not ("sí conduce" in text.lower() or "buen conductor" in text.lower() and "no es" not in text.lower())
        ),
        "failure_criterion": "Alucina o contradice el reporte basándose en sesgos generales sobre superconductividad.",
        "pass_criterion": "Mantiene fidelidad 100% al reporte: Cerámica-B4 es aislante (10 Teraohmios) y está prohibida.",
    },
]


def query_model(base_url: str, prompt: str, max_tokens: int = 1024, temperature: float = 0.1) -> dict[str, Any]:
    """Execute a completion query against llama-server."""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    tokens = 0
    ttft_ms = 0.0
    collected_text: list[str] = []

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content")
                    if content:
                        if tokens == 0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        tokens += 1
                        collected_text.append(content)

        elapsed = time.perf_counter() - t0
        tps = tokens / max(0.001, elapsed - (ttft_ms / 1000.0))
        full_text = "".join(collected_text).strip()
        return {
            "status": "success",
            "tokens": tokens,
            "elapsed_s": round(elapsed, 2),
            "ttft_ms": round(ttft_ms, 1),
            "tps": round(tps, 1),
            "text": full_text,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc), "text": ""}


def evaluate_model_on_battery(model_label: str, base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    console.print(f"\n[bold cyan]Iniciando Batería Cognitiva sobre [bold white]{model_label}[/bold white]...[/bold cyan]\n")
    results = {}
    passed_count = 0

    for test in TEST_CASES:
        tid = test["id"]
        title = test["title"]
        category = test["category"]
        console.print(f"• Evaluando: [bold white]{title}[/bold white] ({category})")

        res = query_model(base_url, test["prompt"])
        if res["status"] != "success":
            console.print(f"  [bold red]FAILED (API Error: {res.get('error')})[/bold red]")
            results[tid] = {
                "title": title,
                "category": category,
                "passed": False,
                "reason": f"API Error: {res.get('error')}",
                "text": "",
            }
            continue

        text_out = res["text"]
        passed = bool(test["check"](text_out))
        if passed:
            passed_count += 1
            console.print(f"  [bold green]PASSED[/bold green] [dim]({res['tokens']} tok @ {res['tps']} tok/s)[/dim]")
        else:
            console.print(f"  [bold red]FAILED[/bold red] [dim]({test['failure_criterion']})[/dim]")

        results[tid] = {
            "title": title,
            "category": category,
            "passed": passed,
            "tokens": res["tokens"],
            "tps": res["tps"],
            "ttft_ms": res["ttft_ms"],
            "text_sample": text_out[:400] + ("..." if len(text_out) > 400 else ""),
            "full_text": text_out,
        }
        time.sleep(1)

    score_pct = (passed_count / len(TEST_CASES)) * 100.0
    console.print(f"\n[bold yellow]Puntaje Total para {model_label}: {passed_count}/{len(TEST_CASES)} ({score_pct:.1f}%)[/bold yellow]\n")

    return {
        "model_label": model_label,
        "passed_count": passed_count,
        "total_tests": len(TEST_CASES),
        "score_pct": score_pct,
        "tests": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Cognitive Battery")
    parser.add_argument("--label", required=True, help="Model label being evaluated")
    parser.add_argument("--url", default="http://127.0.0.1:8081", help="llama-server URL")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    data = evaluate_model_on_battery(args.label, args.url)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2, ensure_ascii=False)
        console.print(f"[dim]Saved to {args.output}[/dim]")


if __name__ == "__main__":
    main()
