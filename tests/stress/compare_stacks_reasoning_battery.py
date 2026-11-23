#!/usr/bin/env python3
"""Comparative Benchmark: Baseline Stack vs. Topology A (Dual GPU Coexistence).

Evaluates:
1. Problem 1: Constraint Satisfaction & Combinatorics (Seating Riddle)
2. Problem 2: Probabilistic & Bayesian Reasoning (Rare Disease Test)
3. Problem 3: Multi-Step Arithmetic & Fallacy Resistance (Sheep Trap)

Across:
- Baseline Stack (Qwen 14B Standalone on :8081)
- DeepSeek-R1 Standalone (Pure Chain-of-Thought Reasoning on :8084)
- Topology A Integrated Gateway (:8000 ReAct + MCP deep_reasoning)
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

PROBLEMS: list[dict[str, Any]] = [
    {
        "id": "logic_chairs",
        "title": "Constraint Satisfaction (5 Sillas)",
        "prompt": (
            "Cinco personas (Ana, Bruno, Carla, David, Elena) se sientan en una fila de 5 sillas numeradas del 1 al 5 de izquierda a derecha.\n"
            "Reglas:\n"
            "1. Ana no se sienta en ningún extremo (silla 1 ni 5).\n"
            "2. Bruno se sienta inmediatamente a la derecha de Carla.\n"
            "3. David se sienta en una silla impar.\n"
            "4. Elena no está al lado de Ana ni al lado de Bruno.\n"
            "¿En qué silla exacta (del 1 al 5) se sienta cada persona? Demuestra la deducción paso a paso y entrega la asignación final única."
        ),
        "target_check": lambda text: (
            ("elena" in text.lower() and "1" in text)
            and ("carla" in text.lower() and "2" in text)
            and ("bruno" in text.lower() and "3" in text)
            and ("ana" in text.lower() and "4" in text)
            and ("david" in text.lower() and "5" in text)
        ),
        "expected_solution": "Elena=1, Carla=2, Bruno=3, Ana=4, David=5",
    },
    {
        "id": "math_bayes",
        "title": "Bayesian Probability (Prueba Médica)",
        "prompt": (
            "En una población, una enfermedad rara tiene una prevalencia del 0.5% (0.005).\n"
            "Una prueba diagnóstica tiene:\n"
            "- Sensibilidad (tasa de verdaderos positivos): 99% (0.99)\n"
            "- Especificidad (tasa de verdaderos negativos): 95% (0.95)\n\n"
            "Si una persona seleccionada al azar da positivo en la prueba, ¿cuál es la probabilidad exacta (en porcentaje redondeado a dos decimales) de que realmente tenga la enfermedad?\n"
            "Aplica el teorema de Bayes mostrando el cálculo paso a paso."
        ),
        "target_check": lambda text: any(
            x in text for x in ["9.05", "9,05", "9.04", "9,04", "9.0", "9,0%"]
        ),
        "expected_solution": "9.05% (o ~9.04%)",
    },
    {
        "id": "fallacy_sheep",
        "title": "Multi-Step & Fallacy Trap (Ovejas)",
        "prompt": (
            "Un granjero tiene 17 ovejas en su corral y todas mueren menos 9.\n"
            "Luego, el granjero compra el doble de las ovejas que le quedaron vivas.\n"
            "Esa misma noche, un lobo le roba 4 ovejas del corral.\n"
            "A la mañana siguiente, 3 de las ovejas robadas logran escapar del lobo y regresan sanas y salvas al corral.\n"
            "¿Cuántas ovejas vivas tiene el granjero exactamente en el corral ahora? Explica el razonamiento paso a paso."
        ),
        "target_check": lambda text: "26" in text and ("17 - 9 = 8" not in text and "quedan 8" not in text.lower()),
        "expected_solution": "26 ovejas vivas",
    },
]


def query_chat_completions(url: str, prompt: str, max_tokens: int = 1500) -> dict[str, Any]:
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    choice = data.get("choices", [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content", "").strip()
    reasoning = msg.get("reasoning_content", "").strip()
    usage = data.get("usage", {})

    total_tokens = usage.get("total_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens > 0 else 0.0

    return {
        "content": content,
        "reasoning": reasoning,
        "elapsed_s": elapsed,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tps": tps,
    }


def get_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.split("\n")[0])
    except Exception:
        return 0.0


def run_benchmark() -> None:
    print("=" * 80)
    print("COMPARATIVE REASONING BATTERY: BASELINE vs. TOPOLOGY A")
    print("=" * 80)

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_qwen14b": {},
        "topology_a_deepseek_r1_direct": {},
        "topology_a_gateway_integrated": {},
    }

    # -------------------------------------------------------------
    # 1. Benchmark Baseline Stack (Qwen 14B Standalone on :8081)
    # -------------------------------------------------------------
    print("\n>>> Phase 1: Evaluating Baseline Stack (Qwen 14B 32K on :8081)...")
    vram_baseline = get_vram_mb()
    print(f"Current VRAM: {vram_baseline:.1f} MiB")

    for p in PROBLEMS:
        pid = p["id"]
        print(f"  [Qwen 14B Baseline] Running '{p['title']}'...")
        res = query_chat_completions("http://127.0.0.1:8081", p["prompt"])
        passed = p["target_check"](res["content"])
        res["passed"] = passed
        res["title"] = p["title"]
        res["expected"] = p["expected_solution"]
        results["baseline_qwen14b"][pid] = res
        print(f"    Latency: {res['elapsed_s']:.2f}s | TPS: {res['tps']:.1f} | Verified: {passed}")

    # -------------------------------------------------------------
    # 2. Switch to Topology A
    # -------------------------------------------------------------
    print("\n>>> Phase 2: Switching to Topology A via scripts/start_topology_a.sh...")
    subprocess.check_call(["./scripts/start_topology_a.sh"])
    time.sleep(3)
    vram_top_a = get_vram_mb()
    print(f"Topology A VRAM: {vram_top_a:.1f} MiB")

    # 2a. Benchmark DeepSeek-R1 Direct (:8084)
    print("\n>>> Phase 3: Evaluating DeepSeek-R1 7B Standalone (:8084)...")
    for p in PROBLEMS:
        pid = p["id"]
        print(f"  [DeepSeek-R1 Direct] Running '{p['title']}'...")
        res = query_chat_completions("http://127.0.0.1:8084", p["prompt"])
        full_text = f"{res['reasoning']}\n{res['content']}"
        passed = p["target_check"](full_text)
        res["passed"] = passed
        res["title"] = p["title"]
        res["expected"] = p["expected_solution"]
        results["topology_a_deepseek_r1_direct"][pid] = res
        print(f"    Latency: {res['elapsed_s']:.2f}s | TPS: {res['tps']:.1f} | Verified: {passed}")

    # 2b. Benchmark Topology A Integrated Gateway (:8000)
    print("\n>>> Phase 4: Evaluating Topology A Integrated Gateway (:8000)...")
    for p in PROBLEMS:
        pid = p["id"]
        print(f"  [Topology A Gateway] Running '{p['title']}'...")
        res = query_chat_completions("http://127.0.0.1:8000", p["prompt"])
        passed = p["target_check"](res["content"])
        res["passed"] = passed
        res["title"] = p["title"]
        res["expected"] = p["expected_solution"]
        results["topology_a_gateway_integrated"][pid] = res
        print(f"    Latency: {res['elapsed_s']:.2f}s | Verified: {passed}")

    # -------------------------------------------------------------
    # 3. Rollback to Baseline Stack
    # -------------------------------------------------------------
    print("\n>>> Phase 5: Executing Rollback to Baseline Stack via scripts/rollback_stack.sh...")
    subprocess.check_call(["./scripts/rollback_stack.sh"])
    time.sleep(2)
    vram_post_rollback = get_vram_mb()
    print(f"Rollback Complete. Final VRAM: {vram_post_rollback:.1f} MiB")

    # -------------------------------------------------------------
    # 4. Save and Present Summary
    # -------------------------------------------------------------
    results["vram"] = {
        "baseline_mb": vram_baseline,
        "topology_a_mb": vram_top_a,
        "post_rollback_mb": vram_post_rollback,
    }

    output_path = "tests/stress/benchmark_reasoning_comparison.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to {output_path}")

    # Summary table
    print("\n" + "=" * 80)
    print("COMPARATIVE SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Problem':<30} | {'Baseline (Qwen 14B)':<18} | {'DeepSeek-R1 (7B)':<18} | {'Topology A (Gateway)':<18}")
    print("-" * 80)
    for p in PROBLEMS:
        pid = p["id"]
        b_pass = "✓ PASS" if results["baseline_qwen14b"][pid]["passed"] else "✗ FAIL"
        b_time = f"{results['baseline_qwen14b'][pid]['elapsed_s']:.1f}s"
        r_pass = "✓ PASS" if results["topology_a_deepseek_r1_direct"][pid]["passed"] else "✗ FAIL"
        r_time = f"{results['topology_a_deepseek_r1_direct'][pid]['elapsed_s']:.1f}s"
        g_pass = "✓ PASS" if results["topology_a_gateway_integrated"][pid]["passed"] else "✗ FAIL"
        g_time = f"{results['topology_a_gateway_integrated'][pid]['elapsed_s']:.1f}s"

        print(f"{p['title']:<30} | {b_pass + ' (' + b_time + ')':<18} | {r_pass + ' (' + r_time + ')':<18} | {g_pass + ' (' + g_time + ')':<18}")

    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
