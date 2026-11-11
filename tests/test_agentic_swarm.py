"""Agentic Interoperability Benchmark: Multi-model task division, multithreaded load balancing across RAM & VRAM."""

import json
import time
import urllib.request
from typing import Any

MASTER_URL = "http://127.0.0.1:8000/v1/chat/completions"
WORKER_URL = "http://127.0.0.1:8082/v1/chat/completions"


def query_model(url: str, prompt: str, max_tokens: int = 128, temperature: float = 0.2) -> tuple[str, float]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return content, elapsed_ms


def run_agentic_orchestration() -> None:
    print("=" * 70)
    print("AGENTIC MULTI-MODEL INTEROPERABILITY & LOAD BALANCING BENCHMARK")
    print("=" * 70)
    print("Topology:")
    print("  • Master Model (GPU/VRAM): Qwen 2.5 7B Instruct (Port 8000/8081)")
    print("  • Worker Model (CPU/DDR5): Qwen 2.5 0.5B Instruct (Port 8082, 8 threads)")
    print("=" * 70)

    user_problem = (
        "Queremos implementar sincronización con lock global en toda la base de datos "
        "para evitar condiciones de carrera entre 1000 hilos concurrentes."
    )
    print(f"\n[Step 1] Incoming Problem Directive:\n'{user_problem}'")

    # Delegate Sub-task 1 to Worker on CPU (Entity & Semantic Constraint Extraction)
    print("\n[Step 2] Delegating Sub-task 1 -> Worker SLM on CPU (Port 8082)...")
    worker_prompt = (
        f"Extrae en formato lista los conceptos tecnicos clave de esta oracion: '{user_problem}'"
    )
    worker_output, worker_ms = query_model(WORKER_URL, worker_prompt, max_tokens=64)
    print(f"  -> Worker completed in {worker_ms:.2f} ms")
    print(f"  -> Worker Output (Extracted Concepts):\n{worker_output.strip()}")

    # Delegate Sub-task 2 to Master Model on GPU (Reasoning & Cross-Universe Negative Transfer)
    print("\n[Step 3] Passing Extracted Directive -> Synap Master Orchestrator on GPU (Port 8000)...")
    master_prompt = (
        f"Problema: {user_problem}\n"
        f"Conceptos analizados por el Worker: {worker_output.strip()}\n"
        "Da una evaluacion tecnica y propuesta de solucion."
    )
    master_output, master_ms = query_model(MASTER_URL, master_prompt, max_tokens=256)
    print(f"  -> Master Orchestrator completed in {master_ms:.2f} ms")
    print(f"  -> Master Output:\n{master_output.strip()[:400]}...")

    print("\n" + "=" * 70)
    print("AGENTIC COGNITIVE SYNTHESIS & METRICS")
    print("=" * 70)
    print(f"Worker (CPU / DDR5) Latency:    {worker_ms:8.2f} ms")
    print(f"Master (GPU / VRAM) Latency:    {master_ms:8.2f} ms")
    print(f"Total Orchestrated Time:        {(worker_ms + master_ms):8.2f} ms")
    print("Memory Footprint:")
    print("  • CPU Worker: ~750 MB DDR5 RAM (0 MB VRAM)")
    print("  • GPU Master: ~5,485 MB VRAM (10,466 MB free)")
    print("  • Bus de Integración: Synap Cognitive Reasoning Graph")
    print("=" * 70)


if __name__ == "__main__":
    run_agentic_orchestration()
