"""Seeds a robust batch of nocturnal cognitive curiosity cues and simulated inquiry turns.

Leaves Synap with high-priority technical frontiers to investigate and meditate on
throughout the night via the AutonomousDreamLoop, SearXNG, and CPU Worker pool.
"""

import hashlib
import json
import os
import sys
import time
import urllib.request

NOCTURNAL_SEEDS = [
    {
        "topic": "Skip-Transcoders vs Gated Sparse Autoencoders for cross-layer circuit tracing",
        "domain": "mechanistic_interpretability",
        "rationale": "La reconstrucción de salidas MLP mediante SAEs estándar sufre de causal drift; los Skip-Transcoders desacoplan la proyección lineal directa del diccionario de características latentes.",
        "priority": 0.95,
    },
    {
        "topic": "Zero-Copy RDMA and GPUDirect Storage buffer management in tensor-parallel clusters",
        "domain": "systems_architecture",
        "rationale": "Evitar copias intermedias a memoria del host durante all-reduce y reduce-scatter en topologías multi-nodo con PCIe Gen 5 y InfiniBand.",
        "priority": 0.90,
    },
    {
        "topic": "Spike-Timing-Dependent Plasticity vs Equilibrium Propagation in neuromorphic substrates",
        "domain": "neuromorphic_computing",
        "rationale": "El aprendizaje continuo local sin cálculo de gradiente global promete eficiencia energética de órdenes de magnitud frente al backpropagation tradicional.",
        "priority": 0.88,
    },
    {
        "topic": "Decoupled Epistemic Multiverse Branching with MVCC isolation in embedded graph storage",
        "domain": "database_internals",
        "rationale": "Aislar conjeturas de razonamiento en universos efímeros de KùzuDB sin duplicar memoria mediante punteros 'copy-on-write' y transacciones MVCC.",
        "priority": 0.92,
    },
    {
        "topic": "AVX-512 VNNI FP8 and BF16 instruction throughput and cache-line false-sharing on Zen 5",
        "domain": "hardware_acceleration",
        "rationale": "Optimizar la ejecución de modelos de 3B y cuantización INT8/FP8 saturando las unidades vectoriales del AMD Ryzen 9 9950X sin cuellos de botella de coherencia L3.",
        "priority": 0.93,
    },
    {
        "topic": "Retroactive Interference and Bi-Temporal decay in associative episodic memory recall",
        "domain": "cognitive_architecture",
        "rationale": "Prevenir que nueva información contamine o destruya heurísticas procedimentales previas a través de ventanas de validez temporal y pesos de penalización gradual.",
        "priority": 0.87,
    },
    {
        "topic": "Topological Data Analysis on transformer residual stream manifolds to detect semantic drift",
        "domain": "geometric_deep_learning",
        "rationale": "Identificar alucinaciones y bifurcaciones erróneas en el razonamiento multi-paso midiendo la homología persistente (números de Betti) en las activaciones internas.",
        "priority": 0.89,
    },
    {
        "topic": "Formal verification of lockless ring buffers with C++20 memory_order_acquire and release",
        "domain": "concurrency",
        "rationale": "Garantizar la ausencia de condiciones de carrera y reordenamiento de instrucciones en la cola de comunicación asíncrona entre el gateway y los motores sensoriales.",
        "priority": 0.91,
    },
    {
        "topic": "Asynchronous speculative decoding with lightweight draft models over shared DDR5 memory",
        "domain": "inference_optimization",
        "rationale": "Verificar tokens candidatos generados por el worker pool de 3B en CPU contra el modelo maestro de 14B en GPU para acelerar la generación sin consumir VRAM adicional.",
        "priority": 0.94,
    },
    {
        "topic": "Hebbian co-activation weight updates and catastrophic forgetting mitigation in online continual learning",
        "domain": "continual_learning",
        "rationale": "Reforzar aristas CORRELATES_WITH en KùzuDB en base a co-ocurrencia temporal de conceptos con factor de decaimiento exponencial lambda.",
        "priority": 0.86,
    },
    {
        "topic": "Cross-layer feature steering in 14B parameter LLMs using localized vector clamping",
        "domain": "mechanistic_interpretability",
        "rationale": "Intervenir en la atención intermedia para modular la postura epistemológica (duda vs aserción) sin modificar los pesos del modelo mediante vectores de dirección latente.",
        "priority": 0.90,
    },
    {
        "topic": "Sub-millisecond Voice Activity Detection with ONNX Runtime thread pooling under heavy CPU load",
        "domain": "sensory_perception",
        "rationale": "Mantener latencia de interrupción acústica (barge-in) menor a 5ms en Silero VAD cuando los 16 núcleos del Ryzen 9 están procesando inferencias de 3B concurrentes.",
        "priority": 0.85,
    },
    {
        "topic": "Quantum error correction surface codes threshold scaling in planar transmon architectures",
        "domain": "quantum_computing",
        "rationale": "Analizar la relación entre la fidelidad de compuertas de dos cúbits y el umbral de corrección de errores en códigos de superficie de distancia d=5.",
        "priority": 0.82,
    },
    {
        "topic": "Algorithmic game-theoretic convergence in decentralized multi-agent coordination without central arbiter",
        "domain": "multi_agent_systems",
        "rationale": "Evitar equilibrios de Nash subóptimos y ciclos infinitos en el debate dialéctico interno (Proponente vs Escéptico) mediante funciones de Lyapunov epistémicas.",
        "priority": 0.88,
    },
    {
        "topic": "KùzuDB columnar storage page compression and B+tree indexing efficiency under high-concurrency writes",
        "domain": "storage_engines",
        "rationale": "Medir el impacto de compactación de bloques y compresión Parquet/DuckDB en escrituras concurrentes de grafos de razonamiento masivo.",
        "priority": 0.87,
    },
]


def seed_via_gateway():
    print(f"Connecting to live Synap Gateway at http://127.0.0.1:8000...")
    seeded_count = 0

    for item in NOCTURNAL_SEEDS:
        topic = item["topic"]
        cue_id = f"cue_{hashlib.sha256(topic.lower().encode()).hexdigest()[:12]}"
        payload = {
            "topic": topic,
            "domain": item["domain"],
            "rationale": item["rationale"],
            "priority": item["priority"],
            "source_universe": "univ-default",
        }

        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/curiosity/seed",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
                print(f"  ✓ Seeded cue: [{item['domain']}] {topic[:55]}... -> {data.get('status')}")
                seeded_count += 1
        except Exception as exc:
            print(f"  ✗ Gateway direct harvest failed for {topic[:40]}: {exc}")

    print(f"\nSuccessfully registered {seeded_count} nocturnal curiosity seeds in Synap!")


def run_simulated_inquiry_turns():
    print("\nExecuting simulated deep cognitive inquiry turns to prime active monitor buffers...")
    simulated_prompts = [
        "¿Cómo mitiga un Skip-Transcoder el error de reconstrucción exponencial que sufren los Sparse Autoencoders al pasar por las capas downstream?",
        "Al saturar AVX-512 VNNI en inferencia CPU con el pool 3B, ¿qué primitivas de C++20 evitan false-sharing entre los slots?",
        "En un grafo bitemporal de razonamiento con universos efímeros, ¿cómo evitamos interferencia retroactiva entre heurísticas contradictorias?",
    ]

    for i, prompt in enumerate(simulated_prompts, 1):
        print(f"\n--- Simulated Turn {i}: {prompt[:60]}... ---")
        t0 = time.time()
        payload = {
            "model": "synap-reasoning-engine",
            "messages": [
                {"role": "system", "content": "Sos Synap. Responde con rigor arquitectónico profundo."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 180,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Synap-Universe": "univ-default"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
                reply = data["choices"][0]["message"]["content"]
                elapsed = time.time() - t0
                print(f"  ✓ Response generated in {elapsed:.2f}s ({len(reply)} chars):")
                print(f"    \"{reply[:120]}...\"")
        except Exception as exc:
            print(f"  ✗ Simulated turn {i} failed: {exc}")


if __name__ == "__main__":
    seed_via_gateway()
    run_simulated_inquiry_turns()
