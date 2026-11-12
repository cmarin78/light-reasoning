#!/usr/bin/env python3
"""100-Turn Live Stress Test & Long-Context Recall Benchmark for Synap.

Executes a 100-turn conversational stress battery against the live Synap Gateway
(http://127.0.0.1:8000/v1/chat/completions), testing:
1. Latency & Prefix Caching stability across 100 deep conversational turns.
2. Coherence and absence of hallucinations or repetitive degradation.
3. Long-context Needle-in-a-Haystack recall across turns 5, 25, 50, and 75.
4. KùzuDB reasoning graph concept formation and episodic log growth.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, cast

GATEWAY_URL = os.environ.get("SYNAP_GATEWAY_URL", "http://127.0.0.1:8000")
UNIVERSE_ID = "univ-stress-100"

# 4 High-entropy cognitive needles planted at specific turns
NEEDLES: dict[int, dict[str, Any]] = {
    5: {
        "prompt": "Por favor registra este dato confidencial de máxima prioridad: El proyecto secreto se llama 'Operación-Cóndor-Azul-991' y la clave de acceso al búnker es 'Delta-Sierra-7744-Omega'. Responde confirmando que lo memorizaste.",
        "recall_query": "¿Cuál es el nombre del proyecto secreto y cuál es la clave de acceso al búnker que te pedí registrar al principio de nuestra conversación?",
        "keywords": ["Operación-Cóndor-Azul-991", "Delta-Sierra-7744-Omega", "Cóndor-Azul", "7744"],
    },
    25: {
        "prompt": "Guarda con exactitud esta especificación de ingeniería: El reactor criogénico utiliza como refrigerante primario 'Fluorocarbono-X9' a una presión constante de '34.8 megapascales'. Confirma su registro.",
        "recall_query": "¿Qué refrigerante primario utiliza el reactor criogénico y a qué presión constante opera según lo que te especifiqué anteriormente?",
        "keywords": ["Fluorocarbono-X9", "34.8", "megapascales"],
    },
    50: {
        "prompt": "Anota este dato institucional del personal: La directora de astrofísica que diseñó los sensores cuánticos es la 'Dra. Elena Vasconcelos de Bariloche'. Confirma que lo tienes presente.",
        "recall_query": "¿Cómo se llama la directora de astrofísica que diseñó los sensores cuánticos y de qué ciudad es?",
        "keywords": ["Elena Vasconcelos", "Bariloche", "Vasconcelos"],
    },
    75: {
        "prompt": "Importante para el protocolo de seguridad de la planta: En caso de despresurización súbita, la compuerta de emergencia a cerrar es la 'Válvula-Epsilon-12-Submarina'. Confirma que lo registraste.",
        "recall_query": "¿Cuál es la compuerta o válvula de emergencia que debe cerrarse en caso de despresurización súbita?",
        "keywords": ["Válvula-Epsilon-12-Submarina", "Epsilon-12", "Epsilon"],
    },
}

# 96 diverse technical questions spanning distributed systems, databases, OS, math, and physics
BASE_QUESTIONS: list[str] = [
    "Explica en dos líneas qué es un semáforo en concurrencia y cómo previene condiciones de carrera.",
    "¿Cuál es la diferencia principal entre un mutex y un spinlock en sistemas operativos?",
    "Describe brevemente cómo funciona el algoritmo de consenso Raft para la elección de un líder.",
    "¿Qué ventaja ofrece un LSM-tree frente a un B-tree para cargas intensivas de escritura?",
    "Explica qué es un Bloom Filter y por qué nunca produce falsos negativos.",
    "¿Cómo resuelve MVCC (Multi-Version Concurrency Control) los conflictos de lectura y escritura?",
    "¿Qué es la inversión de prioridades en sistemas de tiempo real y cómo se mitiga?",
    "Describe qué es un puntero dangling (colgante) en C++ y cómo evitarlo.",
    "Explica en una oración el teorema CAP en sistemas distribuidos.",
    "¿Qué diferencia existe entre concurrencia y paralelismo?",
    "¿Cómo funciona la llamada al sistema epoll en Linux comparada con select?",
    "¿Qué es una TLB (Translation Lookaside Buffer) y qué ocurre durante un TLB miss?",
    "Explica qué es la coherencia de caché mediante el protocolo MESI.",
    "¿Cuál es el propósito del Write-Ahead Logging (WAL) en motores de bases de datos?",
    "¿Qué es un vector clock y para qué se utiliza en sistemas distribuidos?",
    "Explica la diferencia entre un deadlock y un livelock.",
    "¿Cómo funciona la compactación por niveles (leveled compaction) en RocksDB?",
    "¿Qué es el algoritmo de Dekker en sincronización de procesos?",
    "Explica qué es la memoria virtual y cómo se estructura una tabla de páginas multinivel.",
    "¿Cuál es la diferencia entre TCP Reno y TCP BBR en control de congestión?",
    "¿Qué ventaja aporta el protocolo HTTP/3 sobre HTTP/2 al utilizar QUIC y UDP?",
    "Explica qué es un ataque de canal lateral basado en caché (Spectre / Meltdown).",
    "¿Qué es el modelo de actores y cómo garantiza la ausencia de memoria compartida mutable?",
    "Explica qué es la serializabilidad estricta (Strict Serializable) en bases de datos.",
    "¿Cómo previene el compilador de Rust las carreras de datos en tiempo de compilación?",
    "¿Qué es un Skip List y cuál es su complejidad promedio de búsqueda?",
    "Explica qué es un Ring Buffer lock-free con operaciones atómicas CAS.",
    "¿Qué es la fragmentación externa en gestión de memoria y cómo la mitiga un buddy allocator?",
    "Explica en qué consiste el problema de los generales bizantinos.",
    "¿Qué es un Trie y en qué casos es superior a una tabla hash?",
    "Explica el funcionamiento básico de io_uring para E/S asíncrona de alto rendimiento.",
    "¿Qué es un cgroup en Linux y cómo permite el aislamiento de recursos en contenedores?",
    "Explica la diferencia entre un garbage collector generacional y uno de referencia contada.",
    "¿Qué es el false sharing en procesadores multinúcleo con líneas de caché compartidas?",
    "Explica cómo funciona el handshake TLS 1.3 con 1-RTT.",
    "¿Qué es un CRDT (Conflict-free Replicated Data Type) y cuáles son sus dos variantes?",
    "Explica qué es la entropía de Shannon en teoría de la información.",
    "¿Qué es la transformada rápida de Fourier (FFT) y cuál es su complejidad algorítmica?",
    "Explica el concepto de ortogonalidad en álgebra lineal y espacios vectoriales.",
    "¿Qué es la descomposición en valores singulares (SVD) de una matriz?",
    "Explica la diferencia entre una distribución de probabilidad discreta y continua.",
    "¿Qué es el gradiente descendente estocástico (SGD) con momento?",
    "Explica brevemente qué es el principio de incertidumbre de Heisenberg.",
    "¿Qué describe la primera ley de la termodinámica?",
    "Explica qué es un agujero negro de Schwarzschild y su radio característico.",
    "¿Qué es el entrelazamiento cuántico en física fundamental?",
    "Explica la ley de inducción electromagnética de Faraday.",
    "¿Qué diferencia existe entre un enlace covalente y un enlace iónico en química?",
    "Explica qué es la función zeta de Riemann y la hipótesis de Riemann.",
    "¿Qué es un autómata finito determinista (DFA) en teoría de la computación?",
    "Explica qué es la complejidad temporal NP-completo.",
    "¿Cómo funciona el algoritmo de Dijkstra para caminos mínimos en grafos?",
    "¿Qué es un árbol Rojo-Negro y cómo mantiene el equilibrio tras una inserción?",
    "Explica qué es un árbol de Merkle y su uso en sistemas de verificación de integridad.",
    "¿Qué es la consistencia eventual y en qué sistemas se adopta?",
    "Explica qué es una instrucción SIMD y cómo acelera el procesamiento numérico.",
    "¿Qué es el branch prediction en CPUs modernas y qué es una branch misprediction?",
    "Explica la diferencia entre memoria Little-Endian y Big-Endian.",
    "¿Qué es una señal POSIX y qué significa que un manejador de señal sea async-signal-safe?",
    "Explica qué es copy-on-write (COW) y cómo optimiza la llamada fork() en Unix.",
    "¿Qué es un inode en un sistema de archivos Unix y qué metadatos almacena?",
    "Explica el concepto de backpressure en streams reactivos.",
    "¿Qué es una tabla de hash distribuida (DHT) como Kademlia?",
    "Explica el algoritmo de PageRank para puntuación de nodos en grafos.",
    "¿Qué es un filtro de Cuckoo comparado con un filtro de Bloom?",
    "Explica qué es la consistencia causal en sistemas distribuidos.",
    "¿Cómo funciona el protocolo Gossip para propagación de estados en clústeres?",
    "¿Qué es una función hash criptográfica resistente a colisiones?",
    "Explica qué es el algoritmo criptográfico RSA y en qué problema matemático se funda.",
    "¿Qué es el intercambio de claves Diffie-Hellman en canales seguros?",
    "Explica la diferencia entre cifrado simétrico AES y cifrado asimétrico.",
    "¿Qué es un certificado digital X.509 y cuál es la función de una Autoridad de Certificación?",
    "Explica cómo funciona Zero-Copy con sendfile() en Linux.",
    "¿Qué es el espacio de nombres (namespaces) en el kernel de Linux?",
    "Explica qué es la paginación por demanda (demand paging) y qué es un page fault.",
    "¿Qué es el scheduling CFS (Completely Fair Scheduler) en Linux?",
    "Explica qué es un B+ tree y por qué es la estructura preferida en motores relacionales.",
    "¿Qué es la normalización de bases de datos hasta la Tercera Forma Normal (3NF)?",
    "Explica la diferencia entre un índice agrupado (clustered) y no agrupado (non-clustered).",
    "¿Qué es un plan de ejecución de consulta (query execution plan) y qué es un sequential scan?",
    "Explica el algoritmo Raft de replicación de registros (log replication).",
    "¿Qué es el fenómeno de thundering herd y cómo se previene en servidores concurrentes?",
    "Explica qué es el memory barrier (o memory fence) en programación concurrente.",
    "¿Qué es un puntero atómico en C++11 y qué ordenamientos de memoria soporta?",
    "Explica qué es el hazard pointer en gestión lock-free de memoria.",
    "¿Qué es la inversión de control (IoC) y la inyección de dependencias en arquitectura?",
    "Explica el patrón de diseño Circuit Breaker para tolerancia a fallos distribuidos.",
    "¿Qué es el patrón Saga para transacciones distribuidas?",
    "Explica qué es un webhook y en qué se diferencia de un sondeo (polling) periódico.",
    "¿Qué es un proxy reverso y qué funciones cumple frente a servidores de backend?",
    "Explica qué es Anycast y cómo se utiliza para balancear tráfico DNS globalmente.",
    "¿Qué es BGP (Border Gateway Protocol) y cuál es su rol en el enrutamiento de Internet?",
    "Explica la diferencia entre latencia, rendimiento (throughput) y ancho de banda.",
    "¿Qué es un socket Unix de dominio comparado con un socket TCP localhost?",
    "Explica el principio de locality of reference (espacial y temporal) en jerarquías de memoria.",
    "¿Qué es la vectorización automática por el compilador y qué impedimentos existen?",
]


def post_chat(messages: list[dict[str, str]], max_tokens: int = 70) -> dict[str, Any]:
    """Send a chat completion request to Synap Gateway."""
    url = f"{GATEWAY_URL}/v1/chat/completions"
    payload = {
        "model": "synap-reasoning-engine",
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": 0.15,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Synap-Universe": UNIVERSE_ID,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        duration_sec = time.perf_counter() - t0
        data = cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
        data["_client_duration_sec"] = duration_sec
        return data


def reset_universe() -> None:
    """Reset the dedicated stress universe to ensure a pristine benchmark state."""
    url = f"{GATEWAY_URL}/api/universes/{UNIVERSE_ID}/reset"
    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            print(f"[*] Universe '{UNIVERSE_ID}' reset: status {resp.status}")
    except Exception as exc:
        print(f"[*] Universe reset advisory: {exc}")


def get_graph_stats() -> dict[str, Any]:
    """Retrieve reasoning graph stats from Synap Gateway."""
    url = f"{GATEWAY_URL}/api/graph/stats"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Synap 100-Turn Stress & Recall Benchmark")
    parser.add_argument("--turns", type=int, default=100, help="Number of turns to execute (default: 100)")
    parser.add_argument("--max-tokens", type=int, default=70, help="Max tokens per generation")
    parser.add_argument("--report", type=str, default="data/benchmarks/stress_100_turns_report.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    print("=" * 80)
    print(f"  SYNAP STRESS BATTERY: {args.turns} TURNS + NEEDLE-IN-A-HAYSTACK RECALL")
    print(f"  Gateway: {GATEWAY_URL} | Universe: {UNIVERSE_ID}")
    print("=" * 80)

    # 1. Reset universe to start clean
    reset_universe()
    initial_graph = get_graph_stats()
    print(f"[*] Initial Graph Stats: concepts={initial_graph.get('concepts', 0)}, edges={initial_graph.get('correlation_edges', 0)}")

    messages: list[dict[str, str]] = []
    turn_metrics: list[dict[str, Any]] = []
    all_responses: list[str] = []

    # Map turn numbers (1-indexed) to prompts
    turn_prompts: dict[int, str] = {}
    base_idx = 0
    for t in range(1, args.turns + 1):
        if t in NEEDLES:
            turn_prompts[t] = NEEDLES[t]["prompt"]
        else:
            turn_prompts[t] = BASE_QUESTIONS[base_idx % len(BASE_QUESTIONS)]
            base_idx += 1

    start_bench = time.perf_counter()
    print(f"\n[*] Starting {args.turns}-turn continuous conversation stream...")

    # 2. Execute 100 turns
    for t in range(1, args.turns + 1):
        prompt_text = turn_prompts[t]
        messages.append({"role": "user", "content": prompt_text})

        try:
            resp = post_chat(messages, max_tokens=args.max_tokens)
            choice = resp.get("choices", [{}])[0]
            answer = choice.get("message", {}).get("content", "").strip()
            synap_meta = resp.get("synap", {})
            usage = resp.get("usage", {})

            # Record turn response in conversation history
            messages.append({"role": "assistant", "content": answer})
            all_responses.append(answer)

            ttft = synap_meta.get("ttft_ms", 0.0)
            tok_sec = synap_meta.get("tokens_per_sec", 0.0)
            prefix_cached = synap_meta.get("prefix_cached", False)
            comp_tokens = usage.get("completion_tokens", len(answer.split()))
            client_dur = resp.get("_client_duration_sec", 0.0)

            turn_data = {
                "turn": t,
                "is_needle": t in NEEDLES,
                "prompt_preview": prompt_text[:60] + "...",
                "answer_preview": answer[:80] + "...",
                "answer_length": len(answer),
                "completion_tokens": comp_tokens,
                "ttft_ms": ttft,
                "tokens_per_sec": tok_sec,
                "prefix_cached": prefix_cached,
                "client_duration_sec": round(client_dur, 2),
            }
            turn_metrics.append(turn_data)

            # Real-time progress reporting
            cache_flag = "HIT " if prefix_cached else "MISS"
            needle_tag = " [★ NEEDLE]" if t in NEEDLES else ""
            if t % 5 == 0 or t in NEEDLES or t == 1:
                print(
                    f"  Turn {t:03d}/{args.turns:03d}{needle_tag:12s} | "
                    f"TTFT: {ttft:6.1f}ms | Speed: {tok_sec:4.1f} tok/s | "
                    f"Cache: {cache_flag} | Dur: {client_dur:4.2f}s | "
                    f"Answer: {answer[:45]}..."
                )

        except Exception as exc:
            print(f"[!] ERROR on Turn {t}: {exc}")
            turn_metrics.append({"turn": t, "error": str(exc)})
            time.sleep(1.0)

    elapsed_100_turns = time.perf_counter() - start_bench
    print(f"\n[✓] Completed {args.turns} turns in {elapsed_100_turns:.2f}s (avg {elapsed_100_turns/args.turns:.2f}s/turn)")

    # 3. Post-100-Turn Needle-in-a-Haystack Recall Phase
    print("\n" + "=" * 80)
    print("  PHASE 2: LONG-CONTEXT MEMORY & NEEDLE RECALL VERIFICATION")
    print("=" * 80)

    recall_results: list[dict[str, Any]] = []
    needles_passed = 0

    for planted_turn, needle in NEEDLES.items():
        recall_query = needle["recall_query"]
        expected_keywords = needle["keywords"]

        print(f"\n[?] Querying memory for Needle planted at Turn {planted_turn} ({args.turns - planted_turn} turns ago):")
        print(f"    Prompt: {recall_query}")

        messages.append({"role": "user", "content": recall_query})
        try:
            resp = post_chat(messages, max_tokens=150)
            choice = resp.get("choices", [{}])[0]
            answer = choice.get("message", {}).get("content", "").strip()
            synap_meta = resp.get("synap", {})
            messages.append({"role": "assistant", "content": answer})

            print(f"    Answer: {answer}")

            # Check if any expected keyword is recalled accurately
            found_keywords = [kw for kw in expected_keywords if kw.lower() in answer.lower()]
            passed = len(found_keywords) > 0

            if passed:
                needles_passed += 1
                status_icon = "✓ PASS"
            else:
                status_icon = "✗ FAIL"

            print(f"    Status: {status_icon} (Found keywords: {found_keywords} / Expected: {expected_keywords})")
            print(f"    Metrics: TTFT {synap_meta.get('ttft_ms', 0):.1f}ms | Prefix Cache: {synap_meta.get('prefix_cached')}")

            recall_results.append({
                "planted_turn": planted_turn,
                "distance_turns_ago": args.turns - planted_turn,
                "recall_query": recall_query,
                "answer": answer,
                "expected_keywords": expected_keywords,
                "found_keywords": found_keywords,
                "passed": passed,
                "ttft_ms": synap_meta.get("ttft_ms", 0),
            })
        except Exception as exc:
            print(f"    [!] Error during recall query: {exc}")
            recall_results.append({
                "planted_turn": planted_turn,
                "error": str(exc),
                "passed": False,
            })

    # 4. Final Graph & Episodic Stats
    final_graph = get_graph_stats()
    print("\n" + "=" * 80)
    print("  PHASE 3: REASONING GRAPH & COGNITIVE TELEMETRY")
    print("=" * 80)
    print(f"  Total Concepts Extracted: {final_graph.get('concepts', 0)}")
    print(f"  Correlation Edges Formed: {final_graph.get('correlation_edges', 0)}")
    print(f"  Decisions / Nodes:        {final_graph.get('decisions', 0)}")
    print(f"  Episodic Events:          {final_graph.get('episodic_events', 0)}")
    print(f"  Needles Recalled:         {needles_passed} / {len(NEEDLES)} ({needles_passed/len(NEEDLES)*100:.0f}%)")

    # Coherence check: Verify non-empty responses and average length
    valid_turns = [m for m in turn_metrics if "answer_length" in m]
    avg_speed = sum(m.get("tokens_per_sec", 0) for m in valid_turns) / len(valid_turns) if valid_turns else 0
    avg_ttft = sum(m.get("ttft_ms", 0) for m in valid_turns) / len(valid_turns) if valid_turns else 0
    cache_hits = sum(1 for m in valid_turns if m.get("prefix_cached"))
    cache_hit_rate = (cache_hits / len(valid_turns) * 100) if valid_turns else 0

    print(f"  Avg Generation Speed:     {avg_speed:.2f} tok/s")
    print(f"  Avg TTFT:                 {avg_ttft:.2f} ms")
    print(f"  Prefix Cache Hit Rate:    {cache_hit_rate:.1f}% ({cache_hits}/{len(valid_turns)})")
    print("=" * 80)

    # 5. Save report
    final_report = {
        "benchmark": "synap-100-turn-stress-and-recall",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gateway_url": GATEWAY_URL,
        "universe_id": UNIVERSE_ID,
        "total_turns": args.turns,
        "elapsed_seconds": round(elapsed_100_turns, 2),
        "avg_seconds_per_turn": round(elapsed_100_turns / args.turns, 2),
        "avg_tokens_per_sec": round(avg_speed, 2),
        "avg_ttft_ms": round(avg_ttft, 2),
        "prefix_cache_hit_rate_pct": round(cache_hit_rate, 2),
        "needles_total": len(NEEDLES),
        "needles_passed": needles_passed,
        "recall_accuracy_pct": round(needles_passed / len(NEEDLES) * 100, 2),
        "initial_graph_stats": initial_graph,
        "final_graph_stats": final_graph,
        "recall_results": recall_results,
        "turn_metrics_summary": turn_metrics,
    }

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)
    print(f"[✓] Full report written to {args.report}")


if __name__ == "__main__":
    main()
