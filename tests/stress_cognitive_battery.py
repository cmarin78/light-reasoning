"""Stress test battery for Synap: Deep-context eviction, graph recall across turns, and latency profiling."""

import os
import sys
import time
import json
import asyncio
from typing import Any

from cli.chat_session import ChatSession
from storage.kuzu_graph import KuzuGraphEngine
from storage.episodic_log import EpisodicWAL
from storage.vector_index import VectorIndex

STRESS_DB = "./data/stress_test_graph"
STRESS_WAL = "./data/stress_test_wal.duckdb"


async def run_deep_context_stress_test(num_turns: int = 35) -> dict[str, Any]:
    """Run an intensive multi-turn conversation that forces eviction and needle-in-a-haystack graph retrieval."""
    print(f"\n[1/3] Initialising stress session with clean storage at {STRESS_DB}...")
    if os.path.exists(STRESS_WAL):
        try:
            os.remove(STRESS_WAL)
        except Exception:
            pass

    session = ChatSession(
        universe_id="univ-stress",
        db_path=STRESS_DB,
        wal_path=STRESS_WAL,
        offline_simulation=True,  # Fast deterministic simulation for pure architecture & graph stress
    )
    # Configure tight token limit to aggressively force dozens of background evictions
    session.eviction.token_limit = 400
    session.monitor_for("univ-stress").token_limit = 400

    metrics_log: list[dict[str, Any]] = []
    
    # 1. Plant an early cognitive needle at Turn 1
    needle_concept = "Proyecto_Apolo_DeepSeek_Synap_2026"
    needle_fact = f"El nombre clave del reactor cuántico es {needle_concept} y requiere sincronización sin cerrojos globales."
    print(f"[2/3] Simulating {num_turns} conversational turns with background graph eviction...")
    
    start_turn = time.perf_counter()
    async for _ in session.send_message(f"Hola, registra esto con urgencia: {needle_fact}"):
        pass
    first_turn_ms = (time.perf_counter() - start_turn) * 1000.0
    print(f"  -> Turn 00 (Needle planted): {first_turn_ms:.2f} ms")

    # 2. Flood conversation with filler turns to trigger buffer fills and background evictions
    topics = [
        "Optimizacion de matrices en C++ con AVX-512 y registros vectoriales",
        "Diseno de microservicios con gRPC y buffers de protocolo en Go",
        "Arquitectura de red con BGP Anycast y balanceo de carga L4",
        "Estructura de datos LSM-tree comparada con B-Trees en motores de almacenamiento",
        "Gestion de memoria en Rust con ownership, lifetimes y tipos fantasma",
        "Estrategias de compactacion de base de datos relacional y WAL streaming",
        "Modelado de grafos dirigidos aciclicos para orquestacion de pipelines ETL",
        "Aislamiento de transacciones Serializable Snapshot Isolation en PostgreSQL",
        "Protocolo Raft para consenso distribuido y eleccion de lideres con timeouts aleatorios",
        "Optimizacion de kernels CUDA para multiplicacion de matrices en FP16 y BF16"
    ]

    for turn_idx in range(1, num_turns):
        topic = topics[turn_idx % len(topics)]
        prompt = f"Explica en detalle los principios tecnicos de {topic}. Turno de prueba {turn_idx}."
        t0 = time.perf_counter()
        prep = session.prepare_turn(prompt, "univ-stress")
        async for _ in session.stream_prepared(prep):
            pass
        t_total = (time.perf_counter() - t0) * 1000.0
        metrics_log.append({
            "turn": turn_idx,
            "fast_path_ms": prep.fast_path_ms,
            "retrieval_ms": prep.retrieval_ms,
            "activation_ms": prep.activation_ms,
            "transfer_ms": prep.transfer_ms,
            "context_ms": prep.context_ms,
            "total_turn_ms": t_total,
            "buffer_turns": len(session.eviction.get_active_buffer()),
            "zone_tokens": prep.zone_counts.get("total_tokens", 0),
        })
        if turn_idx % 10 == 0:
            print(f"  -> Turn {turn_idx:02d}: fast_path={prep.fast_path_ms:.2f}ms, buffer={len(session.eviction.get_active_buffer())} turns, total={t_total:.2f}ms")

    # Allow background ingestion pipeline to drain
    print("[3/3] Draining background ingestion pipeline into KuzuDB & USearch...")
    while session.pipeline.pending_tasks() > 0:
        time.sleep(0.05)
    drained = session.pipeline.stats().get("batches_processed", 0)
    print(f"  -> Drained {drained} evicted batches into reasoning graph.")

    # 3. Test needle recall: Ask about the needle planted in Turn 1
    recall_query = f"Cual era el nombre clave del reactor cuantico mencionado al inicio?"
    t_recall = time.perf_counter()
    prep_recall = session.prepare_turn(recall_query, "univ-stress")
    recall_latency_ms = (time.perf_counter() - t_recall) * 1000.0
    
    # Check if needle concept or related nodes appear in seed_scores or activated nodes
    activated_nodes = [item["node_id"] for item in prep_recall.activated]
    seed_nodes = list(prep_recall.seed_scores.keys())

    stats = session.get_session_stats()
    session.close()

    return {
        "num_turns": num_turns,
        "drained_batches": drained,
        "graph_stats": stats,
        "first_turn_ms": first_turn_ms,
        "recall_fast_path_ms": prep_recall.fast_path_ms,
        "recall_latency_ms": recall_latency_ms,
        "avg_fast_path_ms": sum(m["fast_path_ms"] for m in metrics_log) / len(metrics_log),
        "max_fast_path_ms": max(m["fast_path_ms"] for m in metrics_log),
        "seed_nodes_found": seed_nodes,
        "activated_nodes_found": activated_nodes,
        "metrics_sample": metrics_log[-5:],
    }


if __name__ == "__main__":
    result = asyncio.run(run_deep_context_stress_test(35))
    print("\n" + "=" * 60)
    print("STRESS TEST REPORT & BOTTLENECK PROFILE")
    print("=" * 60)
    print(f"Total Turns Simulated: {result['num_turns']}")
    print(f"Average Fast Path Latency: {result['avg_fast_path_ms']:.2f} ms")
    print(f"Max Fast Path Latency: {result['max_fast_path_ms']:.2f} ms (Budget: 50.0 ms)")
    print(f"Recall Fast Path Latency: {result['recall_fast_path_ms']:.2f} ms")
    print(f"Graph Entities Ingested: {result['graph_stats']['concepts']} concepts, {result['graph_stats']['decisions']} decisions, {result['graph_stats']['episodic_events']} events")
    print(f"Indexed Concepts in USearch: {result['graph_stats']['indexed_concepts']}")
    print("=" * 60)
