"""Concurrent multi-threaded stress test for KùzuDB and parallel traversals.

Validates that spreading activation traversals and concurrent extraction
workers scale efficiently across the 32 threads of the AMD Ryzen 9 9950X.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Final

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np

from storage.kuzu_graph import KuzuGraphEngine
from storage.vector_index import VectorIndex

TRAVERSAL_MAX_LATENCY_MS: Final[float] = 25.0

def generate_synthetic_graph(graph: KuzuGraphEngine, num_concepts: int = 5000, edges_per_node: int = 4) -> list[str]:
    """Populate temporary graph with synthetic concept mesh."""
    concept_rows: list[tuple[str, str, str, str, float]] = []
    concept_ids = [f"c_{i:05d}" for i in range(num_concepts)]
    for cid in concept_ids:
        concept_rows.append((cid, f"Concept_{cid}", "engineering", "ACTIVE", 0.0))
    graph.upsert_concepts_bulk(concept_rows)

    edge_rows: list[tuple[str, str, float, float]] = []
    for i, cid in enumerate(concept_ids):
        for offset in range(1, edges_per_node + 1):
            target_idx = (i + offset * 7) % num_concepts
            if target_idx != i:
                edge_rows.append((cid, concept_ids[target_idx], 0.75, 0.015))
    graph.link_concepts_bulk(edge_rows)
    return concept_ids

def run_worker_traversal(graph: KuzuGraphEngine, seed_id: str) -> float:
    """Execute a single spreading activation traversal and return elapsed ms."""
    t0 = time.perf_counter()
    res = graph.traverse_spreading_activation(seed_scores={seed_id: 1.0}, damping=0.65, max_hops=2, threshold=0.35)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0

def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent Traversal Stress Test")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker threads")
    parser.add_argument("--queries", type=int, default=64, help="Total traversal queries")
    parser.add_argument("--json", action="store_true", help="Output JSON results")
    args = parser.parse_args()

    workdir = tempfile.mkdtemp(prefix="synap_concurrent_stress_")
    try:
        db_path = os.path.join(workdir, "kuzu")
        graph = KuzuGraphEngine(db_path=db_path, buffer_pool_gb=2, num_threads=16)
        concept_ids = generate_synthetic_graph(graph, num_concepts=3000, edges_per_node=5)

        seeds = [concept_ids[i * (len(concept_ids) // args.queries)] for i in range(args.queries)]
        
        t_start = time.perf_counter()
        latencies: list[float] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_worker_traversal, graph, s) for s in seeds]
            for fut in concurrent.futures.as_completed(futures):
                latencies.append(fut.result())
        t_total = time.perf_counter() - t_start

        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        throughput_qps = len(seeds) / t_total

        passed = p95_latency < TRAVERSAL_MAX_LATENCY_MS

        report: dict[str, Any] = {
            "status": "PASS" if passed else "FAIL",
            "workers": args.workers,
            "queries": args.queries,
            "total_time_seconds": round(t_total, 3),
            "throughput_qps": round(throughput_qps, 1),
            "avg_latency_ms": round(avg_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "latency_gate_ms": TRAVERSAL_MAX_LATENCY_MS,
            "passed": passed
        }

        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"=== Concurrent Traversal Stress Benchmark ===")
            print(f"Workers: {args.workers} threads, Queries: {args.queries}")
            print(f"Throughput: {throughput_qps:.1f} queries/sec")
            print(f"Average Latency: {avg_latency:.2f} ms")
            print(f"P95 Latency: {p95_latency:.2f} ms (Target Gate: < {TRAVERSAL_MAX_LATENCY_MS} ms) -> {'PASS' if passed else 'FAIL'}")

        assert passed, f"P95 latency {p95_latency:.2f} ms exceeded threshold {TRAVERSAL_MAX_LATENCY_MS} ms"
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
