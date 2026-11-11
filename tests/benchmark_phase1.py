#!/usr/bin/env python3
"""Phase 1 compliance benchmark for the Synap storage substrate.

Exercises the three embedded engines (``KuzuGraphEngine``, ``VectorIndex``,
``EpisodicWAL``) against the Phase 1 gates:

1. Bulk ingest of 10,000 concepts and 25,000 correlation edges in < 2.0 s.
2. Two-hop spreading activation latency < 20 ms.
3. ``FAILED_DEAD_END`` concepts are suppressed from the activated frontier.
4. HNSW vector search + save/load round-trip.
5. Append-only episodic WAL with SHA256 content hashes.

The script prints a JSON compliance report on stdout and exits non-zero when
a gate fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Final

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import (  # noqa: E402
    STATE_ACTIVE,
    STATE_FAILED_DEAD_END,
    STATE_HYPOTHESIS,
    KuzuGraphEngine,
)
from storage.vector_index import VectorIndex  # noqa: E402

CONCEPT_COUNT: Final[int] = 10_000
EDGE_COUNT: Final[int] = 25_000
INSERT_BUDGET_SECONDS: Final[float] = 2.0
TRAVERSAL_BUDGET_MS: Final[float] = 20.0
VECTOR_DIMENSIONS: Final[int] = 384
VECTOR_COUNT: Final[int] = 2_000
BUFFER_POOL_GB: Final[int] = int(os.environ.get("AGY_BUFFER_POOL_GB", "4"))
NUM_THREADS: Final[int] = int(os.environ.get("AGY_NUM_THREADS", "16"))


def _build_concepts(count: int) -> list[dict[str, Any]]:
    """Synthetic concept rows; every 500th concept is a penalised dead end."""
    rows: list[dict[str, Any]] = []
    for index in range(count):
        is_dead_end = index % 500 == 0
        rows.append(
            {
                "id": f"c{index:05d}",
                "name": f"concept-{index}",
                "domain": f"domain-{index % 32}",
                "state": STATE_FAILED_DEAD_END if is_dead_end else STATE_HYPOTHESIS,
                "penalty_weight": 1.0 if is_dead_end else 0.0,
            }
        )
    return rows


def _build_edges(count: int, concepts: int) -> list[dict[str, Any]]:
    """Deterministic, duplicate-free correlation edges."""
    rows: list[dict[str, Any]] = []
    for index in range(count):
        source = index % concepts
        target = (index * 7919 + 13 + (index // concepts) * 97) % concepts
        if source == target:
            target = (target + 1) % concepts
        rows.append(
            {
                "source_id": f"c{source:05d}",
                "target_id": f"c{target:05d}",
                "weight": 0.5,
                "decay_lambda": 0.015,
            }
        )
    return rows


def _run() -> dict[str, Any]:
    workdir = tempfile.mkdtemp(prefix="synap_phase1_")
    report: dict[str, Any] = {
        "workdir": workdir,
        "gates": {},
        "metrics": {},
    }
    failures: list[str] = []

    graph: KuzuGraphEngine | None = None
    wal: EpisodicWAL | None = None
    try:
        # ------------------------------------------------------------------
        # Engine construction
        # ------------------------------------------------------------------
        graph = KuzuGraphEngine(
            db_path=os.path.join(workdir, "kuzu_reasoning_graph"),
            buffer_pool_gb=BUFFER_POOL_GB,
            num_threads=NUM_THREADS,
        )
        wal = EpisodicWAL(os.path.join(workdir, "episodic_wal.duckdb"))
        index = VectorIndex(dimensions=VECTOR_DIMENSIONS, capacity=VECTOR_COUNT * 2)
        report["metrics"]["buffer_pool_gb"] = BUFFER_POOL_GB
        report["metrics"]["num_threads"] = NUM_THREADS

        # ------------------------------------------------------------------
        # Gate 1: bulk ingest throughput
        # ------------------------------------------------------------------
        concept_rows = _build_concepts(CONCEPT_COUNT)
        edge_rows = _build_edges(EDGE_COUNT, CONCEPT_COUNT)

        started = time.perf_counter()
        graph.upsert_concepts_bulk(concept_rows)
        concepts_elapsed = time.perf_counter() - started

        started = time.perf_counter()
        graph.link_concepts_bulk(edge_rows)
        edges_elapsed = time.perf_counter() - started

        insert_seconds = concepts_elapsed + edges_elapsed
        node_count = graph.count_rows("Concept")
        rel_count = graph.count_rows("CORRELATES_WITH")
        report["metrics"]["concept_upsert_seconds"] = round(concepts_elapsed, 4)
        report["metrics"]["edge_upsert_seconds"] = round(edges_elapsed, 4)
        report["metrics"]["bulk_insert_seconds"] = round(insert_seconds, 4)
        report["metrics"]["concept_count"] = node_count
        report["metrics"]["edge_count"] = rel_count

        if node_count != CONCEPT_COUNT:
            failures.append(f"expected {CONCEPT_COUNT} concepts, found {node_count}")
        if rel_count != EDGE_COUNT:
            failures.append(f"expected {EDGE_COUNT} edges, found {rel_count}")
        if insert_seconds >= INSERT_BUDGET_SECONDS:
            failures.append(
                f"bulk insert took {insert_seconds:.3f}s (budget {INSERT_BUDGET_SECONDS}s)"
            )
        report["gates"]["bulk_insert_under_2s"] = insert_seconds < INSERT_BUDGET_SECONDS

        # ------------------------------------------------------------------
        # Gate 2: two-hop spreading activation latency
        # ------------------------------------------------------------------
        seed_scores = {f"c{index:05d}": 1.0 for index in (1, 137, 4096)}
        started = time.perf_counter()
        activated = graph.traverse_spreading_activation(seed_scores, max_hops=2)
        traversal_ms = (time.perf_counter() - started) * 1000.0
        report["metrics"]["traversal_latency_ms"] = round(traversal_ms, 3)
        report["metrics"]["activated_nodes"] = len(activated)
        if traversal_ms >= TRAVERSAL_BUDGET_MS:
            failures.append(
                f"traversal took {traversal_ms:.3f}ms (budget {TRAVERSAL_BUDGET_MS}ms)"
            )
        report["gates"]["traversal_under_20ms"] = traversal_ms < TRAVERSAL_BUDGET_MS

        # ------------------------------------------------------------------
        # Gate 3: dead-end suppression
        # ------------------------------------------------------------------
        dead_end_rows = [
            {
                "id": "de_source",
                "name": "seed",
                "domain": "verification",
                "state": STATE_ACTIVE,
                "penalty_weight": 0.0,
            },
            {
                "id": "de_failed",
                "name": "dead-end",
                "domain": "verification",
                "state": STATE_FAILED_DEAD_END,
                "penalty_weight": 1.0,
            },
            {
                "id": "de_downstream",
                "name": "downstream-of-dead-end",
                "domain": "verification",
                "state": STATE_HYPOTHESIS,
                "penalty_weight": 0.0,
            },
            {
                "id": "de_healthy",
                "name": "healthy-sibling",
                "domain": "verification",
                "state": STATE_HYPOTHESIS,
                "penalty_weight": 0.0,
            },
        ]
        graph.upsert_concepts_bulk(dead_end_rows)
        graph.link_concepts_bulk(
            [
                {"source_id": "de_source", "target_id": "de_failed", "weight": 0.9},
                {"source_id": "de_failed", "target_id": "de_downstream", "weight": 0.9},
                {"source_id": "de_source", "target_id": "de_healthy", "weight": 0.9},
            ]
        )
        dead_end_results = graph.traverse_spreading_activation({"de_source": 1.0}, max_hops=2)
        activated_ids = {str(item["node_id"]) for item in dead_end_results}
        report["metrics"]["dead_end_activated_ids"] = sorted(activated_ids)
        dead_end_suppressed = "de_failed" not in activated_ids
        downstream_suppressed = "de_downstream" not in activated_ids
        healthy_activated = "de_healthy" in activated_ids
        if not dead_end_suppressed:
            failures.append("FAILED_DEAD_END concept appeared in the activated frontier")
        if not downstream_suppressed:
            failures.append("concept reachable only through a dead end was activated")
        if not healthy_activated:
            failures.append("healthy sibling was not activated")
        report["gates"]["dead_end_suppressed"] = dead_end_suppressed and downstream_suppressed
        report["gates"]["healthy_sibling_activated"] = healthy_activated

        # ------------------------------------------------------------------
        # Gate 4: HNSW vector index
        # ------------------------------------------------------------------
        rng = np.random.default_rng(20261111)
        vectors = rng.standard_normal((VECTOR_COUNT, VECTOR_DIMENSIONS)).astype(np.float32)
        started = time.perf_counter()
        index.add_batch([(f"c{i:05d}", vectors[i]) for i in range(VECTOR_COUNT)])
        index_build_seconds = time.perf_counter() - started
        search_started = time.perf_counter()
        hits = index.search(vectors[0], top_k=10)
        search_ms = (time.perf_counter() - search_started) * 1000.0
        report["metrics"]["vector_build_seconds"] = round(index_build_seconds, 4)
        report["metrics"]["vector_search_ms"] = round(search_ms, 4)
        report["metrics"]["vector_top_hit"] = hits[0][0] if hits else None
        if not hits or hits[0][0] != "c00000":
            failures.append("vector search did not return the query vector as top hit")
        if hits and abs(hits[0][1] - 1.0) > 1e-3:
            failures.append(f"self-similarity was {hits[0][1]:.4f}, expected 1.0")
        if len(hits) != 10:
            failures.append(f"expected 10 vector hits, got {len(hits)}")
        index_path = os.path.join(workdir, "vectors.usearch")
        index.save(index_path)
        reloaded = VectorIndex(dimensions=VECTOR_DIMENSIONS, capacity=VECTOR_COUNT * 2)
        reloaded.load(index_path)
        reloaded_hits = reloaded.search(vectors[0], top_k=5)
        if not reloaded_hits or reloaded_hits[0][0] != "c00000":
            failures.append("vector index save/load round-trip lost the top hit")
        report["gates"]["vector_index_roundtrip"] = bool(reloaded_hits)

        # ------------------------------------------------------------------
        # Gate 5: episodic WAL
        # ------------------------------------------------------------------
        expected_hash = ""
        for index_no in range(100):
            content = f"turn-{index_no} content"
            expected_hash = wal.append_event(
                f"evt-{index_no:04d}", "universe-bench", index_no, "USER", content
            )
        turns = wal.fetch_turns("universe-bench", limit=10)
        wal_ok = (
            len(turns) == 10
            and [turn["turn_index"] for turn in turns] == list(range(90, 100))
            and turns[-1]["content"] == "turn-99 content"
        )
        digest = hashlib.sha256("turn-99 content".encode("utf-8")).hexdigest()
        if expected_hash != digest:
            failures.append("episodic WAL returned an incorrect SHA256 content hash")
        if not wal_ok:
            failures.append("episodic WAL fetch_turns returned unexpected rows")
        report["metrics"]["wal_events"] = wal.count_events("universe-bench")
        report["gates"]["episodic_wal"] = wal_ok and expected_hash == digest
    finally:
        if wal is not None:
            wal.close()
        if graph is not None:
            graph.close()
        shutil.rmtree(workdir, ignore_errors=True)

    report["gates"]["all_passed"] = not failures
    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    return report


def main() -> int:
    report = _run()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
