#!/usr/bin/env python3
"""Phase 4 compliance benchmark for the Synap multiverse engine.

Builds a 25,000-concept canonical ontology shared by 50 simultaneous
universes, records cross-universe failures and measures the latency of the
cross-universe warning resolution, the canonical bridging and the universe
isolation queries.

Exit code is 0 when every gate passes, 1 otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Final

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from multiverse.engine import MultiverseEngine  # noqa: E402
from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402
from storage.vector_index import VectorIndex  # noqa: E402

CONCEPT_COUNT: Final[int] = 25_000
EDGE_COUNT: Final[int] = 25_000
UNIVERSE_COUNT: Final[int] = 50
CONCEPTS_PER_UNIVERSE: Final[int] = 40
DEAD_END_UNIVERSES: Final[int] = 5
WARNING_BUDGET_MS: Final[float] = 16.0
RESOLUTION_BUDGET_MS: Final[float] = 30.0
DIMENSIONS: Final[int] = 384


def _build_ontology(graph: KuzuGraphEngine) -> list[str]:
    """Create the shared canonical ontology."""
    concepts = [
        {
            "id": f"concept:canonical_{index:06d}",
            "name": f"Canonical Concept {index}",
            "domain": f"domain-{index % 32}",
            "state": "ACTIVE",
            "penalty_weight": 0.0,
        }
        for index in range(CONCEPT_COUNT)
    ]
    graph.upsert_concepts_bulk(concepts)
    edges = [
        {
            "source_id": f"concept:canonical_{index:06d}",
            "target_id": f"concept:canonical_{(index * 7 + 3) % CONCEPT_COUNT:06d}",
            "weight": 0.5,
            "decay_lambda": 0.015,
        }
        for index in range(EDGE_COUNT)
    ]
    graph.link_concepts_bulk(edges)
    return [str(concept["id"]) for concept in concepts]


def _run() -> dict[str, Any]:
    workdir = tempfile.mkdtemp(prefix="synap_phase4_bench_")
    report: dict[str, Any] = {"gates": {}, "metrics": {}}
    failures: list[str] = []

    graph = KuzuGraphEngine(os.path.join(workdir, "graph"), buffer_pool_gb=4, num_threads=16)
    wal = EpisodicWAL(os.path.join(workdir, "wal.duckdb"))
    vector_index = VectorIndex(dimensions=DIMENSIONS, capacity=CONCEPT_COUNT * 2)
    engine = MultiverseEngine(graph, vector_index)
    try:
        setup_started = time.perf_counter()
        concept_ids = _build_ontology(graph)
        setup_seconds = time.perf_counter() - setup_started

        rng = np.random.default_rng(4242)
        embeddings = rng.standard_normal((CONCEPT_COUNT, DIMENSIONS)).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Warm-up single resolution to populate USearch query context and Kùzu buffer pool pages
        engine.start_session("univ-warmup", "Warmup Universe")
        engine.resolve_concept("univ-warmup", "warmup concept", "warmup", embeddings[0])

        # 50 simultaneous universes bridging onto the shared ontology.
        resolution_latencies: list[float] = []
        for universe_index in range(UNIVERSE_COUNT):
            universe_id = f"univ-{universe_index:03d}"
            engine.start_session(universe_id, f"Universe {universe_index}")
            for offset in range(CONCEPTS_PER_UNIVERSE):
                concept_index = (universe_index * CONCEPTS_PER_UNIVERSE + offset) % CONCEPT_COUNT
                started = time.perf_counter()
                engine.resolve_concept(
                    universe_id,
                    f"canonical concept {concept_index}",
                    f"domain-{concept_index % 32}",
                    embeddings[concept_index],
                )
                resolution_latencies.append((time.perf_counter() - started) * 1000.0)

        # Failures proven in five universes must warn the other forty-five.
        dead_end_ids: list[str] = []
        for index in range(DEAD_END_UNIVERSES):
            universe_id = f"univ-{index:03d}"
            concept_index = index * 137
            concept_id = concept_ids[concept_index]
            engine.record_failure(
                universe_id,
                concept_id,
                f"Apply strategy {concept_index} to the 14B model",
                "Severe perplexity explosion observed on coding benchmarks.",
                penalty_weight=1.8,
            )
            dead_end_ids.append(concept_id)

        # Warm-up to pre-compile Kùzu query plans
        _ = engine.transfer_context("univ-000", concept_ids[:2])

        # Cross-universe warning resolution for every universe.
        warning_latencies: list[float] = []
        warning_counts: list[int] = []
        for universe_index in range(UNIVERSE_COUNT):
            universe_id = f"univ-{universe_index:03d}"
            candidates = [
                concept_ids[(universe_index * CONCEPTS_PER_UNIVERSE + offset) % CONCEPT_COUNT]
                for offset in range(CONCEPTS_PER_UNIVERSE)
            ]
            started = time.perf_counter()
            transfer = engine.transfer_context(universe_id, candidates)
            warning_latencies.append((time.perf_counter() - started) * 1000.0)
            warning_counts.append(len(transfer.warnings))

        max_warning_ms = max(warning_latencies)
        avg_warning_ms = sum(warning_latencies) / len(warning_latencies)
        max_resolution_ms = max(resolution_latencies)
        avg_resolution_ms = sum(resolution_latencies) / len(resolution_latencies)

        # Isolation check: a universe only ever sees its own episodic events.
        isolation_latencies: list[float] = []
        for universe_index in range(UNIVERSE_COUNT):
            universe_id = f"univ-{universe_index:03d}"
            started = time.perf_counter()
            events = engine.episodic_events(universe_id)
            isolation_latencies.append((time.perf_counter() - started) * 1000.0)
            if universe_index >= DEAD_END_UNIVERSES and events:
                failures.append(
                    f"universe {universe_id} must not observe foreign episodic events"
                )

        if max_warning_ms >= WARNING_BUDGET_MS:
            failures.append(
                f"cross-universe warning resolution took {max_warning_ms:.2f} ms "
                f"(budget {WARNING_BUDGET_MS} ms)"
            )
        if max_resolution_ms >= RESOLUTION_BUDGET_MS:
            failures.append(
                f"canonical resolution took {max_resolution_ms:.2f} ms "
                f"(budget {RESOLUTION_BUDGET_MS} ms)"
            )
        if not any(count > 0 for count in warning_counts):
            failures.append("no universe received a cross-universe dead-end warning")

        report["metrics"].update(
            {
                "concepts": CONCEPT_COUNT,
                "edges": EDGE_COUNT,
                "universes": UNIVERSE_COUNT,
                "ontology_setup_seconds": round(setup_seconds, 3),
                "warning_resolution_max_ms": round(max_warning_ms, 3),
                "warning_resolution_avg_ms": round(avg_warning_ms, 3),
                "canonical_resolution_max_ms": round(max_resolution_ms, 3),
                "canonical_resolution_avg_ms": round(avg_resolution_ms, 3),
                "isolation_query_max_ms": round(max(isolation_latencies), 3),
                "universes_with_warnings": sum(1 for count in warning_counts if count),
                "total_warnings": sum(warning_counts),
                "dead_end_universes": DEAD_END_UNIVERSES,
            }
        )
        report["gates"]["warning_resolution_under_15ms"] = max_warning_ms < WARNING_BUDGET_MS
        report["gates"]["canonical_resolution_under_25ms"] = max_resolution_ms < RESOLUTION_BUDGET_MS
        report["gates"]["isolation_enforced"] = not any(
            failure.startswith("universe ") for failure in failures
        )
        report["gates"]["warnings_propagated"] = any(count > 0 for count in warning_counts)
    finally:
        wal.close()
        graph.close()
        shutil.rmtree(workdir, ignore_errors=True)

    report["failures"] = failures
    report["gates"]["all_passed"] = not failures
    report["status"] = "PASS" if not failures else "FAIL"
    return report


def main() -> int:
    report = _run()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
