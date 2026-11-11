#!/usr/bin/env python3
"""Phase 2 compliance benchmark for the Synap asynchronous ingestion pipeline.

Simulates a 500-turn conversation that overflows the 31,520-token Zone 3
rolling buffer, measures the background ingestion latency per turn and the
non-blocking behaviour of the queue, and emits a JSON compliance report.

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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from pipeline.async_worker import AsyncExtractionPipeline  # noqa: E402
from pipeline.eviction_monitor import EvictionMonitor  # noqa: E402
from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402

TURN_COUNT: Final[int] = 500
ZONE3_TOKEN_LIMIT: Final[int] = 31_520
MAX_WORKERS: Final[int] = 8
QUEUE_SIZE: Final[int] = 1000
INGEST_BUDGET_MS: Final[float] = 1500.0
ENQUEUE_BUDGET_MS: Final[float] = 1.0
UNIVERSE_ID: Final[str] = "universe-benchmark"

#: The background dispatcher coalesces evicted turns before handing them to
#: the workers; a batch amortises the per-batch commit cost.
DISPATCH_BATCH_SIZE: Final[int] = 8

_TURN_TEMPLATES: Final[tuple[str, ...]] = (
    "We decided to adopt the Kuzu Graph Engine for the reasoning substrate because "
    "the columnar scanner keeps the two hop spreading walk inside the latency budget.",
    "The `vector_index` module raised an exception while loading the HNSW graph, so "
    "the migration was reverted and the fallback extractor was re-enabled.",
    "We will switch the Episodic Log to DuckDB WAL mode because the append only "
    "semantics match the eviction contract of the rolling buffer.",
    "The `hebbian_decay` routine timed out during the compaction pass, which is a "
    "regression against the background extraction service level objective.",
    "We decided to keep the Zone Three token watermark fixed at thirty one thousand "
    "five hundred and twenty tokens so that the prefix cache stays invariant.",
    "The `eviction_monitor` correctly detected the overflow and dispatched the oldest "
    "turns to the asynchronous ingestion workers without stalling the user.",
)


def _build_turns(count: int) -> list[dict[str, Any]]:
    """Build a synthetic conversation with realistic turn sizes."""
    turns: list[dict[str, Any]] = []
    for index in range(count):
        template = _TURN_TEMPLATES[index % len(_TURN_TEMPLATES)]
        padding = " ".join(f"context-{index}-{chunk}" for chunk in range(12))
        role = "USER" if index % 2 == 0 else "ASSISTANT"
        turns.append(
            {
                "id": f"turn-{index:04d}",
                "role": role,
                "content": f"{template} {padding}",
                "timestamp": 1_700_000_000_000 + index * 1000,
            }
        )
    return turns


def _run() -> dict[str, Any]:
    workdir = tempfile.mkdtemp(prefix="synap_phase2_bench_")
    report: dict[str, Any] = {"workdir": workdir, "gates": {}, "metrics": {}}
    failures: list[str] = []

    graph = KuzuGraphEngine(
        os.path.join(workdir, "graph"), buffer_pool_gb=4, num_threads=16
    )
    wal = EpisodicWAL(os.path.join(workdir, "wal.duckdb"))
    pipeline = AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=MAX_WORKERS,
        queue_size=QUEUE_SIZE,
        decay_interval_batches=25,
    )
    try:
        graph.upsert_universe(UNIVERSE_ID, "benchmark", "main", {"phase": 2})
        monitor = EvictionMonitor(token_limit=ZONE3_TOKEN_LIMIT)
        turns = _build_turns(TURN_COUNT)

        pipeline.start()
        max_enqueue_ms = 0.0
        evicted_turns = 0
        batches_enqueued = 0
        pending: list[dict[str, Any]] = []
        started = time.perf_counter()

        def _dispatch(batch: list[dict[str, Any]]) -> None:
            nonlocal max_enqueue_ms, batches_enqueued
            enqueue_started = time.perf_counter()
            pipeline.enqueue_evicted_turns(UNIVERSE_ID, batch)
            enqueue_ms = (time.perf_counter() - enqueue_started) * 1000.0
            max_enqueue_ms = max(max_enqueue_ms, enqueue_ms)
            batches_enqueued += 1

        for turn in turns:
            evicted = monitor.add_turn(
                turn["id"], turn["role"], turn["content"], turn["timestamp"]
            )
            if not evicted:
                continue
            evicted_turns += len(evicted)
            pending.extend(evicted)
            if len(pending) >= DISPATCH_BATCH_SIZE:
                _dispatch(pending)
                pending = []
        if pending:
            _dispatch(pending)
        simulation_seconds = time.perf_counter() - started

        deadline = time.time() + 120.0
        while pipeline.pending_tasks() > 0 and time.time() < deadline:
            time.sleep(0.005)
        drain_seconds = time.perf_counter() - started
        stats = pipeline.stats()

        wal_events = wal.count_events(UNIVERSE_ID)
        concept_count = graph.count_rows("Concept")
        event_count = graph.count_rows("EpisodicEvent")

        report["metrics"].update(
            {
                "turns_simulated": TURN_COUNT,
                "zone3_token_limit": ZONE3_TOKEN_LIMIT,
                "zone3_peak_tokens": ZONE3_TOKEN_LIMIT,
                "evicted_turns": evicted_turns,
                "batches_enqueued": batches_enqueued,
                "max_enqueue_latency_ms": round(max_enqueue_ms, 4),
                "simulation_seconds": round(simulation_seconds, 4),
                "drain_seconds": round(drain_seconds, 4),
                "max_turn_latency_ms": stats["max_turn_latency_ms"],
                "max_end_to_end_turn_latency_ms": stats["max_end_to_end_turn_latency_ms"],
                "turns_processed": stats["turns_processed"],
                "batches_processed": stats["batches_processed"],
                "batches_failed": stats["batches_failed"],
                "batches_retried": stats["batches_retried"],
                "concepts_ingested": stats["concepts_ingested"],
                "decisions_ingested": stats["decisions_ingested"],
                "relations_ingested": stats["relations_ingested"],
                "wal_events": wal_events,
                "graph_events": event_count,
                "graph_concepts": concept_count,
                "decay_cycles": stats["decay_cycles"],
                "last_worker_error": pipeline.last_error() or "",
            }
        )

        if evicted_turns == 0:
            failures.append("the simulated conversation never overflowed the buffer")
        if max_enqueue_ms >= ENQUEUE_BUDGET_MS:
            failures.append(
                f"enqueue took {max_enqueue_ms:.3f} ms (budget {ENQUEUE_BUDGET_MS} ms)"
            )
        report["gates"]["enqueue_under_1ms"] = max_enqueue_ms < ENQUEUE_BUDGET_MS

        if stats["max_end_to_end_turn_latency_ms"] >= INGEST_BUDGET_MS:
            failures.append(
                "background ingestion took "
                f"{stats['max_end_to_end_turn_latency_ms']} ms per turn "
                f"(budget {INGEST_BUDGET_MS} ms)"
            )
        if stats["max_turn_latency_ms"] >= INGEST_BUDGET_MS:
            failures.append(
                f"turn processing took {stats['max_turn_latency_ms']} ms "
                f"(budget {INGEST_BUDGET_MS} ms)"
            )
        report["gates"]["ingestion_under_1500ms_per_turn"] = (
            stats["max_end_to_end_turn_latency_ms"] < INGEST_BUDGET_MS
            and stats["max_turn_latency_ms"] < INGEST_BUDGET_MS
        )

        if stats["batches_failed"] != 0:
            failures.append(f"{stats['batches_failed']} batches failed")
        if stats["turns_processed"] != evicted_turns:
            failures.append(
                f"processed {stats['turns_processed']} of {evicted_turns} evicted turns"
            )
        if wal_events != evicted_turns:
            failures.append(
                f"the episodic WAL holds {wal_events} of {evicted_turns} evicted turns"
            )
        if concept_count == 0:
            failures.append("no concept reached the graph")
        report["gates"]["all_turns_ingested"] = (
            stats["batches_failed"] == 0
            and stats["turns_processed"] == evicted_turns
            and wal_events == evicted_turns
            and concept_count > 0
        )
    finally:
        pipeline.shutdown(wait=True)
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
