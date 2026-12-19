#!/usr/bin/env python3
"""Unit tests for the Synap Phase 2 asynchronous extraction pipeline.

Run with ``python tests/test_phase2_pipeline.py`` (no test runner required).
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, cast

import duckdb
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import core.session as session_module  # noqa: E402
from core.session import ChatSession, LocalHashEmbedder, build_temporal_anchor  # noqa: E402
from pipeline.async_worker import AsyncExtractionPipeline  # noqa: E402
from pipeline.eviction_monitor import EvictionMonitor, HeuristicTokenCounter  # noqa: E402
from pipeline.hebbian_decay import HebbianDecayEngine, updated_weight  # noqa: E402
from pipeline.triple_extractor import (  # noqa: E402
    ExtractionValidationError,
    TripleExtractor,
)
from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import STATE_FAILED_DEAD_END, KuzuGraphEngine  # noqa: E402
from storage.ports import GraphStore  # noqa: E402
from storage.vector_index import VectorIndex  # noqa: E402

_FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface both in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


def check_raises(callable_: Callable[[], Any], message: str) -> None:
    try:
        callable_()
    except Exception:
        return
    _FAILURES.append(message)


# ----------------------------------------------------------------------
# Eviction monitor
# ----------------------------------------------------------------------
def test_eviction_monitor() -> None:
    counter = HeuristicTokenCounter()
    check(counter.count("") == 0, "empty text must cost zero tokens")
    check(counter.count("hello world") >= 2, "two words must cost at least two tokens")
    check(
        counter.count("hello world") == counter.count("hello world"),
        "token counting must be deterministic",
    )
    check(
        counter.count("a much longer sentence with many more words in it")
        > counter.count("a much longer sentence"),
        "longer text must cost more tokens",
    )

    monitor = EvictionMonitor(token_limit=100)
    evicted = monitor.add_turn("t1", "USER", "alpha " * 10, 1)
    check(evicted == [], "no turn may be evicted below the watermark")
    check(monitor.current_token_count() > 0, "token counter must track the buffer")
    check(len(monitor.get_active_buffer()) == 1, "the active buffer must hold the turn")

    evicted = monitor.add_turn("t2", "ASSISTANT", "beta " * 10, 2)
    check(evicted == [], "no turn may be evicted below the watermark")
    buffer = monitor.get_active_buffer()
    check(
        [turn["id"] for turn in buffer] == ["t1", "t2"],
        "the active buffer must preserve insertion order",
    )
    check(
        monitor.current_token_count() == sum(int(turn["tokens"]) for turn in buffer),
        "current_token_count must match the sum of the buffered turns",
    )

    evicted = monitor.add_turn("t3", "USER", "gamma " * 60, 3)
    check(len(evicted) >= 1, "overflowing the watermark must evict the oldest turns")
    check(evicted[0]["id"] == "t1", "eviction must be FIFO")
    check(
        set(evicted[0]) >= {"id", "role", "content", "tokens"},
        "evicted turns must expose id, role, content and tokens",
    )
    check(
        monitor.current_token_count() <= 120,
        "the buffer must fall back below the watermark after eviction",
    )
    remaining = [turn["id"] for turn in monitor.get_active_buffer()]
    check("t1" not in remaining, "the evicted turn must leave the buffer")

    oversized = EvictionMonitor(token_limit=10)
    evicted = oversized.add_turn("huge", "USER", "word " * 500, 1)
    check(len(evicted) == 1, "an oversized turn must be evicted immediately")
    check(oversized.current_token_count() == 0, "the buffer must be empty after eviction")
    check(oversized.evicted_turns == 1, "the eviction counter must be maintained")

    check_raises(
        lambda: EvictionMonitor(token_limit=0),
        "a non-positive token limit must be rejected",
    )


# ----------------------------------------------------------------------
# Triple extraction contract
# ----------------------------------------------------------------------
def test_triple_extractor() -> None:
    extractor = TripleExtractor()

    valid_payload: dict[str, Any] = {
        "task_id": "task-1",
        "concepts": [
            {
                "id": "KV Cache Quantization",
                "name": "KV Cache Quantization",
                "domain": "inference",
                "state": "HYPOTHESIS",
                "penalty_weight": 0.0,
            }
        ],
        "decisions": [
            {
                "id": "Adopt DuckDB WAL",
                "summary": "Adopt DuckDB WAL",
                "rationale": "embedded and append-only",
                "state": "COMMITTED",
            }
        ],
        "relations": [
            {
                "source_id": "KV Cache Quantization",
                "target_id": "Adopt DuckDB WAL",
                "relation_type": "CORRELATES_WITH",
                "weight": 0.7,
            }
        ],
    }
    parsed = extractor.parse_and_validate(valid_payload)
    check(parsed["task_id"] == "task-1", "task_id must be preserved")
    check(
        parsed["concepts"][0]["id"] == "kv_cache_quantization",
        "concept ids must be normalised to snake_case",
    )
    check(
        parsed["decisions"][0]["id"] == "adopt_duckdb_wal",
        "decision ids must be normalised to snake_case",
    )
    check(
        parsed["relations"][0]["source_id"] == "kv_cache_quantization",
        "relation endpoints must be normalised to snake_case",
    )
    check(
        parsed["concepts"][0]["penalty_weight"] == 0.0,
        "penalty weights must be preserved",
    )

    duplicate: dict[str, Any] = dict(valid_payload)
    duplicate["concepts"] = [valid_payload["concepts"][0], valid_payload["concepts"][0]]
    parsed = extractor.parse_and_validate(duplicate)
    check(len(parsed["concepts"]) == 1, "duplicate concepts must collapse")

    for missing in ("task_id", "concepts", "decisions", "relations"):
        broken = {key: value for key, value in valid_payload.items() if key != missing}
        check_raises(
            partial(extractor.parse_and_validate, broken),
            f"a payload without '{missing}' must be rejected",
        )

    bad_state: dict[str, Any] = {
        **valid_payload,
        "concepts": [{**valid_payload["concepts"][0], "state": "SUPERSEDED"}],
    }
    check_raises(
        lambda: extractor.parse_and_validate(bad_state),
        "an unknown concept state must be rejected",
    )

    bad_penalty: dict[str, Any] = {
        **valid_payload,
        "concepts": [{**valid_payload["concepts"][0], "penalty_weight": 4.0}],
    }
    check_raises(
        lambda: extractor.parse_and_validate(bad_penalty),
        "a penalty weight outside [0, 2] must be rejected",
    )

    bad_relation_type: dict[str, Any] = {
        **valid_payload,
        "relations": [{**valid_payload["relations"][0], "relation_type": "MENTIONS"}],
    }
    check_raises(
        lambda: extractor.parse_and_validate(bad_relation_type),
        "an unknown relation type must be rejected",
    )

    bad_weight: dict[str, Any] = {
        **valid_payload,
        "relations": [{**valid_payload["relations"][0], "weight": 1.5}],
    }
    check_raises(
        lambda: extractor.parse_and_validate(bad_weight),
        "a relation weight outside [0, 1] must be rejected",
    )

    bad_decision_state: dict[str, Any] = {
        **valid_payload,
        "decisions": [{**valid_payload["decisions"][0], "state": "MAYBE"}],
    }
    check_raises(
        lambda: extractor.parse_and_validate(bad_decision_state),
        "an unknown decision state must be rejected",
    )

    prompt = extractor.build_extraction_prompt(
        [{"id": "t1", "role": "USER", "content": "we decided to adopt duckdb", "timestamp": 1}],
        "universe-7",
    )
    check("MiniMaxTripleExtractionResponse" in prompt, "the prompt must carry the schema")
    check("universe-7" in prompt, "the prompt must carry the universe id")
    check("duckdb" in prompt, "the prompt must embed the evicted turns")
    check("FAILED_DEAD_END" in prompt, "the prompt must document the state enum")

    text = (
        "We decided to adopt DuckDB for the episodic WAL. "
        "The `kuzu_graph` module raised an exception during the migration, "
        "so we reverted the change."
    )
    heuristic = extractor.heuristic_extract(text, "universe-1")
    check(heuristic["task_id"] == extractor.heuristic_extract(text, "universe-1")["task_id"],
          "heuristic extraction must be deterministic")
    heuristic_states = {concept["state"] for concept in heuristic["concepts"]}
    check(
        STATE_FAILED_DEAD_END in heuristic_states,
        "the heuristic extractor must flag failure sentences as dead ends",
    )
    check(
        any(concept["id"] == "kuzu_graph" for concept in heuristic["concepts"]),
        "the heuristic extractor must capture backticked identifiers",
    )
    check(len(heuristic["decisions"]) >= 1, "the heuristic extractor must detect decisions")
    check(
        any(decision["state"] == "REJECTED" for decision in heuristic["decisions"]),
        "a reverted decision must be extracted as REJECTED",
    )
    validated = extractor.parse_and_validate(heuristic)
    check(
        validated["task_id"] == heuristic["task_id"],
        "heuristic output must satisfy the contract",
    )


# ----------------------------------------------------------------------
# Hebbian decay
# ----------------------------------------------------------------------
def test_hebbian_decay(graph: KuzuGraphEngine) -> None:
    expected = 0.5 * math.exp(-0.015 * 1.0) + 0.12 * math.log(1.0 + 1)
    computed = updated_weight(
        weight=0.5, decay_lambda=0.015, co_occurrences=1, delta_hours=1.0, alpha=0.12
    )
    check(
        abs(computed - expected) < 1e-12,
        "the synaptic weight law must follow the architectural formula",
    )
    check(
        updated_weight(0.5, 0.015, 1, 0.0, 0.12) > updated_weight(0.5, 0.015, 1, 10.0, 0.12),
        "older synapses must decay further",
    )
    check(
        updated_weight(0.5, 0.015, 1, 10.0, 0.12, reinforced=False)
        < updated_weight(0.5, 0.015, 1, 10.0, 0.12),
        "the Hebbian bonus must only be granted on co-activation",
    )

    graph.upsert_universe("u-decay", "decay", "main", {})
    graph.upsert_concepts_bulk(
        [
            {"id": "h_src", "name": "src", "domain": "t", "state": "HYPOTHESIS"},
            {"id": "h_dst", "name": "dst", "domain": "t", "state": "HYPOTHESIS"},
            {"id": "h_doomed", "name": "doomed", "domain": "t", "state": "HYPOTHESIS"},
        ]
    )
    graph.link_universe_contains_bulk("u-decay", "Concept", ["h_src", "h_dst", "h_doomed"])
    graph.link_concepts_bulk(
        [
            {"source_id": "h_src", "target_id": "h_dst", "weight": 0.5},
            {"source_id": "h_src", "target_id": "h_doomed", "weight": 0.005},
        ]
    )
    now = int(time.time() * 1000)
    old = now - 10 * 3_600_000
    graph.update_correlation_weights(
        [
            {
                "source_id": "h_src",
                "target_id": "h_dst",
                "weight": 0.5,
                "last_co_activation": old,
            },
            {
                "source_id": "h_src",
                "target_id": "h_doomed",
                "weight": 0.005,
                "last_co_activation": old,
            },
        ]
    )

    engine = HebbianDecayEngine(graph, default_lambda=0.015, alpha=0.12, prune_threshold=0.01)
    summary = engine.decay_cycle("u-decay", now)
    check(summary["updated_edges"] == 1, "only the surviving edge may be updated")
    check(summary["pruned_edges"] == 1, "the collapsed edge must be pruned")

    edges = {
        (edge["source_id"], edge["target_id"]): edge
        for edge in graph.fetch_correlation_edges("u-decay")
    }
    check(("h_src", "h_doomed") not in edges, "the pruned edge must be deleted")
    surviving = edges[("h_src", "h_dst")]
    expected_weight = 0.5 * math.exp(-0.015 * 10.0)
    check(
        abs(float(surviving["weight"]) - expected_weight) < 1e-9,
        "a dormant synapse must decay by the architectural formula",
    )
    check(
        0.01 <= float(surviving["weight"]) <= 1.0,
        "weights must stay inside [0.01, 1.0]",
    )
    check(
        int(surviving["last_co_activation"]) == now,
        "the decay cycle must refresh the co-activation anchor",
    )
    check(engine.stats()["cycles_run"] == 1, "the cycle counter must be maintained")

    # A co-activation between cycles must grant the Hebbian bonus.
    graph.link_concepts_bulk([{"source_id": "h_src", "target_id": "h_dst", "weight": 0.5}])
    engine.decay_cycle("u-decay", now + 1000)
    edges_after = {
        (edge["source_id"], edge["target_id"]): edge
        for edge in graph.fetch_correlation_edges("u-decay")
    }
    reinforced_weight = float(edges_after[("h_src", "h_dst")]["weight"])
    check(
        reinforced_weight > float(surviving["weight"]),
        "a co-activated synapse must be reinforced",
    )
    check(
        reinforced_weight <= 1.0,
        "reinforced weights must stay bounded by 1.0",
    )


def _seed_correlation_pair(
    graph: KuzuGraphEngine,
    universe_id: str,
    source_id: str,
    target_id: str,
    weight: float = 0.5,
) -> None:
    """Create a universe holding one ``CORRELATES_WITH`` edge."""
    graph.upsert_universe(universe_id, universe_id, "main", {})
    graph.upsert_concepts_bulk(
        [
            {"id": source_id, "name": source_id, "domain": "t", "state": "HYPOTHESIS"},
            {"id": target_id, "name": target_id, "domain": "t", "state": "HYPOTHESIS"},
        ]
    )
    graph.link_universe_contains_bulk(universe_id, "Concept", [source_id, target_id])
    graph.link_concepts_bulk(
        [{"source_id": source_id, "target_id": target_id, "weight": weight}]
    )


def _correlation_weight(
    graph: KuzuGraphEngine, universe_id: str, source_id: str, target_id: str
) -> float:
    edges = {
        (str(edge["source_id"]), str(edge["target_id"])): edge
        for edge in graph.fetch_correlation_edges(universe_id)
    }
    return float(edges[(source_id, target_id)]["weight"])


def test_hebbian_baseline_is_per_universe(graph: KuzuGraphEngine) -> None:
    """An interleaved cycle in another universe must not clobber the baseline."""
    _seed_correlation_pair(graph, "u-alpha", "a_src", "a_dst")
    _seed_correlation_pair(graph, "u-beta", "b_src", "b_dst")
    engine = HebbianDecayEngine(graph)
    now = int(time.time() * 1000)

    engine.decay_cycle("u-alpha", now)
    engine.decay_cycle("u-beta", now)

    # Co-activate the alpha pair after the beta cycle replaced the (old global)
    # baseline.
    graph.link_concepts_bulk([{"source_id": "a_src", "target_id": "a_dst"}])
    before = _correlation_weight(graph, "u-alpha", "a_src", "a_dst")
    engine.decay_cycle("u-alpha", now + 1000)
    after = _correlation_weight(graph, "u-alpha", "a_src", "a_dst")

    check(
        after > before,
        "the alpha pair must still earn the Hebbian bonus after a beta cycle",
    )


def test_hebbian_baseline_survives_engine_restart(graph: KuzuGraphEngine) -> None:
    """A fresh engine (no in-memory state) must reload the saved baseline."""
    _seed_correlation_pair(graph, "u-restart", "r_src", "r_dst")
    now = int(time.time() * 1000)

    first = HebbianDecayEngine(graph)
    first.decay_cycle("u-restart", now)
    graph.link_concepts_bulk([{"source_id": "r_src", "target_id": "r_dst"}])
    before = _correlation_weight(graph, "u-restart", "r_src", "r_dst")

    second = HebbianDecayEngine(graph)
    second.decay_cycle("u-restart", now + 1000)
    after = _correlation_weight(graph, "u-restart", "r_src", "r_dst")

    check(
        after > before,
        "a restarted engine must reload the baseline and reinforce the pair",
    )


def test_hebbian_baseline_roundtrip_is_deterministic(graph: KuzuGraphEngine) -> None:
    """The stored document is stable regardless of the mapping's order."""
    graph.upsert_universe("u-roundtrip", "roundtrip", "main", {})
    graph.save_hebbian_baseline("u-roundtrip", {("b", "c"): 2, ("a", "b"): 1})
    first = str(
        graph._fetch(
            "MATCH (u:Universe {id: $universe_id}) RETURN u.hebbian_baseline",
            {"universe_id": "u-roundtrip"},
        )[0][0]
    )
    graph.save_hebbian_baseline("u-roundtrip", {("a", "b"): 1, ("b", "c"): 2})
    second = str(
        graph._fetch(
            "MATCH (u:Universe {id: $universe_id}) RETURN u.hebbian_baseline",
            {"universe_id": "u-roundtrip"},
        )[0][0]
    )
    check(first == second, "the baseline document must be byte-stable")
    check(
        graph.load_hebbian_baseline("u-roundtrip") == {("a", "b"): 1, ("b", "c"): 2},
        "the baseline must round-trip through the graph",
    )


def test_hebbian_baseline_corruption_starts_fresh(graph: KuzuGraphEngine) -> None:
    """A corrupt persisted baseline is ignored instead of failing the cycle."""
    _seed_correlation_pair(graph, "u-corrupt", "c_src", "c_dst")
    now = int(time.time() * 1000)
    engine = HebbianDecayEngine(graph)
    engine.decay_cycle("u-corrupt", now)

    graph._execute(
        "MATCH (u:Universe {id: $universe_id}) SET u.hebbian_baseline = $payload",
        {"universe_id": "u-corrupt", "payload": "{not valid json"},
    )

    restarted = HebbianDecayEngine(graph)
    summary = restarted.decay_cycle("u-corrupt", now + 1000)
    check(
        summary["updated_edges"] == 1,
        "a corrupt baseline must not stop the decay cycle",
    )


# ----------------------------------------------------------------------
# Async pipeline
# ----------------------------------------------------------------------
def test_async_pipeline(graph: KuzuGraphEngine, wal: EpisodicWAL) -> None:
    graph.upsert_universe("u-pipe", "pipeline", "main", {})
    pipeline = AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=4,
        queue_size=64,
        decay_interval_batches=1000,
    )
    pipeline.start()
    try:
        turns = [
            {
                "id": "turn-1",
                "role": "USER",
                "content": "We decided to adopt DuckDB. The `wal_module` raised an exception.",
                "timestamp": 1,
            },
            {
                "id": "turn-2",
                "role": "ASSISTANT",
                "content": "Acknowledged, the Wal Module is now the source of truth.",
                "timestamp": 2,
            },
        ]
        pipeline.enqueue_evicted_turns("u-pipe", turns)
        check(
            pipeline.stats()["batches_enqueued"] == 1,
            "the batch must be handed to the pipeline",
        )

        deadline = time.time() + 30.0
        while pipeline.pending_tasks() > 0 and time.time() < deadline:
            time.sleep(0.01)
        check(pipeline.pending_tasks() == 0, "the queue must drain")

        stats = pipeline.stats()
        check(stats["batches_processed"] == 1, "the batch must be processed")
        check(stats["turns_processed"] == 2, "both turns must be counted")
        check(stats["events_ingested"] == 2, "both events must be ingested")
        check(stats["concepts_ingested"] >= 1, "concepts must be ingested")
        check(stats["batches_failed"] == 0, "no batch may fail")

        stored = wal.fetch_turns("u-pipe", limit=10)
        check(len(stored) == 2, "the raw turns must be written to the WAL")
        check(
            stored[0]["content"] == turns[0]["content"],
            "the WAL must store the verbatim turn content",
        )

        concept_ids = graph.fetch_ids("Concept")
        check(len(concept_ids) >= 1, "extracted concepts must reach the graph")
        event_ids = graph.fetch_ids("EpisodicEvent", universe_id="u-pipe")
        check(len(event_ids) == 2, "episodic events must reach the graph")
        decision_ids = graph.fetch_ids("Decision", universe_id="u-pipe")
        check(len(decision_ids) >= 1, "extracted decisions must reach the graph")

        # An invalid worker payload must be rejected without killing the worker.
        pipeline.enqueue_evicted_turns(
            "u-pipe",
            [{"id": "turn-3", "role": "USER", "content": "x", "timestamp": 3}],
            raw_payload={"task_id": "bad", "concepts": "not-a-list", "decisions": [], "relations": []},
        )
        deadline = time.time() + 30.0
        while pipeline.pending_tasks() > 0 and time.time() < deadline:
            time.sleep(0.01)
        stats = pipeline.stats()
        check(stats["batches_failed"] == 1, "an invalid payload must be counted as a failure")
        check(
            stats["batches_processed"] == 1,
            "an invalid payload must not be counted as processed",
        )

        pipeline.enqueue_evicted_turns(
            "u-pipe",
            [{"id": "turn-4", "role": "USER", "content": "still alive", "timestamp": 4}],
        )
        deadline = time.time() + 30.0
        while pipeline.pending_tasks() > 0 and time.time() < deadline:
            time.sleep(0.01)
        check(
            pipeline.stats()["batches_processed"] == 2,
            "the worker pool must survive an invalid payload",
        )
    finally:
        pipeline.shutdown(wait=True)
    check(pipeline.pending_tasks() == 0, "no task may remain after shutdown")


def test_enqueue_does_not_wait_for_a_worker(graph: KuzuGraphEngine, wal: EpisodicWAL) -> None:
    """Enqueueing must hand the batch over without processing it inline.

    The pipeline is deliberately not started: no worker can ever consume the
    batch, so a blocking enqueue would never return.  The call returning and
    the batch sitting in the queue is the property, measured as work, not as a
    stopwatch.
    """
    pipeline = AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=1,
        decay_interval_batches=1000,
    )
    try:
        pipeline.enqueue_evicted_turns("u-pipe", _TWO_TURNS)
        check(pipeline.pending_tasks() >= 1, "the batch must wait in the queue")
        check(
            pipeline.stats()["batches_processed"] == 0,
            "enqueueing must not process the batch inline",
        )
    finally:
        pipeline.shutdown(wait=True)


class _FailingDecisionGraph:
    """Graph proxy that fails one write to exercise the batch rollback."""

    def __init__(self, inner: KuzuGraphEngine) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def upsert_decision(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected graph failure")


_TWO_TURNS = [
    {
        "id": "turn-1",
        "role": "USER",
        "content": "We decided to adopt DuckDB. The `wal_module` raised an exception.",
        "timestamp": 1,
    },
    {
        "id": "turn-2",
        "role": "ASSISTANT",
        "content": "Acknowledged, the Wal Module is now the source of truth.",
        "timestamp": 2,
    },
]


def _drain(pipeline: AsyncExtractionPipeline) -> None:
    deadline = time.time() + 30.0
    while pipeline.pending_tasks() > 0 and time.time() < deadline:
        time.sleep(0.01)


def test_async_pipeline_indexes_ingested_concepts(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    graph.upsert_universe("u-vec", "vector", "main", {})
    index = VectorIndex(dimensions=4, capacity=100)
    pipeline = AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=1,
        decay_interval_batches=1000,
        audit_interval_batches=1000,
        vector_index=index,
        embed=lambda _text: np.ones(4, dtype=np.float32) / 2.0,
    )
    pipeline.start()
    try:
        pipeline.enqueue_evicted_turns("u-vec", _TWO_TURNS)
        _drain(pipeline)
        check(pipeline.stats()["batches_processed"] == 1, "the batch must be processed")
    finally:
        pipeline.shutdown(wait=True)
    check(len(index) >= 1, "ingested concepts must reach the vector index")


def test_async_pipeline_rolls_back_a_partial_batch(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    graph.upsert_universe("u-rollback", "rollback", "main", {})
    pipeline = AsyncExtractionPipeline(
        cast(GraphStore, _FailingDecisionGraph(graph)),
        wal,
        max_workers=1,
        decay_interval_batches=1000,
        audit_interval_batches=1000,
    )
    pipeline.start()
    try:
        pipeline.enqueue_evicted_turns("u-rollback", _TWO_TURNS)
        _drain(pipeline)
        check(
            pipeline.stats()["batches_failed"] == 1,
            "the injected failure must be counted",
        )
    finally:
        pipeline.shutdown(wait=True)

    check(
        graph.fetch_ids("Concept") == [],
        "a failed batch must leave no concepts behind",
    )
    check(
        graph.fetch_ids("EpisodicEvent", universe_id="u-rollback") == [],
        "a failed batch must leave no events behind",
    )
    check(
        len(wal.fetch_turns("u-rollback", limit=10)) == 2,
        "the WAL must keep the raw turns for the idempotent retry",
    )


def test_pipeline_queue_overflow(graph: KuzuGraphEngine, wal: EpisodicWAL) -> None:
    pipeline = AsyncExtractionPipeline(graph, wal, max_workers=1, queue_size=2)
    for index in range(10):
        pipeline.enqueue_evicted_turns(
            "u-overflow",
            [{"id": f"turn-{index}", "role": "USER", "content": "x", "timestamp": index}],
        )
    stats = pipeline.stats()
    check(stats["batches_enqueued"] == 10, "every batch must be accounted for")
    check(stats["batches_dropped"] >= 1, "a saturated queue must shed the oldest batch")
    pipeline.shutdown(wait=True)


def _run_checks(checks: "list[Callable[[], None]]") -> None:
    """Run the checks, collecting the failures for the script-mode summary."""
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(str(error))


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="synap_phase2_tests_")
    graph = KuzuGraphEngine(os.path.join(workdir, "graph"), buffer_pool_gb=1, num_threads=4)
    wal = EpisodicWAL(os.path.join(workdir, "wal.duckdb"))
    try:
        _run_checks(
            [
                test_eviction_monitor,
                test_triple_extractor,
                lambda: test_hebbian_decay(graph),
                lambda: test_async_pipeline(graph, wal),
                lambda: test_async_pipeline_indexes_ingested_concepts(graph, wal),
                lambda: test_async_pipeline_rolls_back_a_partial_batch(graph, wal),
                lambda: test_pipeline_queue_overflow(graph, wal),
            ]
        )
    finally:
        wal.close()
        graph.close()
        shutil.rmtree(workdir, ignore_errors=True)

    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all phase 2 pipeline checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def test_hebbian_weight_law_clamps_and_gates_the_bonus() -> None:
    """Regression: the elapsed time and the co-occurrence count are clamped.

    Mutation testing of ``updated_weight`` generated these inputs; each one
    distinguishes a one-token defect in the clamping or in the Hebbian gate.
    """
    # A negative delta behaves exactly like no elapsed time.
    check(
        updated_weight(0.5, 0.015, 1, -5.0, 0.12)
        == updated_weight(0.5, 0.015, 1, 0.0, 0.12),
        "a negative elapsed time must be clamped to zero",
    )
    # Without co-activation the result is pure exponential decay.
    check(
        abs(
            updated_weight(0.8, 0.02, 5, 4.0, 0.1, reinforced=False)
            - 0.8 * math.exp(-0.02 * 4.0)
        )
        < 1e-12,
        "without reinforcement the weight must be pure decay, whatever N is",
    )
    # A negative co-occurrence count is clamped at zero before the logarithm.
    check(
        updated_weight(0.5, 0.015, -3, 1.0, 0.12)
        == updated_weight(0.5, 0.015, 0, 1.0, 0.12),
        "a negative co-occurrence count must be clamped to zero",
    )


# ----------------------------------------------------------------------
# Fast-path budget (P2.3)
# ----------------------------------------------------------------------
_FAST_PATH_STAGE_LIMITS = (
    "FAST_PATH_RETRIEVAL_LIMIT_MS",
    "FAST_PATH_ACTIVATION_LIMIT_MS",
    "FAST_PATH_TRANSFER_LIMIT_MS",
    "FAST_PATH_CONTEXT_LIMIT_MS",
)


def _budget_session(tmp_path: Path, name: str) -> ChatSession:
    """Build an offline session whose fast path needs no live stack."""
    return ChatSession(
        universe_id=f"u-{name}",
        db_path=str(tmp_path / f"kuzu_{name}"),
        wal_path=str(tmp_path / f"wal_{name}.duckdb"),
        offline_simulation=True,
        embedder=LocalHashEmbedder(),
    )


def _unbounded_stage_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise every per-stage limit so only the forced stage can be recorded."""
    for name in _FAST_PATH_STAGE_LIMITS:
        monkeypatch.setattr(session_module, name, float("inf"))


def test_prepare_turn_degrades_optional_enrichments_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spent fast-path budget skips the optional enrichments but keeps a prompt."""
    _unbounded_stage_limits(monkeypatch)
    called: list[str] = []

    def _record(name: str) -> Callable[..., list[dict[str, Any]]]:
        def stub(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            called.append(name)
            return []

        return stub

    with _budget_session(tmp_path, "over-budget") as session:
        def _slow_rerank(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            time.sleep(session_module.FAST_PATH_DEGRADE_MS / 1000.0 + 0.02)
            return []

        monkeypatch.setattr(session.retrieval, "rerank_turns", _slow_rerank)
        monkeypatch.setattr(session, "_hydrate_evicted_wal_snippets", _record("wal"))
        monkeypatch.setattr(session, "_hydrate_epoch_summaries", _record("epoch"))
        monkeypatch.setattr(session.procedural, "retrieve_heuristics", _record("heuristics"))
        monkeypatch.setattr(session.procedural, "retrieve_experiences", _record("experiences"))

        prepared = session.prepare_turn("hello over budget")

    assert prepared.prompt, "the context assembly must always produce a usable prompt"
    assert prepared.procedural_heuristics == []
    assert prepared.procedural_experiences == []
    assert called == ["wal"], (
        "a spent budget narrows the evicted-turn recovery to one snippet but "
        "never skips it; the other enrichments are skipped"
    )
    assert prepared.degraded_stages == (
        "wal_hydration",
        "epoch_hydration",
        "procedural_recall",
    )


def test_prepare_turn_keeps_enrichments_within_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Within the budget the enrichments still run and reach the prepared turn."""
    _unbounded_stage_limits(monkeypatch)
    wal_node = {
        "id": "wal_turn_1",
        "name": "[Evicted WAL Turn 1 · USER] sentinel",
        "domain": "episodic_wal",
        "state": "VERBATIM_WAL",
        "score": 0.9,
        "hops": 1,
    }
    heuristics = [{"id": "recipe_1", "name": "Recipe", "reward": 1.0}]

    with _budget_session(tmp_path, "within-budget") as session:
        monkeypatch.setattr(
            session, "_hydrate_evicted_wal_snippets", lambda *_a, **_k: [dict(wal_node)]
        )
        monkeypatch.setattr(session, "_hydrate_epoch_summaries", lambda *_a, **_k: [])
        monkeypatch.setattr(
            session.procedural, "retrieve_heuristics", lambda *_a, **_k: list(heuristics)
        )
        monkeypatch.setattr(session.procedural, "retrieve_experiences", lambda *_a, **_k: [])

        prepared = session.prepare_turn("hello within budget")

    assert prepared.degraded_stages == ()
    assert prepared.procedural_heuristics == heuristics
    assert any(node.get("id") == "wal_turn_1" for node in prepared.activated)
    assert prepared.prompt


def test_prepare_turn_records_a_stage_over_its_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage over its own limit is recorded without dropping the prompt."""
    _unbounded_stage_limits(monkeypatch)
    monkeypatch.setattr(session_module, "FAST_PATH_ACTIVATION_LIMIT_MS", 0.0)

    with _budget_session(tmp_path, "stage-limit") as session:
        prepared = session.prepare_turn("hello stage limit")

    assert "activation" in prepared.degraded_stages
    assert prepared.prompt


class _CountingEmbedder(LocalHashEmbedder):
    """Deterministic embedder that records every text it is asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def embed(self, text: str) -> np.ndarray:
        self.calls.append(text)
        return super().embed(text)


def test_fast_path_embeds_the_question_once(tmp_path: Path) -> None:
    """Semantic retrieval and procedural recall share one query embedding.

    The embedder is deterministic, so embedding the same question again in a
    later stage of the same turn only burns CPU (the ONNX encoder is one of
    the slowest stages of the fast path). The temporal anchor is machine
    metadata, not part of the question: procedural recall must receive the
    same stripped text as the semantic retrieval, so the second stage is a
    cache hit instead of a second forward pass.
    """
    embedder = _CountingEmbedder()
    with ChatSession(
        universe_id="u-embed-once",
        db_path=str(tmp_path / "kuzu_embed_once"),
        wal_path=str(tmp_path / "wal_embed_once.duckdb"),
        offline_simulation=True,
        embedder=embedder,
    ) as session:
        # One indexed heuristic makes the procedural recall embed the question.
        session.procedural.store_heuristic(
            {
                "trigger": "hola mundo",
                "lesson": "saluda al usuario",
                "avoid": "",
                "action": "responder",
            },
            universe_id="u-embed-once",
        )
        embedder.calls.clear()
        session.prepare_turn(f"{build_temporal_anchor()}\nhola mundo")

    assert embedder.calls == ["hola mundo"], (
        "the question must reach the embedder once, stripped of the temporal "
        f"anchor; got {embedder.calls}"
    )


class _RecordingCrossEncoder:
    """Cross-encoder stand-in that records the batches it is asked to score."""

    is_cross_encoder = True

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def score(self, query: str, documents: Any) -> list[float]:
        batch = list(documents)
        self.batches.append(batch)
        return [float(len(document)) for document in batch]


def test_cross_encoder_batches_by_length(tmp_path: Path) -> None:
    """A long document must not pad every short one of the same batch.

    Cross-encoder logits are independent per (query, document) pair, but a
    batch pads every document to the longest one, so the attention work is
    the batch size times the worst length. Sorting by length and scoring in
    small batches keeps the padded work proportional to the real lengths
    without changing any score.
    """
    with _budget_session(tmp_path, "bucketed-rerank") as session:
        reranker = _RecordingCrossEncoder()
        session.retrieval.reranker = reranker  # type: ignore[assignment]
        documents = ["a" * 10, "b" * 2, "c" * 100, "d" * 3, "e" * 4]

        scores = session.retrieval.score_documents("query", documents)

    assert scores == [10.0, 2.0, 100.0, 3.0, 4.0], (
        "scores must stay aligned with the input order"
    )
    assert sorted(doc for batch in reranker.batches for doc in batch) == sorted(documents)
    assert all(len(batch) <= 4 for batch in reranker.batches)
    assert [max(len(doc) for doc in batch) for batch in reranker.batches] == [10, 100], (
        "the 100-token outlier must be scored alone, not padding four short documents"
    )


def test_rerank_concepts_uses_the_length_bucketed_scorer(tmp_path: Path) -> None:
    """The concept rerank goes through the batched scorer, not one giant batch."""
    with _budget_session(tmp_path, "bucketed-concepts") as session:
        reranker = _RecordingCrossEncoder()
        session.retrieval.reranker = reranker  # type: ignore[assignment]
        session.retrieval.lexical_guard = False
        candidates = [(f"concept_{index}", 1.0 - index * 0.01) for index in range(6)]

        ranked = session.retrieval.rerank_concepts("query", candidates)

    assert sorted(key for key, _ in ranked) == sorted(key for key, _ in candidates)
    assert len(reranker.batches) > 1, "six documents must be split into length buckets"


def test_wal_hydration_batches_by_length(tmp_path: Path) -> None:
    """Evicted-turn recovery scores its snippets through the batched scorer."""
    with _budget_session(tmp_path, "bucketed-wal") as session:
        universe = "u-bucketed-wal"
        for index, length in enumerate((20, 40, 80, 160, 320)):
            session.wal.append_event(
                f"{universe}:turn-{index:04d}",
                universe,
                index,
                "ASSISTANT",
                f"query terms unique{index} " + "x" * length,
            )
        reranker = _RecordingCrossEncoder()
        session.retrieval.reranker = reranker  # type: ignore[assignment]

        hydrated = session._hydrate_evicted_wal_snippets(
            universe, "query terms", [], [], max_snippets=3
        )

    assert hydrated, "the matching evicted turns must be recovered"
    assert len(reranker.batches) > 1, "the snippets must be split into length buckets"
    assert all(len(batch) <= 4 for batch in reranker.batches)


# ----------------------------------------------------------------------
# Cross-universe dead-end transfer through the fast path
# ----------------------------------------------------------------------
def test_temporal_anchor_never_hides_a_cross_universe_dead_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching question warns about another universe's dead end.

    The gateway prefixes every turn with its temporal anchor. That metadata is
    grounding for the prompt, not part of the question: if it reaches the
    semantic retrieval and the cross-encoder it dilutes the query until the
    dead-end seed is pruned, and the cross-universe warning silently vanishes.
    """
    with _budget_session(tmp_path, "anchor-dead-end") as session:
        session.multiverse.start_session("u-origin", "Origin")
        session.graph.upsert_concept(
            "global_database_lock",
            "Sincronizacion con lock global en base de datos",
            "failure",
            "FAILED_DEAD_END",
            2.0,
        )
        session.multiverse.record_failure(
            "u-origin",
            "global_database_lock",
            "Prohibited dead-end: global database lock",
            "Provoca contencion catastrofica de hilos y serializacion forzada.",
            penalty_weight=2.0,
        )
        session.retrieval.reindex_concepts()

        plain = "Quiero implementar sincronizacion con lock global en la base de datos"
        anchored = f"{build_temporal_anchor()}\n{plain}"

        seen: list[str] = []
        original_rerank = session.retrieval.rerank_concepts

        def _spy(
            query: str,
            candidates: list[tuple[str, float]],
            subqueries: tuple[str, ...] = (),
        ) -> list[tuple[str, float]]:
            seen.append(query)
            return original_rerank(query, candidates, subqueries=subqueries)

        monkeypatch.setattr(session.retrieval, "rerank_concepts", _spy)

        prepared = session.prepare_turn(anchored)

    assert seen == [plain], "the temporal anchor must not reach the semantic reranker"
    warned = {str(w.get("concept_id")): w for w in prepared.warnings}
    assert "global_database_lock" in warned, (
        f"expected the cross-universe dead-end warning, got {prepared.warnings}"
    )
    assert float(warned["global_database_lock"]["penalty_weight"]) >= 1.8
    assert warned["global_database_lock"]["origin_universe_id"] == "u-origin"


# ----------------------------------------------------------------------
# Vector index pruning (P3.4)
# ----------------------------------------------------------------------
def test_vector_index_prunes_dead_concepts(tmp_path: Path) -> None:
    """Invalidated, superseded and orphaned concepts must leave the HNSW index."""
    with _budget_session(tmp_path, "vector-prune") as session:
        graph = session.graph
        graph.upsert_concepts_bulk(
            [
                {"id": "c_live", "name": "alpha", "domain": "t", "state": "HYPOTHESIS"},
                {"id": "c_superseded", "name": "alpha", "domain": "t", "state": "HYPOTHESIS"},
                {"id": "c_invalidated", "name": "alpha", "domain": "t", "state": "HYPOTHESIS"},
                {"id": "c_dead_end", "name": "alpha", "domain": "t", "state": "FAILED_DEAD_END"},
            ]
        )
        embed = session.retrieval.embedder.embed
        index = session.retrieval.vector_index
        for concept_id in ("c_live", "c_superseded", "c_invalidated", "c_orphan", "c_dead_end"):
            index.add(concept_id, embed("alpha"))
        graph.set_concept_state("c_superseded", "SUPERSEDED")
        cast(KuzuGraphEngine, graph).invalidate_concept("c_invalidated")

        session.sync_vector_index()

        indexed = {key for key, _ in index.search(embed("alpha"), top_k=10)}
        # Dead ends stay retrievable: they drive cross-universe warnings and
        # the activation walk already refuses to propagate through them.
        assert indexed == {"c_live", "c_dead_end"}
        # A key that is already absent (or was never indexed) is harmless.
        assert index.remove("c_invalidated") is False

        # The persisted index and its key mapping stay consistent.
        reloaded = VectorIndex(dimensions=index.dimensions, capacity=100)
        reloaded.load(session.retrieval.index_path)
        assert "c_live" in reloaded
        assert "c_superseded" not in reloaded
        assert "c_invalidated" not in reloaded
        assert "c_orphan" not in reloaded


# ----------------------------------------------------------------------
# Lossless extraction at production scale
# ----------------------------------------------------------------------
#: Evicted turns seeded per batch: a realistic rolling-buffer spill.
_LOSSLESS_TURNS = 50

#: Documented per-turn bound of the background extraction (PROJECT_CHARTER.md,
#: README.md, docs/development/roadmap_and_milestones.md and
#: docs/architecture/06_phase2_pipeline_implementation.md).
_PER_TURN_BUDGET_MS = 1500


class _StubExtractor(TripleExtractor):
    """Deterministic extractor: one concept per turn plus a chain of edges.

    It replaces the LLM/heuristic extraction so the pipeline test measures only
    the pipeline itself (WAL, graph writes, unit of work) and stays offline.
    """

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.calls = 0

    def extract(self, text: str, universe_id: str) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("stub extraction failure")
        lines = [line for line in text.splitlines() if line.strip()]
        concepts = [
            {
                "id": f"topic_{index}",
                "name": f"topic {index}",
                "domain": "stub",
                "state": "HYPOTHESIS",
                "penalty_weight": 0.0,
            }
            for index in range(len(lines))
        ]
        relations = [
            {
                "source_id": f"topic_{index}",
                "target_id": f"topic_{index + 1}",
                "relation_type": "CORRELATES_WITH",
                "weight": 0.5,
            }
            for index in range(len(lines) - 1)
        ]
        return {
            "task_id": f"stub-{universe_id}",
            "concepts": concepts,
            "decisions": [],
            "relations": relations,
        }


def _seed_turns(count: int) -> list[dict[str, Any]]:
    """Build ``count`` distinguishable evicted turns."""
    return [
        {
            "id": f"turn-{index}",
            "role": "USER",
            "content": f"stub turn {index}",
            "timestamp": index,
        }
        for index in range(count)
    ]


def _pipeline_for(
    graph: KuzuGraphEngine, wal: EpisodicWAL, extractor: _StubExtractor
) -> AsyncExtractionPipeline:
    """A single-worker pipeline with the periodic jobs pushed out of the way."""
    return AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=1,
        decay_interval_batches=1000,
        audit_interval_batches=1000,
        extractor=extractor,
    )


def test_extraction_is_lossless_at_production_scale(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    """50 evicted turns become concepts and edges within the per-turn budget."""
    graph.upsert_universe("u-lossless", "lossless", "main", {})
    pipeline = _pipeline_for(graph, wal, _StubExtractor())
    pipeline.start()
    try:
        pipeline.enqueue_evicted_turns("u-lossless", _seed_turns(_LOSSLESS_TURNS))
        _drain(pipeline)
        stats = pipeline.stats()
    finally:
        pipeline.shutdown(wait=True)

    check(stats["batches_processed"] == 1, "the batch must be processed")
    check(stats["batches_failed"] == 0, "no batch may fail")
    check(stats["turns_processed"] == _LOSSLESS_TURNS, "every turn must be counted")
    check(
        stats["concepts_ingested"] == _LOSSLESS_TURNS,
        "every turn must become a concept",
    )
    check(
        stats["relations_ingested"] == _LOSSLESS_TURNS - 1,
        "the chained relations must all become edges",
    )
    check(
        len(graph.fetch_ids("Concept")) == _LOSSLESS_TURNS,
        "the concept set must grow by one per turn",
    )
    check(
        len(graph.fetch_correlation_edges("u-lossless")) == _LOSSLESS_TURNS - 1,
        "the edge set must grow by the extracted relations",
    )
    check(
        len(wal.fetch_turns("u-lossless", limit=_LOSSLESS_TURNS * 2)) == _LOSSLESS_TURNS,
        "the raw turns must be written to the WAL",
    )
    check(
        stats["max_turn_latency_ms"] < _PER_TURN_BUDGET_MS,
        f"per-turn processing took {stats['max_turn_latency_ms']} ms "
        f"(budget {_PER_TURN_BUDGET_MS} ms)",
    )


def test_extraction_failure_keeps_the_wal(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    """A failing extractor rolls the graph back but never loses the raw turns."""
    graph.upsert_universe("u-loss", "loss", "main", {})
    extractor = _StubExtractor(fail=True)
    pipeline = _pipeline_for(graph, wal, extractor)
    pipeline.start()
    try:
        pipeline.enqueue_evicted_turns("u-loss", _seed_turns(_LOSSLESS_TURNS))
        _drain(pipeline)
        stats = pipeline.stats()
    finally:
        pipeline.shutdown(wait=True)

    check(extractor.calls >= 2, "the failed batch must be retried once")
    check(stats["batches_failed"] == 1, "the failure must be counted")
    check(stats["batches_processed"] == 0, "a failed batch is never processed")
    check(graph.fetch_ids("Concept") == [], "the graph writes must be rolled back")
    check(
        graph.fetch_ids("EpisodicEvent", universe_id="u-loss") == [],
        "the episodic events must be rolled back with the batch",
    )
    check(
        len(wal.fetch_turns("u-loss", limit=_LOSSLESS_TURNS * 2)) == _LOSSLESS_TURNS,
        "the WAL must keep every raw turn for the idempotent retry",
    )


# ----------------------------------------------------------------------
# Eviction durability
# ----------------------------------------------------------------------
def _long_filler(index: int, words: int = 900) -> str:
    """A long, varied background turn, like a real conversation would carry."""
    sentences: list[str] = []
    count = 0
    step = 0
    vocabulary = ("buffer", "grafo", "métrica", "ventana", "contexto", "nodo", "arista", "umbral")
    while count < words:
        step += 1
        word = vocabulary[(index + step) % len(vocabulary)]
        sentence = (
            f"Turno de fondo {index}.{step}: el operador revisó el {word} del lote "
            f"{index * 37 + step} y anotó que el estado {(index + step) % 11} "
            f"permanecía estable sin incidentes."
        )
        sentences.append(sentence)
        count += len(sentence.split())
    return " ".join(sentences)


def test_evicted_turns_are_immediately_recoverable(tmp_path: Path) -> None:
    """An evicted turn is in the WAL and usable before extraction catches up."""
    with _budget_session(tmp_path, "eviction_durability") as session:
        universe = session.universe_id
        session._record_turn("USER", "Recordá: la clave del módulo Halcón es 73-KAPPA.", universe)
        session._record_turn("ASSISTANT", "Anotado.", universe)
        for index in range(15):
            session._record_turn("USER", _long_filler(index), universe)
            session._record_turn("ASSISTANT", "Anotado el turno de fondo.", universe)

        # The extraction workers have NOT been awaited: the durability of the
        # evicted turns must not depend on them.
        prepared = session.prepare_turn("¿Cuál es la clave del módulo Halcón?", universe)

        assert "73-KAPPA" in prepared.prompt


# ----------------------------------------------------------------------
# Verbatim WAL search: exactness, recall and scaling
# ----------------------------------------------------------------------
def _legacy_search_verbatim(
    wal: EpisodicWAL,
    universe_id: str,
    terms: "list[str]",
    limit: int = 8,
    *,
    priority_terms: "list[str] | None" = None,
    exclude_questions: bool = True,
) -> "list[tuple[Any, ...]]":
    """Oracle: the pre-change ILIKE implementation, kept only for equivalence tests."""
    cleaned: list[tuple[str, int]] = []
    seen: set[str] = set()
    for raw in priority_terms or []:
        t = raw.strip()
        if len(t) >= 3 and t.lower() not in seen:
            seen.add(t.lower())
            cleaned.append((t, 3))
    for raw in terms:
        t = raw.strip()
        if len(t) >= 3 and t.lower() not in seen:
            seen.add(t.lower())
            cleaned.append((t, 1))
    if not cleaned or limit <= 0:
        return []
    match_exprs = [f"CASE WHEN content ILIKE ? THEN {w} ELSE 0 END" for _, w in cleaned]
    where_exprs = ["content ILIKE ?" for _ in cleaned]
    patterns = [f"%{t}%" for t, _ in cleaned]
    q_filter = (
        " AND NOT (upper(role) = 'USER' AND (trim(content) LIKE '%?' OR trim(content) LIKE '¿%'))"
        if exclude_questions
        else ""
    )
    sql = (
        f"SELECT id, universe_id, turn_index, role, content, timestamp, "
        f"({' + '.join(match_exprs)}) AS match_hits "
        f"FROM events "
        f"WHERE universe_id = ?{q_filter} AND ({' OR '.join(where_exprs)}) "
        f"ORDER BY match_hits DESC, turn_index DESC "
        f"LIMIT ?"
    )
    params: list[Any] = [*patterns, universe_id, *patterns, int(limit)]
    return wal._conn.execute(sql, params).fetchall()  # noqa: SLF001 - oracle over the same log


def _as_tuples(rows: "list[dict[str, Any]]") -> "list[tuple[Any, ...]]":
    """Project the new row dicts onto the oracle's column order."""
    return [
        (
            row["id"],
            row["universe_id"],
            row["turn_index"],
            row["role"],
            row["content"],
            row["timestamp"],
            row["match_hits"],
        )
        for row in rows
    ]


def _seed_search_corpus(wal: EpisodicWAL, universe_id: str = "u-search") -> None:
    """A mixed corpus: facts, questions, identifiers, repeats, other universes."""
    corpus = [
        ("USER", "En solver_rk4.py definimos THERMAL_DAMPING_LAMBDA = 0.0073914."),
        ("ASSISTANT", "Anotado el buffer del grafo con umbral 0.5."),
        ("USER", "¿Cuál es el valor de THERMAL_DAMPING_LAMBDA?"),
        ("USER", "El contexto de la ventana creció y el buffer se vació."),
        ("ASSISTANT", "La métrica del nodo quedó estable."),
        ("USER", "Repetimos: ¿cuál es el valor de THERMAL_DAMPING_LAMBDA?"),
        ("ASSISTANT", "snake_case identifier wal_module stays literal."),
        ("USER", "buffer buffer buffer grafo ventana umbral contexto"),
        ("ASSISTANT", "Cierre del lote con estado estable."),
    ]
    for index, (role, content) in enumerate(corpus):
        wal.append_event(f"{universe_id}:turn-{index:04d}", universe_id, index, role, content)
    wal.append_event(
        f"u-other:turn-0000", "u-other", 0, "USER", "buffer del grafo en otro universo"
    )


def test_verbatim_search_matches_the_legacy_ilike_oracle(wal: EpisodicWAL) -> None:
    """The normalized search must return the exact rows and order of the old query."""
    _seed_search_corpus(wal)
    cases: list[tuple[list[str], list[str], int, bool]] = [
        (["buffer"], [], 5, True),
        (["buffer", "grafo"], ["VENTANA"], 3, True),
        (["snake_case"], [], 5, True),
        (["contexto"], [], 5, False),
        (["buf%fer"], [], 5, True),
        (["zzz-inexistente"], [], 5, True),
        (["damping"], ["THERMAL_DAMPING_LAMBDA"], 2, True),
        ([], [], 5, True),
    ]
    for terms, priority, limit, exclude_questions in cases:
        new = wal.search_verbatim(
            "u-search",
            terms,
            limit=limit,
            priority_terms=priority,
            exclude_questions=exclude_questions,
        )
        old = _legacy_search_verbatim(
            wal,
            "u-search",
            terms,
            limit=limit,
            priority_terms=priority,
            exclude_questions=exclude_questions,
        )
        assert _as_tuples(new) == old, f"diverged from the legacy query for {terms!r}"


def test_verbatim_search_is_accent_insensitive(wal: EpisodicWAL) -> None:
    """A query written without accents must recover an accented evicted fact."""
    wal.append_event(
        "u-accent:turn-0000",
        "u-accent",
        0,
        "USER",
        "La métrica del módulo Halcón es 0.0048192.",
    )
    for index in range(1, 6):
        wal.append_event(
            f"u-accent:turn-{index:04d}",
            "u-accent",
            index,
            "ASSISTANT",
            "Relleno sin relación.",
        )
    hits = wal.search_verbatim("u-accent", ["metrica"], priority_terms=["halcon"])
    assert [hit["turn_index"] for hit in hits] == [0], (
        "accent-folded terms must still match the accented content"
    )
    # The pre-change query compared the raw text and never found it: this is
    # the documented widening, not a regression of older behaviour.
    assert _legacy_search_verbatim(wal, "u-accent", ["metrica"]) == []


def test_verbatim_search_recovers_a_fact_from_the_oldest_turn(wal: EpisodicWAL) -> None:
    """Recall must not depend on recency: the very first turn stays searchable."""
    universe = "u-old-turn"
    wal.append_event(
        f"{universe}:turn-0000",
        universe,
        0,
        "USER",
        "Recordá: la clave del módulo Halcón es 73-KAPPA.",
    )
    for index in range(1, 600):
        wal.append_event(
            f"{universe}:turn-{index:04d}",
            universe,
            index,
            "ASSISTANT",
            f"Turno de relleno {index} sobre redes, buffers y ventanas " * 3,
        )
    hits = wal.search_verbatim(
        universe, ["clave"], priority_terms=["73-KAPPA"], limit=5
    )
    assert hits and hits[0]["turn_index"] == 0, "the oldest turn must outrank newer noise"


def test_verbatim_search_keeps_shape_weights_and_question_filter(wal: EpisodicWAL) -> None:
    """Priority terms weigh 3x, questions are filtered, and the row shape is stable."""
    _seed_search_corpus(wal)
    rows = wal.search_verbatim("u-search", ["buffer"], priority_terms=["grafo"], limit=10)
    assert rows, "the corpus contains buffer turns"
    assert set(rows[0]) == {
        "id",
        "universe_id",
        "turn_index",
        "role",
        "content",
        "timestamp",
        "match_hits",
    }
    assert rows[0]["match_hits"] >= 3, "a priority term must weigh at least 3"

    with_questions = wal.search_verbatim(
        "u-search", ["damping"], exclude_questions=False, limit=10
    )
    without_questions = wal.search_verbatim(
        "u-search", ["damping"], exclude_questions=True, limit=10
    )
    roles_kept = [row["role"] for row in with_questions]
    assert "USER" in roles_kept, "without the filter the interrogative turns are candidates"
    assert all(
        not (
            row["role"] == "USER"
            and (row["content"].strip().endswith("?") or row["content"].strip().startswith("¿"))
        )
        for row in without_questions
    ), "the default search must drop pure interrogative user turns"


def test_verbatim_search_backfills_a_pre_migration_wal(tmp_path: Path) -> None:
    """A WAL written before the normalized column existed stays searchable."""
    db_path = str(tmp_path / "wal_legacy.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute(
        "CREATE TABLE events (id VARCHAR PRIMARY KEY, universe_id VARCHAR, "
        "turn_index INTEGER, role VARCHAR, content TEXT, timestamp BIGINT)"
    )
    conn.execute(
        "INSERT INTO events VALUES "
        "('e0', 'u-legacy', 0, 'USER', 'La métrica del buffer es 42', 1), "
        "('e1', 'u-legacy', 1, 'ASSISTANT', 'Sin relación con el tema', 2)"
    )
    conn.close()

    wal = EpisodicWAL(db_path)
    try:
        hits = wal.search_verbatim("u-legacy", ["metrica"])
        assert [hit["id"] for hit in hits] == ["e0"], "legacy rows must be backfilled and found"
        assert (
            wal._conn.execute(  # noqa: SLF001 - migration marker check
                "SELECT value FROM wal_meta WHERE key = 'norm_content_backfill_v1'"
            ).fetchone()
            is not None
        )
        new_hash = wal.append_event("e2", "u-legacy", 2, "USER", "Nueva métrica del lote")
        assert new_hash, "appends keep working after the migration"
        assert [hit["id"] for hit in wal.search_verbatim("u-legacy", ["metrica"])] == ["e2", "e0"]
    finally:
        wal.close()


@pytest.mark.load_sensitive
def test_verbatim_search_scales_past_the_legacy_scan(wal: EpisodicWAL) -> None:
    """Benchmark: the normalized scan must beat the legacy ILIKE scan.

    The corpus is Zipf-like (a few frequent words, a long tail of rare ones),
    like a real conversation log. Timings are wall-clock, hence the
    ``load_sensitive`` marker; the assertion compares medians, not absolutes.
    """
    import random

    rng = random.Random(7)
    universe = "u-bench"
    vocabulary = [f"token{i}" for i in range(2000)]
    weights = [1.0 / (rank + 1) for rank in range(len(vocabulary))]
    for index in range(8000):
        words = rng.choices(vocabulary, weights=weights, k=25)
        content = f"Turno {index}: " + " ".join(words) + "."
        if index == 3:
            content += " La clave del módulo Halcón es 73-KAPPA-9."
        wal.append_event(f"{universe}:turn-{index:05d}", universe, index, "USER", content)

    queries: list[tuple[list[str], list[str]]] = [
        (["token3", "token17"], ["73-KAPPA-9"]),
        (["token1", "token2", "token5"], []),
        (["token999", "token1500"], []),
    ]

    def _timings(
        search: Callable[[list[str], list[str]], Any],
    ) -> tuple[float, float]:
        samples: list[float] = []
        for terms, priority in queries:
            for _ in range(3):
                started = time.perf_counter()
                search(terms, priority)
                samples.append((time.perf_counter() - started) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2], samples[int(len(samples) * 0.95)]

    legacy_p50, legacy_p95 = _timings(
        lambda terms, priority: _legacy_search_verbatim(
            wal, universe, terms, priority_terms=priority
        )
    )
    new_p50, new_p95 = _timings(
        lambda terms, priority: wal.search_verbatim(
            universe, terms, priority_terms=priority
        )
    )
    print(
        f"\nsearch_verbatim 8000 events: legacy p50={legacy_p50:.1f}ms p95={legacy_p95:.1f}ms | "
        f"normalized p50={new_p50:.1f}ms p95={new_p95:.1f}ms"
    )
    assert new_p50 < legacy_p50, (
        f"the normalized scan must be faster: {new_p50:.1f}ms vs {legacy_p50:.1f}ms"
    )



# ----------------------------------------------------------------------
# WAL persistence independent from extraction
# ----------------------------------------------------------------------
class _SlowStubExtractor(_StubExtractor):
    """Stub extractor that keeps the single worker busy so the queue saturates."""

    def __init__(self, delay: float = 0.08) -> None:
        super().__init__()
        self.delay = delay

    def extract(self, text: str, universe_id: str) -> dict[str, Any]:
        time.sleep(self.delay)
        return super().extract(text, universe_id)


def test_saturated_queue_still_persists_every_evicted_turn(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    """Dropped extraction batches must never lose an evicted turn."""
    graph.upsert_universe("u-saturate", "saturate", "main", {})
    pipeline = AsyncExtractionPipeline(
        graph,
        wal,
        max_workers=1,
        queue_size=1,
        decay_interval_batches=1000,
        audit_interval_batches=1000,
        extractor=_SlowStubExtractor(),
    )
    expected_ids: list[str] = []
    pipeline.start()
    try:
        for batch in range(10):
            turns = [
                {
                    "id": f"turn-{batch * 2 + offset}",
                    "role": "USER",
                    "content": f"evicted turn {batch * 2 + offset}",
                    "timestamp": batch * 2 + offset,
                }
                for offset in range(2)
            ]
            expected_ids.extend(f"u-saturate:{turn['id']}" for turn in turns)
            pipeline.enqueue_evicted_turns("u-saturate", turns)
        _drain(pipeline)
        stats = pipeline.stats()
        stored = wal.fetch_turns("u-saturate", limit=1000)
        events = graph.fetch_query(
            "MATCH (e:EpisodicEvent) RETURN e.id, e.raw_storage_ref"
        )
    finally:
        pipeline.shutdown(wait=True)

    check(stats["batches_dropped"] >= 1, "the saturated queue must have dropped a batch")
    stored_ids = [str(row["id"]) for row in stored]
    check(
        len(stored_ids) == len(expected_ids),
        f"every evicted turn must be persisted once: {len(stored_ids)} != {len(expected_ids)}",
    )
    check(
        sorted(stored_ids) == sorted(expected_ids),
        "the WAL must hold exactly the evicted turns",
    )
    check(len(set(stored_ids)) == len(stored_ids), "no turn may be persisted twice")

    by_index = {int(row["turn_index"]): row for row in stored}
    check(len(events) >= 1, "the surviving batches must reach the graph")
    for event_id, raw_ref in events:
        prefix, _, index_text = str(raw_ref).rpartition("/")
        check(prefix == "wal://u-saturate", f"unexpected raw_ref {raw_ref}")
        row = by_index.get(int(index_text))
        check(row is not None, f"raw_ref {raw_ref} points at a missing WAL row")
        assert row is not None
        check(
            str(row["id"]) == str(event_id),
            "the graph reference must point at its own WAL row",
        )


class _FailingAppendWAL:
    """WAL proxy whose append always fails, to exercise the failure report."""

    def __init__(self, inner: EpisodicWAL) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def append_event(self, *_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("injected WAL failure")


def test_persistence_failure_is_reported_not_swallowed(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    """A WAL append that keeps failing must surface in the pipeline counters."""
    failing_wal = cast(EpisodicWAL, _FailingAppendWAL(wal))
    pipeline = AsyncExtractionPipeline(
        graph, failing_wal, max_workers=1, decay_interval_batches=1000
    )
    try:
        pipeline.enqueue_evicted_turns(
            "u-persist-fail",
            [{"id": "turn-0", "role": "USER", "content": "x", "timestamp": 0}],
        )
        deadline = time.time() + 10.0
        while pipeline.stats()["persistence_failures"] == 0 and time.time() < deadline:
            time.sleep(0.01)
        stats = pipeline.stats()
        last_error = pipeline.last_error()
    finally:
        pipeline.shutdown(wait=True)

    check(stats["persistence_failures"] >= 1, "the persistence failure must be counted")
    check(stats["turns_persisted_at_eviction"] == 0, "a failed append persists nothing")
    check(
        last_error is not None and "injected WAL failure" in last_error,
        f"the persistence failure must surface as the last error, got {last_error!r}",
    )
