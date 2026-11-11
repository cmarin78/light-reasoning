#!/usr/bin/env python3
"""Regression tests for the Synap Phase 1 storage substrate.

Run with ``python tests/test_phase1_storage.py`` (no test runner required).
Every check exercises consumer-visible behaviour of the public API.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import (  # noqa: E402
    NODE_TABLES,
    REL_TABLES,
    STATE_FAILED_DEAD_END,
    STATE_HYPOTHESIS,
    STATE_VALIDATED,
    KuzuGraphEngine,
)
from storage.vector_index import VectorIndex  # noqa: E402

_FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface both in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


def test_schema(graph: KuzuGraphEngine) -> None:
    for table in NODE_TABLES + REL_TABLES:
        try:
            count = graph.count_rows(table)
        except Exception as exc:  # pragma: no cover - surfaced as a failure below
            check(False, f"table {table} is not queryable: {exc}")
            continue
        check(count >= 0, f"table {table} is not queryable")


def test_node_upserts(graph: KuzuGraphEngine) -> None:
    graph.upsert_universe("u1", "session", "main", {"model": "qwen", "turns": 3})
    rows = graph._fetch(
        "MATCH (u:Universe {id: $id}) RETURN u.name, u.active_branch, u.metadata",
        {"id": "u1"},
    )
    check(len(rows) == 1, "universe was not created")
    check(rows[0][0] == "session", "universe name was not persisted")
    check(rows[0][1] == "main", "universe active_branch was not persisted")
    check('"model"' in str(rows[0][2]), "universe metadata was not stored as JSON")

    graph.upsert_concept("c1", "first", "core", STATE_HYPOTHESIS)
    graph.upsert_concept("c1", "first-renamed", "core", STATE_VALIDATED, penalty_weight=0.75)
    concept = graph.get_concept("c1")
    check(concept is not None, "concept was not created")
    assert concept is not None
    check(concept["name"] == "first-renamed", "concept upsert did not update the name")
    check(concept["state"] == STATE_VALIDATED, "concept upsert did not update the state")
    check(abs(concept["penalty_weight"] - 0.75) < 1e-9, "concept penalty was not updated")

    graph.upsert_episodic_event("e1", "u1", 0, "USER", "hash-abc", "wal://u1/0")
    rows = graph._fetch(
        "MATCH (e:EpisodicEvent {id: $id}) RETURN e.universe_id, e.turn_index, e.role,"
        " e.content_hash, e.raw_storage_ref",
        {"id": "e1"},
    )
    check(len(rows) == 1, "episodic event was not created")
    check(rows[0][3] == "hash-abc", "episodic event content hash was not persisted")
    check(rows[0][4] == "wal://u1/0", "episodic event raw ref was not persisted")

    graph.upsert_decision("d1", "u1", "adopt duckdb", "embedded wal", "COMMITTED", 0.9)
    rows = graph._fetch(
        "MATCH (d:Decision {id: $id}) RETURN d.summary, d.state, d.confidence",
        {"id": "d1"},
    )
    check(len(rows) == 1, "decision was not created")
    check(rows[0][1] == "COMMITTED", "decision state was not persisted")
    check(abs(float(rows[0][2]) - 0.9) < 1e-9, "decision confidence was not persisted")


def test_relation_upserts(graph: KuzuGraphEngine) -> None:
    graph.upsert_universe("u1", "univ-1", "main", {})
    graph.upsert_decision("d1", "u1", "first", "why", "COMMITTED", 0.9)
    graph.upsert_concept("c2", "second", "core", STATE_HYPOTHESIS)
    graph.upsert_decision("d2", "u1", "activate", "why", "PROPOSED", 0.5)
    graph.link_universe_contains("u1", "Concept", "c2")
    graph.link_universe_contains("u1", "Decision", "d2")
    graph.link_activates("Decision", "d2", "c2", weight=0.8)
    graph.link_resulted_in("d2", "Decision", "d1", impact_score=0.4, outcome_status="PARTIAL")

    contains = graph._fetch(
        "MATCH (u:Universe {id: $id})-[r:CONTAINS]->(n) RETURN count(r)",
        {"id": "u1"},
    )
    check(int(contains[0][0]) == 2, "CONTAINS edges were not created")
    activates = graph._fetch(
        "MATCH (d:Decision {id: $id})-[r:ACTIVATES]->(c:Concept) RETURN r.weight",
        {"id": "d2"},
    )
    check(len(activates) == 1, "ACTIVATES edge was not created")
    check(abs(float(activates[0][0]) - 0.8) < 1e-9, "ACTIVATES weight was not persisted")
    resulted = graph._fetch(
        "MATCH (d:Decision {id: $id})-[r:RESULTED_IN]->(t:Decision {id: $tid})"
        " RETURN r.impact_score, r.outcome_status",
        {"id": "d2", "tid": "d1"},
    )
    check(len(resulted) == 1, "RESULTED_IN edge was not created")
    check(resulted[0][1] == "PARTIAL", "RESULTED_IN outcome status was not persisted")


def test_edge_upsert_semantics(graph: KuzuGraphEngine) -> None:
    graph.upsert_concept("c3", "third", "core", STATE_HYPOTHESIS)
    graph.upsert_concept("c4", "fourth", "core", STATE_HYPOTHESIS)
    graph.link_concepts("c3", "c4", weight=0.5)
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.weight, r.co_occurrences",
        {"sid": "c3", "tid": "c4"},
    )
    check(len(rows) == 1, "correlation edge was not created")
    check(abs(float(rows[0][0]) - 0.5) < 1e-9, "correlation edge weight was not persisted")
    check(int(rows[0][1]) == 1, "new correlation edge must start at one co-occurrence")

    graph.link_concepts("c3", "c4", weight=0.5)
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.weight, r.co_occurrences",
        {"sid": "c3", "tid": "c4"},
    )
    check(int(rows[0][1]) == 2, "reinforcement did not increment co-occurrences")
    check(abs(float(rows[0][0]) - 0.6) < 1e-9, "reinforcement did not increase the weight")

    graph.link_concepts_bulk([{"source_id": "c3", "target_id": "c4", "weight": 0.9}])
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.weight, r.co_occurrences",
        {"sid": "c3", "tid": "c4"},
    )
    check(int(rows[0][1]) == 3, "bulk reinforcement did not increment co-occurrences")
    check(abs(float(rows[0][0]) - 0.7) < 1e-9, "bulk reinforcement did not increase the weight")

    graph.link_concepts_bulk([{"source_id": "c3", "target_id": "c4", "weight": 0.9}] * 3)
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.co_occurrences",
        {"sid": "c3", "tid": "c4"},
    )
    check(int(rows[0][0]) == 4, "duplicated bulk rows must collapse into one reinforcement")

    for _ in range(5):
        graph.link_concepts("c3", "c4", weight=1.0)
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.weight",
        {"sid": "c3", "tid": "c4"},
    )
    check(abs(float(rows[0][0]) - 1.0) < 1e-9, "edge weight must be capped at 1.0")

    graph.upsert_concept("c5", "fifth", "core", STATE_HYPOTHESIS)
    graph.link_concepts_bulk([{"source_id": "c3", "target_id": "c5", "weight": 0.6}])
    rows = graph._fetch(
        "MATCH (s:Concept {id: $sid})-[r:CORRELATES_WITH]->(t:Concept {id: $tid})"
        " RETURN r.weight, r.co_occurrences",
        {"sid": "c3", "tid": "c5"},
    )
    check(len(rows) == 1, "bulk insert did not create the new edge")
    check(abs(float(rows[0][0]) - 0.6) < 1e-9, "bulk insert used the wrong edge weight")
    check(int(rows[0][1]) == 1, "bulk insert must start co-occurrences at one")

    raised = False
    try:
        graph.link_concepts_bulk([{"source_id": "c3", "target_id": "ghost", "weight": 0.6}])
    except ValueError:
        raised = True
    check(raised, "linking to a missing concept must raise ValueError")


def test_spreading_activation(graph: KuzuGraphEngine) -> None:
    graph.upsert_concepts_bulk(
        [
            {"id": "sa_seed", "name": "seed", "domain": "t", "state": STATE_HYPOTHESIS},
            {
                "id": "sa_dead",
                "name": "dead",
                "domain": "t",
                "state": STATE_FAILED_DEAD_END,
                "penalty_weight": 1.0,
            },
            {"id": "sa_beyond", "name": "beyond", "domain": "t", "state": STATE_HYPOTHESIS},
            {"id": "sa_fine", "name": "fine", "domain": "t", "state": STATE_HYPOTHESIS},
        ]
    )
    graph.link_concepts_bulk(
        [
            {"source_id": "sa_seed", "target_id": "sa_dead", "weight": 0.9},
            {"source_id": "sa_dead", "target_id": "sa_beyond", "weight": 0.9},
            {"source_id": "sa_seed", "target_id": "sa_fine", "weight": 0.9},
        ]
    )
    results = graph.traverse_spreading_activation({"sa_seed": 1.0}, max_hops=2)
    ids = [str(item["node_id"]) for item in results]
    check("sa_seed" in ids, "the seed node must appear in the activated frontier")
    check("sa_fine" in ids, "a healthy neighbour must appear in the activated frontier")
    check("sa_dead" not in ids, "a FAILED_DEAD_END node must not appear in the frontier")
    check("sa_beyond" not in ids, "a node behind a dead end must not be activated")
    scores = [float(item["score"]) for item in results]
    check(scores == sorted(scores, reverse=True), "results must be sorted by score")
    check(all(float(item["score"]) >= 0.42 for item in results), "results must respect the threshold")

    empty = graph.traverse_spreading_activation({}, max_hops=2)
    check(empty == [], "an empty seed set must yield no results")


def test_vector_index(workdir: str) -> None:
    index = VectorIndex(dimensions=8, capacity=64)
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((32, 8)).astype(np.float32)
    for index_no, vector in enumerate(vectors):
        index.add(f"k{index_no:03d}", vector)
    check(len(index) == 32, "vector index did not register every key")

    hits = index.search(vectors[3], top_k=5)
    check(hits[0][0] == "k003", "the query vector must be its own nearest neighbour")
    check(abs(hits[0][1] - 1.0) < 1e-3, "self similarity must be 1.0")
    check(
        all(hits[i][1] >= hits[i + 1][1] for i in range(len(hits) - 1)),
        "vector hits must be ordered by descending similarity",
    )

    index.add("k000", vectors[0])
    check(len(index) == 32, "re-adding a key must not duplicate it")
    check(index.remove("k001") is True, "removing a known key must report success")
    check(index.remove("k001") is False, "removing an unknown key must report failure")
    check(len(index) == 31, "removal did not shrink the index")

    path = os.path.join(workdir, "vectors.usearch")
    index.save(path)
    reloaded = VectorIndex(dimensions=8, capacity=64)
    reloaded.load(path)
    check(len(reloaded) == 31, "save/load lost the key mapping")
    reloaded_hits = reloaded.search(vectors[3], top_k=3)
    check(reloaded_hits[0][0] == "k003", "save/load lost the nearest neighbour")

    raised = False
    try:
        index.add("bad", np.zeros(4, dtype=np.float32))
    except ValueError:
        raised = True
    check(raised, "a wrong-sized vector must raise ValueError")


def test_episodic_wal(workdir: str) -> None:
    wal = EpisodicWAL(os.path.join(workdir, "wal.duckdb"))
    try:
        digest = wal.append_event("e0", "u", 0, "USER", "hello world")
        check(
            digest == hashlib.sha256("hello world".encode("utf-8")).hexdigest(),
            "append_event must return the SHA256 of the content",
        )
        for turn in range(1, 10):
            wal.append_event(f"e{turn}", "u", turn, "ASSISTANT", f"reply {turn}")
        wal.append_event("other", "v", 0, "USER", "other universe")

        turns = wal.fetch_turns("u", limit=3)
        check(len(turns) == 3, "fetch_turns must honour the limit")
        check([turn["turn_index"] for turn in turns] == [7, 8, 9], "fetch_turns must be ascending")
        check(turns[-1]["content"] == "reply 9", "fetch_turns returned the wrong content")
        check(all(turn["universe_id"] == "u" for turn in turns), "fetch_turns leaked another universe")
        check(wal.count_events("u") == 10, "count_events returned the wrong total")

        raised = False
        try:
            wal.append_event("e0", "u", 0, "USER", "duplicate")
        except Exception:
            raised = True
        check(raised, "a duplicate event id must be rejected")
    finally:
        wal.close()


def _run_checks(checks: "list[Callable[[], None]]") -> None:
    """Run the checks, collecting the failures for the script-mode summary."""
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(str(error))


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="synap_phase1_tests_")
    graph = KuzuGraphEngine(os.path.join(workdir, "graph"), buffer_pool_gb=1, num_threads=4)
    try:
        _run_checks(
            [
                lambda: test_schema(graph),
                lambda: test_node_upserts(graph),
                lambda: test_relation_upserts(graph),
                lambda: test_edge_upsert_semantics(graph),
                lambda: test_spreading_activation(graph),
                lambda: test_vector_index(workdir),
                lambda: test_episodic_wal(workdir),
            ]
        )
    finally:
        graph.close()
        shutil.rmtree(workdir, ignore_errors=True)

    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all phase 1 storage checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
