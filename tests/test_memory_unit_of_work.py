"""Tests for the unit of work that groups the three memory stores.

Run with ``python -m pytest tests/test_memory_unit_of_work.py``.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from pipeline.unit_of_work import MemoryUnitOfWork  # noqa: E402
from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402
from storage.vector_index import VectorIndex  # noqa: E402


def _vector_index() -> VectorIndex:
    return VectorIndex(dimensions=4, capacity=10)


def _vector(value: int) -> np.ndarray:
    vector = np.zeros(4, dtype=np.float32)
    vector[value] = 1.0
    return vector


def test_commit_applies_the_graph_then_the_staged_vectors(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    index = _vector_index()
    with MemoryUnitOfWork(graph, wal, index) as unit:
        graph.upsert_concept("c1", "Concept One", "test", "ACTIVE")
        unit.stage_vector("c1", _vector(0))
        unit.commit()

    assert graph.get_concept("c1") is not None
    assert "c1" in index


def test_wal_participant_is_durable(graph: KuzuGraphEngine, wal: EpisodicWAL) -> None:
    with MemoryUnitOfWork(graph, wal) as unit:
        unit.append_event("u1:0", "u1", 0, "USER", "hello")
        unit.commit()

    turns = wal.fetch_turns("u1", limit=10)
    assert [turn["content"] for turn in turns] == ["hello"]


def test_rollback_discards_graph_writes_and_staged_vectors(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    index = _vector_index()
    with pytest.raises(RuntimeError, match="boom"):
        with MemoryUnitOfWork(graph, wal, index) as unit:
            graph.upsert_concept("c2", "Concept Two", "test", "ACTIVE")
            unit.stage_vector("c2", _vector(1))
            raise RuntimeError("boom")

    assert graph.get_concept("c2") is None
    assert "c2" not in index


def test_nested_graph_writes_join_the_unit_transaction(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    with MemoryUnitOfWork(graph, wal) as unit:
        graph.upsert_concepts_bulk(
            [
                {
                    "id": "c3",
                    "name": "Three",
                    "domain": "test",
                    "state": "ACTIVE",
                    "penalty_weight": 0.0,
                },
                {
                    "id": "c4",
                    "name": "Four",
                    "domain": "test",
                    "state": "ACTIVE",
                    "penalty_weight": 0.0,
                },
            ]
        )
        graph.upsert_decision("d3", "u1", "summary", "rationale", "PROPOSED", 0.5)
        unit.commit()

    assert set(graph.fetch_ids("Concept")) >= {"c3", "c4"}
    assert graph.fetch_ids("Decision") == ["d3"]


def test_vector_failure_after_the_graph_commit_keeps_the_graph(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    class BrokenIndex:
        def add_batch(self, items: Any) -> int:
            raise RuntimeError("vector failure")

    with pytest.raises(RuntimeError, match="vector failure"):
        with MemoryUnitOfWork(graph, wal, BrokenIndex()) as unit:  # type: ignore[arg-type]
            graph.upsert_concept("c5", "Five", "test", "ACTIVE")
            unit.stage_vector("c5", _vector(2))
            unit.commit()

    # The graph is the source of truth: it stays committed while the derived
    # index can be rebuilt by the idempotent retry.
    assert graph.get_concept("c5") is not None


def test_commit_requires_an_active_unit(
    graph: KuzuGraphEngine, wal: EpisodicWAL
) -> None:
    unit = MemoryUnitOfWork(graph, wal)
    with pytest.raises(RuntimeError):
        unit.commit()
