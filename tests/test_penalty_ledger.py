"""Tests for the single dead-end penalty route.

Run with ``python -m pytest tests/test_penalty_ledger.py``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp.tools.record_dead_end import record_dead_end  # noqa: E402
from multiverse.engine import MultiverseEngine  # noqa: E402
from storage.graph import constants, penalty  # noqa: E402
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402
from storage.vector_index import VectorIndex  # noqa: E402


def test_reinforced_penalty_is_monotonic_and_bounded() -> None:
    assert penalty.reinforced_penalty(0.0, 0.2) == penalty.PENALTY_FLOOR
    assert penalty.reinforced_penalty(2.0, 0.5) == 2.0  # never lowered
    assert penalty.reinforced_penalty(1.0, 9.0) == penalty.PENALTY_CEILING
    assert penalty.reinforced_penalty(3.0, 3.0) == penalty.PENALTY_CEILING


def test_suppression_uses_the_single_gamma() -> None:
    assert penalty.suppression(2.0) == penalty.DEAD_END_GAMMA * 2.0
    assert penalty.suppression(-1.0) == 0.0


def test_the_gamma_has_one_definition() -> None:
    assert not hasattr(constants, "DEAD_END_GAMMA")
    from storage.kuzu_graph import DEAD_END_GAMMA

    assert DEAD_END_GAMMA == penalty.DEAD_END_GAMMA


def test_record_dead_end_clamps_through_the_ledger() -> None:
    low = record_dead_end("weak", "weak evidence", penalty_weight=0.2)
    high = record_dead_end("strong", "strong evidence", penalty_weight=9.0)

    assert low["penalty_weight"] == penalty.PENALTY_FLOOR
    assert high["penalty_weight"] == penalty.PENALTY_CEILING


def test_propagation_never_lowers_an_established_penalty(
    graph: KuzuGraphEngine,
) -> None:
    engine = MultiverseEngine(graph, VectorIndex(dimensions=8, capacity=100))
    engine.start_session("univ-penalty", "Penalty")
    graph.upsert_concept("c-penalty", "Penalty Concept", "test", "ACTIVE", 2.5)

    engine.dead_ends.record_failure(
        "univ-penalty", "c-penalty", "attempt one", "weaker reason", penalty_weight=0.5
    )
    assert graph.get_concept("c-penalty")["penalty_weight"] == 2.5  # type: ignore[index]

    engine.dead_ends.record_failure(
        "univ-penalty", "c-penalty", "attempt two", "stronger reason", penalty_weight=9.0
    )
    assert graph.get_concept("c-penalty")["penalty_weight"] == penalty.PENALTY_CEILING  # type: ignore[index]
