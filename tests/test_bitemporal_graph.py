#!/usr/bin/env python3
"""Unit tests for Bi-Temporal Fact Tracking in Synap (KùzuDB).

Tests cover:
1. Custom bi-temporal attributes on Concept and Decision nodes (valid_from, valid_until, recorded_at).
2. Point-in-time invalidation via invalidate_concept and invalidate_decision.
3. Bi-temporal time-travel query (query_as_of):
   - Reconstructing active knowledge at historical valid_time T1.
   - Reconstructing knowledge after invalidation at valid_time T2.
   - System audit filtering based on recorded_at (what the system knew then vs now).
4. Backward compatibility and default timestamp population.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.kuzu_graph import STATE_FAILED_DEAD_END, STATE_VALIDATED, KuzuGraphEngine


def test_bitemporal_concept_and_decision_creation(tmp_path: Path) -> None:
    """Concepts and Decisions retain valid_from, valid_until, and recorded_at timestamps."""
    db_file = tmp_path / "bitemp_test.db"
    kuzu = KuzuGraphEngine(db_path=str(db_file))

    # T=1000: Concept valid in reality from T=500, recorded at T=1000
    kuzu.upsert_concept(
        concept_id="c_distributed_lock",
        name="Distributed Locking",
        domain="consensus",
        state=STATE_VALIDATED,
        valid_from=500,
        valid_until=0,
        recorded_at=1000,
    )

    c = kuzu.get_concept("c_distributed_lock")
    assert c is not None
    assert c["valid_from"] == 500
    assert c["valid_until"] == 0
    assert c["recorded_at"] == 1000

    # Decision created with bi-temporal interval
    kuzu.upsert_universe("univ-test", "Test Universe", "main", {})
    kuzu.upsert_decision(
        decision_id="dec_use_redis_lock",
        universe_id="univ-test",
        summary="Use Redis Redlock",
        rationale="Simple implementation",
        state="COMMITTED",
        confidence=0.9,
        valid_from=600,
        valid_until=0,
        recorded_at=1050,
    )

    decisions = kuzu.fetch_decisions("univ-test")
    assert len(decisions) == 1
    d = decisions[0]
    assert d["valid_from"] == 600
    assert d["valid_until"] == 0
    assert d["recorded_at"] == 1050

    kuzu.close()


def test_bitemporal_invalidation_and_as_of_time_travel(tmp_path: Path) -> None:
    """query_as_of reconstructs historical graph state before and after invalidation."""
    db_file = tmp_path / "as_of_test.db"
    kuzu = KuzuGraphEngine(db_path=str(db_file))
    kuzu.upsert_universe("univ-timetravel", "Time Travel", "main", {})

    # Scenario:
    # At T=100: We decide to use SQLite in-memory (dec_sqlite).
    # At T=200: We record a concept sqlite_in_memory.
    # At T=300: High-concurrency stress test proves deadlock fatal.
    # We invalidate dec_sqlite at T=300 and invalidate concept at T=300.
    # At T=400: We adopt DuckDB WAL (dec_duckdb) with concept duckdb_wal.

    # 1. Historical facts (T=100 to T=200)
    kuzu.upsert_concept(
        "sqlite_in_memory", "SQLite Memory", "storage", STATE_VALIDATED,
        valid_from=100, valid_until=0, recorded_at=120,
    )
    kuzu.upsert_decision(
        "dec_sqlite", "univ-timetravel", "Use SQLite", "Fast in-memory", "COMMITTED", 0.9,
        valid_from=100, valid_until=0, recorded_at=120,
    )

    # 2. Invalidation at T=300
    kuzu.invalidate_concept("sqlite_in_memory", at_timestamp=300, penalty_weight=2.0, recorded_at=300)
    kuzu.invalidate_decision("dec_sqlite", at_timestamp=300, new_state="SUPERSEDED", recorded_at=300)

    # 3. New facts at T=400
    kuzu.upsert_concept(
        "duckdb_wal", "DuckDB WAL", "storage", STATE_VALIDATED,
        valid_from=350, valid_until=0, recorded_at=400,
    )
    kuzu.upsert_decision(
        "dec_duckdb", "univ-timetravel", "Adopt DuckDB WAL", "Superior concurrency", "COMMITTED", 0.95,
        valid_from=350, valid_until=0, recorded_at=400,
    )

    # --- Query 1: Time Travel to T=250 (Before Deadlock Invalidation) ---
    as_of_250 = kuzu.query_as_of(
        universe_id="univ-timetravel",
        as_of_valid_time=250,
        as_of_recorded_at=500,
    )
    # At T=250, SQLite was active; DuckDB didn't exist yet
    concept_ids_250 = {c["id"] for c in as_of_250["concepts"]}
    decision_ids_250 = {d["id"] for d in as_of_250["decisions"]}
    assert "sqlite_in_memory" in concept_ids_250
    assert "duckdb_wal" not in concept_ids_250
    assert "dec_sqlite" in decision_ids_250
    assert "dec_duckdb" not in decision_ids_250

    # --- Query 2: Time Travel to T=450 (Present Time) ---
    as_of_450 = kuzu.query_as_of(
        universe_id="univ-timetravel",
        as_of_valid_time=450,
        as_of_recorded_at=500,
    )
    # At T=450, SQLite is invalidated; DuckDB is the active solution
    concept_ids_450 = {c["id"] for c in as_of_450["concepts"]}
    decision_ids_450 = {d["id"] for d in as_of_450["decisions"]}
    assert "sqlite_in_memory" not in concept_ids_450
    assert "duckdb_wal" in concept_ids_450
    assert "dec_sqlite" not in decision_ids_450
    assert "dec_duckdb" in decision_ids_450

    # --- Query 3: What did the system know at recorded_at=200? ---
    # Even looking at valid_time=450, at recorded_at=200 we had not recorded DuckDB yet
    as_of_sys_200 = kuzu.query_as_of(
        universe_id="univ-timetravel",
        as_of_valid_time=450,
        as_of_recorded_at=200,
    )
    assert as_of_sys_200["decision_count"] == 0
    assert as_of_sys_200["concept_count"] == 0

    kuzu.close()


def test_upsert_concept_preserves_terminal_state(tmp_path: Path) -> None:
    """A dead end survives an implicit upsert; only an explicit override changes it."""
    kuzu = KuzuGraphEngine(db_path=str(tmp_path / "terminal_state.db"))
    kuzu.upsert_concept(
        "c_dead", "Unsafe pickle", "security", STATE_FAILED_DEAD_END, penalty_weight=1.8
    )

    kuzu.upsert_concept("c_dead", "Unsafe pickle", "security", "ACTIVE")

    concept = kuzu.get_concept("c_dead")
    assert concept is not None
    assert concept["state"] == STATE_FAILED_DEAD_END
    assert concept["penalty_weight"] == 1.8

    kuzu.upsert_concept(
        "c_dead", "Unsafe pickle", "security", STATE_VALIDATED, allow_state_override=True
    )
    overridden = kuzu.get_concept("c_dead")
    assert overridden is not None
    assert overridden["state"] == STATE_VALIDATED


def test_bulk_upsert_preserves_terminal_state(tmp_path: Path) -> None:
    """The bulk path protects terminal states with the same rule."""
    kuzu = KuzuGraphEngine(db_path=str(tmp_path / "terminal_bulk.db"))
    kuzu.upsert_concept(
        "c_dead", "Unsafe pickle", "security", STATE_FAILED_DEAD_END, penalty_weight=1.8
    )

    kuzu.upsert_concepts_bulk(
        [{"id": "c_dead", "name": "Unsafe pickle", "domain": "security", "state": "ACTIVE"}]
    )
    preserved = kuzu.get_concept("c_dead")
    assert preserved is not None
    assert preserved["state"] == STATE_FAILED_DEAD_END

    kuzu.upsert_concepts_bulk(
        [{"id": "c_dead", "name": "Unsafe pickle", "domain": "security", "state": "ACTIVE"}],
        allow_state_override=True,
    )
    forced = kuzu.get_concept("c_dead")
    assert forced is not None
    assert forced["state"] == "ACTIVE"
