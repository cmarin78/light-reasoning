"""Tests for the mid-session post-mortem consolidation trigger.

Run with ``python -m pytest tests/test_periodic_consolidation.py``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from core.session import ChatSession  # noqa: E402
from reasoning.post_mortem_consolidator import (  # noqa: E402
    ConsolidationReport,
    PeriodicConsolidation,
    PostMortemConsolidator,
)


def _session(tmp_path: Path) -> ChatSession:
    return ChatSession(
        universe_id="univ-periodic",
        db_path=str(tmp_path / "graph"),
        wal_path=str(tmp_path / "wal.duckdb"),
        offline_simulation=True,
    )


def test_policy_waits_for_the_interval() -> None:
    policy = PeriodicConsolidation(interval_evictions=16)
    assert not policy.due(15, 0)
    assert policy.due(16, 0)
    assert not policy.due(20, 16)
    assert policy.due(32, 16)


def test_policy_can_be_disabled() -> None:
    assert not PeriodicConsolidation(interval_evictions=0).due(1000, 0)


def test_session_schedules_consolidation_when_due(
    tmp_path: Path, monkeypatch: Any
) -> None:
    with _session(tmp_path) as session:
        session._consolidation = PeriodicConsolidation(interval_evictions=3)
        jobs: list[Any] = []
        ran: list[str] = []
        monkeypatch.setattr(session.pipeline, "submit_background", jobs.append)
        monkeypatch.setattr(session, "_consolidate_in_background", ran.append)

        session._maybe_consolidate(2, "univ-periodic")
        assert jobs == []

        session._maybe_consolidate(3, "univ-periodic")
        assert len(jobs) == 1

        # Not due again until the interval accumulates from the last run.
        session._maybe_consolidate(5, "univ-periodic")
        assert len(jobs) == 1

        jobs[0]()
        assert ran == ["univ-periodic"]


def test_periodic_run_skips_the_llm_synthesis(
    tmp_path: Path, monkeypatch: Any
) -> None:
    calls: dict[str, Any] = {}

    def fake_consolidate_sync(
        self: PostMortemConsolidator,
        turns: Any = None,
        universe_id: str | None = None,
        *,
        synthesize: bool = True,
    ) -> ConsolidationReport:
        calls["synthesize"] = synthesize
        calls["universe"] = universe_id
        return ConsolidationReport()

    monkeypatch.setattr(
        PostMortemConsolidator, "consolidate_sync", fake_consolidate_sync
    )
    with _session(tmp_path) as session:
        session._consolidate_in_background("univ-periodic")

    assert calls == {"synthesize": False, "universe": "univ-periodic"}
