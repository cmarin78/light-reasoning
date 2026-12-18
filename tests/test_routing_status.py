"""Tests for the per-turn model routing telemetry.

Run with ``python -m pytest tests/test_routing_status.py``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning.goal.dispatch import (  # noqa: E402
    DispatchSlot,
    GoalTask,
    RoutingDecision,
    RoutingLedger,
    ThroughputDispatcher,
)
from reasoning.goal_orchestrator import routing_status  # noqa: E402


def _task(task_id: str = "t1") -> GoalTask:
    return GoalTask(
        task_id=task_id,
        title="Chapter",
        filename="chapter.md",
        prompt="write",
        path="chapter.md",
    )


def test_routing_status_reports_weights_and_shares() -> None:
    status = routing_status(
        "http://gpu",
        "http://cpu",
        max_workers=4,
        gpu_speed=40.0,
        cpu_speed=10.0,
        prefix_cache_probe=lambda: 0.87654,
        ledger=RoutingLedger(),
    )
    assert status["policy"] == "weighted-fair-queueing"
    assert status["gpu_master"]["share"] == 0.5
    assert status["cpu_pool"]["share"] == 0.5
    assert status["cpu_pool"]["slots"] == 4
    assert status["prefix_cache_hit_rate"] == 0.8765
    assert status["recent_decisions"] == []


def test_dispatcher_records_each_turn_decision() -> None:
    ledger = RoutingLedger()
    dispatcher = ThroughputDispatcher(
        [
            DispatchSlot(0, "GPU Master (:8081)", "http://gpu", weight=3.0, is_gpu=True),
            DispatchSlot(1, "CPU Slot 1 (:8082)", "http://cpu", weight=1.0),
        ],
        ledger=ledger,
    )
    dispatcher.submit(_task())
    picked = dispatcher.acquire(timeout=1.0)
    assert picked is not None

    decision = ledger.last()
    assert decision is not None
    assert decision.turn == 1
    assert decision.slot_name == "GPU Master (:8081)"
    assert decision.is_gpu is True
    dispatcher.release(decision.slot_id)


def test_ledger_is_bounded_and_ordered() -> None:
    ledger = RoutingLedger(capacity=2)
    for turn in range(5):
        ledger.record(RoutingDecision(turn, 0, "slot", "http://gpu", True, 1.0))
    assert [decision.turn for decision in ledger.recent(10)] == [3, 4]
    ledger.clear()
    assert ledger.last() is None


def test_routing_status_exposes_the_recent_decisions() -> None:
    ledger = RoutingLedger()
    ledger.record(RoutingDecision(1, 0, "GPU Master (:8081)", "http://gpu", True, 38.0))
    status = routing_status(
        prefix_cache_probe=lambda: 0.5,
        ledger=ledger,
    )
    assert status["recent_decisions"][0]["slot"] == "GPU Master (:8081)"
    assert status["recent_decisions"][0]["is_gpu"] is True
