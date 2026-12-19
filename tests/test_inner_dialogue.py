#!/usr/bin/env python3
"""Tests for the Inner Speech Dialectic Engine and Autonomous Dream Loop."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning.curiosity_engine import CuriosityEngine, CuriosityExplorationReport
from reasoning.dream_loop import AutonomousDreamLoop
from reasoning.inner_dialogue import (
    DialecticReport,
    InnerDialogueEngine,
    ROLE_EMPIRICIST,
    ROLE_PROPOSER,
    ROLE_SKEPTIC,
)
from storage.kuzu_graph import (
    STATE_CURIOUS_PENDING,
    STATE_FAILED_DEAD_END,
    KuzuGraphEngine,
)


@pytest.fixture
def temp_graph_dir() -> Generator[str, None, None]:
    tmp = tempfile.mkdtemp(prefix="synap_dialectic_test_")
    db_path = os.path.join(tmp, "kuzu_test")
    yield db_path
    shutil.rmtree(tmp, ignore_errors=True)


class FakeSession:
    """Mock session supporting universe forking and graph access."""

    def __init__(self, graph: KuzuGraphEngine) -> None:
        self.universe_id = "univ-main"
        self.graph = graph
        self.forked: dict[str, str] = {}
        self.turns: list[dict[str, Any]] = []

    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        self.forked[new_universe_id] = new_name
        return new_universe_id

    def record_turn(self, role: str, content: str, universe_id: str | None = None) -> None:
        self.turns.append({"role": role, "content": content, "universe_id": universe_id})


class ForkingSession(FakeSession):
    """Fake session that materialises forks (and their decision snapshot).

    ``UniverseBranch.fork`` copies the parent decisions into the child under
    ``{child}~{origin}`` ids, which is exactly the state that must not block
    the ephemeral universe from being pruned.
    """

    def __init__(self, graph: KuzuGraphEngine, *, persist_decision: bool = False) -> None:
        super().__init__(graph)
        self.persist_decision = persist_decision
        graph.upsert_universe(self.universe_id, "main", "main", {})

    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        super().fork_universe(new_universe_id, new_name)
        self.graph.upsert_universe(new_universe_id, new_name, "main", {})
        for decision in self.graph.fetch_decisions(self.universe_id):
            self.graph.upsert_decision(
                f"{new_universe_id}~{decision['id']}",
                new_universe_id,
                str(decision["summary"]),
                str(decision["rationale"]),
                str(decision["state"]),
                float(decision["confidence"]),
            )
        if self.persist_decision:
            self.graph.upsert_decision(
                f"{new_universe_id}:kept",
                new_universe_id,
                "decision that references the fork",
                "must survive pruning",
                "COMMITTED",
                0.9,
            )
        return new_universe_id


def _approving_worker() -> Any:
    """Build a urlopen stand-in that approves every dialectic thesis."""
    calls = {"count": 0}

    def fake_post(req: Any, timeout: float = 15.0) -> Any:
        calls["count"] += 1
        if calls["count"] % 2:
            content = "Propuesta de ring buffer SPSC con alignas(64)."
        else:
            content = json.dumps(
                {"verdict": "APPROVE", "objection": "", "claim_to_verify": None}
            )
        mock_response = MagicMock()
        payload = {"choices": [{"message": {"content": content}}]}
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        return mock_response

    return fake_post



def test_inner_dialogue_approved(temp_graph_dir: str) -> None:
    """When the Skeptic approves the thesis, consensus is reached without arbiter overhead."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine = InnerDialogueEngine(session)

    proposer_reply = "Usar un ring buffer SPSC con alignas(64) y memory_order_acquire/release."
    skeptic_reply = json.dumps({"verdict": "APPROVE", "objection": "", "claim_to_verify": None})

    call_count = 0

    def fake_post(req: Any, timeout: float = 15.0) -> Any:
        nonlocal call_count
        call_count += 1
        content = proposer_reply if call_count == 1 else skeptic_reply
        mock_response = MagicMock()
        payload = {"choices": [{"message": {"content": content}}]}
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        return mock_response

    with patch("urllib.request.urlopen", side_effect=fake_post):
        report = engine.conduct_dialogue("¿Cómo resolver una condición de carrera?")

    assert report.consensus_reached is True
    assert report.challenged is False
    assert len(report.turns) == 2
    assert report.turns[0].role == ROLE_PROPOSER
    assert report.turns[1].role == ROLE_SKEPTIC
    assert "TESIS APROBADA" in report.distilled_resolution
    assert report.ephemeral_universe_id in session.forked

    graph.close()


def test_inner_dialogue_challenged_triggers_empiricist_and_dead_end(temp_graph_dir: str) -> None:
    """When the Skeptic challenges a false abstraction, the Empiricist resolves it and marks dead-end."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine = InnerDialogueEngine(session)

    proposer_reply = "Usar folly::ConcurrentQueue en la GPU."
    skeptic_reply = json.dumps({
        "verdict": "CHALLENGE",
        "objection": "folly::ConcurrentQueue es incompatible y no existe en GPU device code",
        "claim_to_verify": "folly ConcurrentQueue CUDA GPU support",
    })
    empiricist_reply = "La documentación de Folly confirma que es exclusiva de CPU y no compila en CUDA."

    call_count = 0

    def fake_post(req: Any, timeout: float = 15.0) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            content = proposer_reply
        elif call_count == 2:
            content = skeptic_reply
        else:
            content = empiricist_reply

        mock_response = MagicMock()
        payload = {"choices": [{"message": {"content": content}}]}
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        return mock_response

    mock_search = {
        "status": "success",
        "results": [{"snippet": "Folly is a collection of C++17 components developed at Facebook for Linux x86."}],
    }

    with patch("urllib.request.urlopen", side_effect=fake_post), \
         patch("reasoning.inner_dialogue.web_search", return_value=mock_search):
        report = engine.conduct_dialogue("condición de carrera en GPU")

    assert report.challenged is True
    assert len(report.turns) == 3
    assert report.turns[2].role == ROLE_EMPIRICIST
    assert report.dead_end_identified is not None
    assert "OBJECIÓN VALIDADA" in report.distilled_resolution

    # Verify the validated objection was recorded through the dead-end API:
    # it keeps its full text, carries a real penalty, and is addressable by slug.
    assert report.dead_end_identified is not None
    from mcp.tools.record_dead_end import _slugify

    dead_id = _slugify(report.dead_end_identified)
    concept = graph.get_concept(dead_id)
    assert concept is not None
    assert concept["state"] == STATE_FAILED_DEAD_END
    assert concept["name"] == report.dead_end_identified
    assert concept["penalty_weight"] > 0.0

    graph.close()


def test_dialectic_prunes_its_ephemeral_universes(temp_graph_dir: str) -> None:
    """Repeated dialectic cycles leave the universe count bounded."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    graph.upsert_decision(
        "main-decision", "univ-main", "parent", "canonical", "COMMITTED", 0.8
    )
    session = ForkingSession(graph)
    engine = InnerDialogueEngine(session)

    with patch("urllib.request.urlopen", side_effect=_approving_worker()):
        for _ in range(5):
            report = engine.conduct_dialogue("¿Cómo podar universos efímeros?")
            assert report.ephemeral_universe_id not in graph.fetch_ids("Universe")

    assert graph.fetch_ids("Universe") == ["univ-main"]
    assert graph.fetch_ids("Decision") == ["main-decision"]
    graph.close()


def test_dialectic_keeps_a_universe_referenced_by_a_decision(temp_graph_dir: str) -> None:
    """A persisted decision inside the fork keeps that universe alive."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = ForkingSession(graph, persist_decision=True)
    engine = InnerDialogueEngine(session)

    with patch("urllib.request.urlopen", side_effect=_approving_worker()):
        report = engine.conduct_dialogue("¿Cómo preservar un universo referenciado?")

    assert report.ephemeral_universe_id in graph.fetch_ids("Universe")
    assert sorted(graph.fetch_ids("Universe")) == sorted(
        ["univ-main", report.ephemeral_universe_id]
    )
    graph.close()


def test_autonomous_dream_loop_lifecycle() -> None:
    """The AutonomousDreamLoop respects idle thresholds and triggers autonomous cycles."""
    async def run_lifecycle() -> None:
        curiosity_mock = MagicMock()
        curiosity_mock.explore_next_pending_cue.return_value = CuriosityExplorationReport(
            cue_id="cue_idle_1",
            topic="Investigación en reposo",
            success=True,
            concept_id="c_dream",
            sources=["https://example.com/spec"],
            elapsed_ms=50.0,
        )

        loop = AutonomousDreamLoop(
            curiosity_engine=curiosity_mock,
            idle_threshold_sec=0.1,  # Fast idle for testing
            check_interval_sec=0.05,
        )

        # Initially not idle
        loop.record_activity()
        assert loop.is_idle() is False

        # Wait for idle threshold
        await asyncio.sleep(0.15)
        assert loop.is_idle() is True

        # Step cycle
        report = await loop.step_cycle()
        assert report is not None
        assert report.curiosity_explored is True
        assert report.curiosity_report is not None
        assert report.curiosity_report.concept_id == "c_dream"
        assert loop.cycles_completed == 1

        # Record activity resets idle
        loop.record_activity()
        assert loop.is_idle() is False
        skipped = await loop.step_cycle()
        assert skipped is None

    asyncio.run(run_lifecycle())
