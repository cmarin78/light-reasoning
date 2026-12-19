#!/usr/bin/env python3
"""Tests for the Inner Speech Dialectic Engine and Autonomous Dream Loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from typing import Any, AsyncGenerator, Generator, Mapping
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from core.micro_agents import get_micro_agent
from inference.client import InferenceClient
from reasoning.curiosity_engine import CuriosityEngine, CuriosityExplorationReport
from reasoning.dream_loop import AutonomousDreamLoop
from reasoning.inner_dialogue import (
    APPROACHES,
    DEFAULT_DIALECTIC_APPROACH,
    DialecticReport,
    EMPIRICIST_SYSTEM_PROMPT,
    InnerDialogueEngine,
    PROPOSER_SYSTEM_PROMPT,
    ROLE_EMPIRICIST,
    ROLE_PROPOSER,
    ROLE_SKEPTIC,
    SKEPTIC_SYSTEM_PROMPT,
    get_approach,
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


def _urlopen_reply(content: str) -> Any:
    """Build a urlopen stand-in that always answers with ``content``."""

    def fake_post(req: Any, timeout: float = 15.0) -> Any:
        mock_response = MagicMock()
        payload = {"choices": [{"message": {"content": content}}]}
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        return mock_response

    return fake_post


class _ScriptedTransport:
    """Offline transport replaying one scripted reply per stream call.

    A reply may be an exception instance, in which case the stream raises it so
    the executor's failure isolation is exercised without a live stack.
    """

    def __init__(self, replies: list[Any]) -> None:
        self._replies = list(replies)
        self.payloads: list[dict[str, Any]] = []
        self.calls = 0
        self.last_finish_reason = "stop"

    @property
    def time_scale(self) -> float:
        return 1.0

    async def stream(
        self, payload: Mapping[str, Any]
    ) -> AsyncGenerator[str, None]:
        self.payloads.append(dict(payload))
        self.calls += 1
        reply = self._replies.pop(0) if self._replies else ""
        if isinstance(reply, Exception):
            raise reply
        if reply:
            yield str(reply)


def _engine_with_replies(
    session: FakeSession, replies: list[Any]
) -> tuple[InnerDialogueEngine, _ScriptedTransport]:
    """Build an engine whose micro-agent calls replay ``replies`` offline."""
    transport = _ScriptedTransport(replies)
    engine = InnerDialogueEngine(
        session, micro_agent_client=InferenceClient(transport=transport)
    )
    return engine, transport


def test_inner_dialogue_approved(temp_graph_dir: str) -> None:
    """When the Skeptic approves the thesis, consensus is reached without arbiter overhead."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)

    proposer_reply = "Usar un ring buffer SPSC con alignas(64) y memory_order_acquire/release."
    skeptic_reply = json.dumps({"verdict": "APPROVE", "objection": "", "claim_to_verify": None})
    engine, _ = _engine_with_replies(session, [skeptic_reply])

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply(proposer_reply)):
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

    proposer_reply = "Usar folly::ConcurrentQueue en la GPU."
    skeptic_reply = json.dumps({
        "verdict": "CHALLENGE",
        "objection": "folly::ConcurrentQueue es incompatible y no existe en GPU device code",
        "claim_to_verify": "folly ConcurrentQueue CUDA GPU support",
    })
    empiricist_reply = "La documentación de Folly confirma que es exclusiva de CPU y no compila en CUDA."
    engine, _ = _engine_with_replies(session, [skeptic_reply, empiricist_reply])

    mock_search = {
        "status": "success",
        "results": [{"snippet": "Folly is a collection of C++17 components developed at Facebook for Linux x86."}],
    }

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply(proposer_reply)), \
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


def test_skeptic_turn_runs_through_the_reflection_micro_agent(temp_graph_dir: str) -> None:
    """The skeptic role is served by the reflection micro-agent, not a raw worker call."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    skeptic_reply = json.dumps({"verdict": "APPROVE", "objection": "", "claim_to_verify": None})
    engine, transport = _engine_with_replies(session, [skeptic_reply])

    with patch("urllib.request.urlopen") as urlopen:
        out = engine._call_worker(SKEPTIC_SYSTEM_PROMPT, "auditá la propuesta")

    urlopen.assert_not_called()
    assert transport.calls == 1
    prompt = str(transport.payloads[0]["prompt"])
    # The reflection agent owns the system slot; the role prompt survives as task text.
    assert get_micro_agent("reflection").system_prompt in prompt
    assert SKEPTIC_SYSTEM_PROMPT in prompt
    assert out == skeptic_reply
    graph.close()


def test_proposer_keeps_the_direct_worker_call(temp_graph_dir: str) -> None:
    """The proposer stays on the direct worker: no built-in agent generates a proposal."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine, transport = _engine_with_replies(session, [])

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply("propuesta directa")):
        out = engine._call_worker(PROPOSER_SYSTEM_PROMPT, "problema")

    assert out == "propuesta directa"
    assert transport.calls == 0
    graph.close()


def test_empiricist_falls_back_when_the_micro_agent_errors(temp_graph_dir: str) -> None:
    """An error MicroAgentResult routes through the engine's existing fallback, never raising."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    skeptic_reply = json.dumps({
        "verdict": "CHALLENGE",
        "objection": "incompatible con GPU",
        "claim_to_verify": None,
    })
    engine, _ = _engine_with_replies(session, [skeptic_reply, RuntimeError("worker down")])

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply("propuesta")), \
         patch("reasoning.inner_dialogue.web_search", return_value={"status": "success", "results": []}):
        report = engine.conduct_dialogue("condición de carrera")

    assert report.challenged is True
    assert report.turns[2].role == ROLE_EMPIRICIST
    assert "Evidencia empírica sobre" in report.turns[2].content
    assert "La objeción técnica es válida" in report.turns[2].content
    graph.close()


def test_default_approach_is_standard(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no flag and no environment value, the engine keeps today's approach."""
    monkeypatch.delenv("SYNAP_DIALECTIC_APPROACH", raising=False)
    approach = get_approach()
    assert approach.name == DEFAULT_DIALECTIC_APPROACH == "standard"
    assert [role.name for role in approach.roles] == [
        ROLE_PROPOSER,
        ROLE_SKEPTIC,
        ROLE_EMPIRICIST,
        "EXECUTIVE",
    ]


def test_approach_selection_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """``SYNAP_DIALECTIC_APPROACH`` selects the approach when no argument is given."""
    monkeypatch.setenv("SYNAP_DIALECTIC_APPROACH", "hegelian")
    assert get_approach().name == "hegelian"


def test_unknown_approach_falls_back_to_standard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unknown name never fails the dialogue: it warns and runs ``standard``."""
    with caplog.at_level(logging.WARNING):
        approach = get_approach("does-not-exist")
    assert approach.name == "standard"
    assert "Unknown dialectic approach" in caplog.text


@pytest.mark.parametrize(
    "approach_name",
    ["socratic", "hegelian", "steelman", "devil_advocate", "first_principles"],
)
def test_each_approach_runs_end_to_end(
    approach_name: str, temp_graph_dir: str
) -> None:
    """Every registered approach executes its ordered roles and distills a resolution."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine, _ = _engine_with_replies(
        session, ["análisis 1", "análisis 2", "análisis 3"]
    )

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply("respuesta generativa")):
        report = engine.conduct_dialogue("problema de diseño", approach=approach_name)

    expected_roles = [role.name for role in APPROACHES[approach_name].roles]
    assert [turn.role for turn in report.turns] == expected_roles
    assert report.consensus_reached is True
    assert report.challenged is False
    assert report.distilled_resolution.startswith(
        f"[Enfoque Dialéctico Interno: {approach_name.upper()}]"
    )
    assert report.ephemeral_universe_id in session.forked
    graph.close()


def test_approach_selected_by_environment_runs(temp_graph_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment selection reaches conduct_dialogue, not only get_approach."""
    monkeypatch.setenv("SYNAP_DIALECTIC_APPROACH", "hegelian")
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine, _ = _engine_with_replies(session, ["antítesis scriptada"])

    with patch("urllib.request.urlopen", side_effect=_urlopen_reply("tesis y síntesis")):
        report = engine.conduct_dialogue("problema")

    assert [turn.role for turn in report.turns] == ["THESIS", "ANTITHESIS", "SYNTHESIS"]
    assert "HEGELIAN" in report.distilled_resolution
    graph.close()


def test_call_worker_writes_no_memory(temp_graph_dir: str) -> None:
    """A micro-agent turn is ephemeral: no turns, forks, dead ends or decisions are written."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    skeptic_reply = json.dumps({"verdict": "CHALLENGE", "objection": "x", "claim_to_verify": None})
    engine, _ = _engine_with_replies(session, [skeptic_reply])

    with patch("reasoning.inner_dialogue.record_dead_end") as record:
        out = engine._call_worker(SKEPTIC_SYSTEM_PROMPT, "auditá")

    assert out == skeptic_reply
    record.assert_not_called()
    assert session.turns == []
    assert session.forked == {}
    assert graph.fetch_ids("Decision") == []
    graph.close()


def test_call_worker_bridges_inside_a_running_event_loop(temp_graph_dir: str) -> None:
    """Called from async code, the executor runs on its own loop instead of nesting asyncio.run."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = FakeSession(graph)
    engine, transport = _engine_with_replies(session, ["respuesta"])

    async def scenario() -> str:
        assert asyncio.get_running_loop()
        return engine._call_worker(SKEPTIC_SYSTEM_PROMPT, "auditá")

    out = asyncio.run(scenario())

    assert out == "respuesta"
    assert transport.calls == 1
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


def test_dialectic_identity_is_unique_and_the_graph_stays_bounded(
    temp_graph_dir: str,
) -> None:
    """Two runs on the same problem must never share a scratch universe id.

    The scratch id keys the fork snapshot primary keys. Reusing it reused keys
    that a previous run had deleted, and KùzuDB keeps deleted keys in its
    on-disk index, so the next WAL replay failed with a duplicated primary key
    and the graph could not be opened. The clock is frozen here to prove the
    identity does not depend on it, and the graph is reopened to prove the
    pruning left nothing that could collide.
    """
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    session = ForkingSession(graph)
    engine = InnerDialogueEngine(session)

    with patch("reasoning.inner_dialogue.time.time", return_value=1234.5), patch(
        "urllib.request.urlopen", side_effect=_approving_worker()
    ):
        graph.upsert_decision(
            "main-decision", "univ-main", "parent", "canonical", "COMMITTED", 0.8
        )
        first = engine.conduct_dialogue("¿El mismo problema dos veces?")
        second = engine.conduct_dialogue("¿El mismo problema dos veces?")

    assert first.ephemeral_universe_id != second.ephemeral_universe_id
    assert graph.fetch_ids("Universe") == ["univ-main"]
    assert graph.fetch_ids("Decision") == ["main-decision"]
    graph.close()

    reopened = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    try:
        assert reopened.fetch_ids("Universe") == ["univ-main"]
        assert reopened.fetch_ids("Decision") == ["main-decision"]
    finally:
        reopened.close()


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
