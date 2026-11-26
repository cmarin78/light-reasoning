#!/usr/bin/env python3
"""Tests for the branching planner (MCTS) of Synap.

Covers:
1. The branching itself: every branch is a real universe in KùzuDB, the
   branches run concurrently and each one is isolated from the others.
2. The value function: the objective consistency, the dead-end freedom and
   the feasibility of the proposed tool calls decide the winner.
3. The pruning: the dead branches are deleted from the graph and the winning
   trajectory is consolidated into the user's universe.
4. The degradation: a slot that times out (or dies) never breaks the search.
5. The integration: the ReAct directive and the branch policy.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from multiverse.engine import MultiverseEngine  # noqa: E402
from reasoning.mcts_planner import (  # noqa: E402
    BRANCH_FAILURE_THRESHOLD,
    BranchLeaf,
    MCTSPlanner,
    MCTSResult,
    branch_universe_id,
    should_branch,
    tool_requirements,
)
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402


class FakeSession:
    """A session that forks real universes in a real KùzuDB graph."""

    def __init__(self, graph: KuzuGraphEngine, universe_id: str = "univ-default") -> None:
        self.graph = graph
        self.universe_id = universe_id
        self.multiverse = MultiverseEngine(graph, MagicMock())
        self.multiverse.start_session(universe_id, "Parent universe")
        self.turns: list[tuple[str, str, str]] = []
        #: The metadata of every forked universe, captured at fork time.
        self.forked: dict[str, dict[str, Any] | None] = {}

    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        """Fork the current universe into a child branch."""
        self.multiverse.fork_session(self.universe_id, new_universe_id, new_name)
        self.forked[new_universe_id] = self.graph.fetch_universe_metadata(
            new_universe_id
        )
        return new_universe_id

    def record_turn(self, role: str, content: str, universe_id: str) -> None:
        """Record a turn inside a universe."""
        self.turns.append((role, content, universe_id))


class FakePool:
    """A CPU worker pool that answers with a canned branch payload."""

    def __init__(self, answers: dict[str, str], delay: float = 0.0) -> None:
        self.answers = answers
        self.delay = delay
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.requests: list[dict[str, Any]] = []

    def urlopen(self, request: Any, timeout: float | None = None) -> Any:
        """Answer a completion request with the payload of its strategy."""
        payload = json.loads(request.data.decode("utf-8"))
        self.requests.append(payload)
        prompt = payload["messages"][-1]["content"]
        answer = ""
        for marker, text in self.answers.items():
            if marker in prompt:
                answer = text
                break
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(0.05)
            response = MagicMock()
            response.read.return_value = json.dumps(
                {"choices": [{"message": {"content": answer}}]}
            ).encode("utf-8")
            response.__enter__.return_value = response
            return response
        finally:
            with self.lock:
                self.in_flight -= 1

    def slow_urlopen(self, request: Any, timeout: float | None = None) -> Any:
        """Answer a completion request after a delay longer than the budget."""
        time.sleep(1.5)
        raise TimeoutError("the slot never answered")


def _branch_payload(approach: str, answer: str, tools: list[dict[str, Any]] | None = None) -> str:
    """Return the JSON answer of a branch."""
    return json.dumps(
        {"approach": approach, "answer": answer, "tool_calls": tools or []}
    )


@pytest.fixture
def graph(tmp_path: Any) -> Any:
    """Provide an isolated KùzuDB engine."""
    engine = KuzuGraphEngine(
        db_path=str(tmp_path / "kuzu_mcts"), buffer_pool_gb=1, num_threads=2
    )
    yield engine
    engine.close()


# --------------------------------------------------------------------------
# 1. Branching
# --------------------------------------------------------------------------
def test_the_branches_are_real_universes_in_kuzudb(graph: Any) -> None:
    """Every branch forks the universe into an ephemeral KùzuDB universe."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload("via A", "la causa raiz del fallo es X"),
            "ALTERNATIVA": _branch_payload("via B", "la via alternativa llega con Y"),
            "CONSERVADOR": _branch_payload("via C", "la ruta simple es Z"),
        }
    )
    planner = MCTSPlanner(session=session, branch_count=3, timeout_sec=5.0)
    with patch("urllib.request.urlopen", pool.urlopen):
        result = asyncio.run(planner.explore("repara el fallo de compilacion"))

    assert len(result.leaves) == 3
    for leaf in result.leaves:
        assert leaf.universe_id.startswith("univ-mcts-univ-default-")
        assert leaf.universe_id.endswith(f"-branch-{leaf.index}")
    # Every branch was forked into a real universe with its own lineage.
    assert set(session.forked) == {leaf.universe_id for leaf in result.leaves}
    for metadata in session.forked.values():
        assert metadata is not None
        assert metadata["parent_universe_id"] == "univ-default"
    # Each branch recorded its own trajectory inside its own universe, and
    # nothing reached the universe of the user.
    recorded = {universe for _role, _content, universe in session.turns}
    assert recorded == {leaf.universe_id for leaf in result.leaves}
    assert "univ-default" not in recorded


def test_the_branches_run_concurrently(graph: Any) -> None:
    """The branches are explored in parallel, not one after the other."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload("via A", "respuesta A"),
            "ALTERNATIVA": _branch_payload("via B", "respuesta B"),
            "CONSERVADOR": _branch_payload("via C", "respuesta C"),
        },
        delay=0.2,
    )
    planner = MCTSPlanner(session=session, branch_count=3, timeout_sec=10.0)
    with patch("urllib.request.urlopen", pool.urlopen):
        asyncio.run(planner.explore("problema abierto"))
    assert pool.max_in_flight > 1, "the branches did not overlap"


def test_the_branch_ids_follow_the_convention() -> None:
    """The branch ids follow the ``univ-mcts-<id>-branch-<k>`` convention."""
    branch = branch_universe_id("univ-default", 2, "ab12cd")
    assert branch == "univ-mcts-univ-default-ab12cd-branch-2"


# --------------------------------------------------------------------------
# 2. Value function and selection
# --------------------------------------------------------------------------
def test_the_winner_is_the_branch_that_covers_the_objective(graph: Any) -> None:
    """The branch that answers the objective wins the search."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload(
                "via A", "el error de compilacion viene del modulo de autenticacion"
            ),
            "ALTERNATIVA": _branch_payload("via B", "sin relacion con el objetivo"),
            "CONSERVADOR": _branch_payload("via C", "otra cosa sin relacion"),
        }
    )
    planner = MCTSPlanner(session=session, branch_count=3, timeout_sec=5.0)
    with patch("urllib.request.urlopen", pool.urlopen):
        result = asyncio.run(
            planner.explore("repara el error de compilacion del modulo de autenticacion")
        )

    assert result.ok
    assert result.winner is not None
    assert "autenticacion" in result.winner.answer
    assert result.winner.score > 0.0
    assert result.winner.score_parts["objective_consistency"] > 0.0


def test_an_infeasible_tool_call_lowers_the_score(graph: Any) -> None:
    """A branch that proposes a tool that does not exist is penalised."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload(
                "via A",
                "repara el error de compilacion del modulo",
                [{"name": "herramienta_inexistente", "arguments": {}}],
            ),
            "ALTERNATIVA": _branch_payload(
                "via B",
                "repara el error de compilacion del modulo",
                [{"name": "workspace_query", "arguments": {"query": "error"}}],
            ),
        }
    )
    schemas = tool_requirements(
        [
            {
                "type": "function",
                "function": {
                    "name": "workspace_query",
                    "parameters": {"required": ["query"]},
                },
            }
        ]
    )
    planner = MCTSPlanner(
        session=session,
        branch_count=2,
        timeout_sec=5.0,
        tool_schemas=schemas,
    )
    with patch("urllib.request.urlopen", pool.urlopen):
        result = asyncio.run(planner.explore("repara el error de compilacion"))

    assert result.ok
    assert result.winner is not None
    assert result.winner.score_parts["tool_feasibility"] == 1.0
    infeasible = [leaf for leaf in result.leaves if leaf.score_parts["tool_feasibility"] == 0.0]
    assert len(infeasible) == 1


def test_a_branch_with_a_dead_end_is_penalised(graph: Any) -> None:
    """A branch that repeats a proven dead end loses points."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload("via A", "repara el error de compilacion"),
            "ALTERNATIVA": _branch_payload("via B", "repara el error de compilacion"),
        }
    )
    planner = MCTSPlanner(session=session, branch_count=2, timeout_sec=5.0)
    with patch("urllib.request.urlopen", pool.urlopen):
        result = asyncio.run(planner.explore("repara el error de compilacion"))

    assert result.ok
    assert result.winner is not None
    # The branch that repeats the dead end is recorded as a rejected decision
    # inside its own universe, so the value function sees it.
    dead_leaf = result.leaves[1]
    graph.upsert_decision(
        f"{dead_leaf.universe_id}:failure",
        dead_leaf.universe_id,
        "intento fallido",
        "el mismo camino ya se provio fatal",
        "REJECTED",
        0.0,
    )
    scored = planner.score_leaf(dead_leaf, "repara el error de compilacion")
    assert scored.dead_end_freedom < 1.0


# --------------------------------------------------------------------------
# 3. Consolidation and pruning
# --------------------------------------------------------------------------
def test_the_dead_branches_are_pruned_and_the_winner_is_consolidated(graph: Any) -> None:
    """The losers are deleted and the winner lands in the user's universe."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload(
                "via A", "la causa raiz del fallo de compilacion es el import"
            ),
            "ALTERNATIVA": _branch_payload("via B", "nada que ver"),
            "CONSERVADOR": _branch_payload("via C", "tampoco"),
        }
    )
    planner = MCTSPlanner(session=session, branch_count=3, timeout_sec=5.0)
    with patch("urllib.request.urlopen", pool.urlopen):
        result = asyncio.run(planner.explore("diagnostica el fallo de compilacion"))

    assert result.ok
    assert result.winner is not None
    # The dead branches are gone from the graph.
    for universe_id in result.pruned_universes:
        assert graph.fetch_universe_metadata(universe_id) is None
    assert len(result.pruned_universes) == 2
    # The winner survives and its lineage is consolidated in the parent.
    assert graph.fetch_universe_metadata(result.winner.universe_id) is not None
    # The raw draft of the 3B branch never reaches the history of the user as
    # an assistant turn: it would anchor the master model to a shallow draft.
    assistant_turns = [
        content
        for role, content, universe in session.turns
        if universe == "univ-default" and role == "ASSISTANT"
    ]
    assert not any("causa raiz" in content for content in assistant_turns)
    # The consolidation is documented as a decision of the parent universe.
    decisions = graph.fetch_decisions("univ-default")
    assert any("MCTS" in decision["summary"] for decision in decisions)


# --------------------------------------------------------------------------
# 4. Degradation
# --------------------------------------------------------------------------
def test_a_timed_out_slot_does_not_break_the_search(graph: Any) -> None:
    """A slot that never answers is tolerated: the other branches win."""
    session = FakeSession(graph)
    pool = FakePool(
        {
            "ALTERNATIVA": _branch_payload("via B", "la via alternativa llega con Y"),
            "CONSERVADOR": _branch_payload("via C", "la ruta simple es Z"),
        }
    )

    def urlopen(request: Any, timeout: float | None = None) -> Any:
        """Answer fast, except for the branch that must time out."""
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][-1]["content"]
        if "DIAGNOSTICO" in prompt:
            return pool.slow_urlopen(request, timeout)
        return pool.urlopen(request, timeout)

    planner = MCTSPlanner(session=session, branch_count=3, timeout_sec=0.4)
    with patch("urllib.request.urlopen", urlopen):
        result = asyncio.run(planner.explore("problema con un slot muerto"))

    assert result.ok
    assert result.winner is not None
    timed_out = [leaf for leaf in result.leaves if leaf.timed_out]
    assert len(timed_out) == 1
    assert timed_out[0].score < result.winner.score
    # The timed out branch is pruned with the rest of the dead ones.
    assert timed_out[0].universe_id in result.pruned_universes


def test_a_dead_pool_leaves_the_turn_alive(graph: Any) -> None:
    """When no branch answers, the search returns without a winner."""
    session = FakeSession(graph)

    def urlopen(request: Any, timeout: float | None = None) -> Any:
        raise OSError("the pool is down")

    planner = MCTSPlanner(session=session, branch_count=2, timeout_sec=2.0)
    with patch("urllib.request.urlopen", urlopen):
        result = asyncio.run(planner.explore("problema sin pool"))

    assert not result.ok
    assert result.answer == ""
    assert all(leaf.error for leaf in result.leaves)


# --------------------------------------------------------------------------
# 5. Integration: the ReAct policy
# --------------------------------------------------------------------------
def test_two_failures_open_the_branching() -> None:
    """The search opens after two failed attempts, not after one."""
    assert should_branch(0) is False
    assert should_branch(1) is False
    assert should_branch(BRANCH_FAILURE_THRESHOLD) is True
    assert should_branch(5) is True
    assert should_branch(5, enabled=False) is False


def test_the_deep_directive_is_detected_and_stripped() -> None:
    """The '/think:deep' and '/think' directives are recognised and never reach the model."""
    from gateway.react import detect_deep_exploration, strip_deep_directive

    assert detect_deep_exploration("analiza el repo /think:deep") is True
    assert detect_deep_exploration("analiza el repo /think") is True
    assert detect_deep_exploration("/think analiza el repo") is True
    assert detect_deep_exploration("analiza el repo") is False
    assert strip_deep_directive("analiza el repo /think:deep") == "analiza el repo"
    assert strip_deep_directive("analiza el repo /think") == "analiza el repo"
    assert strip_deep_directive("/think analiza el repo") == "analiza el repo"


def test_the_orchestrator_recovers_a_failed_chapter_with_a_branch(graph: Any) -> None:
    """A chapter that fails on every endpoint is recovered by a branch."""
    from reasoning.goal_orchestrator import GoalOrchestrator, GoalPlan, GoalTask

    session = FakeSession(graph)
    pool = FakePool(
        {
            "DIAGNOSTICO": _branch_payload(
                "via A", "el capitulo recovered por una rama paralela"
            ),
        }
    )
    planner = MCTSPlanner(session=session, branch_count=1, timeout_sec=5.0)
    orchestrator = GoalOrchestrator(mcts_planner=planner)
    plan = GoalPlan(
        objective="escribir un manual",
        topic="manual",
        target_dir="/tmp/mcts-goal",
        tasks=[],
        min_total_files=1,
        min_total_words=100,
        estimated_pages=1,
    )
    task = GoalTask(
        task_id="t1",
        title="Introduccion",
        filename="01_introduccion.md",
        path="/tmp/mcts-goal/01_introduccion.md",
        prompt="escribe la introduccion",
        min_words=10,
    )

    def urlopen(request: Any, timeout: float | None = None) -> Any:
        """The inference endpoints are down, but the branch pool answers."""
        payload = json.loads(request.data.decode("utf-8"))
        system = payload["messages"][0].get("content", "")
        if "rama de busqueda" not in system:
            raise OSError("the inference endpoint is down")
        return pool.urlopen(request, timeout)

    with patch("urllib.request.urlopen", urlopen):
        recovered = orchestrator._explore_alternative(task, plan)

    assert "rama paralela" in recovered


# --------------------------------------------------------------------------
# 6. Anti-Fluff Gate
# --------------------------------------------------------------------------
def test_an_evasive_answer_is_penalised(graph: Any) -> None:
    """A branch that dodges the question can never win the search."""
    session = FakeSession(graph)
    planner = MCTSPlanner(session=session, branch_count=2, timeout_sec=5.0)
    objective = "explica como reducir la latencia de inferencia con kv cache"

    evasive = BranchLeaf(
        index=0,
        universe_id="univ-mcts-x-branch-0",
        name="branch 0",
        strategy="DIAGNOSTICO: identifica la causa raiz del fallo",
        answer=(
            "Para obtener más detalles te recomiendo buscar en línea guías y "
            "ejemplos sobre el tema, depende de tu caso concreto."
        ),
    )
    concrete = BranchLeaf(
        index=1,
        universe_id="univ-mcts-x-branch-1",
        name="branch 1",
        strategy="ALTERNATIVA: rehaz el paso por un camino distinto",
        answer=(
            "Para reducir la latencia de inferencia con kv cache: reutiliza el "
            "prefijo cacheado del sistema, fija el bloque de prompts y "
            "desplaza el prefill al contexto compartido entre turnos."
        ),
    )

    evasive_score = planner.score_leaf(evasive, objective)
    concrete_score = planner.score_leaf(concrete, objective)

    assert evasive_score.cop_out == 0.7
    assert concrete_score.cop_out == 0.0
    assert concrete_score.total > evasive_score.total + 0.5
    # The evasive branch cannot even reach the floor of the value function.
    assert evasive_score.total < 0.1


def test_the_cop_out_detection_ignores_case_and_accents(graph: Any) -> None:
    """A branch that writes the evasion without accents is still penalised."""
    session = FakeSession(graph)
    planner = MCTSPlanner(session=session, branch_count=1, timeout_sec=5.0)
    assert planner.cop_out_penalty("Te recomiendo BUSCAR EN LINEA") > 0.0
    assert planner.cop_out_penalty("consultar la documentacion") > 0.0
    assert planner.cop_out_penalty("como modelo de lenguaje no puedo") > 0.0
    assert planner.cop_out_penalty("usa un buffer lock-free con DMA") == 0.0


def test_the_branch_prompt_forbids_the_evasions(graph: Any) -> None:
    """The branch contract forbids the evasive answers."""
    session = FakeSession(graph)
    planner = MCTSPlanner(session=session, branch_count=1, timeout_sec=5.0)
    payload = planner.build_payload("problema", "", planner.strategies[0])
    system = payload["messages"][0]["content"]
    assert "PROHIBIDO" in system
    assert "buscar en linea" in system


# --------------------------------------------------------------------------
# 7. Epistemic scaffold
# --------------------------------------------------------------------------
class FakePlanner:
    """A planner that returns a fixed search result."""

    def __init__(self, outcome: MCTSResult) -> None:
        self.outcome = outcome

    async def explore(
        self,
        problem: str,
        context: str = "",
        *,
        trigger: str = "",
        parent_universe_id: str | None = None,
    ) -> MCTSResult:
        """Return the canned search result."""
        return self.outcome


class FakeStreamSession:
    """The session surface used by the ReAct loop."""

    def __init__(self) -> None:
        self.universe_id = "univ-default"
        self.turns: list[tuple[str, str]] = []
        self.offline_simulation = False
        self.client = SimpleNamespace(last_tool_calls=[])

    def record_turn(self, role: str, content: str, universe_id: str | None = None) -> None:
        """Record a turn."""
        self.turns.append((role, content))

    def prepare_turn(self, user_text: str, universe_id: str | None = None) -> Any:
        """Return a prepared turn."""
        return SimpleNamespace(
            prompt="PROMPT",
            user_text=user_text,
            universe_id=universe_id or "univ-default",
            warnings=[],
            zone_counts={"total_tokens": 10},
            fast_path_ms=1.0,
            procedural_heuristics=[],
        )

    async def stream_raw(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
        tools: Any = None,
    ) -> Any:
        """Yield the final answer of the master."""
        yield "respuesta definitiva del master"

    def known_universes(self) -> list[str]:
        """Return the universes of the session."""
        return ["univ-default"]


def test_the_scaffold_replaces_the_raw_draft_in_the_history() -> None:
    """The 3B draft never becomes an assistant turn: the master gets a scaffold."""
    from gateway.server import _mcts_banner, _mcts_scaffold, _react_stream

    winner = BranchLeaf(
        index=0,
        universe_id="univ-mcts-x-branch-0",
        name="branch 0",
        strategy="DIAGNOSTICO: identifica la causa raiz del fallo",
        approach="el cuello de botella es el prefill del contexto",
        answer="usa un buffer lock-free con DMA y barreras de memoria",
        score=0.8,
    )
    outcome = MCTSResult(
        parent_universe_id="univ-default",
        leaves=(winner,),
        winner=winner,
        pruned_universes=("univ-mcts-x-branch-1",),
        elapsed_ms=1234.0,
        trigger="deep",
    )

    scaffold = _mcts_scaffold(outcome)
    assert scaffold.startswith("[Exploración MCTS previa - Estrategia ganadora: DIAGNOSTICO]")
    assert "Hipótesis evaluada: el cuello de botella es el prefill" in scaffold
    assert "buffer lock-free con DMA" in scaffold
    assert "Prohibido usar evasivas" in scaffold

    banner = _mcts_banner(outcome)
    assert "rama 'DIAGNOSTICO' ganadora" in banner
    assert "1234ms" in banner

    session = FakeStreamSession()
    frames: list[str] = []

    async def run() -> None:
        async for frame in _react_stream(
            session,
            session.prepare_turn("explica el cuello de botella"),
            "univ-default",
            "synap-reasoning-engine",
            "chatcmpl-test",
            1700000000,
            256,
            0.2,
            None,
            3,
            None,
            "",
            False,
            60.0,
            True,
        ):
            frames.append(frame)

    with patch("gateway.server._build_mcts_planner", return_value=FakePlanner(outcome)):
        asyncio.run(run())

    # The raw draft of the branch is not in the history as an assistant turn.
    assistant_turns = [content for role, content in session.turns if role == "ASSISTANT"]
    assert not any("lock-free con DMA" in content for content in assistant_turns)
    # The scaffold reaches the master exactly once, as a user directive.
    scaffolds = [
        content for _role, content in session.turns if "Exploración MCTS previa" in content
    ]
    assert len(scaffolds) == 1
    assert "buffer lock-free con DMA" in scaffolds[0]
    # The client is told that the master is synthesising the answer.
    assert any("Sintetizando en GPU Master" in frame for frame in frames)
