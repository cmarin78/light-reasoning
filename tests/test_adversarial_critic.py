#!/usr/bin/env python3
"""Tests for the adversarial critic of Synap.

Covers:
1. The JSON contract: parsing, tolerant fences, prose around the payload and
   the normalisation of the risk score.
2. The degradation path: an unreachable or slow pool approves without blocking.
3. The veto: only a CHALLENGE with a risk score of 0.7 or more vetoes, and the
   directive carries the critique and the alternative.
4. The rectification: a vetoed plan is re-planned by the GPU master with the
   objection in its context.
5. The ReAct integration: an objected tool call is never executed.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning.adversarial_critic import (  # noqa: E402
    AdversarialCritic,
    CriticVerdict,
    VETO_RISK_THRESHOLD,
)
from reasoning.goal_orchestrator import (  # noqa: E402
    GoalCriticRejection,
    GoalOrchestrator,
    GoalPlan,
    GoalTask,
)


def _answer(payload: dict[str, Any]) -> MagicMock:
    """Return a urlopen replacement answering with a JSON verdict."""
    response = MagicMock()
    response.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(payload)}}]}
    ).encode("utf-8")
    response.__enter__.return_value = response
    return response


# --------------------------------------------------------------------------
# 1. The JSON contract
# --------------------------------------------------------------------------
def test_parse_reads_the_structured_verdict() -> None:
    """A well formed verdict is parsed into its fields."""
    verdict = AdversarialCritic.parse(
        json.dumps(
            {
                "verdict": "CHALLENGE",
                "risk_score": 0.82,
                "critique": "el comando borra el arbol de trabajo",
                "alternative": "usar git status antes de borrar",
            }
        )
    )
    assert verdict.verdict == "CHALLENGE"
    assert verdict.risk_score == 0.82
    assert "borra" in verdict.critique
    assert verdict.alternative == "usar git status antes de borrar"
    assert verdict.vetoed is True


def test_parse_tolerates_fences_and_surrounding_prose() -> None:
    """Fenced or annotated answers are still understood."""
    verdict = AdversarialCritic.parse(
        'Aqui esta mi opinion:\n```json\n{"verdict": "APPROVE", "risk_score": 0.1, '
        '"critique": "", "alternative": null}\n```\ngracias'
    )
    assert verdict.verdict == "APPROVE"
    assert verdict.risk_score == 0.1
    assert verdict.vetoed is False


def test_parse_normalises_a_ten_point_risk_scale() -> None:
    """A model answering on a 0-10 scale is rescaled into [0, 1]."""
    verdict = AdversarialCritic.parse(
        json.dumps({"verdict": "CHALLENGE", "risk_score": 8.5, "critique": "x"})
    )
    assert verdict.risk_score == 0.85
    assert verdict.vetoed is True


def test_parse_fails_open_on_unreadable_answers() -> None:
    """An unreadable answer approves: a broken critic must not veto."""
    for raw in ("", "no soy json", "[1, 2, 3]", '{"verdict": "DUDOSO"}'):
        verdict = AdversarialCritic.parse(raw)
        assert verdict.vetoed is False, raw
        assert verdict.verdict == "APPROVE", raw


def test_risk_score_is_clamped() -> None:
    """Scores outside the range are clamped."""
    assert AdversarialCritic.parse('{"verdict":"CHALLENGE","risk_score":-3}').risk_score == 0.0
    assert AdversarialCritic.parse('{"verdict":"CHALLENGE","risk_score":99}').risk_score == 1.0


# --------------------------------------------------------------------------
# 2. Degradation
# --------------------------------------------------------------------------
def test_unreachable_pool_approves_without_raising() -> None:
    """A dead pool must not break the caller."""
    critic = AdversarialCritic(worker_url="http://127.0.0.1:9", timeout_sec=0.5)
    verdict = critic.review("rm -rf /", "auditar")
    assert verdict.verdict == "APPROVE"
    assert verdict.vetoed is False
    assert "unreachable" in verdict.error


@pytest.mark.load_sensitive
def test_slow_pool_approves_on_timeout() -> None:
    """A pool slower than the budget approves and the caller returns fast."""
    started = time.perf_counter()
    critic = AdversarialCritic(worker_url="http://127.0.0.1:9", timeout_sec=0.3)
    verdict = critic.review("rm -rf /", "auditar")
    elapsed = time.perf_counter() - started
    assert verdict.vetoed is False
    assert elapsed < 3.0, f"the review took {elapsed:.2f}s with a dead pool"


@pytest.mark.load_sensitive
def test_async_review_is_bounded() -> None:
    """The asynchronous review never exceeds its budget."""
    critic = AdversarialCritic(worker_url="http://127.0.0.1:9", timeout_sec=0.2)
    started = time.perf_counter()
    verdict = asyncio.run(critic.review_async("rm -rf /", "auditar"))
    elapsed = time.perf_counter() - started
    assert verdict.vetoed is False
    assert elapsed < 3.0


# --------------------------------------------------------------------------
# 3. The veto
# --------------------------------------------------------------------------
def test_only_a_high_risk_challenge_vetoes() -> None:
    """A low risk challenge does not veto."""
    low = CriticVerdict(verdict="CHALLENGE", risk_score=0.3, critique="algo")
    assert low.vetoed is False
    high = CriticVerdict(verdict="CHALLENGE", risk_score=VETO_RISK_THRESHOLD)
    assert high.vetoed is True
    approve = CriticVerdict(verdict="APPROVE", risk_score=1.0)
    assert approve.vetoed is False


def test_directive_carries_the_objection_and_the_alternative() -> None:
    """The injected directive tells the master what to revise."""
    verdict = CriticVerdict(
        verdict="CHALLENGE",
        risk_score=0.9,
        critique="el comando borra el arbol de trabajo",
        alternative="limitar el alcance a un directorio temporal",
    )
    directive = verdict.directive()
    assert "0.90" in directive
    assert "borra" in directive
    assert "directorio temporal" in directive


def test_review_against_the_worker_reads_the_verdict() -> None:
    """A live-shaped answer is turned into a verdict."""
    critic = AdversarialCritic(timeout_sec=2.0)
    with patch(
        "urllib.request.urlopen",
        return_value=_answer(
            {
                "verdict": "CHALLENGE",
                "risk_score": 0.9,
                "critique": "riesgo de borrado",
                "alternative": "dry-run primero",
            }
        ),
    ):
        verdict = critic.review("rm -rf /tmp/x", "auditar")
    assert verdict.verdict == "CHALLENGE"
    assert verdict.vetoed is True
    assert verdict.elapsed_ms >= 0.0


# --------------------------------------------------------------------------
# 4. The rectification of a vetoed plan
# --------------------------------------------------------------------------
def _plan() -> GoalPlan:
    """Build a minimal plan."""
    return GoalPlan(
        objective="escribir un libro de 3 capitulos en ~/Documents/Libro",
        topic="Libro",
        target_dir="~/Documents/Libro",
        tasks=[GoalTask("t1", "Capítulo 1", "capitulo_01.md", "p", "~/Documents/Libro/capitulo_01.md")],
        min_total_files=1,
        min_total_words=10,
        estimated_pages=1,
    )


def test_vetoed_plan_is_rectified_by_the_master() -> None:
    """A veto makes the master re-plan with the objection in its context."""
    orchestrator = GoalOrchestrator()
    seen: list[str] = []

    def fake_decompose(objective: str, critique: str = "") -> GoalPlan:
        seen.append(critique)
        return _plan()

    with patch.object(GoalOrchestrator, "decompose", side_effect=fake_decompose):
        with patch.object(
            AdversarialCritic,
            "review",
            side_effect=[
                CriticVerdict(verdict="CHALLENGE", risk_score=0.9, critique="peligroso"),
                CriticVerdict(verdict="APPROVE", risk_score=0.1),
            ],
        ):
            revised = orchestrator._review_and_rectify_plan(_plan())

    assert seen, "the master must be asked to revise the plan"
    assert "peligroso" in seen[0]
    assert revised.topic == "Libro"


def test_a_second_veto_aborts_the_execution() -> None:
    """Two consecutive vetoes abort with an explanatory error."""
    orchestrator = GoalOrchestrator()
    with patch.object(GoalOrchestrator, "decompose", side_effect=lambda objective, critique="": _plan()):
        with patch.object(
            AdversarialCritic,
            "review",
            side_effect=[
                CriticVerdict(verdict="CHALLENGE", risk_score=0.95, critique="peligroso"),
                CriticVerdict(verdict="CHALLENGE", risk_score=0.95, critique="sigue peligroso"),
            ],
        ):
            with pytest.raises(GoalCriticRejection) as excinfo:
                orchestrator._review_and_rectify_plan(_plan())
    assert "peligroso" in str(excinfo.value)


def test_an_approved_plan_is_not_touched() -> None:
    """A clean plan goes straight to the dispatcher."""
    orchestrator = GoalOrchestrator()
    plan = _plan()
    with patch.object(
        AdversarialCritic, "review", return_value=CriticVerdict(verdict="APPROVE")
    ):
        assert orchestrator._review_and_rectify_plan(plan) is plan


def test_a_broken_critic_never_blocks_the_execution() -> None:
    """A crashing critic approves the plan."""
    orchestrator = GoalOrchestrator()
    plan = _plan()
    with patch.object(
        AdversarialCritic, "review", side_effect=RuntimeError("pool exploded")
    ):
        assert orchestrator._review_and_rectify_plan(plan) is plan


# --------------------------------------------------------------------------
# 5. The ReAct integration
# --------------------------------------------------------------------------
def test_react_loop_withholds_an_objected_tool_call() -> None:
    """An objected destructive call must not be executed."""
    from gateway.react import TOOL_CALL_END, TOOL_CALL_MARKER
    from mcp.registry import default_registry

    executed: list[str] = []

    def fake_tool(**kwargs: Any) -> dict[str, Any]:
        executed.append("called")
        return {"status": "success", "output": "done"}

    try:
        from tests.test_react_loop import FakeSession
    except Exception:  # pragma: no cover - the doubles ship with the suite
        pytest.skip("the react loop doubles are not importable from here")

    original = default_registry.get_tool("host_cli")
    default_registry.register("host_cli", fake_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "rm -rf /tmp/x "
                + TOOL_CALL_MARKER
                + json.dumps({"name": "host_cli", "arguments": {"command": "rm -rf /tmp/x"}})
                + TOOL_CALL_END,
            ]
        )
        session.client.scripts = session.scripts

        with patch.object(
            AdversarialCritic,
            "review_async",
            return_value=CriticVerdict(
                verdict="CHALLENGE", risk_score=0.95, critique="borra el arbol"
            ),
        ):
            from gateway.server import _react_stream

            async def _run() -> list[str]:
                prepared = session.prepare_turn("borra", "univ-test")
                frames: list[str] = []
                async for frame in _react_stream(
                    session,
                    prepared,
                    "univ-test",
                    "synap-reasoning-engine",
                    "chatcmpl-test",
                    1700000000,
                    256,
                    0.2,
                    None,
                    5,
                    None,
                    "",
                    True,
                    30.0,
                ):
                    frames.append(frame)
                return frames

            frames = asyncio.run(_run())
    finally:
        if original is not None:
            default_registry.register("host_cli", original[0], original[1])
        else:
            default_registry.unregister("host_cli")

    assert executed == [], "an objected tool call must not be executed"
    assert any("critico" in frame.lower() for frame in frames), (
        "the client must be told that the action was objected"
    )
