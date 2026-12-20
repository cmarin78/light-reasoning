"""Evaluation of negative-knowledge designs: scorecard and policy invariants.

The harness itself lives in ``scripts/eval_negative_knowledge.py`` so the
scorecard is reproducible outside pytest. These tests pin its conclusions: the
never-propagate invariant, determinism, the decay floor and the documented
winner.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest

from storage.graph.constants import (
    DEAD_END_SURFACE_ACTIVATION,
    DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    ENVIRONMENTAL_REVALIDATION_TTL_MS,
    EVIDENCE_DECAY_FLOOR,
    EVIDENCE_DECAY_HALF_LIFE_MS,
    NEGATIVE_KNOWLEDGE_POLICIES,
    STATE_FAILED_DEAD_END,
)
from storage.graph.dead_ends import (
    dead_end_needs_revalidation,
    effective_dead_end_penalty,
    evidence_decay_factor,
    normalize_negative_knowledge_policy,
)
from storage.kuzu_graph import KuzuGraphEngine

_SCRIPT: Final[Path] = (
    Path(__file__).resolve().parent.parent / "scripts" / "eval_negative_knowledge.py"
)


def _load_harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_negative_knowledge", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve their module through sys.modules while executing.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HARNESS: Final[ModuleType] = _load_harness()


@pytest.fixture(scope="module")
def scorecard(tmp_path_factory: pytest.TempPathFactory) -> list[Any]:
    """Run the full evaluation once for every test that inspects it."""
    workdir = tmp_path_factory.mktemp("negative-knowledge-eval")
    rows: list[Any] = HARNESS.run_evaluation(str(workdir))
    return rows


def _row(scorecard: list[Any], policy: str) -> Any:
    for row in scorecard:
        if row.policy == policy:
            return row
    raise AssertionError(f"missing scorecard row for {policy}")


def test_every_variant_is_evaluated(scorecard: list[Any]) -> None:
    assert [row.policy for row in scorecard] == list(NEGATIVE_KNOWLEDGE_POLICIES)


def test_no_variant_lets_a_dead_end_propagate(scorecard: list[Any]) -> None:
    for row in scorecard:
        assert row.invariant_violations == 0, row.policy


def test_evaluation_is_bounded_idempotent_and_deterministic(scorecard: list[Any]) -> None:
    for row in scorecard:
        assert row.bounded, row.policy
        assert row.idempotent, row.policy
        assert row.deterministic, row.policy


def test_evidence_decay_is_floored() -> None:
    assert evidence_decay_factor(0) == 1.0
    assert evidence_decay_factor(EVIDENCE_DECAY_HALF_LIFE_MS) == pytest.approx(0.5)
    assert evidence_decay_factor(10_000 * EVIDENCE_DECAY_HALF_LIFE_MS) == EVIDENCE_DECAY_FLOOR


def test_evidence_decay_misses_an_old_valid_dead_end(scorecard: list[Any]) -> None:
    """A decay that ignores confirmation state downgrades a still-valid dead end."""
    assert _row(scorecard, "evidence_decay").missed_blocks >= 1


def test_class_ttl_costs_more_revalidation_work(scorecard: list[Any]) -> None:
    assert (
        _row(scorecard, "class_ttl").revalidation_work
        > _row(scorecard, "baseline").revalidation_work
    )


def test_winner_is_chosen_by_metrics(scorecard: list[Any]) -> None:
    winner = HARNESS.select_winner(scorecard)
    assert winner == "baseline"
    assert winner == DEFAULT_NEGATIVE_KNOWLEDGE_POLICY
    assert _row(scorecard, "baseline").rank_key() == _row(
        scorecard, "stale_aware"
    ).rank_key()


def test_baseline_preserves_current_penalty_semantics() -> None:
    """The incumbent keeps raw activation weight and halves stale warnings."""
    assert (
        effective_dead_end_penalty(
            2.0, "environmental", True, policy="baseline", surface="warning"
        )
        == 1.0
    )
    assert (
        effective_dead_end_penalty(
            2.0, "environmental", True, policy="baseline", surface=DEAD_END_SURFACE_ACTIVATION
        )
        == 2.0
    )
    assert effective_dead_end_penalty(3.0, "durable", True, policy="baseline") == 3.0


def test_stale_aware_reduces_the_activation_penalty() -> None:
    assert (
        effective_dead_end_penalty(
            2.0,
            "environmental",
            True,
            policy="stale_aware",
            surface=DEAD_END_SURFACE_ACTIVATION,
        )
        == 1.0
    )
    assert (
        effective_dead_end_penalty(
            3.0,
            "durable",
            True,
            policy="stale_aware",
            surface=DEAD_END_SURFACE_ACTIVATION,
        )
        == 3.0
    )


def test_class_ttl_never_expires_durable_dead_ends() -> None:
    now = 1_800_000_000_000
    old = now - ENVIRONMENTAL_REVALIDATION_TTL_MS - 1
    assert dead_end_needs_revalidation(
        "environmental",
        "same",
        "same",
        policy="class_ttl",
        recorded_at=old,
        now_ms=now,
    )
    assert not dead_end_needs_revalidation(
        "durable",
        "other",
        "same",
        policy="class_ttl",
        recorded_at=old,
        now_ms=now,
    )


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError):
        normalize_negative_knowledge_policy("wishful_thinking")


def test_annotate_dead_end_accepts_a_second_annotation(graph: KuzuGraphEngine) -> None:
    """Re-annotating a dead end that already carries a timestamp must not overflow."""
    graph.upsert_concept(
        "annotated", "annotated", "evaluation", STATE_FAILED_DEAD_END, penalty_weight=2.0
    )
    graph.annotate_dead_end(
        "annotated",
        dead_end_class="environmental",
        environment_fingerprint="old",
        revalidated_at=1_800_000_000_000,
    )
    assert graph.annotate_dead_end(
        "annotated",
        dead_end_class="environmental",
        environment_fingerprint="new",
    )
    concept = graph.get_concept("annotated")
    assert concept is not None
    assert concept["revalidated_at"] == 1_800_000_000_000
