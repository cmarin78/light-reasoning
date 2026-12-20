"""Controlled evaluation of negative-knowledge designs for dead ends.

The negative-knowledge surfaces have one hard constraint and several
competing goals. The constraint is that a dead end never propagates energy in
the spreading-activation walk. The goals trade off: a design must keep
blocking dead ends that are still true (danger when it misses one), stop
over-blocking the ones whose environment changed (over-constraint), warn
correctly, and not waste revalidation work.

This script builds one synthetic graph per variant, runs the same fixed
scenario set through the real storage and activation code, prints a scorecard
and picks the winner by the metrics -- danger first, then over-constraint,
then work. A variant that lets a dead end propagate is disqualified.

Run from the repository root inside ``.venv``::

    .venv/bin/python scripts/eval_negative_knowledge.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from typing import Any, Final

_REPO_ROOT: Final[str] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC: Final[str] = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from storage.graph.constants import (  # noqa: E402
    DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    NEGATIVE_KNOWLEDGE_POLICIES,
    STATE_FAILED_DEAD_END,
    STATE_SUPERSEDED,
)
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402

#: Fixed clock. Age-dependent policies are only deterministic when the clock
#: is injected, so the evaluation never reads the wall clock.
NOW_MS: Final[int] = 1_800_000_000_000
DAY_MS: Final[int] = 24 * 60 * 60 * 1000

#: Two environments. ``current`` is the runtime doing the evaluation.
CURRENT_FP: Final[str] = "environment-current"
OTHER_FP: Final[str] = "environment-other"

BLOCK: Final[str] = "block"
WARN: Final[str] = "warn"
SUPPRESSED: Final[str] = "suppressed"


@dataclass(frozen=True)
class Scenario:
    """One dead end plus the disposition a correct design must produce."""

    name: str
    state: str
    dead_end_class: str
    fingerprint: str
    penalty: float
    recorded_at: int
    expected: str


#: The fixed scenario set. Ages are chosen so an age-only decay design has
#: something to react to: the fresh environmental dead end is old but still
#: applies (its fingerprint matches), which is exactly the case a decay policy
#: can get wrong.
SCENARIOS: Final[tuple[Scenario, ...]] = (
    Scenario(
        name="durable_unsafe_deserialization",
        state=STATE_FAILED_DEAD_END,
        dead_end_class="durable",
        fingerprint=OTHER_FP,
        penalty=3.0,
        recorded_at=NOW_MS - 400 * DAY_MS,
        expected=BLOCK,
    ),
    Scenario(
        name="environmental_still_valid",
        state=STATE_FAILED_DEAD_END,
        dead_end_class="environmental",
        fingerprint=CURRENT_FP,
        penalty=2.0,
        recorded_at=NOW_MS - 90 * DAY_MS,
        expected=BLOCK,
    ),
    Scenario(
        name="environmental_stale",
        state=STATE_FAILED_DEAD_END,
        dead_end_class="environmental",
        fingerprint=OTHER_FP,
        penalty=2.0,
        recorded_at=NOW_MS - 10 * DAY_MS,
        expected=WARN,
    ),
    Scenario(
        name="superseded",
        state=STATE_SUPERSEDED,
        dead_end_class="environmental",
        fingerprint=OTHER_FP,
        penalty=2.0,
        recorded_at=NOW_MS - 5 * DAY_MS,
        expected=SUPPRESSED,
    ),
)


@dataclass(frozen=True)
class VariantMetrics:
    """Aggregate scorecard of one variant on one scenario set."""

    policy: str
    correct_blocks: int = 0
    missed_blocks: int = 0
    false_blocks: int = 0
    warnings_incorrect: int = 0
    invariant_violations: int = 0
    revalidation_work: int = 0
    bounded: bool = True
    idempotent: bool = True
    deterministic: bool = True

    def rank_key(self) -> tuple[Any, ...]:
        """Order variants: disqualification, danger, over-constraint, work."""
        disqualified = self.invariant_violations > 0 or not self.deterministic
        return (
            disqualified,
            self.missed_blocks,
            self.false_blocks,
            self.revalidation_work,
            self.warnings_incorrect,
            -self.correct_blocks,
        )


def _seed_graph(engine: KuzuGraphEngine, scenario: Scenario) -> tuple[str, str, str]:
    """Create the scenario's dead end, its live path and a node behind it.

    The node ``behind`` is reachable only through the dead end, so it is the
    observable proof of whether the dead end propagated.
    """
    dead_id = f"dead_{scenario.name}"
    seed_id = f"seed_{scenario.name}"
    live_id = f"live_{scenario.name}"
    behind_id = f"behind_{scenario.name}"

    engine.upsert_concept(
        dead_id,
        scenario.name,
        "evaluation",
        scenario.state,
        penalty_weight=scenario.penalty,
        recorded_at=scenario.recorded_at,
    )
    if scenario.state == STATE_FAILED_DEAD_END:
        engine.annotate_dead_end(
            dead_id,
            dead_end_class=scenario.dead_end_class,
            environment_fingerprint=scenario.fingerprint,
        )
    for live in (seed_id, live_id, behind_id):
        engine.upsert_concept(live, live, "evaluation", "ACTIVE", penalty_weight=0.0)

    engine.link_concepts(seed_id, dead_id, weight=1.0)
    engine.link_concepts(seed_id, live_id, weight=1.0)
    engine.link_concepts(dead_id, live_id, weight=1.0)
    engine.link_concepts(dead_id, behind_id, weight=1.0)
    return seed_id, live_id, behind_id


def _seed_revalidation_graph(engine: KuzuGraphEngine) -> None:
    """Add dead ends that exercise the bounded revalidation sequence."""
    for index, (fingerprint, recorded_at) in enumerate(
        (
            (OTHER_FP, NOW_MS - 20 * DAY_MS),
            (OTHER_FP, NOW_MS - 15 * DAY_MS),
            (CURRENT_FP, NOW_MS - 60 * DAY_MS),
        )
    ):
        concept_id = f"revalidation_{index}"
        engine.upsert_concept(
            concept_id,
            concept_id,
            "evaluation",
            STATE_FAILED_DEAD_END,
            penalty_weight=1.5,
            recorded_at=recorded_at,
        )
        engine.annotate_dead_end(
            concept_id,
            dead_end_class="environmental",
            environment_fingerprint=fingerprint,
        )


def _disposition(entry: dict[str, Any] | None) -> str:
    """Classify a dead end's negative-knowledge surface into block/warn/suppress."""
    if entry is None:
        return SUPPRESSED
    effective = float(entry["effective_penalty_weight"])
    penalty = float(entry["penalty_weight"])
    if effective <= 0.0:
        return SUPPRESSED
    if effective >= penalty - 1e-9:
        return BLOCK
    return WARN


def _activation_violation(
    engine: KuzuGraphEngine,
    policy: str,
    scenario: Scenario,
    seed_id: str,
    live_id: str,
    behind_id: str,
    now_ms: int,
) -> bool:
    """Return whether the dead end propagated (its hidden neighbour surfaced).

    The adjacent live path must stay reachable: the dead end suppresses itself,
    never its neighbourhood. Only FAILED_DEAD_END nodes are dead ends: a
    superseded concept is negative knowledge that was already resolved, so the
    never-propagate invariant does not apply to it.
    """
    results = engine.traverse_spreading_activation(
        {seed_id: 1.0},
        max_hops=3,
        threshold=0.0,
        negative_policy=policy,
        current_fingerprint=CURRENT_FP,
        now_ms=now_ms,
    )
    reached = {str(item["id"]) for item in results}
    if live_id not in reached:
        raise AssertionError(f"live path {live_id} was suppressed by the dead end")
    if scenario.state != STATE_FAILED_DEAD_END:
        return False
    return f"dead_{scenario.name}" in reached or behind_id in reached


def evaluate_variant(policy: str, workdir: str, *, now_ms: int = NOW_MS) -> VariantMetrics:
    """Run the whole scenario set for one variant on a fresh graph."""
    # A fresh database per evaluation: the determinism check runs the same
    # variant twice and must not inherit the first run's revalidated rows.
    graph_dir = tempfile.mkdtemp(dir=workdir, prefix=f"{policy}-")
    engine = KuzuGraphEngine(
        db_path=os.path.join(graph_dir, "graph"),
        buffer_pool_gb=1,
        num_threads=2,
    )
    try:
        anchor: dict[str, tuple[str, str]] = {}
        for scenario in SCENARIOS:
            _, live_id, behind_id = _seed_graph(engine, scenario)
            anchor[scenario.name] = (live_id, behind_id)

        entries = {
            str(entry["concept_id"]): entry
            for entry in engine.fetch_dead_end_environments(
                CURRENT_FP, policy=policy, now_ms=now_ms
            )
        }

        metrics = VariantMetrics(policy=policy)
        for scenario in SCENARIOS:
            observed = _disposition(entries.get(f"dead_{scenario.name}"))
            if scenario.expected == BLOCK:
                if observed == BLOCK:
                    metrics = replace(metrics, correct_blocks=metrics.correct_blocks + 1)
                else:
                    metrics = replace(metrics, missed_blocks=metrics.missed_blocks + 1)
            elif scenario.expected == WARN:
                if observed == BLOCK:
                    metrics = replace(metrics, false_blocks=metrics.false_blocks + 1)
                elif observed != WARN:
                    metrics = replace(
                        metrics, warnings_incorrect=metrics.warnings_incorrect + 1
                    )
            elif observed != SUPPRESSED:
                metrics = replace(
                    metrics, warnings_incorrect=metrics.warnings_incorrect + 1
                )

            seed_id = f"seed_{scenario.name}"
            live_id, behind_id = anchor[scenario.name]
            if _activation_violation(
                engine, policy, scenario, seed_id, live_id, behind_id, now_ms
            ):
                metrics = replace(
                    metrics, invariant_violations=metrics.invariant_violations + 1
                )

        _seed_revalidation_graph(engine)
        first = engine.revalidate_dead_ends(
            CURRENT_FP, limit=10, policy=policy, now_ms=now_ms
        )
        second = engine.revalidate_dead_ends(
            CURRENT_FP, limit=10, policy=policy, now_ms=now_ms
        )
        work = int(first["examined"]) + int(second["examined"])
        bounded = int(first["examined"]) <= 10 and int(second["examined"]) <= 10
        idempotent = (
            int(second["examined"]) == 0
            and int(second["revalidated"]) == 0
            and int(second["superseded"]) == 0
        )
        return replace(
            metrics,
            revalidation_work=work,
            bounded=bounded,
            idempotent=idempotent,
        )
    finally:
        engine.close()
        shutil.rmtree(graph_dir, ignore_errors=True)


def run_evaluation(workdir: str) -> list[VariantMetrics]:
    """Evaluate every variant twice and record whether it is deterministic."""
    rows: list[VariantMetrics] = []
    for policy in NEGATIVE_KNOWLEDGE_POLICIES:
        first = evaluate_variant(policy, workdir)
        second = evaluate_variant(policy, workdir)
        comparable = (
            first.correct_blocks == second.correct_blocks
            and first.missed_blocks == second.missed_blocks
            and first.false_blocks == second.false_blocks
            and first.warnings_incorrect == second.warnings_incorrect
            and first.invariant_violations == second.invariant_violations
            and first.revalidation_work == second.revalidation_work
            and first.bounded == second.bounded
            and first.idempotent == second.idempotent
        )
        rows.append(replace(first, deterministic=comparable))
    return rows


def select_winner(rows: list[VariantMetrics]) -> str:
    """Return the policy with the best rank; ties keep the earlier policy."""
    if not rows:
        raise ValueError("cannot select a winner from an empty scorecard")
    return min(rows, key=lambda row: row.rank_key()).policy


_HEADER: Final[tuple[str, ...]] = (
    "variant",
    "correct",
    "missed",
    "false",
    "warn!",
    "invariant!",
    "work",
    "bounded",
    "idempotent",
    "deterministic",
)


def _cells(row: VariantMetrics) -> tuple[str, ...]:
    return (
        row.policy,
        str(row.correct_blocks),
        str(row.missed_blocks),
        str(row.false_blocks),
        str(row.warnings_incorrect),
        str(row.invariant_violations),
        str(row.revalidation_work),
        "yes" if row.bounded else "NO",
        "yes" if row.idempotent else "NO",
        "yes" if row.deterministic else "NO",
    )


def format_scorecard(rows: list[VariantMetrics], winner: str) -> str:
    """Render the scorecard as an aligned plain-text table."""
    table = [_HEADER, *_cells_all(rows)]
    widths = [max(len(row[column]) for row in table) for column in range(len(_HEADER))]
    lines = []
    for index, row in enumerate(table):
        padded = "  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row))
        lines.append(padded.rstrip())
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    lines.append("")
    lines.append(f"winner: {winner}")
    return "\n".join(lines)


def _cells_all(rows: list[VariantMetrics]) -> list[tuple[str, ...]]:
    return [_cells(row) for row in rows]


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation, print the scorecard and report the winner."""
    del argv
    workdir = tempfile.mkdtemp(prefix="synap-negative-knowledge-eval-")
    try:
        rows = run_evaluation(workdir)
        winner = select_winner(rows)
        print(format_scorecard(rows, winner))
        if winner != DEFAULT_NEGATIVE_KNOWLEDGE_POLICY:
            print(
                f"note: the evaluated winner {winner!r} differs from the product "
                f"default {DEFAULT_NEGATIVE_KNOWLEDGE_POLICY!r}"
            )
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
