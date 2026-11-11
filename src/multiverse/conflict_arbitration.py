"""Empirical conflict arbitration (Synap, Phase 4).

When two universes assert contradictory conclusions, Synap does not average
them: it applies the evidence hierarchy of the multiverse architecture doc
(section 5).

===== ======================================= ==============
Tier  Source type                            W (authority)
===== ======================================= ==============
1     Verified execution / compiler output    1.0
2     Code AST / static analysis invariants   0.8
3     Explicit user correction / direct input 0.7
4     Pure model generation / reasoning       0.3
===== ======================================= ==============

The winner is written back to the canonical concept, the causal invalidation
edge ``SUPERSEDES`` is drawn from the winning decision to the losing one and
the losing decision is flagged as superseded in its own universe, so the
stale assumption is refreshed on the next wake-up cycle.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Final, Mapping

from storage.kuzu_graph import KuzuGraphEngine

__all__ = ["ConflictArbitrator", "EvidenceTier", "ASSERTION_CONTRACT"]

#: Fields every assertion must provide.
ASSERTION_CONTRACT: Final[tuple[str, ...]] = (
    "universe_id",
    "decision_id",
    "evidence_tier",
    "assertion",
)


class EvidenceTier(Enum):
    """Authority weight of an evidence source."""

    TIER_1_EXECUTION = 1.0
    TIER_2_STATIC_AST = 0.8
    TIER_3_USER_INPUT = 0.7
    TIER_4_GENERATION = 0.3

    @property
    def authority_weight(self) -> float:
        """Return the authority weight of the tier."""
        return float(self.value)

    @classmethod
    def coerce(cls, value: "EvidenceTier | str | int | float") -> "EvidenceTier":
        """Coerce a tier given as enum, name, label or weight."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            normalised = value.strip().upper().replace(" ", "_").replace("-", "_")
            for member in cls:
                if member.name == normalised:
                    return member
            try:
                return cls.coerce(float(value))
            except ValueError as error:
                raise ValueError(f"unknown evidence tier: {value!r}") from error
        if isinstance(value, (int, float)):
            for member in cls:
                if abs(member.value - float(value)) < 1e-9:
                    return member
        raise ValueError(f"unknown evidence tier: {value!r}")


class ConflictArbitrator:
    """Resolves contradictory assertions between universes."""

    def __init__(self, kuzu_engine: KuzuGraphEngine) -> None:
        self.kuzu_engine = kuzu_engine

    # ------------------------------------------------------------------
    # Arbitration
    # ------------------------------------------------------------------
    def arbitrate(
        self,
        concept_id: str,
        assertion_a: Mapping[str, Any],
        assertion_b: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Arbitrate two conflicting assertions about a concept.

        Returns a resolution document with the winning and losing assertion,
        their authority weights, the persisted ``SUPERSEDES`` edge and the
        state written back to the canonical concept.
        """
        if not concept_id:
            raise ValueError("concept_id must be a non-empty string")
        winner, loser = self._select(assertion_a, assertion_b)

        winner_tier = EvidenceTier.coerce(winner.get("evidence_tier", "TIER_4_GENERATION"))
        loser_tier = EvidenceTier.coerce(loser.get("evidence_tier", "TIER_4_GENERATION"))
        winner_weight = self._weight(winner, winner_tier)
        loser_weight = self._weight(loser, loser_tier)

        concept_state = str(winner.get("concept_state", "VALIDATED"))
        self.kuzu_engine.set_concept_state(concept_id, concept_state)

        winning_decision = str(winner.get("decision_id", ""))
        losing_decision = str(loser.get("decision_id", ""))
        if winning_decision and losing_decision and winning_decision != losing_decision:
            self.kuzu_engine.link_supersedes(
                winning_decision, losing_decision, impact_score=winner_weight
            )
            # The losing universe keeps a stale assumption: flag it so it is
            # refreshed on the next wake-up cycle.
            self.kuzu_engine.upsert_decision(
                losing_decision,
                str(loser.get("universe_id", "")),
                str(loser.get("assertion", "")),
                str(loser.get("rationale", "")),
                "SUPERSEDED",
                float(loser.get("confidence", 0.0)),
            )

        return {
            "concept_id": concept_id,
            "winner": {
                **dict(winner),
                "evidence_tier": winner_tier.name,
                "authority_weight": winner_weight,
            },
            "loser": {
                **dict(loser),
                "evidence_tier": loser_tier.name,
                "authority_weight": loser_weight,
            },
            "resolution": "SUPERSEDED",
            "concept_state": concept_state,
            "supersedes": {
                "winning_decision_id": winning_decision,
                "losing_decision_id": losing_decision,
            },
            "rationale": (
                f"{winner_tier.name} (W={winner_weight:.2f}) overrides "
                f"{loser_tier.name} (W={loser_weight:.2f})"
            ),
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _select(
        self,
        assertion_a: Mapping[str, Any],
        assertion_b: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """Return the (winner, loser) pair of two assertions."""
        self._validate(assertion_a)
        self._validate(assertion_b)
        weight_a = self._weight(
            assertion_a, EvidenceTier.coerce(assertion_a["evidence_tier"])
        )
        weight_b = self._weight(
            assertion_b, EvidenceTier.coerce(assertion_b["evidence_tier"])
        )
        if weight_a > weight_b:
            return assertion_a, assertion_b
        if weight_b > weight_a:
            return assertion_b, assertion_a
        # Equal authority: the older claim stays in force, the universe id
        # breaks the tie deterministically.
        key_a = (int(assertion_a.get("timestamp", 0)), str(assertion_a["universe_id"]))
        key_b = (int(assertion_b.get("timestamp", 0)), str(assertion_b["universe_id"]))
        if key_a <= key_b:
            return assertion_a, assertion_b
        return assertion_b, assertion_a

    @staticmethod
    def _validate(assertion: Mapping[str, Any]) -> None:
        """Validate an assertion against the contract."""
        for field in ASSERTION_CONTRACT:
            if field not in assertion:
                raise ValueError(f"assertion is missing the field '{field}'")
        if not str(assertion["universe_id"]):
            raise ValueError("assertion.universe_id must be a non-empty string")
        if not str(assertion["decision_id"]):
            raise ValueError("assertion.decision_id must be a non-empty string")
        EvidenceTier.coerce(assertion["evidence_tier"])

    @staticmethod
    def _weight(assertion: Mapping[str, Any], tier: EvidenceTier) -> float:
        """Return the authority weight of an assertion."""
        confidence = float(assertion.get("confidence", 1.0))
        confidence = max(0.0, min(1.0, confidence))
        return tier.authority_weight * confidence
