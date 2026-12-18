"""Unified multiverse orchestrator (Synap, Phase 4).

Combines the four multiverse services into one façade:

* :class:`~multiverse.universe_branch.UniverseBranch` — session lifecycle
  and forking.
* :class:`~multiverse.cross_universe_bridge.CrossUniverseBridge` — canonical
  concept resolution.
* :class:`~multiverse.dead_end_propagation.DeadEndPropagator` — negative
  knowledge transfer.
* :class:`~multiverse.conflict_arbitration.ConflictArbitrator` — empirical
  conflict resolution.

The engine also exposes the context pre-assembly hook: the transfer query
returns exactly the warning structures the Zone 2 context compiler injects.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Final, Mapping, Sequence

import numpy as np

from storage.ports import GraphStore
from storage.vector_index import VectorIndex

from .conflict_arbitration import ConflictArbitrator, EvidenceTier
from .cross_universe_bridge import CrossUniverseBridge
from .dead_end_propagation import DEAD_END_STATE, DeadEndPropagator
from .universe_branch import UniverseBranch
from reasoning.engine import DeterministicRuleEngine
from reasoning.rules import InferenceResult

logger = logging.getLogger("synap.multiverse.engine")

__all__ = ["MultiverseEngine", "TransferQuery"]

#: Maximum number of candidates a transfer query resolves at once.
MAX_TRANSFER_CANDIDATES: Final[int] = 250

#: Maximum number of cross-universe contradictions reconciled per call.
MAX_RECONCILE_PAIRS: Final[int] = 32


class TransferQuery:
    """Result of a cross-session transfer query."""

    __slots__ = ("universe_id", "warnings", "warning_block", "candidates", "elapsed_ms")

    def __init__(
        self,
        universe_id: str,
        candidates: list[str],
        warnings: list[dict[str, Any]],
        warning_block: str,
        elapsed_ms: float,
    ) -> None:
        self.universe_id = universe_id
        self.candidates = candidates
        self.warnings = warnings
        self.warning_block = warning_block
        self.elapsed_ms = elapsed_ms

    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable view of the transfer query."""
        return {
            "universe_id": self.universe_id,
            "candidates": list(self.candidates),
            "warnings": list(self.warnings),
            "warning_block": self.warning_block,
            "elapsed_ms": self.elapsed_ms,
        }


class MultiverseEngine:
    """Coordinates sessions, canonical bridging and cross-session transfer."""

    def __init__(
        self,
        kuzu_engine: GraphStore,
        vector_index: VectorIndex,
        *,
        similarity_threshold: float = 0.92,
    ) -> None:
        self.kuzu_engine = kuzu_engine
        self.vector_index = vector_index
        self.bridge = CrossUniverseBridge(
            kuzu_engine, vector_index, similarity_threshold=similarity_threshold
        )
        self.dead_ends = DeadEndPropagator(kuzu_engine)
        self.arbitrator = ConflictArbitrator(kuzu_engine)
        self.reasoning = DeterministicRuleEngine()
        self._sessions: dict[str, UniverseBranch] = {}

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------
    def start_session(
        self,
        universe_id: str,
        name: str,
        parent_universe_id: str | None = None,
    ) -> UniverseBranch:
        """Instantiate a new isolated universe."""
        branch = UniverseBranch(
            universe_id,
            name,
            parent_universe_id,
            engine=self.kuzu_engine,
        )
        self._sessions[universe_id] = branch
        return branch

    def fork_session(
        self,
        parent_universe_id: str,
        new_universe_id: str,
        new_name: str,
    ) -> UniverseBranch:
        """Fork an existing session into a child universe."""
        parent = self._sessions.get(parent_universe_id)
        if parent is None:
            metadata = self.kuzu_engine.fetch_universe_metadata(parent_universe_id)
            if metadata is None:
                raise ValueError(f"unknown universe: {parent_universe_id}")
            parent = UniverseBranch(
                parent_universe_id,
                str(metadata.get("name", parent_universe_id)),
                metadata.get("parent_universe_id"),
                engine=self.kuzu_engine,
                created_at=int(metadata.get("created_at", 0)) or None,
            )
            self._sessions[parent_universe_id] = parent
        child = parent.fork(new_universe_id, new_name)
        self._sessions[new_universe_id] = child
        return child

    def session(self, universe_id: str) -> UniverseBranch | None:
        """Return a live session handle."""
        return self._sessions.get(universe_id)

    def list_universes(self) -> list[str]:
        """Return every universe known to the multiverse."""
        return sorted(self.kuzu_engine.fetch_ids("Universe"))

    # ------------------------------------------------------------------
    # Canonical bridging
    # ------------------------------------------------------------------
    def resolve_concept(
        self,
        universe_id: str,
        name: str,
        domain: str,
        embedding: np.ndarray,
        state: str = "ACTIVE",
        penalty_weight: float = 0.0,
    ) -> str:
        """Resolve a concept onto the canonical ontology."""
        return self.bridge.resolve_or_create_canonical_concept(
            universe_id,
            name,
            domain,
            embedding,
            state=state,
            penalty_weight=penalty_weight,
        )

    def link_cross_universe_success(
        self,
        source_universe_id: str,
        decision_id: str,
        concept_id: str,
        impact_score: float = 1.0,
    ) -> None:
        """Transfer a verified success to the global ontology."""
        self.bridge.link_cross_universe_success(
            source_universe_id, decision_id, concept_id, impact_score=impact_score
        )

    # ------------------------------------------------------------------
    # Negative knowledge transfer
    # ------------------------------------------------------------------
    def record_failure(
        self,
        origin_universe_id: str,
        concept_id: str,
        failed_decision_summary: str,
        rationale: str,
        penalty_weight: float = 1.8,
    ) -> None:
        """Record a proven dead end and propagate it to the ontology."""
        self.dead_ends.record_failure(
            origin_universe_id,
            concept_id,
            failed_decision_summary,
            rationale,
            penalty_weight=penalty_weight,
        )

    def transfer_context(
        self,
        target_universe_id: str,
        candidate_concept_ids: Sequence[str],
        *,
        include_local: bool = False,
        user_text: str | None = None,
    ) -> TransferQuery:
        """Resolve the cross-universe warnings that apply to a universe.

        This is the context pre-assembly hook: it returns the warning
        structures and the ready-to-inject Zone 2 block.
        """
        started = time.perf_counter()
        candidates = list(dict.fromkeys(candidate_concept_ids))[:MAX_TRANSFER_CANDIDATES]
        warnings = self.dead_ends.get_transferable_warnings(
            target_universe_id,
            candidates,
            include_local=include_local,
            user_text=user_text,
        )
        block = self.dead_ends.render_warning_block(warnings)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return TransferQuery(
            target_universe_id,
            candidates,
            warnings,
            block,
            elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Conflict resolution
    # ------------------------------------------------------------------
    def arbitrate(
        self,
        concept_id: str,
        assertion_a: Mapping[str, Any],
        assertion_b: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Arbitrate two conflicting assertions about a concept."""
        return self.arbitrator.arbitrate(concept_id, assertion_a, assertion_b)

    def reconcile_tool_success(
        self,
        universe_id: str,
        tool_name: str,
        *,
        summary: str = "",
        rationale: str = "",
        limit: int = MAX_RECONCILE_PAIRS,
    ) -> list[dict[str, Any]]:
        """Reconcile a verified tool success against cross-universe dead ends.

        A successful execution of ``tool_name`` in ``universe_id`` is positive
        evidence about every dead-end concept of the same tool family
        (``tool_<tool_name>_*``) that another universe recorded. Each
        contradiction is handed to the empirical evidence hierarchy of
        :class:`~multiverse.conflict_arbitration.ConflictArbitrator`: the
        winning state is written back to the concept, the losing decision is
        flagged ``SUPERSEDED`` and a ``SUPERSEDES`` edge is drawn. The verified
        success is also propagated through the canonical bridge
        (``link_cross_universe_success``).

        Bounded to ``limit`` concepts and fail-open: an unreadable graph or an
        invalid assertion is logged and skipped, never raised.
        """
        if not universe_id or not tool_name or limit <= 0:
            return []
        prefix = f"tool_{tool_name}_"
        try:
            dead_ends = self.kuzu_engine.fetch_all_dead_ends()
        except Exception as exc:  # noqa: BLE001 - reconciliation never fails the caller
            logger.warning("could not read the dead ends: %s", exc)
            return []
        concept_ids: list[str] = []
        for entry in dead_ends:
            concept_id = str(entry.get("concept_id", ""))
            if concept_id.startswith(prefix) and concept_id not in concept_ids:
                concept_ids.append(concept_id)
            if len(concept_ids) >= limit:
                break
        resolutions: list[dict[str, Any]] = []
        for concept_id in concept_ids:
            try:
                resolution = self.record_success(
                    universe_id, concept_id, summary=summary, rationale=rationale
                )
            except Exception as exc:  # noqa: BLE001 - one bad concept is skipped
                logger.warning("could not reconcile %s: %s", concept_id, exc)
                continue
            if resolution is not None:
                resolutions.append(resolution)
        return resolutions

    def record_success(
        self,
        universe_id: str,
        concept_id: str,
        *,
        summary: str = "",
        rationale: str = "",
        impact_score: float = 1.0,
    ) -> dict[str, Any] | None:
        """Record a verified success and arbitrate it against a stale dead end.

        The positive decision is persisted in the universe, linked to the
        concept and propagated through the canonical bridge. When the concept
        is a dead end of another universe, the contradictory assertions are
        arbitrated and the resolution document is returned; otherwise the
        method returns ``None`` after the transfer.
        """
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        if not concept_id:
            raise ValueError("concept_id must be a non-empty string")
        decision_id = f"{universe_id}:success:{concept_id}"
        clean_summary = summary or f"Verified success on {concept_id}"
        clean_rationale = rationale or (
            f"A verified execution in universe {universe_id} contradicted the "
            "recorded dead end."
        )
        self.kuzu_engine.upsert_decision(
            decision_id,
            universe_id,
            clean_summary,
            clean_rationale,
            "ACTIVE",
            0.95,
        )
        self.kuzu_engine.link_activates(
            "Decision", decision_id, concept_id, weight=impact_score
        )
        resolution = self._arbitrate_dead_end(
            concept_id,
            decision_id,
            universe_id,
            clean_summary,
            clean_rationale,
        )
        # The existing success-transfer API binds the universe and the decision
        # to the canonical concept (and promotes it to VALIDATED when it can).
        self.link_cross_universe_success(
            universe_id, decision_id, concept_id, impact_score=impact_score
        )
        return resolution

    def _arbitrate_dead_end(
        self,
        concept_id: str,
        success_decision_id: str,
        success_universe_id: str,
        summary: str,
        rationale: str,
    ) -> dict[str, Any] | None:
        """Arbitrate a verified success against the newest cross-universe rejection."""
        concept = self.kuzu_engine.get_concept(concept_id)
        if concept is None or concept["state"] != DEAD_END_STATE:
            return None
        rows = self.kuzu_engine.fetch_query(
            """
            MATCH (d:Decision)-[a:ACTIVATES]->(c:Concept {id: $concept_id})
            WHERE d.state = $state AND d.universe_id <> $universe_id
            RETURN d.id, d.universe_id, d.summary, d.rationale,
                   coalesce(d.confidence, 0.0), coalesce(d.timestamp, 0)
            ORDER BY d.timestamp DESC
            LIMIT 1
            """,
            {
                "concept_id": concept_id,
                "state": "REJECTED",
                "universe_id": success_universe_id,
            },
        )
        if not rows:
            return None
        row = rows[0]
        winner: dict[str, Any] = {
            "universe_id": success_universe_id,
            "decision_id": success_decision_id,
            "evidence_tier": EvidenceTier.TIER_1_EXECUTION,
            "assertion": summary,
            "rationale": rationale,
            "confidence": 0.95,
            "timestamp": int(time.time() * 1000),
            "concept_state": "VALIDATED",
        }
        loser: dict[str, Any] = {
            "universe_id": str(row[1]),
            "decision_id": str(row[0]),
            "evidence_tier": EvidenceTier.TIER_1_EXECUTION,
            "assertion": str(row[2]),
            "rationale": str(row[3]),
            "confidence": float(row[4]),
            "timestamp": int(row[5]),
            "concept_state": DEAD_END_STATE,
        }
        return self.arbitrate(concept_id, winner, loser)

    # ------------------------------------------------------------------
    # Isolation
    # ------------------------------------------------------------------
    def episodic_events(self, universe_id: str) -> list[dict[str, Any]]:
        """Return the episodic events of one universe (and only of it)."""
        rows = self.kuzu_engine.fetch_query(
            """
            MATCH (u:Universe {id: $universe_id})-[:CONTAINS]->(e:EpisodicEvent)
            RETURN e.id, e.turn_index, e.role, e.content_hash, e.timestamp
            ORDER BY e.turn_index ASC
            """,
            {"universe_id": universe_id},
        )
        return [
            {
                "id": str(row[0]),
                "turn_index": int(row[1]) if row[1] is not None else 0,
                "role": str(row[2]),
                "content_hash": str(row[3]),
                "timestamp": int(row[4]) if row[4] is not None else 0,
            }
            for row in rows
        ]

    def export_universe(self, universe_id: str) -> dict[str, Any]:
        """Export a portable snapshot of a universe."""
        branch = self._sessions.get(universe_id)
        if branch is not None:
            return branch.export_snapshot()
        metadata = self.kuzu_engine.fetch_universe_metadata(universe_id)
        if metadata is None:
            raise ValueError(f"unknown universe: {universe_id}")
        return {
            "universe_id": universe_id,
            "name": metadata.get("name", universe_id),
            "parent_universe_id": metadata.get("parent_universe_id"),
            "created_at": metadata.get("created_at", 0),
            "decisions": self.kuzu_engine.fetch_decisions(universe_id),
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def audit_invariants(
        self, universe_id: str | None = None
    ) -> list[InferenceResult]:
        """Execute deterministic forward-chaining rules over KùzuDB at zero token cost.

        Evaluates integrity constraints (e.g. dead-end adoption, supersession retractions,
        transitive penalty diffusion) and automatically writes back enforced state mutations.
        """
        return self.reasoning.apply_to_kuzu(self.kuzu_engine, universe_id=universe_id)

    def evidence_tiers(self) -> dict[str, float]:
        """Return the authority weight of every evidence tier."""
        return {tier.name: tier.authority_weight for tier in EvidenceTier}
