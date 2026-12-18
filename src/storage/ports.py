"""Storage ports: the behavior the consumers depend on, not the adapter.

``GraphStore`` is the subset of the embedded graph engine that the
multiverse, the extraction pipeline and the session use. ``KuzuGraphEngine``
satisfies it structurally; tests and future engines can provide their own
implementation without inheriting from the Kùzu adapter.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Mapping, Protocol, Sequence

__all__ = ["GraphStore"]


class GraphStore(Protocol):
    """The graph operations shared by the cognitive consumers."""

    # -- concepts and decisions ---------------------------------------
    def upsert_concept(
        self,
        concept_id: str,
        name: str,
        domain: str,
        state: str,
        penalty_weight: float = 0.0,
        valid_from: int | None = None,
        valid_until: int = 0,
        recorded_at: int | None = None,
    ) -> None:
        """Insert or update one concept node."""
        ...

    def upsert_concepts_bulk(
        self, rows: Sequence[Mapping[str, Any] | Sequence[Any]]
    ) -> int:
        """Insert or update many concept nodes and return the count."""
        ...

    def get_concept(self, concept_id: str) -> dict[str, Any] | None:
        """Return one concept, or ``None`` when it does not exist."""
        ...

    def fetch_concepts(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the concepts, up to a limit."""
        ...

    def set_concept_state(
        self, concept_id: str, state: str, penalty_weight: float | None = None
    ) -> bool:
        """Change the state (and optional penalty) of a concept."""
        ...

    def upsert_decision(
        self,
        decision_id: str,
        universe_id: str,
        summary: str,
        rationale: str,
        state: str,
        confidence: float,
        valid_from: int | None = None,
        valid_until: int = 0,
        recorded_at: int | None = None,
    ) -> None:
        """Insert or update one decision node."""
        ...

    def fetch_decisions(self, universe_id: str) -> list[dict[str, Any]]:
        """Return the decisions of a universe."""
        ...

    def link_supersedes(
        self, winning_decision_id: str, losing_decision_id: str, impact_score: float = 1.0
    ) -> None:
        """Link a winning decision to the one it supersedes."""
        ...

    # -- episodic events ----------------------------------------------
    def upsert_episodic_event(
        self,
        event_id: str,
        universe_id: str,
        turn_index: int,
        role: str,
        content_hash: str,
        raw_ref: str,
    ) -> None:
        """Insert or update one episodic event."""
        ...

    def upsert_episodic_events_bulk(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> int:
        """Insert or update many episodic events and return the count."""
        ...

    # -- universes and links ------------------------------------------
    def upsert_universe(
        self,
        universe_id: str,
        name: str,
        active_branch: str,
        metadata: dict[str, Any],
    ) -> None:
        """Insert or update one universe node."""
        ...

    def fetch_universe_metadata(self, universe_id: str) -> dict[str, Any] | None:
        """Return the metadata of a universe, or ``None``."""
        ...

    def link_universe_activates(
        self, universe_id: str, concept_id: str, weight: float = 0.5
    ) -> None:
        """Link a universe to a concept it activates."""
        ...

    def link_universe_contains_bulk(
        self, universe_id: str, node_table: str, node_ids: Sequence[str]
    ) -> int:
        """Link a universe to many contained nodes and return the count."""
        ...

    def link_activates(
        self, source_table: str, source_id: str, concept_id: str, weight: float = 0.5
    ) -> None:
        """Link a source node to the concept it activates."""
        ...

    def link_resulted_in(
        self,
        decision_id: str,
        target_table: str,
        target_id: str,
        impact_score: float = 1.0,
        outcome_status: str = "SUCCESS",
    ) -> None:
        """Link a decision to its resulting node."""
        ...

    def link_concepts_bulk(
        self, rows: Sequence[Mapping[str, Any] | Sequence[Any]]
    ) -> int:
        """Link many concept pairs and return the count."""
        ...

    # -- correlation ---------------------------------------------------
    def fetch_correlation_edges(
        self, universe_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return the correlation edges, optionally scoped to a universe."""
        ...

    def update_correlation_weights(
        self, updates: Sequence[Mapping[str, Any]]
    ) -> int:
        """Apply weight updates to correlation edges and return the count."""
        ...

    def delete_correlation_edges(self, pairs: Sequence[tuple[str, str]]) -> int:
        """Delete correlation edges by endpoint pair and return the count."""
        ...

    # -- dead ends -----------------------------------------------------
    def fetch_all_dead_ends(self) -> list[dict[str, Any]]:
        """Return every concept recorded as a dead end with its origin."""
        ...

    def fetch_concept_neighbours(self, concept_ids: Sequence[str]) -> list[str]:
        """Return the 1-hop neighbours of the given concepts."""
        ...

    def fetch_dead_end_origins(self, concept_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Return the failure provenance of the given dead-end concepts."""
        ...

    # -- curiosity -----------------------------------------------------
    def upsert_curiosity_cue(
        self,
        cue_id: str,
        topic: str,
        domain: str = "general",
        rationale: str = "",
        priority: float = 0.5,
        state: str = "PENDING",
        source_universe: str = "univ-default",
        created_at: int | None = None,
        resolved_at: int | None = None,
    ) -> None:
        """Insert or update one curiosity seed."""
        ...

    def fetch_curiosity_cues(
        self, state: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return the curiosity seeds, optionally filtered by state."""
        ...

    def get_curiosity_cue(self, cue_id: str) -> dict[str, Any] | None:
        """Return one curiosity seed, or ``None``."""
        ...

    def resolve_curiosity_cue(self, cue_id: str, state: str = "RESOLVED") -> bool:
        """Mark a curiosity seed resolved and report whether it existed."""
        ...

    def link_grounded_by(
        self, concept_id: str, cue_id: str, relevance: float = 1.0
    ) -> None:
        """Link a distilled concept to the seed that grounded it."""
        ...

    # -- procedural memory and identity -------------------------------
    def get_all_procedural_recipes(self) -> list[dict[str, Any]]:
        """Return every procedural recipe."""
        ...

    def get_user_identity(self, user_id: str) -> dict[str, Any] | None:
        """Return the stored identity of a user, or ``None``."""
        ...

    def record_user_recognition(
        self, user_id: str, universe_id: str = "univ-default", timestamp: int | None = None
    ) -> None:
        """Record that a user was recognized in a universe."""
        ...

    # -- time travel and universe links -------------------------------
    def query_as_of(
        self,
        universe_id: str | None = None,
        as_of_valid_time: int | None = None,
        as_of_recorded_at: int | None = None,
    ) -> dict[str, Any]:
        """Return the graph snapshot as of a valid or recorded time."""
        ...

    def link_universe_contains(
        self, universe_id: str, node_table: str, node_id: str
    ) -> None:
        """Link a universe to one contained node."""
        ...

    # -- generic queries ----------------------------------------------
    def fetch_ids(
        self,
        table: str,
        ids: Sequence[str] | None = None,
        universe_id: str | None = None,
    ) -> list[str]:
        """Return node ids of a table, optionally filtered."""
        ...

    def fetch_query(
        self, query: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """Run a read-only query and return its rows."""
        ...

    def count_rows(self, table: str) -> int:
        """Return the number of rows of a node table."""
        ...

    def traverse_spreading_activation(
        self,
        seed_scores: Mapping[str, float],
        damping: float = 0.65,
        max_hops: int = 2,
        threshold: float = 0.42,
    ) -> list[dict[str, Any]]:
        """Spread activation from the seed concepts."""
        ...

    # -- lifecycle -----------------------------------------------------
    def transaction(self) -> AbstractContextManager[None]:
        """Open one write transaction, or join the one already active."""
        ...

    def close(self) -> None:
        """Release the engine resources."""
        ...
