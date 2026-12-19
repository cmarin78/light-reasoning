"""Universe branching and fork snapshots (Synap, Phase 4).

A *universe* is one isolated session or task branch of the multiverse. This
module owns the branch lineage: creating sessions, forking a session into a
child branch (inheriting the historical decisions up to the fork point while
isolating every later mutation) and exporting a portable snapshot of a
branch.

The parent link is stored in the ``Universe.metadata`` document so the
lineage survives a restart without extending the graph schema.
"""

from __future__ import annotations

import time
from typing import Any, Final

from storage.ports import GraphStore

__all__ = ["UniverseBranch", "UNIVERSE_METADATA_KEYS"]

#: Keys of the ``Universe.metadata`` document used by the multiverse.
UNIVERSE_METADATA_KEYS: Final[tuple[str, ...]] = (
    "parent_universe_id",
    "forked_at",
    "created_at",
)


class UniverseBranch:
    """One isolated session branch of the multiverse."""

    def __init__(
        self,
        universe_id: str,
        name: str,
        parent_universe_id: str | None = None,
        *,
        engine: GraphStore | None = None,
        created_at: int | None = None,
    ) -> None:
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        if not name:
            raise ValueError("name must be a non-empty string")
        if parent_universe_id == universe_id:
            raise ValueError("a universe cannot be its own parent")

        self.universe_id = universe_id
        self.name = name
        self.parent_universe_id = parent_universe_id
        self.created_at = int(created_at) if created_at is not None else int(time.time() * 1000)
        self._engine = engine
        self._snapshot: list[dict[str, Any]] = []

        if engine is not None:
            self._persist(engine)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _persist(self, engine: GraphStore) -> None:
        """Create the ``Universe`` node of this branch."""
        metadata: dict[str, Any] = {"created_at": self.created_at}
        if self.parent_universe_id is not None:
            metadata["parent_universe_id"] = self.parent_universe_id
            metadata["forked_at"] = self.created_at
        engine.upsert_universe(
            self.universe_id,
            self.name,
            "main",
            metadata,
        )

    # ------------------------------------------------------------------
    # Branching
    # ------------------------------------------------------------------
    def fork(self, new_universe_id: str, new_name: str) -> "UniverseBranch":
        """Fork this branch into a child universe.

        The child inherits the historical decisions recorded up to the fork
        point (copied under child-scoped identifiers, so the parent keeps its
        own lineage untouched); every mutation after the fork stays inside the
        child.
        """
        if not new_universe_id:
            raise ValueError("new_universe_id must be a non-empty string")
        if not new_name:
            raise ValueError("new_name must be a non-empty string")

        fork_point = int(time.time() * 1000)
        child = UniverseBranch(
            new_universe_id,
            new_name,
            parent_universe_id=self.universe_id,
            engine=self._engine,
            created_at=fork_point,
        )
        child._snapshot = self._snapshot_decisions(fork_point, new_universe_id)
        if self._engine is not None:
            self._engine.link_universe_contains_bulk(
                new_universe_id, "Decision", [row["id"] for row in child._snapshot]
            )
        return child

    def _snapshot_decisions(
        self,
        fork_point: int,
        child_universe_id: str,
    ) -> list[dict[str, Any]]:
        """Copy the decisions recorded up to ``fork_point`` into the child.

        The copy is idempotent: a decision already present in the child (a
        retried fork into the same universe) is reused instead of being
        upserted again. KùzuDB never reclaims a deleted primary key from its
        on-disk index, so re-inserting a key a previous run deleted would make
        the graph unopenable at WAL replay; skipping the existing rows keeps a
        fork from touching keys it does not own.
        """
        if self._engine is None:
            return []
        decisions = self._engine.fetch_decisions(self.universe_id)
        existing = {
            str(decision["id"])
            for decision in self._engine.fetch_decisions(child_universe_id)
        }
        snapshot: list[dict[str, Any]] = []
        for decision in decisions:
            if decision["timestamp"] and decision["timestamp"] > fork_point:
                continue
            child_id = f"{child_universe_id}~{decision['id']}"
            snapshot.append({**decision, "id": child_id, "origin_id": decision["id"]})
            if child_id in existing:
                continue
            self._engine.upsert_decision(
                child_id,
                child_universe_id,
                decision["summary"],
                decision["rationale"],
                decision["state"],
                decision["confidence"],
            )
            existing.add(child_id)
        return snapshot

    # ------------------------------------------------------------------
    # Lineage
    # ------------------------------------------------------------------
    def is_descendant_of(self, universe_id: str) -> bool:
        """Return whether this branch descends from ``universe_id``."""
        if not universe_id:
            return False
        if self.universe_id == universe_id:
            return False
        parent = self.parent_universe_id
        visited: set[str] = set()
        while parent is not None and parent not in visited:
            if parent == universe_id:
                return True
            visited.add(parent)
            parent = self._parent_of(parent)
        return False

    def _parent_of(self, universe_id: str) -> str | None:
        """Return the parent of a universe (from the graph when available)."""
        if self._engine is None:
            return None
        metadata = self._engine.fetch_universe_metadata(universe_id)
        if not metadata:
            return None
        parent = metadata.get("parent_universe_id")
        return str(parent) if isinstance(parent, str) and parent else None

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_snapshot(self) -> dict[str, Any]:
        """Export a portable snapshot of the branch."""
        snapshot: dict[str, Any] = {
            "universe_id": self.universe_id,
            "name": self.name,
            "parent_universe_id": self.parent_universe_id,
            "created_at": self.created_at,
            "decisions": list(self._snapshot),
        }
        if self._engine is not None:
            metadata = self._engine.fetch_universe_metadata(self.universe_id)
            if metadata is not None:
                snapshot["metadata"] = metadata
            snapshot["decision_count"] = len(
                self._engine.fetch_decisions(self.universe_id)
            )
            snapshot["activated_concepts"] = self._activated_concepts()
        return snapshot

    def _activated_concepts(self) -> list[str]:
        """Return the concepts the universe activated."""
        if self._engine is None:
            return []
        rows = self._engine.fetch_query(
            """
            MATCH (u:Universe {id: $universe_id})-[r:ACTIVATES]->(c:Concept)
            RETURN DISTINCT c.id
            """,
            {"universe_id": self.universe_id},
        )
        return [str(row[0]) for row in rows]

    def to_metadata(self) -> dict[str, Any]:
        """Return the metadata document stored on the ``Universe`` node."""
        metadata: dict[str, Any] = {"created_at": self.created_at}
        if self.parent_universe_id is not None:
            metadata["parent_universe_id"] = self.parent_universe_id
            metadata["forked_at"] = self.created_at
        return metadata

    def __repr__(self) -> str:
        return (
            f"UniverseBranch(universe_id={self.universe_id!r}, name={self.name!r}, "
            f"parent_universe_id={self.parent_universe_id!r})"
        )
