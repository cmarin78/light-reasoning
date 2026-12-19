"""Universe aggregate: universe records, containment and activation links."""

from __future__ import annotations

import json
from typing import Any, Sequence

from .base import GraphPrimitives


class UniverseGraphMixin(GraphPrimitives):
    """Universes methods of KuzuGraphEngine."""

    def upsert_universe(
        self,
        universe_id: str,
        name: str,
        active_branch: str,
        metadata: dict[str, Any],
    ) -> None:
        """Create or update the top-level session/branch boundary node."""
        self._execute(
            """
            MERGE (u:Universe {id: $universe_id})
            ON CREATE SET
                u.created_at = $timestamp,
                u.name = $name,
                u.active_branch = $active_branch,
                u.metadata = $metadata
            ON MATCH SET
                u.name = $name,
                u.active_branch = $active_branch,
                u.metadata = $metadata
            """,
            {
                "universe_id": universe_id,
                "name": name,
                "active_branch": active_branch,
                "metadata": json.dumps(metadata, sort_keys=True, default=str),
                "timestamp": self._now_ms(),
            },
        )

    def link_universe_contains(
        self,
        universe_id: str,
        node_table: str,
        node_id: str,
    ) -> None:
        """Attach a node to a universe via the ``CONTAINS`` relation."""
        if node_table not in ("Concept", "EpisodicEvent", "Decision"):
            raise ValueError(f"unsupported node table for CONTAINS: {node_table}")
        self._execute(
            f"""
            MATCH (u:Universe {{id: $universe_id}}), (n:{node_table} {{id: $node_id}})
            MERGE (u)-[r:CONTAINS]->(n)
            ON CREATE SET r.created_at = $timestamp
            """,
            {
                "universe_id": universe_id,
                "node_id": node_id,
                "timestamp": self._now_ms(),
            },
        )

    def link_universe_contains_bulk(
        self,
        universe_id: str,
        node_table: str,
        node_ids: Sequence[str],
    ) -> int:
        """Attach many nodes of ``node_table`` to a universe via ``CONTAINS``."""
        if node_table not in ("Concept", "EpisodicEvent", "Decision"):
            raise ValueError(f"unsupported node table for CONTAINS: {node_table}")
        unique_ids = list(dict.fromkeys(node_ids))
        if not unique_ids:
            return 0
        rows = [
            {"universe_id": universe_id, "node_id": node_id} for node_id in unique_ids
        ]
        timestamp = self._now_ms()
        with self._transaction():
            self._execute(
                f"""
                UNWIND $rows AS row
                MATCH (u:Universe {{id: row.universe_id}}), (n:{node_table} {{id: row.node_id}})
                MERGE (u)-[r:CONTAINS]->(n)
                ON CREATE SET r.created_at = $timestamp
                """,
                {"rows": rows, "timestamp": timestamp},
            )
        return len(rows)

    def link_universe_activates(
        self,
        universe_id: str,
        concept_id: str,
        weight: float = 0.5,
    ) -> None:
        """Link a universe to a canonical concept it activates.

        This is the cross-universe entity bridge of the multiverse
        architecture doc (section 3.1).
        """
        self._execute(
            """
            MATCH (u:Universe {id: $universe_id}), (c:Concept {id: $concept_id})
            MERGE (u)-[r:ACTIVATES]->(c)
            ON CREATE SET r.weight = $weight,
                            r.last_reinforced = $timestamp,
                            r.co_occurrences = 1
            ON MATCH SET r.weight = CASE WHEN (r.weight + $reinforcement) > 1.0
                                        THEN 1.0 ELSE (r.weight + $reinforcement) END,
                            r.last_reinforced = $timestamp,
                            r.co_occurrences = r.co_occurrences + 1
            """,
            {
                "universe_id": universe_id,
                "concept_id": concept_id,
                "weight": float(weight),
                "reinforcement": 0.1,
                "timestamp": self._now_ms(),
            },
        )

    def fetch_universe_metadata(self, universe_id: str) -> dict[str, Any] | None:
        """Return the metadata of a universe (``None`` when it is unknown)."""
        rows = self._fetch(
            """
            MATCH (u:Universe {id: $universe_id})
            RETURN u.name, u.active_branch, u.metadata, u.created_at
            """,
            {"universe_id": universe_id},
        )
        if not rows:
            return None
        metadata: dict[str, Any] = {}
        raw_metadata = rows[0][2]
        if isinstance(raw_metadata, str) and raw_metadata.strip():
            try:
                parsed = json.loads(raw_metadata)
            except json.JSONDecodeError:
                parsed = {}
            if isinstance(parsed, dict):
                metadata.update(parsed)
        return {
            "id": universe_id,
            "name": str(rows[0][0]),
            "active_branch": str(rows[0][1]),
            "created_at": int(rows[0][3]) if rows[0][3] is not None else 0,
            **metadata,
        }

    def delete_universe(self, universe_id: str) -> bool:
        """Delete a universe and the nodes it owns.

        The decisions and the episodic events recorded inside the universe are
        deleted with it, so a pruned branch leaves no orphan rows behind.
        A node that is still contained by another universe survives: it is
        shared evidence, not this branch's property.
        The concepts activated by the branch survive: they belong to the
        global ontology, not to the branch.

        The whole deletion runs in one transaction: an interrupted prune must
        not leave the universe half-deleted (orphan decisions whose keys a
        later fork could collide with).

        Returns ``True`` when the universe existed and was deleted.
        """
        if self.fetch_universe_metadata(universe_id) is None:
            return False
        with self._transaction():
            self._execute(
                """
                MATCH (d:Decision)
                WHERE d.universe_id = $universe_id
                DETACH DELETE d
                """,
                {"universe_id": universe_id},
            )
            self._execute(
                """
                MATCH (u:Universe {id: $universe_id})-[:CONTAINS]->(d:Decision)
                WHERE NOT EXISTS {
                    MATCH (other:Universe)-[:CONTAINS]->(d)
                    WHERE other.id <> $universe_id
                }
                DETACH DELETE d
                """,
                {"universe_id": universe_id},
            )
            self._execute(
                """
                MATCH (e:EpisodicEvent)
                WHERE e.universe_id = $universe_id
                DETACH DELETE e
                """,
                {"universe_id": universe_id},
            )
            self._execute(
                """
                MATCH (u:Universe {id: $universe_id})-[:CONTAINS]->(e:EpisodicEvent)
                WHERE NOT EXISTS {
                    MATCH (other:Universe)-[:CONTAINS]->(e)
                    WHERE other.id <> $universe_id
                }
                DETACH DELETE e
                """,
                {"universe_id": universe_id},
            )
            self._execute(
                """
                MATCH (u:Universe {id: $universe_id})
                DETACH DELETE u
                """,
                {"universe_id": universe_id},
            )
        return True
