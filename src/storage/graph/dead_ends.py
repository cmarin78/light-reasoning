"""Dead-end aggregate: origins and enumeration of discarded branches."""

from __future__ import annotations

from typing import Any, Sequence

from .base import GraphPrimitives
from .constants import STATE_FAILED_DEAD_END


class DeadEndGraphMixin(GraphPrimitives):
    """Dead ends methods of KuzuGraphEngine."""

    def fetch_dead_end_origins(
        self,
        concept_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Return the failure provenance of the dead-end concepts.

        Each entry describes the universe that proved the path fatal, the
        rationale of the rejected decision and the applied penalty. The dead
        ends are resolved first and their provenance second, so the rel
        tables are only joined for the concepts that actually failed.
        """
        if not concept_ids:
            return []
        dead_ends = self._fetch(
            """
            MATCH (c:Concept)
            WHERE c.id IN $ids AND c.state = $dead_end_state
            RETURN c.id, c.name, c.penalty_weight
            """,
            {"ids": list(concept_ids), "dead_end_state": "FAILED_DEAD_END"},
        )
        if not dead_ends:
            return []
        dead_ids = [str(row[0]) for row in dead_ends]
        names = {str(row[0]): str(row[1]) for row in dead_ends}
        penalties = {str(row[0]): float(row[2] or 0.0) for row in dead_ends}

        rows = self._fetch(
            """
            MATCH (d:Decision)-[r:ACTIVATES]->(c:Concept)
            WHERE c.id IN $ids
            RETURN c.id, d.universe_id, d.summary, d.rationale
            """,
            {"ids": dead_ids},
        )
        origins: list[dict[str, Any]] = []
        found_ids: set[str] = set()
        for row in rows:
            concept_id = str(row[0])
            found_ids.add(concept_id)
            origins.append(
                {
                    "concept_id": concept_id,
                    "concept_name": names.get(concept_id, concept_id),
                    "origin_universe_id": str(row[1]),
                    "summary": str(row[2]),
                    "rationale": str(row[3]),
                    "penalty_weight": penalties.get(concept_id, 0.0),
                    "outcome_status": "FAILED_DEAD_END",
                }
            )
        for dead_id in dead_ids:
            if dead_id not in found_ids:
                origins.append(
                    {
                        "concept_id": dead_id,
                        "concept_name": names.get(dead_id, dead_id),
                        "origin_universe_id": "global",
                        "summary": f"Dead-end concept: {names.get(dead_id, dead_id)}",
                        "rationale": "Prohibited antipattern or security hazard.",
                        "penalty_weight": penalties.get(dead_id, 2.0),
                        "outcome_status": "FAILED_DEAD_END",
                    }
                )
        return origins

    def fetch_all_dead_ends(self) -> list[dict[str, Any]]:
        """Return all concepts recorded in state FAILED_DEAD_END with failure origins."""
        rows = self._fetch(
            """
            MATCH (c:Concept)
            WHERE c.state = $state
            RETURN c.id
            """,
            {"state": STATE_FAILED_DEAD_END},
        )
        if not rows:
            return []
        ids = [str(row[0]) for row in rows]
        return self.fetch_dead_end_origins(ids)
