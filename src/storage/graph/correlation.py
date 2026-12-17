"""Correlation-edge aggregate: weights, decay and pruning."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import GraphPrimitives
from .bulk import BulkGraphMixin


class CorrelationGraphMixin(BulkGraphMixin):
    """Correlation methods of KuzuGraphEngine."""

    def fetch_correlation_edges(
        self,
        universe_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the ``CORRELATES_WITH`` edges, optionally scoped to a universe.

        Each entry carries ``source_id``, ``target_id``, ``weight``,
        ``decay_lambda``, ``last_co_activation`` and ``co_occurrences``.
        """
        if universe_id is None:
            rows = self._fetch(
                """
                MATCH (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                RETURN s.id, t.id, r.weight, r.decay_lambda,
                       r.last_co_activation, r.co_occurrences
                """
            )
        else:
            rows = self._fetch(
                """
                MATCH (u:Universe {id: $universe_id})-[c:CONTAINS]->(s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                RETURN s.id, t.id, r.weight, r.decay_lambda,
                       r.last_co_activation, r.co_occurrences
                """,
                {"universe_id": universe_id},
            )
        return [
            {
                "source_id": str(row[0]),
                "target_id": str(row[1]),
                "weight": float(row[2]) if row[2] is not None else 0.0,
                "decay_lambda": float(row[3]) if row[3] is not None else 0.015,
                "last_co_activation": int(row[4]) if row[4] is not None else 0,
                "co_occurrences": int(row[5]) if row[5] is not None else 0,
            }
            for row in rows
        ]

    def update_correlation_weights(
        self,
        updates: Sequence[Mapping[str, Any]],
    ) -> int:
        """Set new synaptic weights on existing ``CORRELATES_WITH`` edges.

        Each update carries ``source_id``, ``target_id``, ``weight`` and an
        optional ``last_co_activation`` timestamp. The updates are staged and
        applied through a single hash join: KùzuDB's ``UNWIND`` + ``SET``
        combination only writes the last row of the list, while the join
        formulation writes every row.
        """
        if not updates:
            return 0
        rows = [
            (
                str(update["source_id"]),
                str(update["target_id"]),
                float(update["weight"]),
                float(update.get("decay_lambda", 0.015)),
                int(update.get("last_co_activation", 0)),
            )
            for update in updates
        ]
        with self._transaction():
            self._stage_weight_rows(rows)
            self._execute(
                """
                MATCH (p:__synap_stage_weight), (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                WHERE p.src = s.id AND p.tgt = t.id
                SET r.weight = p.weight,
                    r.last_co_activation = p.last_co_activation
                """
            )
        return len(rows)

    def delete_correlation_edges(self, pairs: Sequence[tuple[str, str]]) -> int:
        """Delete the given ``(source_id, target_id)`` correlation edges."""
        if not pairs:
            return 0
        rows = [
            [str(index), source, target] for index, (source, target) in enumerate(pairs)
        ]
        with self._transaction():
            self._stage("__synap_stage_prune", ("id", "src", "tgt"), rows)
            self._execute(
                """
                MATCH (p:__synap_stage_prune), (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                WHERE p.src = s.id AND p.tgt = t.id
                DELETE r
                """
            )
        return len(rows)
