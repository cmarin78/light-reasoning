"""Correlation-edge aggregate: weights, decay and pruning."""

from __future__ import annotations

import json
from typing import Any, Final, Mapping, Sequence

from .base import GraphPrimitives
from .bulk import BulkGraphMixin

#: ``Universe`` property that persists the Hebbian co-occurrence baseline.
#: It lives on the universe node itself so that it is per-universe by
#: construction and disappears with the universe when it is pruned.
_HEBBIAN_BASELINE_COLUMN: Final[str] = "hebbian_baseline"

#: Version of the serialized baseline document (a stable JSON envelope).
_HEBBIAN_BASELINE_VERSION: Final[int] = 1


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

    # -- Hebbian baseline ----------------------------------------------
    def load_hebbian_baseline(self, universe_id: str) -> dict[tuple[str, str], int]:
        """Return the persisted Hebbian baseline of one universe.

        The baseline maps a ``(source_id, target_id)`` correlation pair to the
        ``co_occurrences`` count observed at the end of the previous decay
        cycle. A missing, unreadable or corrupt document yields an empty
        baseline, so the next cycle starts fresh instead of failing.
        """
        self._ensure_hebbian_baseline_column()
        try:
            rows = self._fetch(
                f"""
                MATCH (u:Universe {{id: $universe_id}})
                RETURN u.{_HEBBIAN_BASELINE_COLUMN}
                """,
                {"universe_id": universe_id},
            )
        except Exception:
            return {}
        if not rows or not rows[0][0]:
            return {}
        try:
            document = json.loads(str(rows[0][0]))
        except (TypeError, ValueError):
            return {}
        if not isinstance(document, dict):
            return {}
        if document.get("version") != _HEBBIAN_BASELINE_VERSION:
            return {}
        entries = document.get("edges")
        if not isinstance(entries, list):
            return {}
        baseline: dict[tuple[str, str], int] = {}
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 3:
                continue
            source, target, count = entry
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            try:
                baseline[(source, target)] = int(count)
            except (TypeError, ValueError):
                continue
        return baseline

    def save_hebbian_baseline(
        self, universe_id: str, baseline: Mapping[tuple[str, str], int]
    ) -> None:
        """Persist the Hebbian baseline of one universe deterministically.

        The entries are sorted by endpoint pair before serialization, so the
        stored document is byte-stable regardless of the in-memory insertion
        order of the baseline.
        """
        self._ensure_hebbian_baseline_column()
        document = {
            "version": _HEBBIAN_BASELINE_VERSION,
            "edges": [
                [source, target, int(count)]
                for (source, target), count in sorted(baseline.items())
            ],
        }
        self._execute(
            f"""
            MATCH (u:Universe {{id: $universe_id}})
            SET u.{_HEBBIAN_BASELINE_COLUMN} = $payload
            """,
            {
                "universe_id": universe_id,
                "payload": json.dumps(document, sort_keys=True),
            },
        )

    def _ensure_hebbian_baseline_column(self) -> None:
        """Add the baseline column to an existing graph, like other migrations.

        New databases get it on first use and old ones are migrated in place;
        a failed migration only disables persistence, never the decay cycle.
        """
        try:
            self._fetch(
                f"MATCH (u:Universe) RETURN u.{_HEBBIAN_BASELINE_COLUMN} LIMIT 1"
            )
            return
        except Exception:
            pass
        try:
            self._execute(
                f"ALTER TABLE Universe ADD {_HEBBIAN_BASELINE_COLUMN} STRING DEFAULT ''"
            )
        except Exception:
            pass
