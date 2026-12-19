"""Query surface: raw reads, identifier scans and bi-temporal snapshots."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import GraphPrimitives
from .constants import NODE_TABLES, REL_TABLES


class QueryGraphMixin(GraphPrimitives):
    """Queries methods of KuzuGraphEngine."""

    def fetch_query(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
    ) -> list[tuple[Any, ...]]:
        """Run a read query and return its rows.

        Read-only escape hatch for the multiverse layer, which needs
        projections the typed helpers do not cover.
        """
        return self._fetch(query, params)

    def query_as_of(
        self,
        universe_id: str | None = None,
        as_of_valid_time: int | None = None,
        as_of_recorded_at: int | None = None,
    ) -> dict[str, Any]:
        """Perform bi-temporal point-in-time snapshot query over concepts and decisions.

        Reconstructs the exact cognitive state:
        - valid_time: when the fact was true in reality (valid_from <= T_val AND (valid_until = 0 OR valid_until > T_val)).
        - recorded_at: what the system knew at T_rec (recorded_at <= T_rec).
        """
        now = self._now_ms()
        vt = now if as_of_valid_time is None else int(as_of_valid_time)
        rt = now if as_of_recorded_at is None else int(as_of_recorded_at)

        concept_query = """
        MATCH (c:Concept)
        WHERE c.valid_from <= $vt
          AND (c.valid_until = 0 OR c.valid_until > $vt)
          AND c.recorded_at <= $rt
        RETURN c.id, c.name, c.domain, c.state,
               coalesce(c.penalty_weight, 0.0), coalesce(c.activation_score, 0.0),
               coalesce(c.valid_from, 0), coalesce(c.valid_until, 0), coalesce(c.recorded_at, 0)
        """
        concept_rows = self._fetch(concept_query, {"vt": vt, "rt": rt})
        concepts = [
            {
                "id": str(r[0]),
                "name": str(r[1]),
                "domain": str(r[2]),
                "state": str(r[3]),
                "penalty_weight": float(r[4]),
                "activation_score": float(r[5]),
                "valid_from": int(r[6]),
                "valid_until": int(r[7]),
                "recorded_at": int(r[8]),
            }
            for r in concept_rows
        ]

        if universe_id:
            dec_query = """
            MATCH (d:Decision)
            WHERE d.universe_id = $uid
              AND d.valid_from <= $vt
              AND (d.valid_until = 0 OR d.valid_until > $vt)
              AND d.recorded_at <= $rt
            RETURN d.id, d.summary, d.rationale, d.state,
                   coalesce(d.confidence, 0.0), d.timestamp,
                   coalesce(d.valid_from, 0), coalesce(d.valid_until, 0), coalesce(d.recorded_at, 0)
            """
            params = {"uid": universe_id, "vt": vt, "rt": rt}
        else:
            dec_query = """
            MATCH (d:Decision)
            WHERE d.valid_from <= $vt
              AND (d.valid_until = 0 OR d.valid_until > $vt)
              AND d.recorded_at <= $rt
            RETURN d.id, d.summary, d.rationale, d.state,
                   coalesce(d.confidence, 0.0), d.timestamp,
                   coalesce(d.valid_from, 0), coalesce(d.valid_until, 0), coalesce(d.recorded_at, 0)
            """
            params = {"vt": vt, "rt": rt}

        dec_rows = self._fetch(dec_query, params)
        decisions = [
            {
                "id": str(r[0]),
                "summary": str(r[1]),
                "rationale": str(r[2]),
                "state": str(r[3]),
                "confidence": float(r[4]),
                "timestamp": int(r[5]) if r[5] is not None else 0,
                "valid_from": int(r[6]),
                "valid_until": int(r[7]),
                "recorded_at": int(r[8]),
            }
            for r in dec_rows
        ]

        return {
            "as_of_valid_time": vt,
            "as_of_recorded_at": rt,
            "universe_id": universe_id,
            "concept_count": len(concepts),
            "decision_count": len(decisions),
            "concepts": concepts,
            "decisions": decisions,
        }

    def fetch_ids(
        self,
        table: str,
        ids: Sequence[str] | None = None,
        universe_id: str | None = None,
    ) -> list[str]:
        """Return the ids of the nodes of ``table`` matching the given filters.

        ``ids`` filters on the primary key, ``universe_id`` filters on the
        owning universe. Passing neither returns every id of the table.
        """
        if table not in NODE_TABLES:
            raise ValueError(f"unknown node table: {table}")
        if universe_id is not None:
            rows = self._fetch(
                f"MATCH (n:{table}) WHERE n.universe_id = $universe_id RETURN n.id",
                {"universe_id": universe_id},
            )
        elif ids:
            rows = self._fetch(
                f"MATCH (n:{table}) WHERE n.id IN $ids RETURN n.id",
                {"ids": list(ids)},
            )
        else:
            rows = self._fetch(f"MATCH (n:{table}) RETURN n.id")
        return [str(row[0]) for row in rows]

    def count_rows(self, table: str) -> int:
        if table in NODE_TABLES:
            rows = self._fetch(f"MATCH (n:{table}) RETURN count(n)")
        elif table in REL_TABLES:
            rows = self._fetch(f"MATCH (s)-[r:{table}]->(t) RETURN count(r)")
        else:
            raise ValueError(f"unknown table: {table}")
        return int(rows[0][0]) if rows else 0
