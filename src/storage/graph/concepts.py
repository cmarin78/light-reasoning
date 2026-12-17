"""Concept aggregate and the bulk copy paths it shares.

The staging/copy helpers are generic Kùzu primitives, but the concept writes
are their only callers, so they travel together to keep the mixin typed.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from typing import Any, Mapping, Sequence

from .base import GraphPrimitives
from .constants import BASE_ACTIVATION_SCORE, STATE_FAILED_DEAD_END, STATE_HYPOTHESIS


class ConceptGraphMixin(GraphPrimitives):
    """Concepts methods of KuzuGraphEngine."""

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
        """Create or update an atomic semantic concept node with bi-temporal validity."""
        now = self._now_ms()
        vf = now if valid_from is None else int(valid_from)
        rec = now if recorded_at is None else int(recorded_at)
        vu = int(valid_until)
        self._execute(
            """
            MERGE (c:Concept {id: $concept_id})
            ON CREATE SET
                c.name = $name,
                c.domain = $domain,
                c.state = $state,
                c.created_at = $timestamp,
                c.last_activated = $timestamp,
                c.activation_score = $activation_score,
                c.penalty_weight = $penalty_weight,
                c.valid_from = $valid_from,
                c.valid_until = $valid_until,
                c.recorded_at = $recorded_at
            ON MATCH SET
                c.name = $name,
                c.domain = $domain,
                c.state = $state,
                c.penalty_weight = $penalty_weight,
                c.last_activated = $timestamp,
                c.valid_from = CASE WHEN $valid_from <> 0 THEN $valid_from ELSE c.valid_from END,
                c.valid_until = CASE WHEN $valid_until <> 0 THEN $valid_until ELSE c.valid_until END,
                c.recorded_at = $recorded_at
            """,
            {
                "concept_id": concept_id,
                "name": name,
                "domain": domain,
                "state": state,
                "penalty_weight": float(penalty_weight),
                "activation_score": BASE_ACTIVATION_SCORE,
                "valid_from": vf,
                "valid_until": vu,
                "recorded_at": rec,
                "timestamp": now,
            },
        )

    def invalidate_concept(
        self,
        concept_id: str,
        at_timestamp: int | None = None,
        penalty_weight: float | None = None,
        recorded_at: int | None = None,
    ) -> None:
        """Invalidate a concept bi-temporally by bounding its valid_until window."""
        ts = self._now_ms() if at_timestamp is None else int(at_timestamp)
        rec = self._now_ms() if recorded_at is None else int(recorded_at)
        penalty = 1.8 if penalty_weight is None else float(penalty_weight)
        self._execute(
            """
            MATCH (c:Concept {id: $concept_id})
            SET c.state = $state,
                c.valid_until = $valid_until,
                c.penalty_weight = $penalty,
                c.recorded_at = $recorded_at
            """,
            {
                "concept_id": concept_id,
                "state": STATE_FAILED_DEAD_END,
                "valid_until": ts,
                "penalty": penalty,
                "recorded_at": rec,
            },
        )

    def link_concepts(
        self,
        source_id: str,
        target_id: str,
        weight: float = 0.5,
        decay_lambda: float = 0.015,
    ) -> None:
        """Create or reinforce a Hebbian ``CORRELATES_WITH`` edge."""
        self._execute(
            """
            MATCH (s:Concept {id: $source_id}), (t:Concept {id: $target_id})
            MERGE (s)-[r:CORRELATES_WITH]->(t)
            ON CREATE SET
                r.weight = $weight,
                r.decay_lambda = $decay_lambda,
                r.last_co_activation = $timestamp,
                r.co_occurrences = 1
            ON MATCH SET
                r.weight = CASE WHEN (r.weight + $reinforcement) > 1.0
                                THEN 1.0 ELSE (r.weight + $reinforcement) END,
                r.decay_lambda = $decay_lambda,
                r.last_co_activation = $timestamp,
                r.co_occurrences = r.co_occurrences + 1
            """,
            {
                "source_id": source_id,
                "target_id": target_id,
                "weight": float(weight),
                "decay_lambda": float(decay_lambda),
                "reinforcement": 0.1,
                "timestamp": self._now_ms(),
            },
        )

    def upsert_concepts_bulk(
        self,
        rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    ) -> int:
        """Upsert many concepts in a single transaction (``UNWIND`` + ``MERGE``).

        Rows are either mappings with the keys ``id``/``concept_id``, ``name``,
        ``domain``, ``state`` and ``penalty_weight``, or positional tuples
        ``(id, name, domain, state, penalty_weight)``. Returns the number of
        rows processed.
        """
        if not rows:
            return 0
        timestamp = self._now_ms()
        payload = [self._concept_row(row, timestamp=timestamp) for row in rows]
        with self._transaction():
            self._execute(
                """
                UNWIND $rows AS row
                MERGE (c:Concept {id: row.id})
                ON CREATE SET
                    c.name = row.name,
                    c.domain = row.domain,
                    c.state = row.state,
                    c.created_at = $timestamp,
                    c.last_activated = $timestamp,
                    c.activation_score = $activation_score,
                    c.penalty_weight = row.penalty_weight,
                    c.valid_from = cast(row.valid_from, 'INT64'),
                    c.valid_until = cast(row.valid_until, 'INT64'),
                    c.recorded_at = cast(row.recorded_at, 'INT64')
                ON MATCH SET
                    c.name = row.name,
                    c.domain = row.domain,
                    c.state = row.state,
                    c.penalty_weight = row.penalty_weight,
                    c.last_activated = $timestamp,
                    c.valid_until = CASE WHEN cast(row.valid_until, 'INT64') <> 0 THEN cast(row.valid_until, 'INT64') ELSE c.valid_until END,
                    c.recorded_at = cast(row.recorded_at, 'INT64')
                """,
                {
                    "rows": payload,
                    "timestamp": timestamp,
                    "activation_score": BASE_ACTIVATION_SCORE,
                },
            )
        return len(payload)

    @staticmethod
    def _concept_row(
        row: Mapping[str, Any] | Sequence[Any], timestamp: int = 0
    ) -> dict[str, Any]:
        """Normalise a concept row given as a mapping or a positional tuple."""
        vf_default = timestamp if timestamp != 0 else 0
        if isinstance(row, Mapping):
            vf = int(row.get("valid_from", 0)) or vf_default
            rec = int(row.get("recorded_at", 0)) or vf_default
            return {
                "id": str(row.get("id", row.get("concept_id", ""))),
                "name": str(row.get("name", "")),
                "domain": str(row.get("domain", "")),
                "state": str(row.get("state", STATE_HYPOTHESIS)),
                "penalty_weight": float(row.get("penalty_weight", 0.0)),
                "valid_from": vf,
                "valid_until": int(row.get("valid_until", 0)),
                "recorded_at": rec,
            }
        values = list(row)
        if len(values) < 4:
            raise ValueError(
                "concept tuples must be (id, name, domain, state[, penalty_weight])"
            )
        vf = int(values[5]) if len(values) > 5 and values[5] else vf_default
        vu = int(values[6]) if len(values) > 6 else 0
        rec = int(values[7]) if len(values) > 7 and values[7] else vf_default
        return {
            "id": str(values[0]),
            "name": str(values[1]),
            "domain": str(values[2]),
            "state": str(values[3]),
            "penalty_weight": float(values[4]) if len(values) > 4 else 0.0,
            "valid_from": vf,
            "valid_until": vu,
            "recorded_at": rec,
        }

    @staticmethod
    def _edge_row(row: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
        """Normalise an edge row given as a mapping or a positional tuple."""
        if isinstance(row, Mapping):
            return {
                "source_id": str(row.get("source_id", row.get("source", ""))),
                "target_id": str(row.get("target_id", row.get("target", ""))),
                "weight": float(row.get("weight", 0.5)),
                "decay_lambda": float(row.get("decay_lambda", 0.015)),
                "last_co_activation": int(row.get("last_co_activation", 0)),
            }
        values = list(row)
        if len(values) < 4:
            raise ValueError(
                "edge tuples must be (source_id, target_id, weight, decay_lambda[, timestamp])"
            )
        timestamp = int(values[4]) if len(values) > 4 else 0
        if 0 < timestamp < 100_000_000_000:
            # Seconds-precision timestamps are normalised to milliseconds.
            timestamp *= 1000
        return {
            "source_id": str(values[0]),
            "target_id": str(values[1]),
            "weight": float(values[2]),
            "decay_lambda": float(values[3]),
            "last_co_activation": timestamp,
        }

    def link_concepts_bulk(
        self,
        rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    ) -> int:
        """Reinforce many ``CORRELATES_WITH`` edges in bulk.

        Rows are either mappings with the keys ``source_id``/``source``,
        ``target_id``/``target``, ``weight``, ``decay_lambda`` and an optional
        ``last_co_activation``, or positional tuples
        ``(source_id, target_id, weight, decay_lambda[, timestamp])``. Duplicate
        ``(source, target)`` pairs inside one call are collapsed into a single
        edge.

        Edges that do not exist yet are materialised with KùzuDB's bulk loader
        (``COPY``), which resolves the endpoint primary keys in one pass; edges
        that already exist are reinforced exactly like the single-edge
        ``ON MATCH`` clause. The bulk loader is an order of magnitude faster
        than per-row ``MERGE``, which degrades into per-row primary-key scans.
        """
        if not rows:
            return 0
        pairs: list[tuple[str, str, float, float, int]] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            normalised = self._edge_row(row)
            source = normalised["source_id"]
            target = normalised["target_id"]
            if not source or not target:
                raise ValueError("edge rows require both a source and a target id")
            key = (source, target)
            if key in seen:
                continue
            seen.add(key)
            pairs.append(
                (
                    source,
                    target,
                    normalised["weight"],
                    normalised["decay_lambda"],
                    normalised["last_co_activation"],
                )
            )
        if not pairs:
            return 0

        timestamp = self._now_ms()
        concept_ids = sorted(
            {source for source, _, _, _, _ in pairs}
            | {target for _, target, _, _, _ in pairs}
        )
        self._assert_concepts_exist(concept_ids)

        existing = {
            (str(row[0]), str(row[1]))
            for row in self._fetch(
                """
                MATCH (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                WHERE s.id IN $sources AND t.id IN $targets
                RETURN s.id, t.id
                """,
                {
                    "sources": sorted({source for source, _, _, _, _ in pairs}),
                    "targets": sorted({target for _, target, _, _, _ in pairs}),
                },
            )
        }

        created = [pair for pair in pairs if (pair[0], pair[1]) not in existing]
        reinforced = [pair for pair in pairs if (pair[0], pair[1]) in existing]

        if created:
            self._copy_edges(created, timestamp)
        if reinforced:
            staged: list[dict[str, Any]] = [
                {
                    "id": str(index),
                    "src": source,
                    "tgt": target,
                    "decay_lambda": decay_lambda,
                    "last_co_activation": last_co_activation or timestamp,
                }
                for index, (source, target, _, decay_lambda, last_co_activation)
                in enumerate(reinforced)
            ]
            with self._transaction():
                self._stage_weight_rows(
                    [
                        (
                            row["src"],
                            row["tgt"],
                            0.0,
                            row["decay_lambda"],
                            row["last_co_activation"],
                        )
                        for row in staged
                    ]
                )
                self._execute(
                    """
                    MATCH (p:__synap_stage_weight), (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                    WHERE p.src = s.id AND p.tgt = t.id
                    SET r.weight = CASE WHEN (r.weight + $reinforcement) > 1.0
                                        THEN 1.0 ELSE (r.weight + $reinforcement) END,
                        r.decay_lambda = p.decay_lambda,
                        r.last_co_activation = $timestamp,
                        r.co_occurrences = r.co_occurrences + 1
                    """,
                    {"reinforcement": 0.1, "timestamp": timestamp},
                )
        return len(pairs)

    def upsert_episodic_events_bulk(
        self,
        rows: Sequence[Mapping[str, Any]],
    ) -> int:
        """Upsert many ``EpisodicEvent`` nodes in a single transaction.

        Each row accepts ``id``, ``universe_id``, ``turn_index``, ``role``,
        ``content_hash`` and ``raw_ref``.
        """
        if not rows:
            return 0
        payload = [
            {
                "id": str(row.get("id", "")),
                "universe_id": str(row.get("universe_id", "")),
                "turn_index": int(row.get("turn_index", 0)),
                "role": str(row.get("role", "")),
                "content_hash": str(row.get("content_hash", "")),
                "raw_ref": str(row.get("raw_ref", "")),
            }
            for row in rows
        ]
        timestamp = self._now_ms()
        with self._transaction():
            self._execute(
                """
                UNWIND $rows AS row
                MERGE (e:EpisodicEvent {id: row.id})
                ON CREATE SET
                    e.universe_id = row.universe_id,
                    e.turn_index = row.turn_index,
                    e.role = row.role,
                    e.content_hash = row.content_hash,
                    e.raw_storage_ref = row.raw_ref,
                    e.timestamp = $timestamp
                ON MATCH SET
                    e.universe_id = row.universe_id,
                    e.turn_index = row.turn_index,
                    e.role = row.role,
                    e.content_hash = row.content_hash,
                    e.raw_storage_ref = row.raw_ref,
                    e.timestamp = $timestamp
                """,
                {"rows": payload, "timestamp": timestamp},
            )
        return len(payload)

    def set_concept_state(
        self,
        concept_id: str,
        state: str,
        penalty_weight: float | None = None,
    ) -> bool:
        """Update the lifecycle state (and penalty) of a concept."""
        if penalty_weight is None:
            self._execute(
                """
                MATCH (c:Concept {id: $concept_id})
                SET c.state = $state, c.last_activated = $timestamp
                """,
                {"concept_id": concept_id, "state": state, "timestamp": self._now_ms()},
            )
        else:
            self._execute(
                """
                MATCH (c:Concept {id: $concept_id})
                SET c.state = $state,
                    c.penalty_weight = $penalty_weight,
                    c.last_activated = $timestamp
                """,
                {
                    "concept_id": concept_id,
                    "state": state,
                    "penalty_weight": float(penalty_weight),
                    "timestamp": self._now_ms(),
                },
            )
        return self.get_concept(concept_id) is not None

    def fetch_concept_neighbours(self, concept_ids: Sequence[str]) -> list[str]:
        """Return the 1-hop ``CORRELATES_WITH`` neighbours of the concepts.

        The undirected pattern scans the rel table once instead of twice.
        """
        if not concept_ids:
            return []
        rows = self._fetch(
            """
            MATCH (c:Concept)-[r:CORRELATES_WITH]-(n:Concept)
            WHERE c.id IN $ids
            RETURN DISTINCT n.id
            """,
            {"ids": list(concept_ids)},
        )
        return [str(row[0]) for row in rows]

    def _stage(
        self,
        table: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
    ) -> None:
        """Replace the content of a scratch table with ``rows``."""
        self._execute(f"MATCH (p:{table}) DELETE p")
        if rows:
            self._copy_into_table(table, columns, rows)

    def _stage_weight_rows(
        self,
        rows: Sequence[tuple[str, str, float, float, int]],
    ) -> None:
        """Stage correlation edges for the join-based update statements."""
        self._stage(
            "__synap_stage_weight",
            ("id", "src", "tgt", "weight", "decay_lambda", "last_co_activation"),
            [
                [
                    str(index),
                    source,
                    target,
                    weight,
                    decay_lambda,
                    last_co_activation,
                ]
                for index, (source, target, weight, decay_lambda, last_co_activation)
                in enumerate(rows)
            ],
        )

    def _copy_into_table(
        self,
        table: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
    ) -> None:
        """Bulk-load rows into a node table through KùzuDB's ``COPY`` loader."""
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            suffix=".csv",
            prefix="synap_stage_",
            delete=False,
            encoding="utf-8",
        )
        path = handle.name
        try:
            writer = csv.writer(handle)
            writer.writerow(list(columns))
            writer.writerows(rows)
            handle.close()
            self._execute(f"COPY {table} FROM '{path}' (HEADER)")
        finally:
            handle.close()
            try:
                os.unlink(path)
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass

    def _assert_concepts_exist(self, concept_ids: Sequence[str]) -> None:
        if not concept_ids:
            return
        known = {
            str(row[0])
            for row in self._fetch(
                "MATCH (c:Concept) WHERE c.id IN $ids RETURN c.id",
                {"ids": list(concept_ids)},
            )
        }
        missing = [concept_id for concept_id in concept_ids if concept_id not in known]
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"{len(missing)} concept(s) referenced by the batch do not exist: {preview}"
                + (" ..." if len(missing) > 5 else "")
            )

    def _copy_edges(
        self,
        pairs: Sequence[tuple[str, str, float, float, int]],
        timestamp: int,
    ) -> None:
        """Bulk-load new edges through KùzuDB's ``COPY`` loader."""
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            suffix=".csv",
            prefix="agy_edges_",
            delete=False,
            encoding="utf-8",
        )
        path = handle.name
        try:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "source_id",
                    "target_id",
                    "weight",
                    "decay_lambda",
                    "last_co_activation",
                    "co_occurrences",
                ]
            )
            for source, target, weight, decay_lambda, last_co_activation in pairs:
                writer.writerow(
                    [
                        source,
                        target,
                        weight,
                        decay_lambda,
                        last_co_activation or timestamp,
                        1,
                    ]
                )
            handle.close()
            with self._transaction():
                self._execute(f"COPY CORRELATES_WITH FROM '{path}' (HEADER)")
        finally:
            handle.close()
            try:
                os.unlink(path)
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass

    def get_concept(self, concept_id: str) -> dict[str, Any] | None:
        """Return a single concept node, or ``None`` when absent."""
        rows = self._fetch(
            """
            MATCH (c:Concept {id: $id})
            RETURN c.id, c.name, c.domain, c.state,
                   coalesce(c.penalty_weight, 0.0), coalesce(c.activation_score, 0.0),
                   coalesce(c.valid_from, 0), coalesce(c.valid_until, 0), coalesce(c.recorded_at, 0)
            """,
            {"id": concept_id},
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "id": str(row[0]),
            "name": str(row[1]),
            "domain": str(row[2]),
            "state": str(row[3]),
            "penalty_weight": float(row[4]),
            "activation_score": float(row[5]),
            "valid_from": int(row[6]) if row[6] is not None else 0,
            "valid_until": int(row[7]) if row[7] is not None else 0,
            "recorded_at": int(row[8]) if row[8] is not None else 0,
        }

    def fetch_concepts(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return a list of concepts stored in KùzuDB."""
        rows = self._fetch(
            """
            MATCH (c:Concept)
            RETURN c.id, c.name, c.domain, c.state, coalesce(c.activation_score, 0.0)
            LIMIT $limit
            """,
            {"limit": limit},
        )
        return [
            {
                "id": str(r[0]),
                "name": str(r[1]),
                "domain": str(r[2]),
                "state": str(r[3]),
                "activation_score": float(r[4]),
            }
            for r in rows
        ]
