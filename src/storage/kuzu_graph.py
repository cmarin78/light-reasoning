"""KùzuDB-backed in-process property graph engine (Agy, Phase 1).

The engine owns the canonical relational substrate described in
``docs/architecture/01_memory_and_graph_topology.md``:

* Node tables ``Universe``, ``Concept``, ``EpisodicEvent``, ``Decision``.
* Rel tables ``CONTAINS``, ``ACTIVATES``, ``CORRELATES_WITH``, ``RESULTED_IN``.

All persistence is embedded and in-process (no sockets, no client/server
round-trip). Writes use parameterized Cypher (``$parameter`` notation) and
reads use the columnar scanner for the two-hop spreading activation walk.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from collections import Counter
from typing import Any, Final, Mapping, Sequence

import kuzu

__all__ = ["KuzuGraphEngine", "NODE_TABLES", "REL_TABLES"]

_BYTES_PER_GB: Final[int] = 1024 * 1024 * 1024
_DEFAULT_BUFFER_POOL_GB: Final[int] = 32
_DEFAULT_NUM_THREADS: Final[int] = 16

#: Node state constants (see architecture doc, section 3).
STATE_HYPOTHESIS: Final[str] = "HYPOTHESIS"
STATE_ACTIVE: Final[str] = "ACTIVE"
STATE_VALIDATED: Final[str] = "VALIDATED"
STATE_FAILED_DEAD_END: Final[str] = "FAILED_DEAD_END"
STATE_SUPERSEDED: Final[str] = "SUPERSEDED"

#: Penalty scalars applied when activation reaches a dampened node.
DEAD_END_GAMMA: Final[float] = 1.5
SUPERSEDED_GAMMA: Final[float] = 0.5

#: Minimum activation required for a node to keep propagating energy.
FRONTIER_MIN_ACTIVATION: Final[float] = 0.1

#: Base activation score assigned to freshly created concepts.
BASE_ACTIVATION_SCORE: Final[float] = 0.5

NODE_TABLES: Final[tuple[str, ...]] = ("Universe", "Concept", "EpisodicEvent", "Decision")
REL_TABLES: Final[tuple[str, ...]] = ("CONTAINS", "ACTIVATES", "CORRELATES_WITH", "RESULTED_IN")

#: Exact DDL from ``docs/architecture/01_memory_and_graph_topology.md`` (section 2.1).
SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE NODE TABLE IF NOT EXISTS Universe (
        id STRING,
        created_at INT64,
        name STRING,
        active_branch STRING,
        metadata STRING,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Concept (
        id STRING,
        name STRING,
        domain STRING,
        state STRING,
        embedding_id STRING,
        created_at INT64,
        last_activated INT64,
        activation_score DOUBLE,
        penalty_weight DOUBLE,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS EpisodicEvent (
        id STRING,
        universe_id STRING,
        turn_index INT32,
        role STRING,
        content_hash STRING,
        raw_storage_ref STRING,
        timestamp INT64,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Decision (
        id STRING,
        universe_id STRING,
        summary STRING,
        rationale STRING,
        state STRING,
        confidence DOUBLE,
        timestamp INT64,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS CONTAINS (
        FROM Universe TO Concept,
        FROM Universe TO EpisodicEvent,
        FROM Universe TO Decision,
        created_at INT64
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS ACTIVATES (
        FROM EpisodicEvent TO Concept,
        FROM Decision TO Concept,
        weight DOUBLE,
        last_reinforced INT64,
        co_occurrences INT32
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS CORRELATES_WITH (
        FROM Concept TO Concept,
        weight DOUBLE,
        decay_lambda DOUBLE,
        last_co_activation INT64,
        co_occurrences INT32
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS RESULTED_IN (
        FROM Decision TO EpisodicEvent,
        FROM Decision TO Decision,
        impact_score DOUBLE,
        outcome_status STRING
    )
    """,
)


class KuzuGraphEngine:
    """Embedded KùzuDB graph engine with buffered, batched write paths.

    The engine is intentionally synchronous and single-connection: KùzuDB runs
    inside the host process, so the only cost of a query is the query itself.
    """

    def __init__(
        self,
        db_path: str = "./data/kuzu_reasoning_graph",
        buffer_pool_gb: int = 32,
        num_threads: int = 16,
    ) -> None:
        if buffer_pool_gb <= 0:
            raise ValueError("buffer_pool_gb must be positive")
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")

        self.db_path = db_path
        self.buffer_pool_gb = buffer_pool_gb
        self.num_threads = num_threads

        buffer_pool_size = buffer_pool_gb * _BYTES_PER_GB
        self._db = self._create_database(db_path, buffer_pool_size, num_threads)
        self._conn = kuzu.Connection(self._db)
        self._initialize_schema()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _create_database(db_path: str, buffer_pool_size: int, num_threads: int) -> Any:
        """Instantiate ``kuzu.Database``, degrading gracefully across versions.

        Newer Kùzu releases renamed/removed some constructor knobs; the engine
        must keep working (with engine defaults) rather than crash.
        """
        attempts: tuple[dict[str, Any], ...] = (
            {
                "buffer_pool_size": buffer_pool_size,
                "max_num_threads": num_threads,
                "enable_compression": True,
            },
            {
                "buffer_pool_size": buffer_pool_size,
                "max_num_threads": num_threads,
                "compression": True,
            },
            {"buffer_pool_size": buffer_pool_size, "max_num_threads": num_threads},
            {"buffer_pool_size": buffer_pool_size},
            {},
        )
        last_error: TypeError | None = None
        for kwargs in attempts:
            try:
                return kuzu.Database(db_path, **kwargs)
            except TypeError as exc:  # pragma: no cover - depends on kuzu version
                last_error = exc
        raise RuntimeError("unable to construct kuzu.Database") from last_error

    def _initialize_schema(self) -> None:
        for ddl in SCHEMA_DDL:
            self._conn.execute(ddl)

    # ------------------------------------------------------------------
    # Low level helpers
    # ------------------------------------------------------------------
    def _execute(self, query: str, params: Mapping[str, Any] | None = None) -> None:
        self._conn.execute(query, dict(params) if params is not None else {})

    def _fetch(self, query: str, params: Mapping[str, Any] | None = None) -> list[tuple[Any, ...]]:
        result = self._conn.execute(query, dict(params) if params is not None else {})
        if isinstance(result, list):
            result = result[-1]
        rows: list[tuple[Any, ...]] = []
        while result.has_next():
            rows.append(tuple(result.get_next()))
        return rows

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    # ------------------------------------------------------------------
    # Node upserts
    # ------------------------------------------------------------------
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

    def upsert_concept(
        self,
        concept_id: str,
        name: str,
        domain: str,
        state: str,
        penalty_weight: float = 0.0,
    ) -> None:
        """Create or update an atomic semantic concept node."""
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
                c.penalty_weight = $penalty_weight
            ON MATCH SET
                c.name = $name,
                c.domain = $domain,
                c.state = $state,
                c.penalty_weight = $penalty_weight,
                c.last_activated = $timestamp
            """,
            {
                "concept_id": concept_id,
                "name": name,
                "domain": domain,
                "state": state,
                "penalty_weight": float(penalty_weight),
                "activation_score": BASE_ACTIVATION_SCORE,
                "timestamp": self._now_ms(),
            },
        )

    def upsert_episodic_event(
        self,
        event_id: str,
        universe_id: str,
        turn_index: int,
        role: str,
        content_hash: str,
        raw_ref: str,
    ) -> None:
        """Create or update a chronological conversational event node."""
        self._execute(
            """
            MERGE (e:EpisodicEvent {id: $event_id})
            ON CREATE SET
                e.universe_id = $universe_id,
                e.turn_index = $turn_index,
                e.role = $role,
                e.content_hash = $content_hash,
                e.raw_storage_ref = $raw_ref,
                e.timestamp = $timestamp
            ON MATCH SET
                e.universe_id = $universe_id,
                e.turn_index = $turn_index,
                e.role = $role,
                e.content_hash = $content_hash,
                e.raw_storage_ref = $raw_ref,
                e.timestamp = $timestamp
            """,
            {
                "event_id": event_id,
                "universe_id": universe_id,
                "turn_index": int(turn_index),
                "role": role,
                "content_hash": content_hash,
                "raw_ref": raw_ref,
                "timestamp": self._now_ms(),
            },
        )

    def upsert_decision(
        self,
        decision_id: str,
        universe_id: str,
        summary: str,
        rationale: str,
        state: str,
        confidence: float,
    ) -> None:
        """Create or update a discrete architectural / operational decision node."""
        self._execute(
            """
            MERGE (d:Decision {id: $decision_id})
            ON CREATE SET
                d.universe_id = $universe_id,
                d.summary = $summary,
                d.rationale = $rationale,
                d.state = $state,
                d.confidence = $confidence,
                d.timestamp = $timestamp
            ON MATCH SET
                d.universe_id = $universe_id,
                d.summary = $summary,
                d.rationale = $rationale,
                d.state = $state,
                d.confidence = $confidence,
                d.timestamp = $timestamp
            """,
            {
                "decision_id": decision_id,
                "universe_id": universe_id,
                "summary": summary,
                "rationale": rationale,
                "state": state,
                "confidence": float(confidence),
                "timestamp": self._now_ms(),
            },
        )

    # ------------------------------------------------------------------
    # Edge upserts
    # ------------------------------------------------------------------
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

    def link_activates(
        self,
        source_table: str,
        source_id: str,
        concept_id: str,
        weight: float = 0.5,
    ) -> None:
        """Link an episodic event or decision to the concept it activates."""
        if source_table not in ("EpisodicEvent", "Decision"):
            raise ValueError(f"unsupported source table for ACTIVATES: {source_table}")
        self._execute(
            f"""
            MATCH (s:{source_table} {{id: $source_id}}), (c:Concept {{id: $concept_id}})
            MERGE (s)-[r:ACTIVATES]->(c)
            ON CREATE SET
                r.weight = $weight,
                r.last_reinforced = $timestamp,
                r.co_occurrences = 1
            ON MATCH SET
                r.weight = CASE WHEN (r.weight + $reinforcement) > 1.0
                                THEN 1.0 ELSE (r.weight + $reinforcement) END,
                r.last_reinforced = $timestamp,
                r.co_occurrences = r.co_occurrences + 1
            """,
            {
                "source_id": source_id,
                "concept_id": concept_id,
                "weight": float(weight),
                "reinforcement": 0.1,
                "timestamp": self._now_ms(),
            },
        )

    def link_resulted_in(
        self,
        decision_id: str,
        target_table: str,
        target_id: str,
        impact_score: float = 1.0,
        outcome_status: str = "SUCCESS",
    ) -> None:
        """Link a decision to the episodic event or decision it produced."""
        if target_table not in ("EpisodicEvent", "Decision"):
            raise ValueError(f"unsupported target table for RESULTED_IN: {target_table}")
        self._execute(
            f"""
            MATCH (d:Decision {{id: $decision_id}}), (t:{target_table} {{id: $target_id}})
            MERGE (d)-[r:RESULTED_IN]->(t)
            ON CREATE SET
                r.impact_score = $impact_score,
                r.outcome_status = $outcome_status
            ON MATCH SET
                r.impact_score = $impact_score,
                r.outcome_status = $outcome_status
            """,
            {
                "decision_id": decision_id,
                "target_id": target_id,
                "impact_score": float(impact_score),
                "outcome_status": outcome_status,
            },
        )

    # ------------------------------------------------------------------
    # Batched write paths
    # ------------------------------------------------------------------
    def upsert_concepts_bulk(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Upsert many concepts in a single transaction (``UNWIND`` + ``MERGE``).

        Each row accepts ``id``/``concept_id``, ``name``, ``domain``, ``state``
        and ``penalty_weight``. Returns the number of rows processed.
        """
        if not rows:
            return 0
        payload = [
            {
                "id": str(row.get("id", row.get("concept_id", ""))),
                "name": str(row.get("name", "")),
                "domain": str(row.get("domain", "")),
                "state": str(row.get("state", STATE_HYPOTHESIS)),
                "penalty_weight": float(row.get("penalty_weight", 0.0)),
            }
            for row in rows
        ]
        timestamp = self._now_ms()
        self._execute("BEGIN TRANSACTION")
        try:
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
                    c.penalty_weight = row.penalty_weight
                ON MATCH SET
                    c.name = row.name,
                    c.domain = row.domain,
                    c.state = row.state,
                    c.penalty_weight = row.penalty_weight,
                    c.last_activated = $timestamp
                """,
                {
                    "rows": payload,
                    "timestamp": timestamp,
                    "activation_score": BASE_ACTIVATION_SCORE,
                },
            )
        except Exception:
            self._execute("ROLLBACK")
            raise
        self._execute("COMMIT")
        return len(payload)

    def link_concepts_bulk(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Reinforce many ``CORRELATES_WITH`` edges in bulk.

        Each row accepts ``source_id``/``source``, ``target_id``/``target``,
        ``weight`` and ``decay_lambda``. Duplicate ``(source, target)`` pairs
        inside one call are collapsed into a single edge.

        Edges that do not exist yet are materialised with KùzuDB's bulk loader
        (``COPY``), which resolves the endpoint primary keys in one pass; edges
        that already exist are reinforced exactly like the single-edge
        ``ON MATCH`` clause. The bulk loader is an order of magnitude faster
        than per-row ``MERGE``, which degrades into per-row primary-key scans.
        """
        if not rows:
            return 0
        pairs: list[tuple[str, str, float, float]] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            source = str(row.get("source_id", row.get("source", "")))
            target = str(row.get("target_id", row.get("target", "")))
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
                    float(row.get("weight", 0.5)),
                    float(row.get("decay_lambda", 0.015)),
                )
            )
        if not pairs:
            return 0

        timestamp = self._now_ms()
        concept_ids = sorted({source for source, _, _, _ in pairs} | {target for _, target, _, _ in pairs})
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
                    "sources": sorted({source for source, _, _, _ in pairs}),
                    "targets": sorted({target for _, target, _, _ in pairs}),
                },
            )
        }

        created = [pair for pair in pairs if (pair[0], pair[1]) not in existing]
        reinforced = [pair for pair in pairs if (pair[0], pair[1]) in existing]

        if created:
            self._copy_edges(created, timestamp)
        if reinforced:
            self._execute("BEGIN TRANSACTION")
            try:
                self._execute(
                    """
                    UNWIND $rows AS row
                    MATCH (s:Concept {id: row.source_id})-[r:CORRELATES_WITH]->(t:Concept {id: row.target_id})
                    SET r.weight = CASE WHEN (r.weight + $reinforcement) > 1.0
                                        THEN 1.0 ELSE (r.weight + $reinforcement) END,
                        r.decay_lambda = row.decay_lambda,
                        r.last_co_activation = $timestamp,
                        r.co_occurrences = r.co_occurrences + 1
                    """,
                    {
                        "rows": [
                            {
                                "source_id": source,
                                "target_id": target,
                                "decay_lambda": decay_lambda,
                            }
                            for source, target, _, decay_lambda in reinforced
                        ],
                        "reinforcement": 0.1,
                        "timestamp": timestamp,
                    },
                )
            except Exception:
                self._execute("ROLLBACK")
                raise
            self._execute("COMMIT")
        return len(pairs)

    def _assert_concepts_exist(self, concept_ids: Sequence[str]) -> None:
        """Raise ``ValueError`` when referenced concepts are missing."""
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
        pairs: Sequence[tuple[str, str, float, float]],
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
            for source, target, weight, decay_lambda in pairs:
                writer.writerow(
                    [source, target, weight, decay_lambda, timestamp, 1]
                )
            handle.close()
            self._execute("BEGIN TRANSACTION")
            try:
                self._execute(f"COPY CORRELATES_WITH FROM '{path}' (HEADER)")
            except Exception:
                self._execute("ROLLBACK")
                raise
            self._execute("COMMIT")
        finally:
            handle.close()
            try:
                os.unlink(path)
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass

    # ------------------------------------------------------------------
    # Spreading activation
    # ------------------------------------------------------------------
    def traverse_spreading_activation(
        self,
        seed_scores: Mapping[str, float],
        damping: float = 0.65,
        max_hops: int = 2,
        threshold: float = 0.42,
    ) -> list[dict[str, Any]]:
        """Run the two-hop spreading activation walk with dead-end suppression.

        Implements (architecture doc, section 4.2)::

            A_i^(k+1) = sigma(A_i^(k) + d * sum_j W_ji/sqrt(deg(j)) * A_j^(k)
                              - gamma_i * P_i)

        Nodes in state ``FAILED_DEAD_END`` receive a ``gamma = 1.5`` penalty
        proportional to their accumulated ``penalty_weight``; they are excluded
        from the returned frontier and never propagate energy further.
        """
        if not seed_scores:
            return []
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")

        activation: dict[str, float] = {
            node_id: float(score) for node_id, score in seed_scores.items()
        }
        metadata: dict[str, tuple[str, str, float]] = {}
        dead_ends: set[str] = set()
        hop_of: dict[str, int] = {node_id: 0 for node_id in activation}

        # Seed metadata (names/states) so the frontier is self-describing.
        for row in self._fetch(
            """
            MATCH (c:Concept)
            WHERE c.id IN $ids
            RETURN c.id, c.name, c.state, coalesce(c.penalty_weight, 0.0)
            """,
            {"ids": list(seed_scores.keys())},
        ):
            node_id = str(row[0])
            if node_id not in activation:
                continue
            metadata[node_id] = (str(row[1]), str(row[2]), float(row[3]))
            if row[2] == STATE_FAILED_DEAD_END:
                dead_ends.add(node_id)

        frontier: set[str] = {
            node_id
            for node_id, score in activation.items()
            if score > FRONTIER_MIN_ACTIVATION and node_id not in dead_ends
        }

        for hop in range(1, max_hops + 1):
            if not frontier:
                break
            rows = self._fetch(
                """
                MATCH (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                WHERE s.id IN $frontier
                RETURN s.id, t.id, t.name, t.state,
                       coalesce(t.penalty_weight, 0.0), r.weight
                """,
                {"frontier": sorted(frontier)},
            )
            if not rows:
                break

            # Out-degree of the frontier sources, used for the sqrt(deg(j))
            # normalisation that prevents hub dominance.
            degree: Counter[str] = Counter()
            for row in rows:
                degree[str(row[0])] += 1

            incoming: dict[str, float] = {}
            new_metadata: dict[str, tuple[str, str, float]] = {}
            for source_id, target_id, name, state, penalty, weight in rows:
                src = str(source_id)
                tgt = str(target_id)
                if src in dead_ends:
                    continue
                source_energy = activation.get(src, 0.0)
                if source_energy <= 0.0:
                    continue
                norm = math.sqrt(max(degree[src], 1))
                transfer = (source_energy * float(weight) / norm) * damping
                if transfer <= 0.0:
                    continue
                incoming[tgt] = incoming.get(tgt, 0.0) + transfer
                new_metadata[tgt] = (str(name), str(state), float(penalty))

            if not incoming:
                break

            next_frontier: set[str] = set()
            for target_id, energy in incoming.items():
                name, state, penalty = new_metadata[target_id]
                gamma = 0.0
                if state == STATE_FAILED_DEAD_END:
                    gamma = DEAD_END_GAMMA
                elif state == STATE_SUPERSEDED:
                    gamma = SUPERSEDED_GAMMA
                prior = activation.get(target_id, 0.0)
                value = prior + energy - gamma * penalty
                activation[target_id] = 1.0 / (1.0 + math.exp(-value))
                metadata[target_id] = (name, state, penalty)
                if state == STATE_FAILED_DEAD_END:
                    dead_ends.add(target_id)
                    continue
                if target_id not in hop_of:
                    hop_of[target_id] = hop
                if activation[target_id] > FRONTIER_MIN_ACTIVATION:
                    next_frontier.add(target_id)

            frontier = next_frontier

        results: list[dict[str, Any]] = []
        for node_id, score in activation.items():
            if node_id in dead_ends:
                continue
            if score < threshold:
                continue
            name, state, penalty = metadata.get(node_id, (node_id, "", 0.0))
            results.append(
                {
                    "node_id": node_id,
                    "name": name,
                    "state": state,
                    "score": float(score),
                    "penalty": float(penalty),
                    "hops": int(hop_of.get(node_id, 0)),
                }
            )
        results.sort(key=lambda item: (-float(item["score"]), str(item["node_id"])))
        return results

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------
    def get_concept(self, concept_id: str) -> dict[str, Any] | None:
        """Return a single concept node, or ``None`` when absent."""
        rows = self._fetch(
            """
            MATCH (c:Concept {id: $id})
            RETURN c.id, c.name, c.domain, c.state,
                   coalesce(c.penalty_weight, 0.0), coalesce(c.activation_score, 0.0)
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
        }

    def count_rows(self, table: str) -> int:
        """Count rows of a node or rel table (diagnostics / benchmarks)."""
        if table in NODE_TABLES:
            rows = self._fetch(f"MATCH (n:{table}) RETURN count(n)")
        elif table in REL_TABLES:
            rows = self._fetch(f"MATCH (s)-[r:{table}]->(t) RETURN count(r)")
        else:
            raise ValueError(f"unknown table: {table}")
        return int(rows[0][0]) if rows else 0

    def close(self) -> None:
        """Release the connection and database handles."""
        try:
            self._conn.close()
        finally:
            close_db = getattr(self._db, "close", None)
            if callable(close_db):
                close_db()
