"""KùzuDB-backed in-process property graph engine (Synap, Phase 1).

The engine owns the canonical relational substrate described in
``docs/architecture/01_memory_and_graph_topology.md``:

* Node tables ``Universe``, ``Concept``, ``EpisodicEvent``, ``Decision``.
* Rel tables ``CONTAINS``, ``ACTIVATES``, ``CORRELATES_WITH``, ``RESULTED_IN``.

All persistence is embedded and in-process (no sockets, no client/server
round-trip). Writes use parameterized Cypher (``$parameter`` notation) and
reads use the columnar scanner for the two-hop spreading activation walk.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import tempfile
import threading
import time
from collections import Counter
from typing import Any, Final, Iterator, Mapping, Sequence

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

#: Curiosity cue state constants
STATE_CURIOUS_PENDING: Final[str] = "PENDING"
STATE_CURIOUS_EXPLORING: Final[str] = "EXPLORING"
STATE_CURIOUS_RESOLVED: Final[str] = "RESOLVED"
STATE_CURIOUS_DISCARDED: Final[str] = "DISCARDED"

#: Penalty scalars applied when activation reaches a dampened node.
DEAD_END_GAMMA: Final[float] = 1.5
SUPERSEDED_GAMMA: Final[float] = 0.5

#: Minimum activation required for a node to keep propagating energy.
FRONTIER_MIN_ACTIVATION: Final[float] = 0.1

#: Base activation score assigned to freshly created concepts.
BASE_ACTIVATION_SCORE: Final[float] = 0.5

NODE_TABLES: Final[tuple[str, ...]] = (
    "Universe",
    "Concept",
    "EpisodicEvent",
    "Decision",
    "TaskPattern",
    "Recipe",
    "ProceduralHeuristic",
    "CuriosityCue",
    "UserIdentity",
)
REL_TABLES: Final[tuple[str, ...]] = (
    "CONTAINS",
    "ACTIVATES",
    "CORRELATES_WITH",
    "RESULTED_IN",
    "RESOLVED_BY",
    "OPERATES_ON",
    "GROUNDED_BY",
    "RECOGNIZED_IN",
)

#: Internal scratch tables used by the bulk write paths. They are created once
#: and reused: KùzuDB's DDL takes a catalog lock, so creating and dropping a
#: staging table per batch would serialise the background workers.
_STAGE_TABLES: Final[dict[str, str]] = {
    "__synap_stage_weight": (
        "id STRING, src STRING, tgt STRING, weight DOUBLE, "
        "decay_lambda DOUBLE, last_co_activation INT64, PRIMARY KEY (id)"
    ),
    "__synap_stage_prune": "id STRING, src STRING, tgt STRING, PRIMARY KEY (id)",
    "__synap_stage_contains": (
        "id STRING, universe_id STRING, node_id STRING, PRIMARY KEY (id)"
    ),
}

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
        valid_from INT64,
        valid_until INT64,
        recorded_at INT64,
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
        valid_from INT64,
        valid_until INT64,
        recorded_at INT64,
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
        FROM Universe TO Concept,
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
    """
    CREATE REL TABLE IF NOT EXISTS SUPERSEDES (
        FROM Decision TO Decision,
        impact_score DOUBLE,
        resolved_at INT64
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS TaskPattern (
        id STRING,
        name STRING,
        signature STRING,
        domain STRING,
        created_at INT64,
        success_count INT32,
        failure_count INT32,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Recipe (
        id STRING,
        name STRING,
        tool_sequence STRING,
        guidelines STRING,
        state STRING,
        reward_weight DOUBLE,
        penalty_weight DOUBLE,
        last_used INT64,
        execution_count INT32,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS RESOLVED_BY (
        FROM TaskPattern TO Recipe,
        weight DOUBLE,
        last_reinforced INT64,
        success_rate DOUBLE
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS ProceduralHeuristic (
        id STRING,
        trigger STRING,
        lesson STRING,
        avoid STRING,
        action STRING,
        confidence DOUBLE,
        universe_id STRING,
        source STRING,
        created_at INT64,
        usage_count INT32,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS OPERATES_ON (
        FROM Recipe TO Concept,
        relevance DOUBLE
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS CuriosityCue (
        id STRING,
        topic STRING,
        domain STRING,
        rationale STRING,
        priority DOUBLE,
        state STRING,
        source_universe STRING,
        created_at INT64,
        resolved_at INT64,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS GROUNDED_BY (
        FROM Concept TO CuriosityCue,
        relevance DOUBLE
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS UserIdentity (
        id STRING,
        name STRING,
        first_seen INT64,
        last_seen INT64,
        interaction_count INT64,
        metadata STRING,
        PRIMARY KEY (id)
    )
    """,
    """
    CREATE REL TABLE IF NOT EXISTS RECOGNIZED_IN (
        FROM UserIdentity TO Universe,
        timestamp INT64
    )
    """,
)


class KuzuGraphEngine:
    """Embedded KùzuDB graph engine with buffered, batched write paths.

    The engine runs entirely inside the host process, so the only cost of a
    query is the query itself.

    Threading model: KùzuDB allows a single write transaction at a time, so
    writes are funnelled through one connection guarded by a re-entrant lock,
    while each reading thread gets its own connection. Reads still take the
    same lock, so they never observe a half-applied transaction; the price is
    that read and write phases are serialized instead of overlapped.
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

        directory = os.path.dirname(os.path.abspath(db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)

        buffer_pool_size = buffer_pool_gb * _BYTES_PER_GB
        self._db = self._create_database(db_path, buffer_pool_size, num_threads)
        self._write_lock = threading.RLock()
        self._connection_lock = threading.Lock()
        self._read_connections: list[Any] = []
        self._local = threading.local()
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
        for table, columns in _STAGE_TABLES.items():
            self._conn.execute(
                f"CREATE NODE TABLE IF NOT EXISTS {table} ({columns})"
            )
        self._migrate_activates_pairs()
        self._migrate_bitemporal_columns()

    def _migrate_bitemporal_columns(self) -> None:
        """Ensure bi-temporal columns exist on existing Concept and Decision tables."""
        for table in ("Concept", "Decision"):
            for col in ("valid_from", "valid_until", "recorded_at"):
                try:
                    self._conn.execute(f"MATCH (n:{table}) RETURN n.{col} LIMIT 1")
                except Exception:
                    try:
                        self._conn.execute(f"ALTER TABLE {table} ADD {col} INT64 DEFAULT 0")
                    except Exception:
                        pass

    def _migrate_activates_pairs(self) -> None:
        """Add the ``Universe -> Concept`` pair to an existing ACTIVATES table.

        The cross-session multiverse (architecture doc 03, section 3.1) links a
        universe to the canonical concepts it activates. KùzuDB cannot add a
        FROM/TO pair to an existing rel table, so the table is rebuilt and the
        existing edges are copied over.
        """
        try:
            self._conn.execute(
                "MATCH (u:Universe)-[r:ACTIVATES]->(c:Concept) RETURN count(r)"
            )
            return
        except Exception:
            pass

        edges: list[tuple[str, str, str, float, int, int]] = []
        for source_table in ("EpisodicEvent", "Decision"):
            for row in self._fetch(
                f"""
                MATCH (s:{source_table})-[r:ACTIVATES]->(t:Concept)
                RETURN s.id, t.id,
                       coalesce(r.weight, 0.5),
                       coalesce(r.last_reinforced, 0),
                       coalesce(r.co_occurrences, 1)
                """
            ):
                edges.append(
                    (
                        source_table,
                        str(row[0]),
                        str(row[1]),
                        float(row[2]),
                        int(row[3]),
                        int(row[4]),
                    )
                )

        self._conn.execute("ALTER TABLE ACTIVATES RENAME TO __agy_activates_old")
        self._conn.execute(
            """
            CREATE REL TABLE ACTIVATES (
                FROM EpisodicEvent TO Concept,
                FROM Decision TO Concept,
                FROM Universe TO Concept,
                weight DOUBLE,
                last_reinforced INT64,
                co_occurrences INT32
            )
            """
        )
        for source_table, source_id, target_id, weight, reinforced, occurrences in edges:
            self._conn.execute(
                f"""
                MATCH (s:{source_table} {{id: $source_id}}), (t:Concept {{id: $target_id}})
                MERGE (s)-[r:ACTIVATES]->(t)
                ON CREATE SET r.weight = $weight,
                                r.last_reinforced = $reinforced,
                                r.co_occurrences = $occurrences
                """,
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "weight": weight,
                    "reinforced": reinforced,
                    "occurrences": occurrences,
                },
            )
        self._conn.execute("DROP TABLE __agy_activates_old")

    # ------------------------------------------------------------------
    # Low level helpers
    # ------------------------------------------------------------------
    def _execute(self, query: str, params: Mapping[str, Any] | None = None) -> None:
        """Execute a write statement under the engine write lock."""
        with self._write_lock:
            self._conn.execute(query, dict(params) if params is not None else {})

    def _fetch(self, query: str, params: Mapping[str, Any] | None = None) -> list[tuple[Any, ...]]:
        """Execute a read statement serialized against write checkpoints via RLock."""
        with self._write_lock:
            result = self._read_connection().execute(
                query, dict(params) if params is not None else {}
            )
            if isinstance(result, list):
                result = result[-1]
            rows: list[tuple[Any, ...]] = []
            while result.has_next():
                rows.append(tuple(result.get_next()))
            return rows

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

    def _read_connection(self) -> Any:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = kuzu.Connection(self._db)
            self._local.connection = connection
            with self._connection_lock:
                self._read_connections.append(connection)
        return connection

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[None]:
        """Run a block inside a single write transaction.

        The engine write lock is held for the whole transaction so that a
        concurrent writer cannot interleave statements into it.
        """
        with self._write_lock:
            self._conn.execute("BEGIN TRANSACTION")
            try:
                yield
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:  # pragma: no cover - transaction already aborted
                    pass
                raise
            self._conn.execute("COMMIT")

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
        valid_from: int | None = None,
        valid_until: int = 0,
        recorded_at: int | None = None,
    ) -> None:
        """Create or update a discrete architectural / operational decision node with bi-temporal validity."""
        now = self._now_ms()
        vf = now if valid_from is None else int(valid_from)
        rec = now if recorded_at is None else int(recorded_at)
        vu = int(valid_until)
        self._execute(
            """
            MERGE (d:Decision {id: $decision_id})
            ON CREATE SET
                d.universe_id = $universe_id,
                d.summary = $summary,
                d.rationale = $rationale,
                d.state = $state,
                d.confidence = $confidence,
                d.timestamp = $timestamp,
                d.valid_from = $valid_from,
                d.valid_until = $valid_until,
                d.recorded_at = $recorded_at
            ON MATCH SET
                d.universe_id = $universe_id,
                d.summary = $summary,
                d.rationale = $rationale,
                d.state = $state,
                d.confidence = $confidence,
                d.timestamp = $timestamp,
                d.valid_from = CASE WHEN $valid_from <> 0 THEN $valid_from ELSE d.valid_from END,
                d.valid_until = CASE WHEN $valid_until <> 0 THEN $valid_until ELSE d.valid_until END,
                d.recorded_at = $recorded_at
            """,
            {
                "decision_id": decision_id,
                "universe_id": universe_id,
                "summary": summary,
                "rationale": rationale,
                "state": state,
                "confidence": float(confidence),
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

    def invalidate_decision(
        self,
        decision_id: str,
        at_timestamp: int | None = None,
        new_state: str = "SUPERSEDED",
        recorded_at: int | None = None,
    ) -> None:
        """Invalidate a decision bi-temporally by bounding its valid_until window."""
        ts = self._now_ms() if at_timestamp is None else int(at_timestamp)
        rec = self._now_ms() if recorded_at is None else int(recorded_at)
        self._execute(
            """
            MATCH (d:Decision {id: $decision_id})
            SET d.state = $state,
                d.valid_until = $valid_until,
                d.recorded_at = $recorded_at
            """,
            {
                "decision_id": decision_id,
                "state": new_state,
                "valid_until": ts,
                "recorded_at": rec,
            },
        )

    def upsert_task_pattern(
        self,
        pattern_id: str,
        name: str,
        signature: str,
        domain: str = "general",
        success_count: int = 0,
        failure_count: int = 0,
    ) -> None:
        """Create or update a procedural task pattern node."""
        self._execute(
            """
            MERGE (p:TaskPattern {id: $pattern_id})
            ON CREATE SET
                p.name = $name,
                p.signature = $signature,
                p.domain = $domain,
                p.created_at = $timestamp,
                p.success_count = $success_count,
                p.failure_count = $failure_count
            ON MATCH SET
                p.name = $name,
                p.signature = $signature,
                p.domain = $domain,
                p.success_count = $success_count,
                p.failure_count = $failure_count
            """,
            {
                "pattern_id": pattern_id,
                "name": name,
                "signature": signature,
                "domain": domain,
                "success_count": int(success_count),
                "failure_count": int(failure_count),
                "timestamp": self._now_ms(),
            },
        )

    def upsert_recipe(
        self,
        recipe_id: str,
        name: str,
        tool_sequence: list[str] | str,
        guidelines: str,
        state: str = STATE_VALIDATED,
        reward_weight: float = 1.0,
        penalty_weight: float = 0.0,
        execution_count: int = 0,
    ) -> None:
        """Create or update an operational recipe/heuristic node."""
        seq_str = (
            json.dumps(tool_sequence)
            if isinstance(tool_sequence, list)
            else str(tool_sequence)
        )
        self._execute(
            """
            MERGE (r:Recipe {id: $recipe_id})
            ON CREATE SET
                r.name = $name,
                r.tool_sequence = $tool_sequence,
                r.guidelines = $guidelines,
                r.state = $state,
                r.reward_weight = $reward_weight,
                r.penalty_weight = $penalty_weight,
                r.last_used = $timestamp,
                r.execution_count = $execution_count
            ON MATCH SET
                r.name = $name,
                r.tool_sequence = $tool_sequence,
                r.guidelines = $guidelines,
                r.state = $state,
                r.reward_weight = $reward_weight,
                r.penalty_weight = $penalty_weight,
                r.last_used = $timestamp,
                r.execution_count = $execution_count
            """,
            {
                "recipe_id": recipe_id,
                "name": name,
                "tool_sequence": seq_str,
                "guidelines": guidelines,
                "state": state,
                "reward_weight": float(reward_weight),
                "penalty_weight": float(penalty_weight),
                "execution_count": int(execution_count),
                "timestamp": self._now_ms(),
            },
        )

    # ------------------------------------------------------------------
    # Procedural heuristics (post-mortem consolidation)
    # ------------------------------------------------------------------
    def upsert_procedural_heuristic(
        self,
        heuristic_id: str,
        trigger: str,
        lesson: str,
        avoid: str,
        action: str,
        confidence: float = 0.5,
        universe_id: str = "",
        source: str = "post-mortem",
    ) -> None:
        """Create or update a consolidated heuristic.

        The heuristic is the procedural counterpart of the declarative facts:
        it records *when* a situation appeared, *what* was learned, *what*
        must be avoided and *what* to do instead.
        """
        self._execute(
            """
            MERGE (h:ProceduralHeuristic {id: $heuristic_id})
            ON CREATE SET
                h.trigger = $trigger,
                h.lesson = $lesson,
                h.avoid = $avoid,
                h.action = $action,
                h.confidence = $confidence,
                h.universe_id = $universe_id,
                h.source = $source,
                h.created_at = $timestamp,
                h.usage_count = 0
            ON MATCH SET
                h.trigger = $trigger,
                h.lesson = $lesson,
                h.avoid = $avoid,
                h.action = $action,
                h.confidence = $confidence,
                h.universe_id = $universe_id,
                h.source = $source
            """,
            {
                "heuristic_id": heuristic_id,
                "trigger": trigger,
                "lesson": lesson,
                "avoid": avoid,
                "action": action,
                "confidence": float(confidence),
                "universe_id": universe_id,
                "source": source,
                "timestamp": self._now_ms(),
            },
        )

    def fetch_procedural_heuristics(
        self,
        universe_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return the consolidated heuristics, optionally scoped to a universe."""
        if universe_id:
            rows = self._fetch(
                """
                MATCH (h:ProceduralHeuristic)
                WHERE h.universe_id = $universe_id
                RETURN h.id, h.trigger, h.lesson, h.avoid, h.action,
                       h.confidence, h.universe_id, h.source, h.created_at,
                       h.usage_count
                LIMIT $limit
                """,
                {"universe_id": universe_id, "limit": int(limit)},
            )
        else:
            rows = self._fetch(
                """
                MATCH (h:ProceduralHeuristic)
                RETURN h.id, h.trigger, h.lesson, h.avoid, h.action,
                       h.confidence, h.universe_id, h.source, h.created_at,
                       h.usage_count
                LIMIT $limit
                """,
                {"limit": int(limit)},
            )
        return [
            {
                "id": str(row[0]),
                "trigger": str(row[1]),
                "lesson": str(row[2]),
                "avoid": str(row[3]),
                "action": str(row[4]),
                "confidence": float(row[5] or 0.0),
                "universe_id": str(row[6]),
                "source": str(row[7]),
                "created_at": int(row[8] or 0),
                "usage_count": int(row[9] or 0),
            }
            for row in rows
        ]

    def get_procedural_heuristic(self, heuristic_id: str) -> dict[str, Any] | None:
        """Return a consolidated heuristic by id (``None`` when unknown)."""
        rows = self._fetch(
            """
            MATCH (h:ProceduralHeuristic {id: $heuristic_id})
            RETURN h.id, h.trigger, h.lesson, h.avoid, h.action,
                   h.confidence, h.universe_id, h.source, h.created_at,
                   h.usage_count
            """,
            {"heuristic_id": heuristic_id},
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "id": str(row[0]),
            "trigger": str(row[1]),
            "lesson": str(row[2]),
            "avoid": str(row[3]),
            "action": str(row[4]),
            "confidence": float(row[5] or 0.0),
            "universe_id": str(row[6]),
            "source": str(row[7]),
            "created_at": int(row[8] or 0),
            "usage_count": int(row[9] or 0),
        }

    def mark_procedural_heuristic_used(self, heuristic_id: str) -> None:
        """Record that a consolidated heuristic was injected into a turn."""
        self._execute(
            """
            MATCH (h:ProceduralHeuristic {id: $heuristic_id})
            SET h.usage_count = h.usage_count + 1
            """,
            {"heuristic_id": heuristic_id},
        )

    def delete_procedural_heuristic(self, heuristic_id: str) -> bool:
        """Delete a consolidated heuristic from KùzuDB by its exact ID."""
        clean = str(heuristic_id).strip()
        if not clean:
            return False
        existing = self.get_procedural_heuristic(clean)
        if existing is None:
            return False
        self._execute(
            """
            MATCH (h:ProceduralHeuristic {id: $heuristic_id})
            DELETE h
            """,
            {"heuristic_id": clean},
        )
        return True

    def purge_procedural_heuristics(self, query: str) -> int:
        """Delete heuristics matching ID, trigger, lesson, or avoid text."""
        clean = str(query).strip().lower()
        if not clean:
            return 0
        if self.delete_procedural_heuristic(query.strip()):
            return 1
        all_heuristics = self.fetch_procedural_heuristics(limit=1000)
        to_delete = [
            h["id"]
            for h in all_heuristics
            if clean in str(h.get("id", "")).lower()
            or clean in str(h.get("trigger", "")).lower()
            or clean in str(h.get("lesson", "")).lower()
            or clean in str(h.get("avoid", "").lower())
            or clean in str(h.get("action", "").lower())
        ]
        for hid in to_delete:
            self.delete_procedural_heuristic(hid)
        return len(to_delete)

    # ------------------------------------------------------------------
    # Curiosity Cues
    # ------------------------------------------------------------------
    def upsert_curiosity_cue(
        self,
        cue_id: str,
        topic: str,
        domain: str = "general",
        rationale: str = "",
        priority: float = 0.5,
        state: str = STATE_CURIOUS_PENDING,
        source_universe: str = "univ-default",
        created_at: int | None = None,
        resolved_at: int | None = None,
    ) -> None:
        """Upsert a curiosity cue node."""
        clean_id = str(cue_id).strip()
        ts = created_at if created_at is not None else self._now_ms()
        res_ts = resolved_at if resolved_at is not None else 0
        self._execute(
            """
            MERGE (c:CuriosityCue {id: $cue_id})
            ON CREATE SET
                c.topic = $topic,
                c.domain = $domain,
                c.rationale = $rationale,
                c.priority = $priority,
                c.state = $state,
                c.source_universe = $source_universe,
                c.created_at = $created_at,
                c.resolved_at = $resolved_at
            ON MATCH SET
                c.topic = $topic,
                c.domain = $domain,
                c.rationale = $rationale,
                c.priority = $priority,
                c.state = $state,
                c.source_universe = $source_universe,
                c.resolved_at = $resolved_at
            """,
            {
                "cue_id": clean_id,
                "topic": topic.strip(),
                "domain": domain.strip(),
                "rationale": rationale.strip(),
                "priority": float(priority),
                "state": state,
                "source_universe": source_universe,
                "created_at": ts,
                "resolved_at": res_ts,
            },
        )

    def get_curiosity_cue(self, cue_id: str) -> dict[str, Any] | None:
        """Return a curiosity cue by its exact ID."""
        rows = self._fetch(
            """
            MATCH (c:CuriosityCue {id: $cue_id})
            RETURN c.id, c.topic, c.domain, c.rationale, c.priority, c.state, c.source_universe, c.created_at, c.resolved_at
            """,
            {"cue_id": cue_id.strip()},
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "id": str(row[0]),
            "topic": str(row[1]),
            "domain": str(row[2]),
            "rationale": str(row[3]),
            "priority": float(row[4] or 0.0),
            "state": str(row[5]),
            "source_universe": str(row[6]),
            "created_at": int(row[7] or 0),
            "resolved_at": int(row[8] or 0),
        }

    def fetch_curiosity_cues(
        self,
        state: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch curiosity cues, optionally filtered by state."""
        if state:
            rows = self._fetch(
                """
                MATCH (c:CuriosityCue)
                WHERE c.state = $state
                RETURN c.id, c.topic, c.domain, c.rationale, c.priority, c.state, c.source_universe, c.created_at, c.resolved_at
                ORDER BY c.priority DESC, c.created_at DESC
                LIMIT $limit
                """,
                {"state": state, "limit": limit},
            )
        else:
            rows = self._fetch(
                """
                MATCH (c:CuriosityCue)
                RETURN c.id, c.topic, c.domain, c.rationale, c.priority, c.state, c.source_universe, c.created_at, c.resolved_at
                ORDER BY c.priority DESC, c.created_at DESC
                LIMIT $limit
                """,
                {"limit": limit},
            )
        return [
            {
                "id": str(r[0]),
                "topic": str(r[1]),
                "domain": str(r[2]),
                "rationale": str(r[3]),
                "priority": float(r[4] or 0.0),
                "state": str(r[5]),
                "source_universe": str(r[6]),
                "created_at": int(r[7] or 0),
                "resolved_at": int(r[8] or 0),
            }
            for r in rows
        ]

    def resolve_curiosity_cue(self, cue_id: str, state: str = STATE_CURIOUS_RESOLVED) -> bool:
        """Mark a curiosity cue as resolved or discarded."""
        clean = cue_id.strip()
        existing = self.get_curiosity_cue(clean)
        if existing is None:
            return False
        self._execute(
            """
            MATCH (c:CuriosityCue {id: $cue_id})
            SET c.state = $state, c.resolved_at = $now
            """,
            {"cue_id": clean, "state": state, "now": self._now_ms()},
        )
        return True

    def link_grounded_by(self, concept_id: str, cue_id: str, relevance: float = 1.0) -> None:
        """Link a declarative Concept to the CuriosityCue that motivated its discovery."""
        self._execute(
            """
            MATCH (c:Concept {id: $concept_id}), (q:CuriosityCue {id: $cue_id})
            MERGE (c)-[r:GROUNDED_BY]->(q)
            ON CREATE SET r.relevance = $relevance
            ON MATCH SET r.relevance = $relevance
            """,
            {"concept_id": concept_id, "cue_id": cue_id, "relevance": float(relevance)},
        )

    # ------------------------------------------------------------------
    # User identity & facial recognition nodes
    # ------------------------------------------------------------------
    def upsert_user_identity(
        self,
        user_id: str,
        name: str,
        metadata: dict[str, Any] | None = None,
        timestamp: int | None = None,
    ) -> None:
        """Insert or update a recognized user identity node."""
        clean_id = user_id.strip()
        ts = timestamp if timestamp is not None else self._now_ms()
        meta_str = json.dumps(metadata or {}, ensure_ascii=False)
        self._execute(
            """
            MERGE (u:UserIdentity {id: $user_id})
            ON CREATE SET
                u.name = $name,
                u.first_seen = $ts,
                u.last_seen = $ts,
                u.interaction_count = 1,
                u.metadata = $metadata
            ON MATCH SET
                u.name = $name,
                u.last_seen = $ts,
                u.interaction_count = u.interaction_count + 1,
                u.metadata = $metadata
            """,
            {
                "user_id": clean_id,
                "name": name.strip(),
                "ts": ts,
                "metadata": meta_str,
            },
        )

    def get_user_identity(self, user_id: str) -> dict[str, Any] | None:
        """Return a user identity by user_id."""
        rows = self._fetch(
            """
            MATCH (u:UserIdentity {id: $user_id})
            RETURN u.id, u.name, u.first_seen, u.last_seen, u.interaction_count, u.metadata
            """,
            {"user_id": user_id.strip()},
        )
        if not rows:
            return None
        row = rows[0]
        try:
            meta = json.loads(row[5]) if row[5] else {}
        except Exception:
            meta = {}
        return {
            "id": row[0],
            "name": row[1],
            "first_seen": row[2],
            "last_seen": row[3],
            "interaction_count": row[4],
            "metadata": meta,
        }

    def record_user_recognition(
        self,
        user_id: str,
        universe_id: str = "univ-default",
        timestamp: int | None = None,
    ) -> None:
        """Record that a user was recognized within an active universe session."""
        ts = timestamp if timestamp is not None else self._now_ms()
        self._execute(
            """
            MATCH (u:UserIdentity {id: $user_id}), (univ:Universe {id: $universe_id})
            MERGE (u)-[r:RECOGNIZED_IN]->(univ)
            ON CREATE SET r.timestamp = $ts
            ON MATCH SET r.timestamp = $ts
            """,
            {
                "user_id": user_id.strip(),
                "universe_id": universe_id.strip(),
                "ts": ts,
            },
        )

    def list_user_identities(self, limit: int = 50) -> list[dict[str, Any]]:
        """List all registered user identities ordered by last_seen descending."""
        rows = self._fetch(
            """
            MATCH (u:UserIdentity)
            RETURN u.id, u.name, u.first_seen, u.last_seen, u.interaction_count, u.metadata
            ORDER BY u.last_seen DESC
            LIMIT $limit
            """,
            {"limit": limit},
        )
        results = []
        for row in rows:
            try:
                meta = json.loads(row[5]) if row[5] else {}
            except Exception:
                meta = {}
            results.append({
                "id": row[0],
                "name": row[1],
                "first_seen": row[2],
                "last_seen": row[3],
                "interaction_count": row[4],
                "metadata": meta,
            })
        return results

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

    def link_resolved_by(
        self,
        pattern_id: str,
        recipe_id: str,
        weight: float = 1.0,
        success_rate: float = 1.0,
    ) -> None:
        """Link a task pattern to an implementing recipe."""
        self._execute(
            """
            MATCH (p:TaskPattern {id: $pattern_id}), (r:Recipe {id: $recipe_id})
            MERGE (p)-[rel:RESOLVED_BY]->(r)
            ON CREATE SET
                rel.weight = $weight,
                rel.last_reinforced = $timestamp,
                rel.success_rate = $success_rate
            ON MATCH SET
                rel.weight = $weight,
                rel.last_reinforced = $timestamp,
                rel.success_rate = $success_rate
            """,
            {
                "pattern_id": pattern_id,
                "recipe_id": recipe_id,
                "weight": float(weight),
                "success_rate": float(success_rate),
                "timestamp": self._now_ms(),
            },
        )

    def link_operates_on(
        self,
        recipe_id: str,
        concept_id: str,
        relevance: float = 1.0,
    ) -> None:
        """Link a procedural recipe to a declarative concept it acts upon."""
        self._execute(
            """
            MATCH (r:Recipe {id: $recipe_id}), (c:Concept {id: $concept_id})
            MERGE (r)-[rel:OPERATES_ON]->(c)
            ON CREATE SET rel.relevance = $relevance
            ON MATCH SET rel.relevance = $relevance
            """,
            {
                "recipe_id": recipe_id,
                "concept_id": concept_id,
                "relevance": float(relevance),
            },
        )

    # ------------------------------------------------------------------
    # Batched write paths
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Multiverse helpers (Phase 4: canonical bridging, dead ends, conflicts)
    # ------------------------------------------------------------------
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

    def link_supersedes(
        self,
        winning_decision_id: str,
        losing_decision_id: str,
        impact_score: float = 1.0,
    ) -> None:
        """Draw the causal invalidation edge between two decisions."""
        self._execute(
            """
            MATCH (w:Decision {id: $winning_id}), (l:Decision {id: $losing_id})
            MERGE (w)-[r:SUPERSEDES]->(l)
            ON CREATE SET r.impact_score = $impact_score,
                            r.resolved_at = $timestamp
            ON MATCH SET r.impact_score = $impact_score,
                            r.resolved_at = $timestamp
            """,
            {
                "winning_id": winning_decision_id,
                "losing_id": losing_decision_id,
                "impact_score": float(impact_score),
                "timestamp": self._now_ms(),
            },
        )

    def fetch_decisions(self, universe_id: str) -> list[dict[str, Any]]:
        """Return the decisions recorded in a universe."""
        rows = self._fetch(
            """
            MATCH (d:Decision)
            WHERE d.universe_id = $universe_id
            RETURN d.id, d.summary, d.rationale, d.state,
                   coalesce(d.confidence, 0.0), d.timestamp,
                   coalesce(d.valid_from, 0), coalesce(d.valid_until, 0), coalesce(d.recorded_at, 0)
            """,
            {"universe_id": universe_id},
        )
        return [
            {
                "id": str(row[0]),
                "summary": str(row[1]),
                "rationale": str(row[2]),
                "state": str(row[3]),
                "confidence": float(row[4]),
                "timestamp": int(row[5]) if row[5] is not None else 0,
                "valid_from": int(row[6]) if row[6] is not None else 0,
                "valid_until": int(row[7]) if row[7] is not None else 0,
                "recorded_at": int(row[8]) if row[8] is not None else 0,
            }
            for row in rows
        ]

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
        The concepts activated by the branch survive: they belong to the
        global ontology, not to the branch.

        Returns ``True`` when the universe existed and was deleted.
        """
        if self.fetch_universe_metadata(universe_id) is None:
            return False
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
            MATCH (e:EpisodicEvent)
            WHERE e.universe_id = $universe_id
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

    # ------------------------------------------------------------------
    # Edge maintenance (Phase 2: Hebbian decay & compaction)
    # ------------------------------------------------------------------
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
                    "id": node_id,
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

    def get_task_pattern(self, pattern_id: str) -> dict[str, Any] | None:
        """Return a single TaskPattern node, or None when absent."""
        rows = self._fetch(
            """
            MATCH (p:TaskPattern {id: $id})
            RETURN p.id, p.name, p.signature, p.domain, p.created_at,
                   coalesce(p.success_count, 0), coalesce(p.failure_count, 0)
            """,
            {"id": pattern_id},
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "id": str(row[0]),
            "name": str(row[1]),
            "signature": str(row[2]),
            "domain": str(row[3]),
            "created_at": int(row[4]),
            "success_count": int(row[5]),
            "failure_count": int(row[6]),
        }

    def get_recipe(self, recipe_id: str) -> dict[str, Any] | None:
        """Return a single Recipe node, or None when absent."""
        rows = self._fetch(
            """
            MATCH (r:Recipe {id: $id})
            RETURN r.id, r.name, r.tool_sequence, r.guidelines, r.state,
                   coalesce(r.reward_weight, 1.0), coalesce(r.penalty_weight, 0.0),
                   coalesce(r.last_used, 0), coalesce(r.execution_count, 0)
            """,
            {"id": recipe_id},
        )
        if not rows:
            return None
        row = rows[0]
        tools: list[str] = []
        try:
            tools = json.loads(str(row[2]))
        except Exception:
            tools = [str(row[2])] if str(row[2]) else []
        return {
            "id": str(row[0]),
            "name": str(row[1]),
            "tool_sequence": tools,
            "guidelines": str(row[3]),
            "state": str(row[4]),
            "reward_weight": float(row[5]),
            "penalty_weight": float(row[6]),
            "last_used": int(row[7]),
            "execution_count": int(row[8]),
        }

    def get_recipes_for_pattern(self, pattern_id: str) -> list[dict[str, Any]]:
        """Fetch all recipes linked to a task pattern ordered by net weight."""
        rows = self._fetch(
            """
            MATCH (p:TaskPattern {id: $pattern_id})-[rel:RESOLVED_BY]->(r:Recipe)
            RETURN r.id, r.name, r.tool_sequence, r.guidelines, r.state,
                   coalesce(r.reward_weight, 1.0), coalesce(r.penalty_weight, 0.0),
                   coalesce(rel.weight, 1.0)
            ORDER BY (coalesce(r.reward_weight, 1.0) - coalesce(r.penalty_weight, 0.0)) DESC
            """,
            {"pattern_id": pattern_id},
        )
        results: list[dict[str, Any]] = []
        for row in rows:
            tools: list[str] = []
            try:
                tools = json.loads(str(row[2]))
            except Exception:
                tools = [str(row[2])] if str(row[2]) else []
            results.append({
                "id": str(row[0]),
                "name": str(row[1]),
                "tool_sequence": tools,
                "guidelines": str(row[3]),
                "state": str(row[4]),
                "reward_weight": float(row[5]),
                "penalty_weight": float(row[6]),
                "rel_weight": float(row[7]),
            })
        return results

    def get_all_procedural_recipes(self) -> list[dict[str, Any]]:
        """Return all recipes across the procedural memory graph."""
        rows = self._fetch(
            """
            MATCH (r:Recipe)
            RETURN r.id, r.name, r.tool_sequence, r.guidelines, r.state,
                   coalesce(r.reward_weight, 1.0), coalesce(r.penalty_weight, 0.0),
                   coalesce(r.execution_count, 0)
            ORDER BY (coalesce(r.reward_weight, 1.0) - coalesce(r.penalty_weight, 0.0)) DESC
            """
        )
        results: list[dict[str, Any]] = []
        for row in rows:
            tools: list[str] = []
            try:
                tools = json.loads(str(row[2]))
            except Exception:
                tools = [str(row[2])] if str(row[2]) else []
            results.append({
                "id": str(row[0]),
                "name": str(row[1]),
                "tool_sequence": tools,
                "guidelines": str(row[3]),
                "state": str(row[4]),
                "reward_weight": float(row[5]),
                "penalty_weight": float(row[6]),
                "execution_count": int(row[7]),
            })
        return results

    def reinforce_recipe(
        self,
        recipe_id: str,
        success: bool,
        reward_delta: float = 0.2,
        penalty_delta: float = 0.5,
    ) -> None:
        """Reinforce or penalize a recipe based on outcome."""
        rec = self.get_recipe(recipe_id)
        if not rec:
            return
        reward = rec["reward_weight"]
        penalty = rec["penalty_weight"]
        count = rec["execution_count"] + 1
        state = rec["state"]

        if success:
            reward += reward_delta
            if state == STATE_FAILED_DEAD_END and reward > penalty * 1.5:
                state = STATE_VALIDATED
        else:
            penalty += penalty_delta
            if penalty >= 2.0 and penalty > reward * 1.5:
                state = STATE_FAILED_DEAD_END

        self._execute(
            """
            MATCH (r:Recipe {id: $recipe_id})
            SET r.reward_weight = $reward,
                r.penalty_weight = $penalty,
                r.execution_count = $count,
                r.state = $state,
                r.last_used = $timestamp
            """,
            {
                "recipe_id": recipe_id,
                "reward": float(reward),
                "penalty": float(penalty),
                "count": int(count),
                "state": state,
                "timestamp": self._now_ms(),
            },
        )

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

    def close(self) -> None:
        """Release the connection and database handles."""
        with self._connection_lock:
            read_connections = list(self._read_connections)
            self._read_connections.clear()
        for connection in read_connections:
            try:
                connection.close()
            except Exception:  # pragma: no cover - best effort cleanup
                pass
        try:
            self._conn.close()
        finally:
            close_db = getattr(self._db, "close", None)
            if callable(close_db):
                close_db()
