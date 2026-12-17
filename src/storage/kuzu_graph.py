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

from .graph.activation import ActivationGraphMixin
from .graph.concepts import ConceptGraphMixin
from .graph.curiosity import CuriosityGraphMixin
from .graph.dead_ends import DeadEndGraphMixin
from .graph.procedural import ProceduralGraphMixin
from .graph.universes import UniverseGraphMixin
from .graph.user_identity import UserIdentityGraphMixin

from .graph.constants import BASE_ACTIVATION_SCORE as BASE_ACTIVATION_SCORE
from .graph.constants import DEAD_END_GAMMA as DEAD_END_GAMMA
from .graph.constants import FRONTIER_MIN_ACTIVATION as FRONTIER_MIN_ACTIVATION
from .graph.constants import STATE_HYPOTHESIS as STATE_HYPOTHESIS
from .graph.constants import STATE_ACTIVE as STATE_ACTIVE
from .graph.constants import STATE_VALIDATED as STATE_VALIDATED
from .graph.constants import STATE_FAILED_DEAD_END as STATE_FAILED_DEAD_END
from .graph.constants import STATE_SUPERSEDED as STATE_SUPERSEDED
from .graph.constants import SUPERSEDED_GAMMA as SUPERSEDED_GAMMA
from .graph.constants import STATE_CURIOUS_PENDING as STATE_CURIOUS_PENDING
from .graph.constants import STATE_CURIOUS_EXPLORING as STATE_CURIOUS_EXPLORING
from .graph.constants import STATE_CURIOUS_RESOLVED as STATE_CURIOUS_RESOLVED
from .graph.constants import STATE_CURIOUS_DISCARDED as STATE_CURIOUS_DISCARDED

__all__ = ["KuzuGraphEngine", "NODE_TABLES", "REL_TABLES"]

_BYTES_PER_GB: Final[int] = 1024 * 1024 * 1024
_DEFAULT_BUFFER_POOL_GB: Final[int] = 32
_DEFAULT_NUM_THREADS: Final[int] = 16

#: Node state constants (see architecture doc, section 3).

#: Curiosity cue state constants

#: Penalty scalars applied when activation reaches a dampened node.

#: Minimum activation required for a node to keep propagating energy.

#: Base activation score assigned to freshly created concepts.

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


class KuzuGraphEngine(
    ActivationGraphMixin,
    ConceptGraphMixin,
    CuriosityGraphMixin,
    UserIdentityGraphMixin,
    ProceduralGraphMixin,
    DeadEndGraphMixin,
    UniverseGraphMixin,
):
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


    # ------------------------------------------------------------------
    # Procedural heuristics (post-mortem consolidation)
    # ------------------------------------------------------------------






    # ------------------------------------------------------------------
    # Curiosity Cues
    # ------------------------------------------------------------------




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




    # ------------------------------------------------------------------
    # Edge upserts
    # ------------------------------------------------------------------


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






    # ------------------------------------------------------------------
    # Multiverse helpers (Phase 4: canonical bridging, dead ends, conflicts)
    # ------------------------------------------------------------------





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






    # ------------------------------------------------------------------
    # Spreading activation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------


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
