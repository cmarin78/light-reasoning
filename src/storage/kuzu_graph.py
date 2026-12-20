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
from .graph.correlation import CorrelationGraphMixin
from .graph.episodic import EpisodicGraphMixin
from .graph.links import LinkGraphMixin
from .graph.queries import QueryGraphMixin
from .graph.concepts import ConceptGraphMixin
from .graph.curiosity import CuriosityGraphMixin
from .graph.dead_ends import DeadEndGraphMixin
from .graph.penalty import DEAD_END_GAMMA as DEAD_END_GAMMA
from .graph.procedural import ProceduralGraphMixin
from .graph.universes import UniverseGraphMixin
from .graph.user_identity import UserIdentityGraphMixin

from .graph.constants import BASE_ACTIVATION_SCORE as BASE_ACTIVATION_SCORE
from .graph.constants import FRONTIER_MIN_ACTIVATION as FRONTIER_MIN_ACTIVATION
from .graph.constants import NODE_TABLES as NODE_TABLES
from .graph.constants import REL_TABLES as REL_TABLES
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
        dead_end_class STRING,
        environment_fingerprint STRING,
        revalidated_at INT64,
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
    CorrelationGraphMixin,
    EpisodicGraphMixin,
    LinkGraphMixin,
    QueryGraphMixin,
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
        self._migrate_negative_knowledge_columns()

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

    def _migrate_negative_knowledge_columns(self) -> None:
        """Ensure the dead-end environment columns exist on an existing Concept table.

        Kùzu is schema-full, so a database created before negative knowledge
        became environment-aware needs an explicit ``ALTER TABLE`` per column,
        exactly like the bi-temporal migration above.
        """
        for col, ddl_type in (
            ("dead_end_class", "STRING DEFAULT ''"),
            ("environment_fingerprint", "STRING DEFAULT ''"),
            ("revalidated_at", "INT64 DEFAULT 0"),
        ):
            try:
                self._conn.execute(f"MATCH (n:Concept) RETURN n.{col} LIMIT 1")
            except Exception:
                try:
                    self._conn.execute(f"ALTER TABLE Concept ADD {col} {ddl_type}")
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
        """Execute a read statement serialized against write checkpoints via RLock.

        Inside a write transaction the read goes through the write connection,
        because KùzuDB only exposes uncommitted writes to the connection that
        owns the transaction.
        """
        with self._write_lock:
            connection = (
                self._conn
                if getattr(self._local, "transaction_depth", 0)
                else self._read_connection()
            )
            result = connection.execute(
                query, dict(params) if params is not None else {}
            )
            if isinstance(result, list):
                result = result[-1]
            rows: list[tuple[Any, ...]] = []
            while result.has_next():
                rows.append(tuple(result.get_next()))
            return rows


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
        concurrent writer cannot interleave statements into it. Nested calls
        join the outer transaction instead of opening a second one.
        """
        depth = getattr(self._local, "transaction_depth", 0)
        if depth:
            self._local.transaction_depth = depth + 1
            try:
                yield
            finally:
                self._local.transaction_depth = depth
            return
        with self._write_lock:
            self._conn.execute("BEGIN TRANSACTION")
            self._local.transaction_depth = 1
            try:
                yield
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:  # pragma: no cover - transaction already aborted
                    pass
                raise
            else:
                self._conn.execute("COMMIT")
            finally:
                self._local.transaction_depth = 0

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        """Open one write transaction, or join the one already active."""
        return self._transaction()

    # ------------------------------------------------------------------
    # Node upserts
    # ------------------------------------------------------------------








    # ------------------------------------------------------------------
    # Procedural heuristics (post-mortem consolidation)
    # ------------------------------------------------------------------






    # ------------------------------------------------------------------
    # Curiosity Cues
    # ------------------------------------------------------------------





    # ------------------------------------------------------------------
    # User identity & facial recognition nodes
    # ------------------------------------------------------------------




    # ------------------------------------------------------------------
    # Edge upserts
    # ------------------------------------------------------------------






    # ------------------------------------------------------------------
    # Batched write paths
    # ------------------------------------------------------------------






    # ------------------------------------------------------------------
    # Multiverse helpers (Phase 4: canonical bridging, dead ends, conflicts)
    # ------------------------------------------------------------------









    # ------------------------------------------------------------------
    # Edge maintenance (Phase 2: Hebbian decay & compaction)
    # ------------------------------------------------------------------








    # ------------------------------------------------------------------
    # Spreading activation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------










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
