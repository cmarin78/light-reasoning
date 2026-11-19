"""Append-only episodic write-ahead log (Synap, Phase 1).

Raw conversational turns are stored verbatim in an embedded DuckDB database.
The graph layer only keeps a pointer (``raw_storage_ref``) plus a content hash
on the corresponding ``EpisodicEvent`` node, so the lossless transcript never
gets duplicated into the graph.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Any, Final, Sequence

import duckdb

__all__ = ["EpisodicWAL", "EVENTS_SCHEMA"]

#: Schema for the append-only event log.
EVENTS_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS events (
    id VARCHAR PRIMARY KEY,
    universe_id VARCHAR,
    turn_index INTEGER,
    role VARCHAR,
    content TEXT,
    timestamp BIGINT
)
"""


class EpisodicWAL:
    """Embedded DuckDB-backed append-only episodic log.

    A single DuckDB connection is shared by the background ingestion workers,
    so every statement is serialised behind a lock. The log is append-only and
    rejects duplicate event ids.
    """

    def __init__(self, db_path: str = "./data/episodic_wal.duckdb") -> None:
        if not db_path:
            raise ValueError("db_path must be a non-empty path")
        self.db_path = db_path
        directory = os.path.dirname(os.path.abspath(db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = duckdb.connect(db_path)
        self._conn.execute(EVENTS_SCHEMA)

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def append_event(
        self,
        event_id: str,
        universe_id: str,
        turn_index: int,
        role: str,
        content: str,
    ) -> str:
        """Append one conversational turn and return its SHA256 content hash."""
        if not event_id:
            raise ValueError("event_id must be a non-empty string")
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO events (id, universe_id, turn_index, role, content, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    event_id,
                    universe_id,
                    int(turn_index),
                    role,
                    content,
                    int(time.time() * 1000),
                ],
            )
        return content_hash

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def fetch_turns(self, universe_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent ``limit`` turns of a universe, oldest first."""
        if limit <= 0:
            return []
        rows = self._execute(
            """
            SELECT id, universe_id, turn_index, role, content, timestamp
            FROM events
            WHERE universe_id = ?
            ORDER BY turn_index DESC
            LIMIT ?
            """,
            [universe_id, int(limit)],
        ).fetchall()
        turns = [
            {
                "id": str(row[0]),
                "universe_id": str(row[1]),
                "turn_index": int(row[2]),
                "role": str(row[3]),
                "content": str(row[4]),
                "timestamp": int(row[5]),
            }
            for row in rows
        ]
        turns.reverse()
        return turns

    def count_events(self, universe_id: str | None = None) -> int:
        """Count stored events, optionally restricted to one universe."""
        if universe_id is None:
            row = self._execute("SELECT count(*) FROM events").fetchone()
        else:
            row = self._execute(
                "SELECT count(*) FROM events WHERE universe_id = ?", [universe_id]
            ).fetchone()
        return int(row[0]) if row else 0

    def search_verbatim(
        self,
        universe_id: str,
        terms: Sequence[str],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Retrieve evicted verbatim turns matching any of ``terms`` in DuckDB.

        Ranks hits by the number of distinct matched terms (descending) and
        recency (``turn_index DESC``). Runs entirely in-process in ~1-3 ms.
        """
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            t = raw.strip()
            low = t.lower()
            if len(t) >= 3 and low not in seen:
                seen.add(low)
                cleaned.append(t)
        if not cleaned or limit <= 0:
            return []

        match_exprs = ["CASE WHEN content ILIKE ? THEN 1 ELSE 0 END" for _ in cleaned]
        where_exprs = ["content ILIKE ?" for _ in cleaned]
        patterns = [f"%{t}%" for t in cleaned]
        sql = (
            f"SELECT id, universe_id, turn_index, role, content, timestamp, "
            f"({' + '.join(match_exprs)}) AS match_hits "
            f"FROM events "
            f"WHERE universe_id = ? AND ({' OR '.join(where_exprs)}) "
            f"ORDER BY match_hits DESC, turn_index DESC "
            f"LIMIT ?"
        )
        params: list[Any] = [*patterns, universe_id, *patterns, int(limit)]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": str(row[0]),
                "universe_id": str(row[1]),
                "turn_index": int(row[2]),
                "role": str(row[3]),
                "content": str(row[4]),
                "timestamp": int(row[5]),
                "match_hits": int(row[6]),
            }
            for row in rows
        ]

    def fetch_by_turn_indices(
        self,
        universe_id: str,
        indices: Sequence[int],
    ) -> list[dict[str, Any]]:
        """Hydrate specific verbatim turns by their ``turn_index`` pointers."""
        clean_idx = sorted({int(i) for i in indices if int(i) >= 0})
        if not clean_idx:
            return []
        placeholders = ", ".join("?" for _ in clean_idx)
        sql = (
            f"SELECT id, universe_id, turn_index, role, content, timestamp "
            f"FROM events "
            f"WHERE universe_id = ? AND turn_index IN ({placeholders}) "
            f"ORDER BY turn_index ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, [universe_id, *clean_idx]).fetchall()
        return [
            {
                "id": str(row[0]),
                "universe_id": str(row[1]),
                "turn_index": int(row[2]),
                "role": str(row[3]),
                "content": str(row[4]),
                "timestamp": int(row[5]),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _execute(self, query: str, params: list[Any] | None = None) -> Any:
        """Run a statement under the log lock."""
        with self._lock:
            if params is None:
                return self._conn.execute(query)
            return self._conn.execute(query, params)

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "EpisodicWAL":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
