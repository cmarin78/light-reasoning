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
from typing import Any, Final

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
