"""User-identity aggregate: KùzuDB identities and recognition traces."""

from __future__ import annotations

import json
from typing import Any

from .base import GraphPrimitives


class UserIdentityGraphMixin(GraphPrimitives):
    """User identity methods of KuzuGraphEngine."""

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
