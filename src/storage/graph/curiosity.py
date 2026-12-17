"""Curiosity-cue aggregate: cues, states and grounding links."""

from __future__ import annotations

from typing import Any

from .base import GraphPrimitives
from .constants import STATE_CURIOUS_PENDING, STATE_CURIOUS_RESOLVED


class CuriosityGraphMixin(GraphPrimitives):
    """Curiosity methods of KuzuGraphEngine."""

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
