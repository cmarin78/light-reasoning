"""Episodic aggregate: events, decisions and task-pattern records."""

from __future__ import annotations

from typing import Any

from .base import GraphPrimitives


class EpisodicGraphMixin(GraphPrimitives):
    """Episodic methods of KuzuGraphEngine."""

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
