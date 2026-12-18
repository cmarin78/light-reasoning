"""Procedural-memory aggregate: heuristics, recipes and task patterns."""

from __future__ import annotations

import json
from typing import Any

from .base import GraphPrimitives
from .constants import STATE_FAILED_DEAD_END, STATE_VALIDATED


class ProceduralGraphMixin(GraphPrimitives):
    """Procedural methods of KuzuGraphEngine."""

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
            SET h.usage_count = coalesce(h.usage_count, 0) + 1
            """,
            {"heuristic_id": heuristic_id},
        )

    def reinforce_procedural_heuristic(
        self,
        heuristic_id: str,
        success: bool,
        reward_delta: float = 0.05,
        penalty_delta: float = 0.1,
    ) -> None:
        """Nudge a consolidated heuristic's confidence from an execution outcome.

        A success gently reinforces the lesson and a failure decays it. The
        confidence is always clamped to ``[0, 1]`` and the node is never
        deleted: a lesson that no longer holds simply stops being injected.
        """
        rec = self.get_procedural_heuristic(heuristic_id)
        if rec is None:
            return
        confidence = float(rec["confidence"])
        if success:
            confidence += reward_delta
        else:
            confidence -= penalty_delta
        confidence = min(1.0, max(0.0, confidence))
        self._execute(
            """
            MATCH (h:ProceduralHeuristic {id: $heuristic_id})
            SET h.confidence = $confidence
            """,
            {"heuristic_id": heuristic_id, "confidence": confidence},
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
