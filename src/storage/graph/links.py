"""Cross-aggregate link writes between graph nodes."""

from __future__ import annotations

from .base import GraphPrimitives


class LinkGraphMixin(GraphPrimitives):
    """Links methods of KuzuGraphEngine."""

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
