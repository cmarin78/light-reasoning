"""Cognitive route group: experiences, curiosity, dream and dialectic."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from fastapi import FastAPI, HTTPException

from gateway.session_manager import SessionManager

logger = logging.getLogger("synap.gateway")


def register_cognitive_routes(app: FastAPI, session_manager: SessionManager) -> None:
    """Register the cognitive endpoints on ``app``.

    The routes are the verbatim handlers that used to live in
    ``gateway/server.py``: experiences, curiosity, dream and dialectic.
    """

    @app.get("/api/experiences")
    async def list_experiences(
        universe_id: str | None = None,
        query: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return the consolidated heuristics, optionally ranked by similarity.

        Without a ``query`` the stored heuristics are listed; with one, the
        ones that match it semantically are returned first.
        """
        session = session_manager.session()
        if query:
            experiences = session.procedural.retrieve_experiences(query, top_k=top_k)
        else:
            experiences = session.procedural.graph.fetch_procedural_heuristics(
                universe_id=universe_id
            )[:top_k]
        return {
            "universe_id": universe_id or session.universe_id,
            "count": len(experiences),
            "experiences": experiences,
        }

    @app.post("/api/experiences/purge")
    async def purge_experiences(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Purge heuristics matching query or ID from KùzuDB and rebuild the vector index."""
        query = str((payload or {}).get("query", "")).strip() if payload else ""
        session = session_manager.session()
        purged = session.procedural.purge_heuristics(query) if query else 0
        return {
            "query": query,
            "purged_count": purged,
            "status": "ok",
        }

    @app.get("/api/curiosity/cues")
    async def list_curiosity_cues(
        state: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List active or resolved curiosity cues from KùzuDB."""
        session = session_manager.session()
        cues = session.graph.fetch_curiosity_cues(state=state, limit=limit)
        return {
            "count": len(cues),
            "state_filter": state,
            "cues": cues,
        }

    @app.post("/api/curiosity/harvest")
    async def harvest_curiosity(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Harvest curiosity cues from recent conversation turns in a universe."""
        session = session_manager.session()
        universe_id = str((payload or {}).get("universe_id", "")).strip() if payload else ""
        target_universe = universe_id or session.universe_id
        monitor = session.monitor_for(target_universe)
        turns = monitor.get_active_buffer()
        from reasoning.curiosity_engine import CuriosityEngine
        curiosity = CuriosityEngine(session.graph, session.procedural)
        cues = curiosity.harvest_cues_from_turns(turns, universe_id=target_universe)
        return {
            "universe_id": target_universe,
            "harvested_count": len(cues),
            "cues": cues,
            "status": "ok",
        }

    @app.post("/api/curiosity/seed")
    async def seed_curiosity_cue(payload: dict[str, Any]) -> dict[str, Any]:
        """Directly register a new high-priority curiosity cue into the graph."""
        session = session_manager.session()
        topic = str(payload.get("topic", "")).strip()
        if not topic:
            raise HTTPException(status_code=400, detail="topic is required")
        domain = str(payload.get("domain", "system")).strip()
        rationale = str(payload.get("rationale", "")).strip()
        priority = float(payload.get("priority", 0.5))
        source_universe = str(payload.get("source_universe", "univ-default")).strip()
        cue_id = f"cue_{hashlib.sha256(topic.lower().encode()).hexdigest()[:12]}"
        session.graph.upsert_curiosity_cue(
            cue_id=cue_id,
            topic=topic,
            domain=domain,
            rationale=rationale,
            priority=priority,
            state="PENDING",
            source_universe=source_universe,
        )
        return {"status": "ok", "cue_id": cue_id, "topic": topic}

    @app.post("/api/curiosity/explore")
    async def explore_curiosity(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Autonomously research a curiosity cue and distill concepts/heuristics."""
        session = session_manager.session()
        cue_id = str((payload or {}).get("cue_id", "")).strip() if payload else ""
        from reasoning.curiosity_engine import CuriosityEngine, CuriosityExplorationReport
        curiosity = CuriosityEngine(session.graph, session.procedural)
        report: CuriosityExplorationReport | None
        if cue_id:
            report = curiosity.explore_cue(cue_id)
        else:
            report = curiosity.explore_next_pending_cue()
        if report is None:
            return {"status": "empty", "message": "No pending curiosity cues to explore."}
        return {
            "status": "ok" if report.success else "error",
            "cue_id": report.cue_id,
            "topic": report.topic,
            "concept_id": report.concept_id,
            "heuristic_id": report.heuristic_id,
            "sources": report.sources,
            "elapsed_ms": report.elapsed_ms,
            "error": report.error,
        }

    @app.get("/api/dream/status")
    async def dream_status() -> dict[str, Any]:
        """Return the status of the autonomous dream loop."""
        from reasoning.dream_loop import AutonomousDreamLoop
        loop: AutonomousDreamLoop | None = getattr(app.state, "dream_loop", None)
        if loop is None:
            return {"status": "inactive"}
        return {
            "status": "running",
            "is_idle": loop.is_idle(),
            "idle_seconds": round(loop.idle_seconds, 1),
            "idle_threshold_sec": loop.idle_threshold_sec,
            "cycles_completed": loop.cycles_completed,
        }

    @app.post("/api/dream/cycle")
    async def trigger_dream_cycle() -> dict[str, Any]:
        """Manually trigger an autonomous cognitive dream cycle."""
        from reasoning.dream_loop import AutonomousDreamLoop
        loop: AutonomousDreamLoop | None = getattr(app.state, "dream_loop", None)
        if loop is None:
            return {"status": "error", "message": "Dream loop not initialized"}
        report = await loop.step_cycle()
        if report is None:
            return {"status": "skipped", "message": "System is not idle"}
        return {
            "status": "ok",
            "curiosity_explored": report.curiosity_explored,
            "topic": report.curiosity_report.topic if report.curiosity_report else None,
            "elapsed_ms": report.elapsed_ms,
        }

    @app.post("/api/dialectic/debate")
    async def run_dialectic_debate(
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an inner speech dialectic debate on a problem."""
        problem = str(payload.get("problem", "")).strip()
        context = str(payload.get("context", "")).strip()
        universe_id = str(payload.get("universe_id", "")).strip() or None
        approach = str(payload.get("approach", "")).strip() or None
        if not problem:
            raise HTTPException(status_code=400, detail="problem is required")
        session = session_manager.session()
        from reasoning.inner_dialogue import InnerDialogueEngine
        engine = InnerDialogueEngine(session)
        report = engine.conduct_dialogue(
            problem, context, parent_universe_id=universe_id, approach=approach
        )
        return {
            "problem": report.problem,
            "ephemeral_universe_id": report.ephemeral_universe_id,
            "challenged": report.challenged,
            "turns_count": len(report.turns),
            "turns": [{"role": t.role, "content": t.content, "verdict": t.verdict} for t in report.turns],
            "distilled_resolution": report.distilled_resolution,
            "dead_end_identified": report.dead_end_identified,
            "elapsed_ms": report.elapsed_ms,
        }
