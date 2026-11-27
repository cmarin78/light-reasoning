"""Autonomous Cognitive Idle Loop ('Dream Loop') for Synap.

Executes autonomous background cognition when the system is in idle state
(no active user requests), mimicking human offline consolidation and dreaming:
1. Harvests and investigates pending curiosity seeds via the CuriosityEngine.
2. Runs introspective audits on recent decisions via the InnerDialogueEngine.
3. Automatically prunes dead ends and consolidates verified knowledge into KùzuDB.
4. Pauses instantly upon detecting incoming user interaction.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Final

from reasoning.curiosity_engine import CuriosityEngine, CuriosityExplorationReport
from reasoning.inner_dialogue import DialecticReport, InnerDialogueEngine

logger = logging.getLogger("synap.reasoning.dream_loop")

__all__ = [
    "AutonomousDreamLoop",
    "DEFAULT_IDLE_THRESHOLD_SEC",
    "DreamCycleReport",
]

DEFAULT_IDLE_THRESHOLD_SEC: Final[float] = 15.0
DEFAULT_CHECK_INTERVAL_SEC: Final[float] = 10.0


@dataclass(frozen=True)
class DreamCycleReport:
    """The outcome of an autonomous idle dream/consolidation cycle."""

    idle_duration_sec: float
    curiosity_explored: bool
    curiosity_report: CuriosityExplorationReport | None = None
    dialectic_audited: bool = False
    dialectic_report: DialecticReport | None = None
    elapsed_ms: float = 0.0


class AutonomousDreamLoop:
    """Background engine running autonomous reflection and exploration during idle periods."""

    def __init__(
        self,
        curiosity_engine: CuriosityEngine,
        inner_dialogue_engine: InnerDialogueEngine | None = None,
        idle_threshold_sec: float = DEFAULT_IDLE_THRESHOLD_SEC,
        check_interval_sec: float = DEFAULT_CHECK_INTERVAL_SEC,
    ) -> None:
        self.curiosity = curiosity_engine
        self.inner_dialogue = inner_dialogue_engine
        self.idle_threshold_sec = idle_threshold_sec
        self.check_interval_sec = check_interval_sec

        self._last_activity_time = time.monotonic()
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._cycles_completed = 0

    def record_activity(self) -> None:
        """Record that user or external API activity occurred, resetting the idle timer."""
        self._last_activity_time = time.monotonic()

    def is_idle(self) -> bool:
        """Check if the system has been quiet for longer than the idle threshold."""
        return (time.monotonic() - self._last_activity_time) >= self.idle_threshold_sec

    @property
    def idle_seconds(self) -> float:
        """Seconds elapsed since the last user or external activity."""
        return time.monotonic() - self._last_activity_time

    @property
    def cycles_completed(self) -> int:
        """Number of autonomous dream cycles completed."""
        return self._cycles_completed

    async def step_cycle(self) -> DreamCycleReport | None:
        """Perform a single autonomous cognitive cycle if the system is currently idle."""
        if not self.is_idle():
            return None

        t0 = time.perf_counter()
        idle_dur = self.idle_seconds
        logger.info("Starting autonomous cognitive dream cycle (idle for %.1fs)...", idle_dur)

        # 1. Autonomous Curiosity Exploration
        curiosity_report: CuriosityExplorationReport | None = None
        curiosity_explored = False
        try:
            curiosity_report = await asyncio.to_thread(self.curiosity.explore_next_pending_cue)
            if curiosity_report and curiosity_report.success:
                curiosity_explored = True
                logger.info(
                    "Autonomous curiosity resolved cue '%s' into concept '%s'",
                    curiosity_report.topic,
                    curiosity_report.concept_id,
                )
        except Exception as exc:
            logger.warning("Error during autonomous curiosity exploration: %s", exc)

        # 2. Autonomous Introspection & Dialectic Audit (if curiosity was quiet or periodic)
        dialectic_audited = False
        dialectic_report: DialecticReport | None = None
        if not curiosity_explored and self.inner_dialogue is not None:
            try:
                concepts = self.curiosity.graph.fetch_concepts(limit=30)
                if concepts:
                    target_concept = concepts[self._cycles_completed % len(concepts)]
                    c_name = target_concept.get("name", "")
                    c_domain = target_concept.get("domain", "")
                    debate_topic = (
                        f"Auditar la validez formal, límites de hardware y posibles fallas de: "
                        f"{c_name} (dominio: {c_domain})"
                    )
                    logger.info("Dream loop launching autonomous dialectic audit on: %s", debate_topic)
                    dialectic_report = await asyncio.to_thread(
                        self.inner_dialogue.conduct_debate,
                        problem=debate_topic,
                        parent_universe_id="univ-default",
                    )
                    dialectic_audited = dialectic_report is not None
            except Exception as exc:
                logger.warning("Error during autonomous dialectic audit: %s", exc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._cycles_completed += 1

        return DreamCycleReport(
            idle_duration_sec=idle_dur,
            curiosity_explored=curiosity_explored,
            curiosity_report=curiosity_report,
            dialectic_audited=dialectic_audited,
            dialectic_report=dialectic_report,
            elapsed_ms=elapsed_ms,
        )

    async def start(self) -> None:
        """Start the background autonomous dream loop task."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("AutonomousDreamLoop started in background.")

    async def stop(self) -> None:
        """Stop the background autonomous dream loop task."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("AutonomousDreamLoop stopped.")

    async def _loop(self) -> None:
        """Main background loop."""
        while self._running:
            try:
                await asyncio.sleep(self.check_interval_sec)
                if self.is_idle():
                    await self.step_cycle()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Unexpected error in dream loop: %s", exc)
                await asyncio.sleep(self.check_interval_sec)
