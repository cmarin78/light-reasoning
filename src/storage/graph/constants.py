"""Graph state constants shared by the engine and its aggregate mixins."""

from __future__ import annotations

from typing import Final

STATE_HYPOTHESIS: Final[str] = "HYPOTHESIS"
STATE_ACTIVE: Final[str] = "ACTIVE"
STATE_VALIDATED: Final[str] = "VALIDATED"
STATE_FAILED_DEAD_END: Final[str] = "FAILED_DEAD_END"
STATE_SUPERSEDED: Final[str] = "SUPERSEDED"

#: Concept states that are terminal: an implicit upsert never overwrites them.
TERMINAL_CONCEPT_STATES: Final[tuple[str, ...]] = (STATE_FAILED_DEAD_END, STATE_SUPERSEDED)
STATE_CURIOUS_PENDING: Final[str] = "PENDING"
STATE_CURIOUS_EXPLORING: Final[str] = "EXPLORING"
STATE_CURIOUS_RESOLVED: Final[str] = "RESOLVED"
STATE_CURIOUS_DISCARDED: Final[str] = "DISCARDED"
SUPERSEDED_GAMMA: Final[float] = 0.5
FRONTIER_MIN_ACTIVATION: Final[float] = 0.1
BASE_ACTIVATION_SCORE: Final[float] = 0.5

NODE_TABLES: Final[tuple[str, ...]] = (
    "Universe",
    "Concept",
    "EpisodicEvent",
    "Decision",
    "TaskPattern",
    "Recipe",
    "ProceduralHeuristic",
    "CuriosityCue",
    "UserIdentity",
)

REL_TABLES: Final[tuple[str, ...]] = (
    "CONTAINS",
    "ACTIVATES",
    "CORRELATES_WITH",
    "RESULTED_IN",
    "RESOLVED_BY",
    "OPERATES_ON",
    "GROUNDED_BY",
    "RECOGNIZED_IN",
)
