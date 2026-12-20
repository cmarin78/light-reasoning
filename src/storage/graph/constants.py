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

# ---------------------------------------------------------------------------
# Negative-knowledge environment awareness
# ---------------------------------------------------------------------------
#: A durable dead end is a logical or safety truth: it holds in every
#: environment (for example, unsafe deserialization is unsafe everywhere).
DEAD_END_CLASS_DURABLE: Final[str] = "durable"

#: An environmental dead end depends on the runtime that learned it (model,
#: version, hardware, tooling) and may stop applying when that runtime changes.
DEAD_END_CLASS_ENVIRONMENTAL: Final[str] = "environmental"

#: Admissible classes. Unknown rationale defaults to environmental, because a
#: missing explanation is not evidence that a failure is universal.
DEAD_END_CLASSES: Final[tuple[str, ...]] = (
    DEAD_END_CLASS_DURABLE,
    DEAD_END_CLASS_ENVIRONMENTAL,
)
DEFAULT_DEAD_END_CLASS: Final[str] = DEAD_END_CLASS_ENVIRONMENTAL

#: Multiplier applied to the penalty of a stale environmental dead end. A stale
#: dead end still warns, but at half strength, so it informs without blocking.
#: Durable dead ends are never scaled.
STALE_PENALTY_FACTOR: Final[float] = 0.5

#: Conservative rationale markers of a durable (logical/safety) dead end. They
#: are matched case-insensitively against the concept name and rationale; an
#: explicit class always overrides them.
DURABLE_RATIONALE_HINTS: Final[tuple[str, ...]] = (
    "unsafe",
    "insecure",
    "insegur",
    "vulnerab",
    "security",
    "seguridad",
    "injection",
    "inyecc",
    "deserializ",
    "remote code",
    "rce",
    "privilege escalation",
    "escalada de privilegios",
    "data loss",
    "corrupt",
    "credential",
    "secret leak",
    "peligro",
)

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
