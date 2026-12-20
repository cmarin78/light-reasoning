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

# ---------------------------------------------------------------------------
# Negative-knowledge policies
# ---------------------------------------------------------------------------
#: Where a dead end's penalty is observed. The same policy may behave
#: differently on each surface: the activation walk never lets a dead end
#: propagate, while the warning surface ranks and explains it.
DEAD_END_SURFACE_ACTIVATION: Final[str] = "activation"
DEAD_END_SURFACE_WARNING: Final[str] = "warning"
DEAD_END_SURFACES: Final[tuple[str, ...]] = (
    DEAD_END_SURFACE_ACTIVATION,
    DEAD_END_SURFACE_WARNING,
)

#: Current behaviour: activation uses the raw penalty, and staleness only
#: reduces the penalty where negative knowledge is surfaced (warnings,
#: ranking, stats, revalidation).
NEGATIVE_KNOWLEDGE_POLICY_BASELINE: Final[str] = "baseline"

#: Activation also uses the staleness-adjusted penalty of environmental dead
#: ends; durable dead ends keep their full weight everywhere.
NEGATIVE_KNOWLEDGE_POLICY_STALE_AWARE: Final[str] = "stale_aware"

#: The penalty decays with the time since the last confirmation as well as
#: with fingerprint change, floored so a dead end never vanishes entirely.
NEGATIVE_KNOWLEDGE_POLICY_EVIDENCE_DECAY: Final[str] = "evidence_decay"

#: Environmental dead ends get a revalidation TTL; durable ones never expire.
NEGATIVE_KNOWLEDGE_POLICY_CLASS_TTL: Final[str] = "class_ttl"

#: Every admissible policy. The order is the evaluation's deterministic
#: tie-break: on an equal scorecard the earlier policy keeps the incumbent.
NEGATIVE_KNOWLEDGE_POLICIES: Final[tuple[str, ...]] = (
    NEGATIVE_KNOWLEDGE_POLICY_BASELINE,
    NEGATIVE_KNOWLEDGE_POLICY_STALE_AWARE,
    NEGATIVE_KNOWLEDGE_POLICY_EVIDENCE_DECAY,
    NEGATIVE_KNOWLEDGE_POLICY_CLASS_TTL,
)

#: The policy the product uses. It is the winner of the controlled evaluation
#: in ``scripts/eval_negative_knowledge.py`` (see the task document); the other
#: variants stay reachable through the switch.
DEFAULT_NEGATIVE_KNOWLEDGE_POLICY: Final[str] = NEGATIVE_KNOWLEDGE_POLICY_BASELINE

#: Half-life of the evidence-decay policy: after this long without a
#: confirmation the factor halves. One month keeps a dead end informative for a
#: whole release cycle before it fades.
EVIDENCE_DECAY_HALF_LIFE_MS: Final[int] = 30 * 24 * 60 * 60 * 1000

#: Floor of the evidence-decay factor: a decayed dead end still keeps a
#: quarter of its penalty, so it warns forever instead of disappearing.
EVIDENCE_DECAY_FLOOR: Final[float] = 0.25

#: How long an environmental dead end may go unconfirmed before the
#: class-TTL policy revalidates it even when its fingerprint did not change.
ENVIRONMENTAL_REVALIDATION_TTL_MS: Final[int] = 7 * 24 * 60 * 60 * 1000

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
