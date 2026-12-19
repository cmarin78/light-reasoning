"""The single reinforcement route of dead-end penalties.

A dead end carries one penalty weight. It is written by every producer of
negative evidence (rejected turns, guardrail failures, dialectic objections,
cross-universe failures) and read by the spreading-activation walk that
suppresses it. Both sides go through this module so the admissible range and
the suppression strength are defined once, and the synaptic decay clamps its
weights with the same bounds helper.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "DEAD_END_GAMMA",
    "PENALTY_CEILING",
    "PENALTY_FLOOR",
    "clamp",
    "reinforced_penalty",
    "suppression",
]

#: Lower bound of the penalty of a proven dead end.
PENALTY_FLOOR: Final[float] = 1.0

#: Upper bound of the penalty of a proven dead end.
PENALTY_CEILING: Final[float] = 3.0

#: Multiplier that turns a penalty into subtracted activation energy.
DEAD_END_GAMMA: Final[float] = 1.5


def clamp(value: float, low: float, high: float) -> float:
    """Return ``value`` bounded to ``[low, high]``."""
    return min(high, max(low, float(value)))


def reinforced_penalty(existing: float, requested: float) -> float:
    """Return the monotonic, bounded penalty of a dead end.

    Reinforcement only grows: a weaker request never lowers an established
    penalty, and the result always stays inside the admissible range.
    """
    return clamp(
        max(float(existing), float(requested)), PENALTY_FLOOR, PENALTY_CEILING
    )


def suppression(penalty: float) -> float:
    """Return the activation energy a dead end subtracts."""
    return DEAD_END_GAMMA * max(0.0, float(penalty))
