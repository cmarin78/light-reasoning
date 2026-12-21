"""Deep-exploration directives and the ReAct iteration budget."""

from __future__ import annotations

import re
from typing import Final

from reasoning.mcts_planner import MCTSPlanner, MCTSResult

#: Directives that ask the turn to explore in depth instead of retrying linearly.
DEEP_THINK_DIRECTIVE: Final[str] = "/think:deep"
DEEP_THINK_DIRECTIVES: Final[tuple[str, ...]] = ("/think:deep", "/think")

#: Maximum number of tool iterations in a single ReAct loop.
MAX_TOOL_ITERATIONS: Final[int] = 10

#: Hard safety ceiling for a client-requested iteration budget.
MAX_TOOL_ITERATIONS_CEILING: Final[int] = 20


def detect_deep_exploration(text: str) -> bool:
    """Return whether the text asks for a deep (branching) exploration.

    Recognises both ``/think:deep`` and ``/think`` anywhere in the message,
    so either directive can be appended or prepended to a question.
    """
    lower = (text or "").lower()
    return any(d in lower for d in DEEP_THINK_DIRECTIVES)


def strip_deep_directive(text: str) -> str:
    """Return the text without deep-exploration directives."""
    if not text:
        return ""
    cleaned = text
    for directive in sorted(DEEP_THINK_DIRECTIVES, key=len, reverse=True):
        cleaned = re.sub(re.escape(directive), "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def run_deep_exploration(
    planner: MCTSPlanner,
    problem: str,
    context: str = "",
    *,
    trigger: str = "deep",
) -> MCTSResult:
    """Explore the problem in parallel branches and return the search result.

    The planner forks the current universe, evaluates every leaf and prunes the
    dead branches; the caller receives the winner and the list of pruned
    universes.
    """
    return await planner.explore(problem, context, trigger=trigger)


def resolve_max_tool_iterations(value: int | None) -> int:
    """Clamp a requested ReAct iteration budget into ``[1, MAX_TOOL_ITERATIONS_CEILING]``.

    ``None`` (or a non-positive value) falls back to the default budget of
    :data:`MAX_TOOL_ITERATIONS`.
    """
    if value is None or value <= 0:
        return MAX_TOOL_ITERATIONS
    return max(1, min(int(value), MAX_TOOL_ITERATIONS_CEILING))
