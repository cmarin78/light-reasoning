"""The slash-command grammar shared by both REPLs and its handlers.

This module is the stable facade: the handlers live in cohesive sibling
modules (:mod:`cli.repl.router`, :mod:`cli.repl.basic_commands`,
:mod:`cli.repl.memory_commands`, :mod:`cli.repl.curiosity` and
:mod:`cli.repl.cognitive_commands`), and everything is re-exported here so
``cli.commands.chat`` and the tests keep importing the same names.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rich.console import Console

from cli.repl.basic_commands import (
    _execute_host_command as _execute_host_command,
    _goal_context_text as _goal_context_text,
    _handle_abort as _handle_abort,
    _handle_clear as _handle_clear,
    _handle_help as _handle_help,
    _handle_host_command as _handle_host_command,
    _make_exit_handler as _make_exit_handler,
    _make_goal_handler as _make_goal_handler,
    _make_reflect_handler as _make_reflect_handler,
    _make_stats_handler as _make_stats_handler,
    _make_think_handler as _make_think_handler,
)
from cli.repl.cognitive_commands import (
    _make_dialectic_handler as _make_dialectic_handler,
    _make_dream_handler as _make_dream_handler,
    _make_gateway_fork_handler as _make_gateway_fork_handler,
    _make_local_fork_handler as _make_local_fork_handler,
    _parse_dialectic_args as _parse_dialectic_args,
)
from cli.repl.curiosity import (
    CuriosityBackend as CuriosityBackend,
    GatewayCuriosityBackend as GatewayCuriosityBackend,
    SessionCuriosityBackend as SessionCuriosityBackend,
    _make_curiosity_handler as _make_curiosity_handler,
)
from cli.repl.memory_commands import (
    _make_purge_handler as _make_purge_handler,
    _make_reject_handler as _make_reject_handler,
    _make_warnings_handler as _make_warnings_handler,
    _purge_in_session as _purge_in_session,
    _purge_via_gateway as _purge_via_gateway,
    _reject_in_session as _reject_in_session,
    _reject_via_gateway as _reject_via_gateway,
)
from cli.repl.router import (
    CommandHandler as CommandHandler,
    CommandOutcome as CommandOutcome,
    SlashCommandRouter as SlashCommandRouter,
)
from cli.runtime import _gateway_json as _gateway_json
from reasoning.goal_orchestrator import GoalExecutionResult, GoalPlan

__all__ = [
    "CommandHandler",
    "CommandOutcome",
    "CuriosityBackend",
    "GatewayCuriosityBackend",
    "SessionCuriosityBackend",
    "SlashCommandRouter",
    "_ReplBackend",
    "_build_command_router",
    "_execute_host_command",
    "_gateway_json",
    "_goal_context_text",
    "_handle_abort",
    "_handle_clear",
    "_handle_help",
    "_handle_host_command",
    "_make_curiosity_handler",
    "_make_dialectic_handler",
    "_make_dream_handler",
    "_make_exit_handler",
    "_make_gateway_fork_handler",
    "_make_goal_handler",
    "_make_local_fork_handler",
    "_make_purge_handler",
    "_make_reflect_handler",
    "_make_reject_handler",
    "_make_stats_handler",
    "_make_think_handler",
    "_make_warnings_handler",
    "_parse_dialectic_args",
    "_purge_in_session",
    "_purge_via_gateway",
    "_reject_in_session",
    "_reject_via_gateway",
]


@dataclass(frozen=True)
class _ReplBackend:
    """The execution backend behind one REPL's shared command table.

    ``_build_command_router`` owns the command grammar and the handlers both
    REPLs share; a backend only supplies the side effects that genuinely
    differ (the gateway talks HTTP, the local REPL owns a ``ChatSession``) and
    any command that exists in one mode only.
    """

    consolidate: Callable[[Console], None]
    purge: Callable[[str], tuple[str, int, str]]
    reject: Callable[[str], int]
    curiosity: CuriosityBackend
    think: Callable[[str, Console], None]
    fork: CommandHandler
    stats: Callable[[], Any]
    goal_execute: Callable[[str, Console], tuple[GoalPlan, GoalExecutionResult] | None]
    goal_record_context: Callable[[str], None]
    extras: tuple[tuple[str, CommandHandler], ...] = ()


def _build_command_router(backend: _ReplBackend) -> SlashCommandRouter:
    """Register the command table shared by both REPLs.

    ``/fork`` is the one command whose *effect* genuinely differs: the
    gateway REPL can only switch the active universe id (the gateway owns the
    database), while the local REPL forks the universe in-process. Each mode
    passes its own handler instead of one silently winning. ``extras`` holds
    the commands that exist in one mode only.
    """
    router = SlashCommandRouter()
    router.register("/help", _handle_help, "/?")
    router.register("/clear", _handle_clear)
    router.register("/command", _handle_host_command)
    router.register("/abort", _handle_abort)
    router.register_exact("/exit --drop", _handle_abort)
    router.register_exact("/quit --drop", _handle_abort)
    router.register("/exit", _make_exit_handler(backend.consolidate), "/quit")
    router.register("/reflect", _make_reflect_handler(backend.consolidate))
    router.register("/purge", _make_purge_handler(backend.purge))
    router.register("/reject", _make_reject_handler(backend.reject))
    router.register("/curiosity", _make_curiosity_handler(backend.curiosity))
    router.register("/think", _make_think_handler(backend.think), "/think:deep")
    router.register("/fork", backend.fork)
    router.register("/stats", _make_stats_handler(backend.stats))
    router.register(
        "/goal", _make_goal_handler(backend.goal_execute, backend.goal_record_context)
    )
    for name, handler in backend.extras:
        router.register(name, handler)
    return router
