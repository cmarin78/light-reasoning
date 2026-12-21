"""The slash-command grammar shared by both REPLs."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import TypeAlias

from rich.console import Console


class CommandOutcome(str, Enum):
    """What the REPL must do after one input line."""

    MESSAGE = "message"  # not a command: send it to the model
    HANDLED = "handled"  # a command ran: read the next line
    EXIT = "exit"  # leave the REPL


CommandHandler: TypeAlias = Callable[[str, Console], CommandOutcome]


class SlashCommandRouter:
    """The single dispatch table of the interactive REPLs.

    Both the gateway-backed and the in-process REPL share this grammar
    (``/name args``). Each one registers only the commands it supports, so
    a command can no longer exist in one loop and silently drift from the
    other: the registered sets are explicit and testable.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, CommandHandler] = {}
        self._exact: dict[str, CommandHandler] = {}
        self._aliases: dict[str, str] = {}

    def register(self, name: str, handler: CommandHandler, *aliases: str) -> None:
        """Register a command and its aliases."""
        self._handlers[name] = handler
        for alias in aliases:
            self._aliases[alias] = name

    def register_exact(self, text: str, handler: CommandHandler) -> None:
        """Register a command matched on the whole line (e.g. ``/exit --drop``)."""
        self._exact[text] = handler

    @property
    def commands(self) -> tuple[str, ...]:
        """Return the registered command names, sorted."""
        return tuple(sorted(self._handlers))

    def dispatch(self, user_input: str, console: Console) -> CommandOutcome:
        """Route one input line.

        Anything that is not a registered command stays a message for the
        model, which preserves the historical fall-through behavior.
        """
        if not user_input.startswith("/"):
            return CommandOutcome.MESSAGE
        exact = self._exact.get(user_input)
        if exact is not None:
            return exact("", console)
        name, _, args = user_input.partition(" ")
        handler = self._handlers.get(self._aliases.get(name, name))
        if handler is None:
            return CommandOutcome.MESSAGE
        return handler(args.strip(), console)
