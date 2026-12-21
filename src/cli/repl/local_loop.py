"""The in-process interactive REPL loop backed by a ``ChatSession``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.text import Text

from cli.repl.commands import CommandOutcome, SlashCommandRouter
from core.session import ChatSession


def run_local_repl(
    session: ChatSession,
    console: Console,
    *,
    read_input: Callable[..., str],
    create_prompt_session: Callable[[], Any],
    build_router: Callable[[ChatSession], SlashCommandRouter],
    run_turn: Callable[..., None],
) -> None:
    """Run the interactive loop until the user leaves.

    The collaborators are injected so ``cli.commands.chat`` stays the single
    place that binds them: the historical tests replace them on that module.
    """
    console.print(
        Text(
            "Type a message and press enter. Commands: /goal, /think, /command, /fork, /stats, /warnings, /reflect, /help, /exit (type '/' for menu)",
            style="dim",
        )
    )
    router = build_router(session)
    prompt_session = create_prompt_session()
    while True:
        try:
            user_input = read_input(
                prompt_session, console, universe_id=session.universe_id
            )
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not user_input:
            continue
        outcome = router.dispatch(user_input, console)
        if outcome is CommandOutcome.EXIT:
            return
        if outcome is CommandOutcome.HANDLED:
            continue
        run_turn(session, user_input, console)
