"""The interactive REPL loop that talks to the running Synap gateway."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.text import Text

from cli.repl.commands import CommandOutcome, SlashCommandRouter


def run_gateway_repl(
    universe_id: str,
    console: Console,
    gateway_url: str,
    *,
    read_input: Callable[..., str],
    create_prompt_session: Callable[[], Any],
    build_router: Callable[
        [str, Callable[[], str], Callable[[str], None]], SlashCommandRouter
    ],
    stream_turn: Callable[..., None],
) -> None:
    """Run the interactive loop against the running Synap gateway.

    The collaborators are injected so ``cli.commands.chat`` stays the single
    place that binds them: the historical tests replace them on that module.
    """
    console.print(
        Text(
            "Type a message and press enter. Commands: /goal, /think, /command, /fork, /stats, /reflect, /help, /exit (type '/' for menu)",
            style="dim",
        )
    )
    current_universe = universe_id

    def get_universe() -> str:
        return current_universe

    def set_universe(new_id: str) -> None:
        nonlocal current_universe
        current_universe = new_id

    router = build_router(gateway_url, get_universe, set_universe)
    prompt_session = create_prompt_session()
    while True:
        try:
            user_input = read_input(
                prompt_session, console, universe_id=current_universe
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
        stream_turn(user_input, current_universe, console, gateway_url)
