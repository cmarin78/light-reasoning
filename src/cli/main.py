"""Synap command line interface.

Registered as the ``synap`` console script (``synap = "cli.main:app"``):

* ``synap chat`` — interactive streaming REPL inside a universe;
* ``synap session list|fork`` — universe lifecycle and lineage;
* ``synap graph stats|dead-ends`` — inspection of the reasoning graph;
* ``synap server start|stop|status`` — supervision of ``llama-server``.

The command groups live in ``cli/commands/``; this module only builds the
Typer app, wires them together and keeps the historical import surface.
"""

from __future__ import annotations

import typer

from cli.runtime import DEFAULT_GATEWAY_URL

__all__ = ["app", "main"]

app = typer.Typer(
    name="synap",
    help="Synap: Universal Reasoning Graph & Infinite Context Orchestrator",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    tui: bool = typer.Option(
        False,
        "--tui",
        help="Launch the Hermes interactive TUI integrated with Synap.",
    ),
    omp: bool = typer.Option(
        False,
        "--omp",
        help="Launch Oh My Pi (omp) integrated with Synap.",
    ),
    gateway_url: str = typer.Option(
        DEFAULT_GATEWAY_URL,
        "--gateway-url",
        help="Synap Gateway base URL for external integrations.",
    ),
) -> None:
    """Synap: Universal Reasoning Graph & Infinite Context Orchestrator."""
    if tui:
        launch_hermes_tui(gateway_url=gateway_url)
        raise typer.Exit(0)
    if omp:
        launch_omp(gateway_url=gateway_url)
        raise typer.Exit(0)


# Historical import surface: tests and external callers still import these
# names from ``cli.main``, so they stay re-exported here after the splits.
from cli.agents import (
    ensure_hermes_synap_profile as ensure_hermes_synap_profile,
    ensure_omp_synap_profile as ensure_omp_synap_profile,
    launch_hermes_tui,
    launch_omp,
)
from cli.commands.chat import (
    _consolidate_via_gateway as _consolidate_via_gateway,
    _execute_host_command as _execute_host_command,
    _run_gateway_repl as _run_gateway_repl,
    _stream_gateway_turn as _stream_gateway_turn,
    register_chat_commands,
)
from cli.commands.graph import register_graph_commands
from cli.commands.service import register_service_commands
from cli.commands.server import (
    _gateway_start,
    _gateway_stop,
    _server_start,
    _server_stop,
    register_server_commands,
)
from cli.commands.session import register_session_commands
from cli.commands.status import _render_status, register_status_commands

register_chat_commands(app)
register_graph_commands(app)
register_service_commands(app)
register_session_commands(app)
register_status_commands(app)
register_server_commands(app)


def main() -> None:
    """Entry point of the ``synap`` console script."""
    app()


if __name__ == "__main__":
    main()
