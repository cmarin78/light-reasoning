"""Interactive chat and goal commands.

The REPL machinery lives in :mod:`cli.repl`; this module keeps the ``chat``
and ``goal`` Typer entry points and re-exports the historical names so
``cli.main`` and the tests keep importing them from here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import rich.box
import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cli.agents import launch_hermes_tui, launch_omp
from cli.display import get_console, print_banner
from cli.prompt import create_interactive_prompt_session, read_user_input
from cli.repl.commands import (
    CommandHandler as CommandHandler,
    CommandOutcome as CommandOutcome,
    CuriosityBackend as CuriosityBackend,
    GatewayCuriosityBackend as GatewayCuriosityBackend,
    SessionCuriosityBackend as SessionCuriosityBackend,
    SlashCommandRouter as SlashCommandRouter,
    _ReplBackend as _ReplBackend,
    _build_command_router as _build_command_router,
    _execute_host_command as _execute_host_command,
    _goal_context_text as _goal_context_text,
    _handle_abort as _handle_abort,
    _handle_clear as _handle_clear,
    _handle_help as _handle_help,
    _handle_host_command as _handle_host_command,
    _make_curiosity_handler as _make_curiosity_handler,
    _make_dialectic_handler as _make_dialectic_handler,
    _make_dream_handler as _make_dream_handler,
    _make_exit_handler as _make_exit_handler,
    _make_gateway_fork_handler as _make_gateway_fork_handler,
    _make_goal_handler as _make_goal_handler,
    _make_local_fork_handler as _make_local_fork_handler,
    _make_purge_handler as _make_purge_handler,
    _make_reflect_handler as _make_reflect_handler,
    _make_reject_handler as _make_reject_handler,
    _make_stats_handler as _make_stats_handler,
    _make_think_handler as _make_think_handler,
    _make_warnings_handler as _make_warnings_handler,
    _parse_dialectic_args as _parse_dialectic_args,
    _purge_in_session as _purge_in_session,
    _purge_via_gateway as _purge_via_gateway,
    _reject_in_session as _reject_in_session,
    _reject_via_gateway as _reject_via_gateway,
)
from cli.repl.consolidation import (
    _consolidate_session as _consolidate_session,
    _consolidate_via_gateway as _consolidate_via_gateway,
)
from cli.repl.gateway_loop import run_gateway_repl
from cli.repl.local_loop import run_local_repl
from cli.repl.rendering import _render_goal_live_monitor as _render_goal_live_monitor
from cli.repl.streaming import (
    GATEWAY_STREAM_TIMEOUT_SEC as GATEWAY_STREAM_TIMEOUT_SEC,
    _INTERRUPT_NOTICE as _INTERRUPT_NOTICE,
    _announce_interrupt as _announce_interrupt,
    _run_deep_exploration as _run_deep_exploration,
    _run_gateway_single_turn as _run_gateway_single_turn,
    _run_single_turn as _run_single_turn,
    _stream_gateway_turn as _stream_gateway_turn,
)
from cli.runtime import (
    DEFAULT_CPU_SERVER_URL,
    DEFAULT_DB_PATH,
    DEFAULT_GATEWAY_URL,
    DEFAULT_SERVER_URL,
    DEFAULT_WAL_PATH,
    _gateway_json as _gateway_json,
    _use_gateway,
)
from core.session import ChatSession
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    SemanticSanityError,
)


def _execute_goal_command(
    objective: str,
    console: Console,
    master_url: str = DEFAULT_SERVER_URL,
    worker_url: str = DEFAULT_CPU_SERVER_URL,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> tuple[GoalPlan, GoalExecutionResult] | None:
    """Execute an autonomous long-running goal with live UI and deterministic audit."""
    console.print()
    console.print(
        Panel(
            Text.assemble(
                ("🎯 SYNAP AUTONOMOUS GOAL ORCHESTRATOR\n", "bold cyan"),
                ("Objective: ", "dim"),
                (f"{objective}\n", "white"),
                ("Execution Stack: ", "dim"),
                ("GPU Master (:8081) + 4x CPU Worker Pool (:8082, 0 MB VRAM)", "bold green"),
            ),
            border_style="cyan",
            title="[bold yellow]Goal Dispatch[/bold yellow]",
            box=rich.box.ROUNDED,
        )
    )

    orchestrator = GoalOrchestrator(
        master_url=master_url,
        worker_url=worker_url,
        gateway_url=gateway_url,
        max_workers=4,
    )

    console.print(Text("Decomposing objective into structured task plan...", style="dim cyan"))
    try:
        plan = orchestrator.decompose(objective)
    except SemanticSanityError as error:
        # The plan does not identify a real subject: nothing is dispatched.
        console.print(
            Panel(
                Text(str(error), style="bold red"),
                title="[bold red]Plan rejected by the semantic gate[/bold red]",
                border_style="red",
                box=rich.box.ROUNDED,
            )
        )
        return None

    # Show decomposition plan table
    plan_table = Table(title=f"Plan Decomposition: {plan.topic}", box=rich.box.ROUNDED)
    plan_table.add_column("#", style="dim", width=4)
    plan_table.add_column("Task / Chapter Title", style="cyan")
    plan_table.add_column("Filename", style="dim white")
    plan_table.add_column("Min Words", justify="right", style="green")

    for i, task in enumerate(plan.tasks, start=1):
        plan_table.add_row(str(i), task.title, task.filename, f"{task.min_words:,}")

    console.print(plan_table)
    console.print(
        Text(
            f"📁 Target Directory: {plan.target_dir}\n"
            f"📊 Tasks: {len(plan.tasks)} | Word Budget: {plan.min_total_words:,} words | Est. Volume: {plan.estimated_pages} pages",
            style="bold yellow",
        )
    )
    console.print()

    # Progress execution with Live progress monitor
    with Live(console=console, refresh_per_second=4) as live:
        def on_task_progress(snapshot_or_task: Any, *args: Any) -> None:
            if isinstance(snapshot_or_task, GoalProgressSnapshot):
                live.update(_render_goal_live_monitor(snapshot_or_task))

        try:
            result = orchestrator.execute(plan, progress_callback=on_task_progress)
        except SemanticSanityError as error:
            console.print(
                Panel(
                    Text(str(error), style="bold red"),
                    title="[bold red]Execution aborted by the semantic gate[/bold red]",
                    border_style="red",
                    box=rich.box.ROUNDED,
                )
            )
            return None

    console.print()

    # Verification Report Table
    ver = result.verification
    report_table = Table(title="Deterministic Verification Gate (Disk Evidence Audit)", box=rich.box.ROUNDED)
    report_table.add_column("File", style="cyan")
    report_table.add_column("Status", justify="center")
    report_table.add_column("Words", justify="right", style="bold green")
    report_table.add_column("Bytes", justify="right", style="dim")
    report_table.add_column("Est. Pages", justify="right", style="yellow")

    for item in ver.details:
        status_badge = "[bold green]PASS[/bold green]" if item["status"] == "ok" else f"[bold red]{item['status'].upper()}[/bold red]"
        pages = round(item["words"] / 250.0, 1) if item["words"] else 0.0
        report_table.add_row(
            item["filename"],
            status_badge,
            f"{item['words']:,}",
            f"{item['bytes']:,} B",
            f"{pages:.1f}",
        )

    console.print(report_table)

    summary_style = "bold green" if result.success else "bold red"
    status_label = "GOAL ACCOMPLISHED (Deterministic Assertions Verified)" if result.success else "GOAL INCOMPLETE"
    console.print(
        Panel(
            Text.assemble(
                (f"{status_label}\n", summary_style),
                ("Location: ", "dim"),
                (f"{plan.target_dir}\n", "white"),
                ("Files Created: ", "dim"),
                (f"{ver.files_present}/{ver.files_checked} (Empty: {len(ver.empty_files)})\n", "white"),
                ("Total Words: ", "dim"),
                (f"{ver.total_words:,} words\n", "white"),
                ("Total Pages: ", "dim"),
                (f"{ver.estimated_pages:.1f} pages\n", "white"),
                ("Total Tokens: ", "dim"),
                (
                    f"{result.total_tokens:,} tokens ({result.total_completion_tokens:,} completion / "
                    f"{result.total_prompt_tokens:,} prompt)\n",
                    "cyan",
                ),
                ("Average Speed: ", "dim"),
                (f"{result.avg_speed_tok_s:.1f} tok/s\n", "yellow"),
                ("Total Time: ", "dim"),
                (f"{result.elapsed_sec:.1f}s\n", "white"),
            ),
            border_style="green" if result.success else "red",
            title="[bold yellow]Goal Summary[/bold yellow]",
            box=rich.box.ROUNDED,
        )
    )
    return plan, result


def _build_gateway_command_router(
    gateway_url: str,
    get_universe: Callable[[], str],
    set_universe: Callable[[str], None],
) -> SlashCommandRouter:
    """Register the commands of the gateway-backed REPL."""
    return _build_command_router(
        _ReplBackend(
            consolidate=lambda console: _consolidate_via_gateway(
                get_universe(), console, gateway_url
            ),
            purge=lambda target: _purge_via_gateway(target, gateway_url, get_universe()),
            reject=lambda reason: _reject_via_gateway(
                reason, gateway_url, get_universe()
            ),
            curiosity=GatewayCuriosityBackend(gateway_url, get_universe),
            think=lambda query, console: _stream_gateway_turn(
                query, get_universe(), console, gateway_url, deep_exploration=True
            ),
            # The gateway owns the database, so the CLI can only point the
            # conversation at another universe id; it cannot fork it here.
            fork=_make_gateway_fork_handler(set_universe),
            stats=lambda: _gateway_json("/api/universes", url=gateway_url),
            goal_execute=lambda objective, console: _execute_goal_command(
                objective, console, gateway_url=gateway_url
            ),
            goal_record_context=lambda text: _gateway_json(
                f"/api/universes/{get_universe()}/context",
                method="POST",
                data={"text": text, "role": "SYSTEM"},
                url=gateway_url,
            ),
            extras=(
                ("/dialectic", _make_dialectic_handler(gateway_url, get_universe)),
                ("/dream", _make_dream_handler(gateway_url)),
            ),
        )
    )


def _build_local_command_router(session: ChatSession) -> SlashCommandRouter:
    """Register the commands of the in-process REPL."""
    return _build_command_router(
        _ReplBackend(
            consolidate=lambda console: _consolidate_session(session, console),
            purge=lambda target: _purge_in_session(session, target),
            reject=lambda reason: _reject_in_session(session, reason),
            curiosity=SessionCuriosityBackend(session),
            think=lambda query, console: _run_single_turn(
                session, query, console, deep_exploration=True
            ),
            # This REPL owns the session, so it forks a real child universe.
            fork=_make_local_fork_handler(session),
            stats=lambda: session.get_session_stats(),
            goal_execute=lambda objective, console: _execute_goal_command(
                objective, console, master_url=session.server_url
            ),
            goal_record_context=lambda text: session.record_turn(
                "SYSTEM", text, session.universe_id
            ),
            extras=(("/warnings", _make_warnings_handler(session)),),
        )
    )


def _run_gateway_repl(
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> None:
    """Run the interactive loop against the running Synap gateway."""
    run_gateway_repl(
        universe_id,
        console,
        gateway_url,
        read_input=read_user_input,
        create_prompt_session=create_interactive_prompt_session,
        build_router=_build_gateway_command_router,
        stream_turn=_stream_gateway_turn,
    )


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------
def chat(
    universe_id: str = typer.Option("univ-default", help="Universe to chat in."),
    simulated: bool = typer.Option(
        False, "--simulated", help="Force the offline RTX 4060 Ti simulator."
    ),
    server_url: str = typer.Option(DEFAULT_SERVER_URL, help="llama-server base URL."),
    gateway_url: str = typer.Option(DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."),
    message: str = typer.Option(
        "", "--message", "-m", help="Send a single message and exit."
    ),
    tui: bool = typer.Option(
        False, "--tui", help="Launch Hermes interactive TUI connected to Synap."
    ),
    omp: bool = typer.Option(
        False, "--omp", help="Launch Oh My Pi (omp) connected to Synap."
    ),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
    wal_path: str = typer.Option(DEFAULT_WAL_PATH, help="DuckDB episodic log path."),
    mcts: bool = typer.Option(
        False,
        "--mcts",
        help="Explore the turn in parallel branches (MCTS) instead of retrying linearly.",
    ),
) -> None:
    """Start the interactive chat REPL inside a universe."""
    if tui:
        launch_hermes_tui(gateway_url=gateway_url)
        return
    if omp:
        launch_omp(gateway_url=gateway_url)
        return

    console = get_console()
    print_banner(console)

    # When the Synap Gateway is already running, route through it to avoid
    # exclusive file lock collisions on KùzuDB and unlock the full MCP ReAct loop.
    if not simulated and _use_gateway(db_path, gateway_url):
        console.print(
            Text(
                f"Connected to live Synap Gateway at {gateway_url} (Universe: {universe_id})",
                style="bold green",
            )
        )
        if message:
            _run_gateway_single_turn(message, universe_id, console, gateway_url, mcts)
            return
        _run_gateway_repl(universe_id, console, gateway_url)
        return

    try:
        session = ChatSession(
            universe_id=universe_id,
            db_path=db_path,
            wal_path=wal_path,
            server_url=server_url,
            offline_simulation=simulated,
        )
    except RuntimeError as exc:
        if "lock on file" in str(exc).lower():
            console.print(
                Text(
                    f"Error: KùzuDB database at '{db_path}' is locked by another process.\n"
                    f"If 'synap api' is running, make sure the gateway is accessible on {gateway_url}.\n"
                    f"Otherwise, stop the conflicting process and try again.",
                    style="bold red",
                )
            )
            raise typer.Exit(code=1) from None
        raise
    try:
        if not session.server_is_reachable():
            console.print(
                Text(
                    "llama-server is not reachable — falling back to the offline "
                    "RTX 4060 Ti simulator.",
                    style="yellow",
                )
            )
        if message:
            _run_single_turn(session, message, console, mcts)
            return
        _run_repl(session, console)
    finally:
        session.close()


def goal(
    objective: str = typer.Argument(
        ..., help="Autonomous goal objective description."
    ),
    master_url: str = typer.Option(DEFAULT_SERVER_URL, help="GPU master model URL."),
    worker_url: str = typer.Option(DEFAULT_CPU_SERVER_URL, help="CPU worker pool URL."),
    gateway_url: str = typer.Option(DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."),
) -> None:
    """Execute an autonomous multi-step goal with deterministic verification."""
    console = get_console()
    print_banner(console)
    _execute_goal_command(
        objective=objective,
        console=console,
        master_url=master_url,
        worker_url=worker_url,
        gateway_url=gateway_url,
    )


def _run_repl(session: ChatSession, console: Console) -> None:
    """Run the interactive loop until the user leaves."""
    run_local_repl(
        session,
        console,
        read_input=read_user_input,
        create_prompt_session=create_interactive_prompt_session,
        build_router=_build_local_command_router,
        run_turn=_run_single_turn,
    )


def register_chat_commands(app: typer.Typer) -> None:
    """Register the ``chat`` and ``goal`` commands on ``app``."""
    app.command()(chat)
    app.command()(goal)
