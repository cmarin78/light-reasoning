"""Interactive chat and goal commands, with their gateway and REPL helpers."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Protocol, TypeAlias

import rich.box
import typer
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cli.agents import launch_hermes_tui, launch_omp
from cli.display import (
    get_console,
    print_banner,
    print_metrics,
    render_markdown_stream,
    render_tool_call_result,
    render_tool_call_start,
    render_turn_telemetry,
    render_warning_banner,
)
from cli.prompt import (
    create_interactive_prompt_session,
    print_command_help,
    read_user_input,
)
from cli.runtime import (
    DEFAULT_CPU_SERVER_URL,
    DEFAULT_DB_PATH,
    DEFAULT_GATEWAY_URL,
    DEFAULT_SERVER_URL,
    DEFAULT_WAL_PATH,
    _gateway_json,
    _use_gateway,
)
from core.session import ChatSession
from inference import config as inference_config
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    SemanticSanityError,
)

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------








































# ----------------------------------------------------------------------
# Gateway fallback
# ----------------------------------------------------------------------
# KùzuDB takes an exclusive file lock, so a read-only CLI command would fail
# with "Could not set lock on file" while ``synap api`` is serving the same
# database. The CLI therefore asks the running gateway first and only opens
# the database itself when no gateway answers.








_INTERRUPT_NOTICE = (
    "\n  ⚠ Generación interrumpida. Volviendo al prompt; la sesión sigue activa.\n"
)

#: The gateway owns the turn deadline, so the CLI stream waits exactly that
#: long: a shorter client timeout would cut a slow turn before the server
#: closes it and report a spurious error.
GATEWAY_STREAM_TIMEOUT_SEC: Final[float] = inference_config.DEFAULT_TURN_TIMEOUT_SEC


def _announce_interrupt(console: Console) -> None:
    """Report Ctrl+C as a stopped stream, not a closed session."""
    console.print(Text(_INTERRUPT_NOTICE, style="bold yellow"))


def _stream_gateway_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Stream a completion from the Synap Gateway, handling ReAct tool events."""
    payload = {
        "model": inference_config.MAIN_MODEL_REQUEST_ID,
        "messages": [{"role": "user", "content": message}],
        "stream": True,
        "deep_exploration": deep_exploration,
    }
    req = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Synap-Universe": universe_id,
        },
    )
    try:
        response = urllib.request.urlopen(req, timeout=GATEWAY_STREAM_TIMEOUT_SEC)
        last_synap_meta: dict[str, Any] = {}
        with render_markdown_stream(console) as streamer:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type")
                if event_type == "tool_call_start":
                    tool = event.get("tool") or ""
                    args = event.get("arguments", {})
                    render_tool_call_start(tool, args, console)
                elif event_type == "tool_call_result":
                    tool = event.get("tool") or ""
                    status = event.get("status") or "success"
                    dur = event.get("duration_ms") or 0.0
                    output = event.get("output")
                    render_tool_call_result(tool, status, dur, output, console)

                if "synap" in event and isinstance(event["synap"], dict):
                    last_synap_meta.update(event["synap"])

                choices = event.get("choices") or []
                for choice in choices:
                    delta = choice.get("delta") or {}
                    if delta.get("reset"):
                        streamer.reset()
                        continue
                    content = delta.get("content")
                    if content:
                        streamer.write(content)
    except KeyboardInterrupt:
        # Ctrl+C stops the stream; the live region is closed by the
        # render_markdown_stream context manager before we get here.
        _announce_interrupt(console)
        return
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        console.print(Text(f"\n[Error en el stream del Gateway: {exc}]", style="bold red"))
        return

    if last_synap_meta:
        ttft = float(last_synap_meta.get("ttft_ms", 0.0))
        speed = float(last_synap_meta.get("tokens_per_sec", 0.0))
        cached = bool(last_synap_meta.get("prefix_cached", False))
        tokens = int(last_synap_meta.get("total_tokens", 0))
        render_turn_telemetry(
            ttft_ms=ttft,
            speed_tps=speed,
            total_tokens=tokens,
            universe_id=universe_id,
            prefix_cached=cached,
            model_name="Qwen 2.5 14B (GPU Master)",
            console=console,
        )


def _render_goal_live_monitor(snapshot: GoalProgressSnapshot) -> Group:
    """Render real-time visual monitor showing worker pool states, delegation, progress and tokens."""
    completed = snapshot.completed_tasks
    total = max(1, snapshot.total_tasks)
    pct = int((completed / total) * 100)
    bar_width = 28
    filled = int(bar_width * (pct / 100.0))
    bar_str = "█" * filled + "░" * (bar_width - filled)

    header_text = Text.assemble(
        ("🎯 Goal: ", "bold cyan"),
        (f"{snapshot.plan.topic}\n", "bold white"),
        ("📁 Target: ", "dim"),
        (f"{snapshot.plan.target_dir}\n", "dim white"),
        ("📊 Objective Progress: ", "bold yellow"),
        (
            f"[{bar_str}] {pct}% ({completed}/{total} tasks) | "
            f"{snapshot.total_words_written:,} words on disk\n",
            "bold green",
        ),
        ("⚡ Resource Telemetry: ", "bold magenta"),
        (
            f"{snapshot.total_tokens_consumed:,} tokens consumed | "
            f"Speed: {snapshot.current_speed_tok_s:.1f} tok/s avg | "
            f"4x CPU Slots active (0 MB VRAM)",
            "cyan",
        ),
        ("⚖️  Cluster Balance: ", "bold magenta"),
        (
            f"GPU absorbed {snapshot.gpu_tasks_absorbed} tasks | "
            f"CPU absorbed {snapshot.cpu_tasks_absorbed} tasks | "
            f"Effective speedup {snapshot.effective_speedup_ratio:.2f}x vs single worker | "
            f"Prefix cache hit {snapshot.prefix_cache_hit_rate * 100:.1f}%",
            "cyan",
        ),
    )
    header_panel = Panel(
        header_text,
        title="[bold yellow]Synap Autonomous Goal Monitor[/bold yellow]",
        border_style="cyan",
        box=rich.box.ROUNDED,
    )

    worker_table = Table(
        title="Execution Stack & Worker Pool Allocation",
        box=rich.box.ROUNDED,
        expand=True,
    )
    worker_table.add_column("Worker / Slot", style="bold cyan", width=22)
    worker_table.add_column("Status", justify="center", width=14)
    worker_table.add_column("Current Task / Delegation", style="white")
    worker_table.add_column("Tokens", justify="right", style="green", width=10)
    worker_table.add_column("Speed", justify="right", style="yellow", width=12)

    for slot in snapshot.worker_slots:
        if slot.state == "working":
            status_style = "[bold green]WORKING[/bold green]"
        elif slot.state in {"standby", "supervising"}:
            status_style = "[bold blue]STANDBY[/bold blue]"
        elif slot.state == "idle":
            status_style = "[dim yellow]WAITING[/dim yellow]"
        elif slot.state == "completed":
            status_style = "[bold cyan]DONE[/bold cyan]"
        else:
            status_style = f"[red]{slot.state.upper()}[/red]"

        speed_str = f"{slot.speed_tok_s:.1f} t/s" if slot.speed_tok_s > 0 else "-"
        tok_str = f"{slot.tokens_processed:,}" if slot.tokens_processed > 0 else "-"
        worker_table.add_row(
            slot.name,
            status_style,
            slot.current_task,
            tok_str,
            speed_str,
        )

    event_text = Text(f"Latest Event: {snapshot.latest_event}", style="dim italic")

    return Group(header_panel, worker_table, event_text)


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


def _execute_host_command(command_str: str, console: Console) -> None:
    """Execute a host command via host_cli and render its output to console."""
    from mcp.tools.host_cli import host_cli

    render_tool_call_start("host_cli", {"command": command_str}, console)
    t0 = time.perf_counter()
    res = host_cli(command_str)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    status = str(res.get("status", "error"))
    render_tool_call_result("host_cli", status, elapsed_ms, res, console)

    if status.lower() == "success":
        stdout = res.get("stdout", "")
        if stdout:
            console.print(
                Panel(
                    stdout.rstrip(),
                    border_style="dim green",
                    box=rich.box.ROUNDED,
                    title=f"[bold green]$ {command_str}[/]",
                )
            )
        else:
            console.print(Text("  (no output)\n", style="dim"))
    else:
        err = res.get("error") or res.get("stderr") or "Command failed"
        console.print(
            Panel(
                str(err).rstrip(),
                border_style="bold red",
                box=rich.box.ROUNDED,
                title=f"[bold red]$ {command_str} (error)[/]",
            )
        )


def _run_gateway_single_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Send one message to the gateway and print the streamed reply with its telemetry."""
    _stream_gateway_turn(message, universe_id, console, gateway_url, deep_exploration)


# ----------------------------------------------------------------------
# REPL slash commands
# ----------------------------------------------------------------------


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


# -- shared handlers ---------------------------------------------------


def _handle_help(_args: str, console: Console) -> CommandOutcome:
    print_command_help(console)
    return CommandOutcome.HANDLED


def _handle_clear(_args: str, console: Console) -> CommandOutcome:
    console.clear()
    return CommandOutcome.HANDLED


def _handle_abort(_args: str, console: Console) -> CommandOutcome:
    console.print(
        Text(
            "\n  ⚠ Sesión abortada sin consolidación post-mortem. Trayectoria descartada.\n",
            style="bold yellow",
        )
    )
    return CommandOutcome.EXIT


def _handle_host_command(args: str, console: Console) -> CommandOutcome:
    if not args:
        console.print(
            Text(
                "\n  usage: /command <diagnóstico-cli>\n"
                "  ejemplos: /command git status  ·  /command df -h  ·  /command free -m  ·  /command nvidia-smi\n",
                style="bold yellow",
            )
        )
        return CommandOutcome.HANDLED
    _execute_host_command(args, console)
    return CommandOutcome.HANDLED


def _make_exit_handler(consolidate: Callable[[Console], None]) -> CommandHandler:
    def handle(_args: str, console: Console) -> CommandOutcome:
        consolidate(console)
        return CommandOutcome.EXIT

    return handle


def _make_reflect_handler(consolidate: Callable[[Console], None]) -> CommandHandler:
    def handle(_args: str, console: Console) -> CommandOutcome:
        consolidate(console)
        return CommandOutcome.HANDLED

    return handle


def _make_think_handler(
    run_deep: Callable[[str, Console], None],
) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        if not args:
            console.print(
                Text(
                    "\n  usage: /think <problema u objetivo para explorar profundamente>\n"
                    "  ejemplo: /think ¿cuál es la mejor arquitectura de base de datos para Synap?\n",
                    style="bold yellow",
                )
            )
            return CommandOutcome.HANDLED
        run_deep(args, console)
        return CommandOutcome.HANDLED

    return handle


def _make_purge_handler(
    purge: Callable[[str], tuple[str, int, str]],
) -> CommandHandler:
    """Build the ``/purge`` handler.

    ``purge(target)`` returns ``(kind, count, universe_id)`` where kind is
    ``"turns"`` for the last exchange or ``"heuristics"`` for a query.
    """

    def handle(args: str, console: Console) -> CommandOutcome:
        kind, count, universe_id = purge(args)
        if kind == "turns":
            message = (
                f"\n  ✓ Purgado el último intercambio ({count} turnos) "
                f"del buffer activo de '{universe_id}'.\n"
            )
        else:
            message = (
                f"\n  ✓ Purgadas {count} heurística(s) que coincidían con "
                f"'{args}' de KùzuDB y USearch HNSW.\n"
            )
        console.print(Text(message, style="bold green"))
        return CommandOutcome.HANDLED

    return handle


def _make_reject_handler(reject: Callable[[str], int]) -> CommandHandler:
    """Build the ``/reject`` handler; ``reject(reason)`` returns removed turns."""

    def handle(args: str, console: Console) -> CommandOutcome:
        reason = args or "Respuesta rechazada explícitamente por el usuario"
        removed = reject(reason)
        console.print(
            Text(
                f"\n  ✓ Registrado callejón sin salida (FAILED_DEAD_END) con penalización: '{reason}'.\n"
                f"  ✓ Último intercambio ({removed} turnos) purgado del buffer para no repetir el error.\n",
                style="bold green",
            )
        )
        return CommandOutcome.HANDLED

    return handle


def _make_stats_handler(fetch: Callable[[], Any]) -> CommandHandler:
    def handle(_args: str, console: Console) -> CommandOutcome:
        console.print()
        console.print_json(json.dumps(fetch() or {}, default=str))
        console.print()
        return CommandOutcome.HANDLED

    return handle


def _goal_context_text(plan: GoalPlan) -> str:
    file_names = ", ".join(task.filename for task in plan.tasks)
    return (
        f"[Objetivo completado: '{plan.topic}'. "
        f"Directorio de trabajo activo: {plan.target_dir}. "
        f"Archivos generados: {file_names}]"
    )


def _make_goal_handler(
    execute: Callable[[str, Console], tuple[GoalPlan, GoalExecutionResult] | None],
    record_context: Callable[[str], None],
) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        if not args:
            console.print(Text("\n  usage: /goal <objective>\n", style="bold yellow"))
            return CommandOutcome.HANDLED
        executed = execute(args, console)
        if executed is not None:
            plan, result = executed
            if result.success and plan.target_dir:
                try:
                    from workspace.indexer import default_workspace_indexer

                    default_workspace_indexer.index_workspace(plan.target_dir)
                except Exception:
                    pass
                try:
                    record_context(_goal_context_text(plan))
                except Exception:
                    pass
        return CommandOutcome.HANDLED

    return handle


# -- curiosity ---------------------------------------------------------


class CuriosityBackend(Protocol):
    """The curiosity surface the ``/curiosity`` command needs."""

    def harvest(self) -> int:
        """Harvest new cues and return how many were stored."""
        ...

    def explore(self, cue_id: str) -> dict[str, Any]:
        """Explore one cue (or the next pending one) and return a report."""
        ...

    def cues(self) -> list[dict[str, Any]]:
        """Return the known curiosity seeds."""
        ...


class GatewayCuriosityBackend:
    """Curiosity over the running gateway API."""

    def __init__(self, gateway_url: str, universe_id: Callable[[], str]) -> None:
        self._gateway_url = gateway_url
        self._universe_id = universe_id

    def harvest(self) -> int:
        res = _gateway_json(
            "/api/curiosity/harvest",
            method="POST",
            data={"universe_id": self._universe_id()},
            url=self._gateway_url,
        )
        return int(res.get("harvested_count", 0)) if isinstance(res, dict) else 0

    def explore(self, cue_id: str) -> dict[str, Any]:
        res = _gateway_json(
            "/api/curiosity/explore",
            method="POST",
            data={"cue_id": cue_id} if cue_id else {},
            url=self._gateway_url,
        )
        payload = res if isinstance(res, dict) else {}
        if payload.get("status") == "ok":
            return {
                "ok": True,
                "topic": payload.get("topic"),
                "concept_id": payload.get("concept_id"),
                "heuristic_id": payload.get("heuristic_id"),
                "elapsed_ms": payload.get("elapsed_ms", 0.0),
            }
        message = str(
            payload.get("message")
            or payload.get("error")
            or "No se pudo explorar la semilla"
        )
        return {"ok": False, "error": message}

    def cues(self) -> list[dict[str, Any]]:
        res = _gateway_json("/api/curiosity/cues", method="GET", url=self._gateway_url)
        return list(res.get("cues") or []) if isinstance(res, dict) else []


class SessionCuriosityBackend:
    """Curiosity over the in-process session graph and procedural memory."""

    def __init__(self, session: ChatSession) -> None:
        self._session = session

    def _engine(self) -> Any:
        from reasoning.curiosity_engine import CuriosityEngine

        return CuriosityEngine(self._session.graph, self._session.procedural)

    def harvest(self) -> int:
        turns = self._session.monitor_for(
            self._session.universe_id
        ).get_active_buffer()
        cues = self._engine().harvest_cues_from_turns(
            turns, universe_id=self._session.universe_id
        )
        return len(cues)

    def explore(self, cue_id: str) -> dict[str, Any]:
        engine = self._engine()
        report = (
            engine.explore_cue(cue_id) if cue_id else engine.explore_next_pending_cue()
        )
        if report is not None and report.success:
            return {
                "ok": True,
                "topic": report.topic,
                "concept_id": report.concept_id,
                "heuristic_id": report.heuristic_id,
                "elapsed_ms": report.elapsed_ms,
            }
        error = (
            report.error
            if report is not None
            else "No hay semillas pendientes para explorar."
        )
        return {"ok": False, "error": error}

    def cues(self) -> list[dict[str, Any]]:
        return list(self._session.graph.fetch_curiosity_cues(limit=20))


def _make_curiosity_handler(backend: CuriosityBackend) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        subcmd, _, rest = args.partition(" ")
        subcmd = subcmd.lower() or "status"
        if subcmd == "harvest":
            harvested = backend.harvest()
            console.print(
                Text(
                    f"\n  ✓ Cosechadas {harvested} nueva(s) semilla(s) de curiosidad a partir de brechas técnicas.\n",
                    style="bold green" if harvested > 0 else "dim",
                )
            )
        elif subcmd == "explore":
            cue_id = rest.strip()
            console.print(
                Text(
                    "\n  🔍 Explorando autónomamente en CPU Pool (:8082) y SearXNG...",
                    style="bold cyan",
                )
            )
            report = backend.explore(cue_id)
            if report.get("ok"):
                elapsed = float(report.get("elapsed_ms", 0.0) or 0.0)
                console.print(
                    Text(
                        f"\n  ✓ Exploración completada: '{report.get('topic')}'\n"
                        f"  ✓ Concepto destilado: {report.get('concept_id')} en KùzuDB\n"
                        f"  ✓ Heurística procedural indexada: {report.get('heuristic_id')} ({elapsed:.0f}ms)\n",
                        style="bold green",
                    )
                )
            else:
                console.print(
                    Text(
                        f"\n  ℹ {report.get('error', 'No se pudo explorar la semilla')}\n",
                        style="yellow",
                    )
                )
        else:
            cues = backend.cues()
            if not cues:
                console.print(
                    Text(
                        "\n  ℹ No hay semillas de curiosidad registradas. Usa '/curiosity harvest' para cosechar brechas.\n",
                        style="dim",
                    )
                )
            else:
                console.print(
                    Text(
                        f"\n  === Semillas de Curiosidad Epistémica ({len(cues)}) ===",
                        style="bold cyan",
                    )
                )
                for cue in cues[:10]:
                    state_style = (
                        "bold green"
                        if cue.get("state") == "RESOLVED"
                        else "bold yellow"
                    )
                    console.print(
                        Text(
                            f"  • [{cue.get('state')}] {cue.get('topic')} (prioridad: {cue.get('priority', 0.0):.2f}, dominio: {cue.get('domain')})\n"
                            f"    Razón: {cue.get('rationale')}\n",
                            style=state_style,
                        )
                    )
        return CommandOutcome.HANDLED

    return handle


# -- mode-specific handlers -------------------------------------------


def _make_gateway_fork_handler(
    set_universe: Callable[[str], None],
) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        parts = args.split()
        if not parts:
            console.print(Text("\n  usage: /fork <new-universe-id>\n", style="bold red"))
            return CommandOutcome.HANDLED
        set_universe(parts[0])
        console.print(
            Text(
                f"\n  ✓ switched active universe to '{parts[0]}'\n",
                style="bold green",
            )
        )
        return CommandOutcome.HANDLED

    return handle


def _make_local_fork_handler(session: ChatSession) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        parts = args.split()
        if not parts:
            console.print(
                Text("\n  usage: /fork <new-universe-id> [name]\n", style="bold red")
            )
            return CommandOutcome.HANDLED
        new_id = parts[0]
        new_name = parts[1] if len(parts) > 1 else f"Session {new_id}"
        try:
            session.fork_universe(new_id, new_name)
        except ValueError as error:
            console.print(Text(f"\n  {error}\n", style="bold red"))
            return CommandOutcome.HANDLED
        console.print(Text(f"\n  ✓ forked into universe {new_id}\n", style="bold green"))
        return CommandOutcome.HANDLED

    return handle


def _parse_dialectic_args(args: str) -> tuple[str, str | None]:
    """Split ``--approach <name>`` out of the dialectic arguments.

    The option is accepted anywhere (``--approach name`` or
    ``--approach=name``); everything else is the problem text.
    """
    tokens = args.split()
    approach: str | None = None
    problem: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--approach":
            if index + 1 < len(tokens):
                approach = tokens[index + 1]
                index += 2
            else:
                index += 1
            continue
        if token.startswith("--approach="):
            approach = token.split("=", 1)[1]
            index += 1
            continue
        problem.append(token)
        index += 1
    return " ".join(problem), approach


def _make_dialectic_handler(
    gateway_url: str,
    get_universe: Callable[[], str],
) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        problem, approach = _parse_dialectic_args(args)
        if not problem:
            console.print(
                Text(
                    "\n  usage: /dialectic [--approach <enfoque>] <problema o propuesta técnica para debatir internamente>\n",
                    style="bold yellow",
                )
            )
            return CommandOutcome.HANDLED
        if approach is not None:
            # Imported here: the CLI only needs the registry to validate the
            # flag, and the reasoning package pulls in heavy dependencies.
            from reasoning.inner_dialogue import APPROACHES, DEFAULT_DIALECTIC_APPROACH

            if approach.lower() not in APPROACHES:
                console.print(
                    Text(
                        f"\n  ⚠️ Enfoque desconocido '{approach}'. Se usará "
                        f"'{DEFAULT_DIALECTIC_APPROACH}'.\n  Enfoques disponibles: "
                        f"{', '.join(sorted(APPROACHES))}\n",
                        style="bold yellow",
                    )
                )
                approach = None
        console.print(
            Text(
                f"\n  🧠 Iniciando debate dialéctico interno en universo efímero sobre: '{problem}'"
                f"{f' (enfoque: {approach})' if approach else ''}...",
                style="bold magenta",
            )
        )
        data: dict[str, Any] = {"problem": problem, "universe_id": get_universe()}
        if approach is not None:
            data["approach"] = approach
        res = _gateway_json(
            "/api/dialectic/debate",
            method="POST",
            data=data,
            url=gateway_url,
        )
        payload = res if isinstance(res, dict) else {}
        for turn in payload.get("turns") or []:
            role = str(turn.get("role", ""))
            content = str(turn.get("content", ""))
            verdict = str(turn.get("verdict", ""))
            style = (
                "bold green"
                if role == "PROPOSER"
                else ("bold red" if role == "SKEPTIC" else "bold cyan")
            )
            console.print(Text(f"\n  [{role} · {verdict}]:", style=style))
            console.print(Text(f"  {content}\n"))
        if payload.get("dead_end_identified"):
            console.print(
                Text(
                    f"  ⚠️ Callejón sin salida detectado y registrado: {payload.get('dead_end_identified')}\n",
                    style="bold red",
                )
            )
        elapsed_ms = float(payload.get("elapsed_ms", 0.0) or 0.0)
        console.print(
            Text(
                f"  ✓ Resolución destilada ({elapsed_ms:.0f}ms):\n  {payload.get('distilled_resolution')}\n",
                style="bold yellow",
            )
        )
        return CommandOutcome.HANDLED

    return handle


def _make_dream_handler(gateway_url: str) -> CommandHandler:
    def handle(args: str, console: Console) -> CommandOutcome:
        subcmd = args.lower() or "status"
        if subcmd == "cycle":
            console.print(
                Text(
                    "\n  🌙 Forzando ciclo autónomo de ensueño cognitivo...",
                    style="bold cyan",
                )
            )
            res = _gateway_json("/api/dream/cycle", method="POST", url=gateway_url)
            payload = res if isinstance(res, dict) else {}
            if payload.get("status") == "ok":
                topic_str = (
                    f" sobre '{payload.get('topic')}'" if payload.get("topic") else ""
                )
                elapsed = float(payload.get("elapsed_ms", 0.0) or 0.0)
                console.print(
                    Text(
                        f"\n  ✓ Ciclo completado{topic_str} en {elapsed:.0f}ms.\n",
                        style="bold green",
                    )
                )
            else:
                console.print(
                    Text(
                        f"\n  ℹ {payload.get('message', 'Ciclo omitido')}\n",
                        style="yellow",
                    )
                )
        else:
            res = _gateway_json("/api/dream/status", method="GET", url=gateway_url)
            payload = res if isinstance(res, dict) else {}
            console.print(
                Text(
                    f"\n  === Estado del Autonomous Dream Loop ===\n"
                    f"  • Estado: {payload.get('status')}\n"
                    f"  • En reposo (idle): {payload.get('is_idle')} ({payload.get('idle_seconds')}s sin tráfico)\n"
                    f"  • Umbral de reposo: {payload.get('idle_threshold_sec')}s\n"
                    f"  • Ciclos completados: {payload.get('cycles_completed')}\n",
                    style="bold cyan",
                )
            )
        return CommandOutcome.HANDLED

    return handle


def _make_warnings_handler(session: ChatSession) -> CommandHandler:
    def handle(_args: str, console: Console) -> CommandOutcome:
        console.print()
        prepared = session.last_prepared
        if prepared is None:
            console.print(Text("no turn has been executed yet", style="dim"))
        else:
            render_warning_banner(prepared.warnings, console)
        console.print()
        return CommandOutcome.HANDLED

    return handle


# -- mode-specific side effects ---------------------------------------


def _purge_via_gateway(
    target: str, gateway_url: str, universe_id: str
) -> tuple[str, int, str]:
    if not target or target == ":last":
        res = _gateway_json(
            f"/api/universes/{universe_id}/rollback",
            method="POST",
            url=gateway_url,
        )
        removed = int(res.get("removed_turns", 0)) if isinstance(res, dict) else 0
        return "turns", removed, universe_id
    res = _gateway_json(
        "/api/experiences/purge",
        method="POST",
        data={"query": target},
        url=gateway_url,
    )
    count = int(res.get("purged_count", 0)) if isinstance(res, dict) else 0
    return "heuristics", count, universe_id


def _purge_in_session(session: ChatSession, target: str) -> tuple[str, int, str]:
    if not target or target == ":last":
        removed = session.rollback_last_exchange(session.universe_id)
        return "turns", len(removed), session.universe_id
    return "heuristics", session.procedural.purge_heuristics(target), session.universe_id


def _reject_via_gateway(reason: str, gateway_url: str, universe_id: str) -> int:
    res = _gateway_json(
        f"/api/universes/{universe_id}/reject",
        method="POST",
        data={"reason": reason},
        url=gateway_url,
    )
    return int(res.get("removed_turns", 0)) if isinstance(res, dict) else 0


def _reject_in_session(session: ChatSession, reason: str) -> int:
    removed = session.rollback_last_exchange(session.universe_id)
    session.record_dead_end(reason, session.universe_id)
    return len(removed)


# -- router builders ---------------------------------------------------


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

    router = _build_gateway_command_router(gateway_url, get_universe, set_universe)
    prompt_session = create_interactive_prompt_session()
    while True:
        try:
            user_input = read_user_input(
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
        _stream_gateway_turn(user_input, current_universe, console, gateway_url)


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


def _consolidate_session(session: ChatSession, console: Console) -> None:
    """Consolidate the trajectory of the session into reusable heuristics.

    The post-mortem reads the rolling buffer, mines the rectified errors, the
    success patterns and the corrections of the user, and stores the lessons
    in the procedural memory of the engine.
    """
    from reasoning.post_mortem_consolidator import PostMortemConsolidator

    consolidator = PostMortemConsolidator(session=session)
    try:
        report = consolidator.consolidate_sync()
    except Exception as exc:  # noqa: BLE001 - the exit path never fails
        console.print(Text(f"\n  x the consolidation failed: {exc}\n", style="bold red"))
        return
    if report.count:
        console.print(
            Text(
                f"\n  ✓ {report.count} consolidated experiences stored "
                f"({report.events_analysed} events analysed)\n",
                style="bold green",
            )
        )
    else:
        console.print(
            Text("\n  no experience to consolidate in this session\n", style="dim")
        )


def _consolidate_via_gateway(
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> None:
    """Ask the gateway to consolidate the trajectory it owns."""
    payload = json.dumps({"universe_id": universe_id}).encode("utf-8")
    request = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/api/reflect",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        console.print(
            Text(f"\n  x the gateway could not consolidate: {exc}\n", style="bold red")
        )
        return
    count = int(body.get("count", 0) or 0)
    if count:
        console.print(
            Text(
                f"\n  ✓ {count} consolidated experiences stored "
                f"({body.get('events_analysed', 0)} events analysed)\n",
                style="bold green",
            )
        )
    else:
        console.print(
            Text("\n  no experience to consolidate in this session\n", style="dim")
        )


def _run_single_turn(
    session: ChatSession,
    message: str,
    console: Console,
    deep_exploration: bool = False,
) -> None:
    """Send one message and print the streamed reply with its telemetry."""
    if deep_exploration:
        try:
            _run_deep_exploration(session, message, console)
        except KeyboardInterrupt:
            _announce_interrupt(console)
            return
    prepared = session.prepare_turn(message)
    if prepared.warnings:
        render_warning_banner(prepared.warnings, console)

    async def _stream() -> None:
        with render_markdown_stream(console) as streamer:
            async for chunk in session.stream_prepared(prepared):
                streamer.write(chunk)

    try:
        asyncio.run(_stream())
    except KeyboardInterrupt:
        # The stream's context manager already closed the live region.
        _announce_interrupt(console)
        return
    metrics = session.client.last_metrics
    if metrics is not None:
        print_metrics(metrics, prepared.zone_counts, session.universe_id, console)


def _run_deep_exploration(
    session: ChatSession,
    message: str,
    console: Console,
) -> None:
    """Explore the message in parallel branches and record the winning one."""
    from mcp import default_registry
    from reasoning.mcts_planner import MCTSPlanner, tool_requirements

    planner = MCTSPlanner(
        session=session,
        tool_schemas=tool_requirements(default_registry.get_tool_schemas()),
    )
    console.print(
        Text("Exploracion profunda: forzando ramas paralelas...", style="dim cyan")
    )
    outcome = planner.explore_sync(message, trigger="cli")
    if outcome.ok and outcome.winner is not None:
        console.print(
            Text(
                f"Rama ganadora: {outcome.winner.universe_id} "
                f"(puntuacion {outcome.winner.score:.3f}, "
                f"{len(outcome.pruned_universes)} ramas podadas).",
                style="green",
            )
        )
    else:
        console.print(
            Text(
                "Ninguna rama produjo una respuesta; se continua por la via lineal.",
                style="yellow",
            )
        )


def _run_repl(session: ChatSession, console: Console) -> None:
    """Run the interactive loop until the user leaves."""
    console.print(
        Text(
            "Type a message and press enter. Commands: /goal, /think, /command, /fork, /stats, /warnings, /reflect, /help, /exit (type '/' for menu)",
            style="dim",
        )
    )
    router = _build_local_command_router(session)
    prompt_session = create_interactive_prompt_session()
    while True:
        try:
            user_input = read_user_input(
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
        _run_single_turn(session, user_input, console)


def register_chat_commands(app: typer.Typer) -> None:
    """Register the ``chat`` and ``goal`` commands on ``app``."""
    app.command()(chat)
    app.command()(goal)
