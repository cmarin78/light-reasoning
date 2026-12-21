"""The slash-command grammar shared by both REPLs and its handlers."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, TypeAlias

import rich.box
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from cli.display import (
    render_tool_call_result,
    render_tool_call_start,
    render_warning_banner,
)
from cli.prompt import print_command_help
from cli.runtime import _gateway_json
from core.session import ChatSession
from reasoning.goal_orchestrator import GoalExecutionResult, GoalPlan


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
