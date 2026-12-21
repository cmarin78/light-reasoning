"""Slash commands that only render output or wrap a shared callback."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import rich.box
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from cli.display import render_tool_call_result, render_tool_call_start
from cli.prompt import print_command_help
from cli.repl.router import CommandHandler, CommandOutcome
from cli.repl.seams import execute_host_command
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
    execute_host_command(args, console)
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
