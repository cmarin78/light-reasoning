"""Slash commands that drive cognition: fork, dialectic and dream."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.text import Text

from cli.repl.router import CommandHandler, CommandOutcome
from cli.repl.seams import gateway_json
from core.session import ChatSession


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
        res = gateway_json(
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
            res = gateway_json("/api/dream/cycle", method="POST", url=gateway_url)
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
            res = gateway_json("/api/dream/status", method="GET", url=gateway_url)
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
