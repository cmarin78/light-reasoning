"""Slash commands for the memory buffer: purge, reject and warnings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.text import Text

from cli.display import render_warning_banner
from cli.repl.router import CommandHandler, CommandOutcome
from cli.repl.seams import gateway_json
from core.session import ChatSession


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


def _purge_via_gateway(
    target: str, gateway_url: str, universe_id: str
) -> tuple[str, int, str]:
    if not target or target == ":last":
        res = gateway_json(
            f"/api/universes/{universe_id}/rollback",
            method="POST",
            url=gateway_url,
        )
        removed = int(res.get("removed_turns", 0)) if isinstance(res, dict) else 0
        return "turns", removed, universe_id
    res = gateway_json(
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
    res = gateway_json(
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
