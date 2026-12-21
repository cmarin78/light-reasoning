"""The ``/curiosity`` command and its gateway/in-session backends."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from rich.console import Console
from rich.text import Text

from cli.repl.router import CommandHandler, CommandOutcome
from cli.repl.seams import gateway_json
from core.session import ChatSession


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
        res = gateway_json(
            "/api/curiosity/harvest",
            method="POST",
            data={"universe_id": self._universe_id()},
            url=self._gateway_url,
        )
        return int(res.get("harvested_count", 0)) if isinstance(res, dict) else 0

    def explore(self, cue_id: str) -> dict[str, Any]:
        res = gateway_json(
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
        res = gateway_json("/api/curiosity/cues", method="GET", url=self._gateway_url)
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
