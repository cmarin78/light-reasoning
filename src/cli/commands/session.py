"""Session commands: list, inspect and fork persisted conversation sessions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cli.display import get_console
from cli.runtime import (
    DEFAULT_DB_PATH,
    DEFAULT_WAL_PATH,
    _gateway_json,
    _gateway_online,
    _open_graph,
    _use_gateway,
)
from storage.episodic_log import EpisodicWAL
from storage.kuzu_graph import KuzuGraphEngine


def register_session_commands(app: typer.Typer) -> None:
    """Register the ``session`` command group on ``app``."""
    app.command()(session)


def _universe_lineages(graph: KuzuGraphEngine) -> list[dict[str, Any]]:
    """Return the lineage of every universe of the graph."""
    rows = graph.fetch_query(
        "MATCH (u:Universe) RETURN u.id, u.name, u.created_at, u.metadata"
    )
    lineages: list[dict[str, Any]] = []
    for row in rows:
        metadata: dict[str, Any] = {}
        raw = row[3]
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {}
            if isinstance(parsed, dict):
                metadata.update(parsed)
        lineages.append(
            {
                "universe_id": str(row[0]),
                "name": str(row[1]),
                "created_at": int(row[2]) if row[2] is not None else 0,
                "parent_universe_id": metadata.get("parent_universe_id"),
            }
        )
    lineages.sort(key=lambda entry: str(entry["universe_id"]))
    return lineages

def session(
    action: str = typer.Argument("list", help="list | fork"),
    universe_id: str = typer.Argument("", help="Parent universe (fork)."),
    parent_id: str = typer.Argument("", help="New universe id (fork)."),
    new_id: str = typer.Option("", "--new-id", help="Explicit id of the new universe."),
    name: str = typer.Option("", help="Name of the new universe."),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
    wal_path: str = typer.Option(DEFAULT_WAL_PATH, help="DuckDB episodic log path."),
) -> None:
    """Inspect the universes or fork a branch."""
    console = get_console()
    normalised = action.strip().lower()
    if normalised == "list":
        # Read-only: prefer the running gateway to avoid the KùzuDB file lock.
        if _use_gateway(db_path) and _session_list_from_gateway(console):
            return
    graph = _open_graph(db_path)
    wal = _open_wal(wal_path)
    try:
        if normalised == "list":
            _session_list(graph, wal, console)
            return
        if normalised == "fork":
            parent = universe_id or parent_id
            child = new_id or (parent_id if parent_id and universe_id else "")
            if not parent or not child:
                console.print(
                    Text(
                        "usage: synap session fork <parent-universe-id> <new-universe-id>",
                        style="red",
                    )
                )
                raise typer.Exit(code=2)
            _session_fork(graph, parent, child, name or f"Session {child}", console)
            return
        console.print(Text(f"unknown action: {action}", style="red"))
        raise typer.Exit(code=2)
    finally:
        wal.close()
        graph.close()

def _open_wal(wal_path: str) -> EpisodicWAL:
    """Open the episodic log, tolerating a missing file."""
    path = Path(wal_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return EpisodicWAL(str(path))

def _session_list_from_gateway(console: Console) -> bool:
    """Render the universe table from the running gateway.

    Returns ``False`` when no gateway answers, so the caller falls back to the
    direct database access.
    """
    if not _gateway_online():
        return False
    payload = _gateway_json("/api/universes")
    if not isinstance(payload, dict):
        return False
    universes = payload.get("universes")
    if not isinstance(universes, list):
        return False
    details = payload.get("details")
    records = details if isinstance(details, list) else []

    table = Table(title="Synap universes", header_style="bold cyan", expand=False)
    table.add_column("Universe", style="bold")
    table.add_column("Name")
    table.add_column("Parent", style="dim")
    table.add_column("Events", justify="right")
    table.add_column("Decisions", justify="right")
    if records:
        for record in records:
            table.add_row(
                str(record.get("id", "")),
                str(record.get("name", "")),
                str(record.get("parent_universe_id") or "—"),
                str(record.get("events", 0)),
                str(record.get("decisions", 0)),
            )
    else:
        for universe in universes:
            table.add_row(str(universe), str(universe), "—", "—", "—")
    console.print(table)
    console.print(
        Text("served by the running Synap gateway", style="dim")
    )
    return True

def _session_list(
    graph: KuzuGraphEngine,
    wal: EpisodicWAL,
    console: Console,
) -> None:
    """Render the universe table."""
    lineages = _universe_lineages(graph)
    table = Table(title="Synap universes", header_style="bold cyan", expand=False)
    table.add_column("Universe", style="bold")
    table.add_column("Name")
    table.add_column("Parent", style="dim")
    table.add_column("Turns", justify="right")
    table.add_column("Events", justify="right")
    table.add_column("Decisions", justify="right")
    for lineage in lineages:
        universe = str(lineage["universe_id"])
        events = graph.fetch_query(
            """
            MATCH (u:Universe {id: $id})-[:CONTAINS]->(e:EpisodicEvent)
            RETURN count(e)
            """,
            {"id": universe},
        )
        decisions = graph.fetch_query(
            """
            MATCH (u:Universe {id: $id})-[:CONTAINS]->(d:Decision)
            RETURN count(d)
            """,
            {"id": universe},
        )
        table.add_row(
            universe,
            str(lineage["name"]),
            str(lineage["parent_universe_id"] or "—"),
            str(wal.count_events(universe)),
            str(int(events[0][0]) if events else 0),
            str(int(decisions[0][0]) if decisions else 0),
        )
    if not lineages:
        console.print(Text("no universes yet — start one with `synap chat`", style="dim"))
        return
    console.print(table)

def _session_fork(
    graph: KuzuGraphEngine,
    parent: str,
    child: str,
    child_name: str,
    console: Console,
) -> None:
    """Fork a universe branch."""
    from multiverse.universe_branch import UniverseBranch

    metadata = graph.fetch_universe_metadata(parent)
    if metadata is None:
        console.print(Text(f"unknown universe: {parent}", style="red"))
        raise typer.Exit(code=2)
    branch = UniverseBranch(
        parent,
        str(metadata.get("name", parent)),
        metadata.get("parent_universe_id"),
        engine=graph,
        created_at=int(metadata.get("created_at", 0)) or None,
    )
    forked = branch.fork(child, child_name)
    console.print(
        Panel(
            Text(
                f"forked {parent} → {forked.universe_id}\n"
                f"inherited decisions: {len(forked.export_snapshot().get('decisions', []))}",
                style="green",
            ),
            border_style="green",
            expand=False,
        )
    )
