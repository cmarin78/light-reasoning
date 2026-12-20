"""Graph inspection commands: audit, history, stats and dead ends."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cli.display import get_console
from cli.runtime import (
    DEFAULT_DB_PATH,
    DEFAULT_GATEWAY_URL,
    _gateway_json,
    _gateway_online,
    _open_graph,
    _use_gateway,
)
from storage.kuzu_graph import KuzuGraphEngine


def register_graph_commands(app: typer.Typer) -> None:
    """Register the ``graph`` command group on ``app``."""
    app.command()(graph)


def _dead_end_entries(graph: KuzuGraphEngine) -> list[dict[str, Any]]:
    """Return every ``FAILED_DEAD_END`` concept with its provenance."""
    rows = graph.fetch_query(
        "MATCH (c:Concept) WHERE c.state = $state RETURN c.id, c.name, c.penalty_weight",
        {"state": "FAILED_DEAD_END"},
    )
    entries: list[dict[str, Any]] = []
    for row in rows:
        concept_id = str(row[0])
        origins = graph.fetch_dead_end_origins([concept_id])
        entries.append(
            {
                "concept_id": concept_id,
                "name": str(row[1]),
                "penalty_weight": float(row[2] or 0.0),
                "origin_universe_id": origins[0]["origin_universe_id"] if origins else "",
                "rationale": origins[0]["rationale"] if origins else "",
            }
        )
    entries.sort(key=lambda entry: -float(entry["penalty_weight"]))
    return entries

def graph(
    action: str = typer.Argument(
        "stats", help="stats | dead-ends | audit | history | revalidate"
    ),
    domain: str = typer.Option("", help="Restrict the statistics to a domain."),
    universe_id: str = typer.Option("", help="Optional universe filter for audit/history."),
    valid_at_ms: int = typer.Option(0, help="Valid-time epoch ms for bi-temporal history (0 = now)."),
    recorded_at_ms: int = typer.Option(0, help="Recorded-at epoch ms for bi-temporal history (0 = now)."),
    limit: int = typer.Option(10, help="Maximum dead ends to revalidate."),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
) -> None:
    """Inspect, audit, or time-travel the reasoning graph."""
    console = get_console()
    normalised = action.strip().lower()
    # Read-only / gateway-backed paths avoid KùzuDB exclusive file lock conflicts.
    if normalised == "stats" and _use_gateway(db_path) and _graph_stats_from_gateway(domain, console):
        return
    if (
        normalised in {"dead-ends", "deadends"}
        and _use_gateway(db_path)
        and _graph_dead_ends_from_gateway(console)
    ):
        return
    if normalised == "audit" and _use_gateway(db_path) and _graph_audit_from_gateway(universe_id, console):
        return
    if (
        normalised == "history"
        and _use_gateway(db_path)
        and _graph_history_from_gateway(universe_id, valid_at_ms, recorded_at_ms, console)
    ):
        return
    engine = _open_graph(db_path)
    try:
        if normalised == "stats":
            _graph_stats(engine, domain, console)
            return
        if normalised in {"dead-ends", "deadends"}:
            _graph_dead_ends(engine, console)
            return
        if normalised == "audit":
            _graph_audit(engine, universe_id or None, console)
            return
        if normalised == "history":
            _graph_history(
                engine,
                universe_id or None,
                valid_at_ms or None,
                recorded_at_ms or None,
                console,
            )
            return
        if normalised == "revalidate":
            _graph_revalidate(engine, limit, console)
            return
        console.print(Text(f"unknown action: {action}", style="red"))
        raise typer.Exit(code=2)
    finally:
        engine.close()

def _graph_audit_from_gateway(universe_id: str, console: Console) -> bool:
    """Trigger symbolic reasoning audit via the running gateway."""
    if not _gateway_online():
        return False
    query = f"?universe_id={universe_id}" if universe_id else ""
    req = urllib.request.Request(
        f"{DEFAULT_GATEWAY_URL.rstrip('/')}/api/graph/audit{query}",
        data=b"",
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            if int(resp.status) != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False
    _render_audit_table(payload.get("inferences", []), console, via_gateway=True)
    return True

def _graph_audit(engine: KuzuGraphEngine, universe_id: str | None, console: Console) -> None:
    """Run deterministic symbolic rules directly against KùzuDB."""
    from reasoning.engine import DeterministicRuleEngine

    reasoner = DeterministicRuleEngine()
    results = reasoner.apply_to_kuzu(engine, universe_id=universe_id)
    inferences = [
        {
            "rule_id": res.rule_id,
            "rule_name": res.rule_name,
            "conclusion": str(res.derived_fact),
            "explanation": res.format_explanation(),
            "confidence": res.confidence,
        }
        for res in results
    ]
    _render_audit_table(inferences, console, via_gateway=False)

def _render_audit_table(
    inferences: list[dict[str, Any]],
    console: Console,
    *,
    via_gateway: bool,
) -> None:
    if not inferences:
        console.print(Text("No invariant violations or new symbolic deductions.", style="green"))
        if via_gateway:
            console.print(Text("served by the running Synap gateway", style="dim"))
        return
    table = Table(title="Symbolic Reasoning Audit", header_style="bold magenta", expand=False)
    table.add_column("Rule", style="bold")
    table.add_column("Conclusion", style="yellow")
    table.add_column("Explanation")
    for item in inferences:
        table.add_row(
            f"{item.get('rule_id', '')} ({item.get('rule_name', '')})",
            str(item.get("conclusion", "")),
            str(item.get("explanation", "")),
        )
    console.print(table)
    if via_gateway:
        console.print(Text("served by the running Synap gateway", style="dim"))

def _graph_history_from_gateway(
    universe_id: str,
    valid_at_ms: int,
    recorded_at_ms: int,
    console: Console,
) -> bool:
    """Fetch a bi-temporal snapshot from the running gateway."""
    if not _gateway_online():
        return False
    params: list[str] = []
    if universe_id:
        params.append(f"universe_id={universe_id}")
    if valid_at_ms:
        params.append(f"valid_at_ms={valid_at_ms}")
    if recorded_at_ms:
        params.append(f"recorded_at_ms={recorded_at_ms}")
    qs = f"?{'&'.join(params)}" if params else ""
    payload = _gateway_json(f"/api/graph/as-of{qs}")
    if not isinstance(payload, dict):
        return False
    _render_history_table(payload, console, via_gateway=True)
    return True

def _graph_history(
    engine: KuzuGraphEngine,
    universe_id: str | None,
    valid_at_ms: int | None,
    recorded_at_ms: int | None,
    console: Console,
) -> None:
    """Query a bi-temporal snapshot directly against KùzuDB."""
    snapshot = engine.query_as_of(
        universe_id=universe_id,
        as_of_valid_time=valid_at_ms,
        as_of_recorded_at=recorded_at_ms,
    )
    _render_history_table(snapshot, console, via_gateway=False)

def _graph_revalidate(engine: KuzuGraphEngine, limit: int, console: Console) -> None:
    """Re-check a bounded batch of stale environmental dead ends.

    No tool is executed here: the command refreshes the environment fingerprint
    of the selected dead ends so they stop being stale. A caller that can prove
    a path now succeeds uses :meth:`KuzuGraphEngine.revalidate_dead_ends` with
    the ``SUPERSEDES`` reconciliation instead.
    """
    from inference.config import environment_fingerprint

    fingerprint = environment_fingerprint()
    report = engine.revalidate_dead_ends(fingerprint, limit=limit)
    table = Table(title="Dead-end revalidation", header_style="bold red", expand=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Environment fingerprint", fingerprint)
    table.add_row("Limit", str(report["limit"]))
    table.add_row("Examined", str(report["examined"]))
    table.add_row("Revalidated", str(report["revalidated"]))
    table.add_row("Superseded", str(report["superseded"]))
    table.add_row("Protected (durable)", str(report["protected"]))
    console.print(table)


def _render_history_table(
    snapshot: dict[str, Any],
    console: Console,
    *,
    via_gateway: bool,
) -> None:
    concepts = snapshot.get("concepts", [])
    decisions = snapshot.get("decisions", [])
    table = Table(
        title=f"Bi-Temporal Snapshot (valid_at={snapshot.get('as_of_valid_time')} | recorded_at={snapshot.get('as_of_recorded_at')})",
        header_style="bold cyan",
        expand=False,
    )
    table.add_column("Kind", style="bold")
    table.add_column("ID")
    table.add_column("Name / Summary")
    table.add_column("State", style="yellow")
    for c in concepts[:25]:
        table.add_row("Concept", str(c.get("id", "")), str(c.get("name", "")), str(c.get("state", "")))
    for d in decisions[:25]:
        table.add_row("Decision", str(d.get("id", "")), str(d.get("summary", ""))[:60], str(d.get("state", "")))
    console.print(table)
    console.print(
        Text(
            f"Total active at snapshot: {len(concepts)} concepts, {len(decisions)} decisions",
            style="dim",
        )
    )
    if via_gateway:
        console.print(Text("served by the running Synap gateway", style="dim"))

def _graph_stats_from_gateway(domain: str, console: Console) -> bool:
    """Render the graph statistics served by the running gateway."""
    if not _gateway_online():
        return False
    payload = _gateway_json("/api/graph/stats")
    if not isinstance(payload, dict):
        return False

    table = Table(title="Synap graph", header_style="bold cyan", expand=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for label, key in (
        ("Concepts", "concepts"),
        ("Correlation edges", "correlation_edges"),
        ("Active universes", "universes"),
        ("Episodic events", "episodic_events"),
        ("Decisions", "decisions"),
    ):
        table.add_row(label, str(payload.get(key, 0)))
    if domain:
        table.add_row(f"Domain filter", domain)
    console.print(table)
    console.print(Text("served by the running Synap gateway", style="dim"))
    return True

def _graph_dead_ends_from_gateway(console: Console) -> bool:
    """Render the dead ends served by the running gateway."""
    if not _gateway_online():
        return False
    payload = _gateway_json("/api/graph/dead-ends")
    if not isinstance(payload, dict):
        return False
    entries = payload.get("dead_ends")
    if not isinstance(entries, list):
        return False
    if not entries:
        console.print(Text("no dead ends recorded", style="dim"))
        return True

    table = Table(title="Known dead ends", header_style="bold red", expand=False)
    table.add_column("Concept", style="bold yellow")
    table.add_column("Origin", style="dim")
    table.add_column("Penalty", justify="right", style="bold red")
    table.add_column("Rationale", style="yellow")
    for entry in entries:
        table.add_row(
            f"⚠ {entry.get('concept_id', '')}",
            str(entry.get("origin_universe_id") or "—"),
            f"{float(entry.get('penalty_weight', 0.0)):.2f}",
            str(entry.get("rationale") or "—"),
        )
    console.print(table)
    console.print(Text("served by the running Synap gateway", style="dim"))
    return True

def _graph_stats(engine: KuzuGraphEngine, domain: str, console: Console) -> None:
    """Render the graph statistics."""
    concepts = engine.count_rows("Concept")
    edges = engine.count_rows("CORRELATES_WITH")
    universes = engine.count_rows("Universe")
    events = engine.count_rows("EpisodicEvent")
    decisions = engine.count_rows("Decision")
    dead_ends = len(_dead_end_entries(engine))
    from inference.config import environment_fingerprint

    environment = engine.dead_end_environment_stats(environment_fingerprint())

    table = Table(title="Synap graph", header_style="bold cyan", expand=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Concepts", str(concepts))
    table.add_row("Correlation edges", str(edges))
    table.add_row("Active universes", str(universes))
    table.add_row("Known dead ends", str(dead_ends))
    table.add_row("Stale dead ends", str(environment["stale"]))
    table.add_row("Revalidated dead ends", str(environment["revalidated"]))
    table.add_row("Superseded dead ends", str(environment["superseded"]))
    table.add_row("Episodic events", str(events))
    table.add_row("Decisions", str(decisions))
    if domain:
        scoped = engine.fetch_query(
            "MATCH (c:Concept) WHERE c.domain = $domain RETURN count(c)",
            {"domain": domain},
        )
        table.add_row(f"Concepts in '{domain}'", str(int(scoped[0][0]) if scoped else 0))
    console.print(table)

def _graph_dead_ends(engine: KuzuGraphEngine, console: Console) -> None:
    """Render the recorded dead ends."""
    entries = _dead_end_entries(engine)
    if not entries:
        console.print(Text("no dead ends recorded", style="dim"))
        return
    table = Table(title="Known dead ends", header_style="bold red", expand=False)
    table.add_column("Concept", style="bold yellow")
    table.add_column("Origin", style="dim")
    table.add_column("Penalty", justify="right", style="bold red")
    table.add_column("Rationale", style="yellow")
    for entry in entries:
        table.add_row(
            f"⚠ {entry['concept_id']}",
            str(entry["origin_universe_id"] or "—"),
            f"{float(entry['penalty_weight']):.2f}",
            str(entry["rationale"] or "—"),
        )
    console.print(table)
