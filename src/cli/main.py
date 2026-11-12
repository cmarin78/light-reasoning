"""Synap command line interface.

Registered as the ``synap`` console script (``synap = "cli.main:app"``):

* ``synap chat`` — interactive streaming REPL inside a universe;
* ``synap session list|fork`` — universe lifecycle and lineage;
* ``synap graph stats|dead-ends`` — inspection of the reasoning graph;
* ``synap server start|stop|status`` — supervision of ``llama-server``.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cli.chat_session import SYSTEM_MANIFEST, ChatSession
from cli.display import (
    get_console,
    print_banner,
    print_metrics,
    render_markdown_stream,
    render_warning_banner,
)
from inference.llama_server_manager import LlamaServerError, LlamaServerManager
from storage.episodic_log import EpisodicWAL
from storage.kuzu_graph import KuzuGraphEngine

__all__ = ["app", "main"]

DEFAULT_DB_PATH: Final[str] = "./data/kuzu_reasoning_graph"
DEFAULT_WAL_PATH: Final[str] = "./data/episodic_wal.duckdb"
DEFAULT_SERVER_URL: Final[str] = "http://127.0.0.1:8081"
DEFAULT_MODEL: Final[str] = (
    "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    if os.path.exists("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf")
    else "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
)
DEFAULT_DRAFT_MODEL: Final[str] = "models/Qwen2.5-0.5B-Instruct-Q8_0.gguf"
SERVER_STATE_PATH: Final[str] = "./data/synap_server.json"

#: Default endpoint of the local Synap gateway (``synap api``).
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"

app = typer.Typer(
    name="synap",
    help="Synap: Universal Reasoning Graph & Infinite Context Orchestrator",
    no_args_is_help=True,
    add_completion=False,
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _server_state_path() -> Path:
    return Path(SERVER_STATE_PATH)


def _read_server_state() -> dict[str, Any]:
    path = _server_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _write_server_state(state: dict[str, Any]) -> None:
    path = _server_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _clear_server_state() -> None:
    path = _server_state_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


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


def _open_graph(db_path: str) -> KuzuGraphEngine:
    return KuzuGraphEngine(db_path)


# ----------------------------------------------------------------------
# Gateway fallback
# ----------------------------------------------------------------------
# KùzuDB takes an exclusive file lock, so a read-only CLI command would fail
# with "Could not set lock on file" while ``synap api`` is serving the same
# database. The CLI therefore asks the running gateway first and only opens
# the database itself when no gateway answers.
def _use_gateway(db_path: str, url: str = DEFAULT_GATEWAY_URL) -> bool:
    """Return whether the gateway may answer for ``db_path``.

    The gateway only serves the default database, so a command aimed at
    another path must open it directly.
    """
    if os.path.abspath(db_path) != os.path.abspath(DEFAULT_DB_PATH):
        return False
    return _gateway_online(url)


def _gateway_online(url: str = DEFAULT_GATEWAY_URL, timeout: float = 0.4) -> bool:
    """Return whether the Synap gateway answers its health endpoint."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as response:
            return int(response.status) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _gateway_json(path: str, url: str = DEFAULT_GATEWAY_URL, timeout: float = 2.0) -> Any:
    """Fetch a JSON document from the gateway, or ``None`` when unreachable."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}{path}", timeout=timeout) as response:
            if int(response.status) != 200:
                return None
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------
@app.command()
def chat(
    universe_id: str = typer.Option("univ-default", help="Universe to chat in."),
    simulated: bool = typer.Option(
        False, "--simulated", help="Force the offline RTX 4060 Ti simulator."
    ),
    server_url: str = typer.Option(DEFAULT_SERVER_URL, help="llama-server base URL."),
    message: str = typer.Option(
        "", "--message", "-m", help="Send a single message and exit."
    ),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
    wal_path: str = typer.Option(DEFAULT_WAL_PATH, help="DuckDB episodic log path."),
) -> None:
    """Start the interactive chat REPL inside a universe."""
    console = get_console()
    print_banner(console)
    session = ChatSession(
        universe_id=universe_id,
        db_path=db_path,
        wal_path=wal_path,
        server_url=server_url,
        offline_simulation=simulated,
    )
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
            _run_single_turn(session, message, console)
            return
        _run_repl(session, console)
    finally:
        session.close()


def _run_single_turn(session: ChatSession, message: str, console: Console) -> None:
    """Send one message and print the streamed reply with its telemetry."""
    prepared = session.prepare_turn(message)
    if prepared.warnings:
        render_warning_banner(prepared.warnings, console)

    async def _stream() -> None:
        with render_markdown_stream(console) as streamer:
            async for chunk in session.stream_prepared(prepared):
                streamer.write(chunk)

    asyncio.run(_stream())
    metrics = session.client.last_metrics
    if metrics is not None:
        print_metrics(metrics, prepared.zone_counts, session.universe_id, console)


def _run_repl(session: ChatSession, console: Console) -> None:
    """Run the interactive loop until the user leaves."""
    console.print(
        Text(
            "Type a message and press enter. Commands: /fork <new-id> [name], "
            "/stats, /warnings, /exit",
            style="dim",
        )
    )
    while True:
        try:
            user_input = console.input("[bold cyan]you ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            return
        if user_input.startswith("/fork"):
            parts = user_input.split()
            if len(parts) < 2:
                console.print(Text("usage: /fork <new-universe-id> [name]", style="red"))
                continue
            new_id = parts[1]
            new_name = parts[2] if len(parts) > 2 else f"Session {new_id}"
            try:
                session.fork_universe(new_id, new_name)
            except ValueError as error:
                console.print(Text(str(error), style="red"))
                continue
            console.print(Text(f"forked into universe {new_id}", style="green"))
            continue
        if user_input == "/stats":
            console.print_json(json.dumps(session.get_session_stats(), default=str))
            continue
        if user_input == "/warnings":
            prepared = session.last_prepared
            if prepared is None:
                console.print(Text("no turn has been executed yet", style="dim"))
            else:
                render_warning_banner(prepared.warnings, console)
            continue
        _run_single_turn(session, user_input, console)


@app.command()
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


@app.command()
def graph(
    action: str = typer.Argument("stats", help="stats | dead-ends"),
    domain: str = typer.Option("", help="Restrict the statistics to a domain."),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
) -> None:
    """Inspect the reasoning graph."""
    console = get_console()
    normalised = action.strip().lower()
    # Read-only: prefer the running gateway to avoid the KùzuDB file lock.
    if normalised == "stats" and _use_gateway(db_path) and _graph_stats_from_gateway(domain, console):
        return
    if (
        normalised in {"dead-ends", "deadends"}
        and _use_gateway(db_path)
        and _graph_dead_ends_from_gateway(console)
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
        console.print(Text(f"unknown action: {action}", style="red"))
        raise typer.Exit(code=2)
    finally:
        engine.close()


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

    table = Table(title="Synap graph", header_style="bold cyan", expand=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Concepts", str(concepts))
    table.add_row("Correlation edges", str(edges))
    table.add_row("Active universes", str(universes))
    table.add_row("Known dead ends", str(dead_ends))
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


@app.command()
def server(
    action: str = typer.Argument("status", help="start | stop | status"),
    model: str = typer.Option(DEFAULT_MODEL, help="Main GGUF model."),
    draft_model: str = typer.Option(DEFAULT_DRAFT_MODEL, help="Speculative draft GGUF."),
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(8081, help="Bind port."),
    timeout: float = typer.Option(60.0, help="Seconds to wait for readiness."),
) -> None:
    """Supervise the local llama-server process."""
    console = get_console()
    normalised = action.strip().lower()
    if normalised == "start":
        _server_start(model, draft_model, host, port, timeout, console)
        return
    if normalised == "stop":
        _server_stop(console)
        return
    if normalised == "status":
        _server_status(console)
        return
    console.print(Text(f"unknown action: {action}", style="red"))
    raise typer.Exit(code=2)


def _server_start(
    model: str,
    draft_model: str,
    host: str,
    port: int,
    timeout: float,
    console: Console,
) -> None:
    """Launch llama-server and record its state."""
    state = _read_server_state()
    pid = state.get("pid")
    if isinstance(pid, int) and _process_alive(pid):
        console.print(Text(f"llama-server already running (pid {pid})", style="yellow"))
        return
    manager = LlamaServerManager(
        model_path=model,
        draft_model_path=draft_model or None,
        host=host,
        port=port,
    )
    try:
        manager.start()
    except LlamaServerError as error:
        console.print(Text(str(error), style="red"))
        raise typer.Exit(code=1) from error
    ready = manager.wait_until_ready(timeout_sec=timeout)
    _write_server_state(
        {
            "pid": manager.pid,
            "host": host,
            "port": port,
            "model": model,
            "draft_model": draft_model,
            "ready": ready,
            "started_at": int(time.time()),
        }
    )
    if ready:
        console.print(
            Text(f"llama-server ready on http://{host}:{port} (pid {manager.pid})", style="green")
        )
        return
    console.print(
        Text(
            f"llama-server started (pid {manager.pid}) but not ready after {timeout:.0f}s — "
            "see the server logs.",
            style="yellow",
        )
    )


def _server_stop(console: Console) -> None:
    """Stop the supervised llama-server process."""
    state = _read_server_state()
    pid = state.get("pid")
    if not isinstance(pid, int) or not _process_alive(pid):
        _clear_server_state()
        console.print(Text("no running llama-server", style="dim"))
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as error:
        console.print(Text(f"failed to stop llama-server: {error}", style="red"))
        raise typer.Exit(code=1) from error
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and _process_alive(pid):
        time.sleep(0.1)
    if _process_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    _clear_server_state()
    console.print(Text(f"stopped llama-server (pid {pid})", style="green"))


def _server_status(console: Console) -> None:
    """Report the state of the supervised llama-server process."""
    state = _read_server_state()
    if not state:
        console.print(Text("llama-server is not supervised", style="dim"))
        return
    pid = state.get("pid")
    alive = isinstance(pid, int) and _process_alive(pid)
    table = Table(title="llama-server", header_style="bold cyan", expand=False)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Process", "running" if alive else "stopped")
    table.add_row("PID", str(pid))
    table.add_row("Endpoint", f"http://{state.get('host', '127.0.0.1')}:{state.get('port', 8081)}")
    table.add_row("Model", str(state.get("model", "")))
    table.add_row("Draft model", str(state.get("draft_model", "")))
    console.print(table)


@app.command(name="api")
def api(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
    wal_path: str = typer.Option(DEFAULT_WAL_PATH, help="DuckDB episodic log path."),
    server_url: str = typer.Option(DEFAULT_SERVER_URL, help="llama-server base URL."),
    uploads_dir: str = typer.Option("./data/uploads", help="Directory for uploaded attachments."),
) -> None:
    """Launch the OpenAI-compatible Synap Cognitive API Gateway."""
    import uvicorn
    from gateway.server import create_app

    console = get_console()
    console.print(
        Panel(
            Text(
                f"Synap OpenAI-compatible Cognitive Gateway\n"
                f"Listening on: http://{host}:{port}\n"
                f"Forwarding cognitive context to: {server_url}\n"
                f"OpenAI endpoint: http://{host}:{port}/v1/chat/completions",
                style="bold green",
            ),
            title="Synap Gateway",
            border_style="green",
        )
    )
    gateway_app = create_app(
        db_path=db_path,
        wal_path=wal_path,
        server_url=server_url,
        uploads_dir=uploads_dir,
    )
    uvicorn.run(gateway_app, host=host, port=port, log_level="info")


def main() -> None:
    """Entry point of the ``synap`` console script."""
    app()


if __name__ == "__main__":
    main()
