"""Status and TUI commands: process overview and the interactive launcher."""

from __future__ import annotations

import os
import subprocess
import urllib.request

import typer
from rich.console import Console
from rich.table import Table

from cli.agents import launch_hermes_tui
from cli.display import get_console
from inference import config as inference_config
from cli.runtime import (
    DEFAULT_CPU_SERVER_URL,
    DEFAULT_DB_PATH,
    DEFAULT_GATEWAY_URL,
    DEFAULT_SEARXNG_URL,
    DEFAULT_SERVER_URL,
    DEFAULT_WAL_PATH,
    _gateway_json,
    _process_alive,
    _probe_llama_server,
    _read_gateway_state,
)


def register_status_commands(app: typer.Typer) -> None:
    """Register the ``status``, ``tui`` and ``identity`` commands on ``app``."""
    app.command()(status)
    app.command()(tui)
    app.command()(identity)


def _render_status(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    gpu_server_url: str = DEFAULT_SERVER_URL,
    cpu_server_url: str = DEFAULT_CPU_SERVER_URL,
    searxng_url: str = DEFAULT_SEARXNG_URL,
    db_path: str = DEFAULT_DB_PATH,
    console: Console | None = None,
) -> None:
    """Render the cluster status table."""
    if console is None:
        console = get_console()
    table = Table(title="Synap Cognitive Cluster Status", header_style="bold cyan", expand=False)
    table.add_column("Component", style="bold")
    table.add_column("Endpoint")
    table.add_column("Status")
    table.add_column("Loaded Model / Details", style="yellow")

    # 1. GPU Master Server
    gpu_props = _probe_llama_server(gpu_server_url)
    if gpu_props is not None:
        model_name = str(gpu_props.get("model_alias") or gpu_props.get("model_path") or "Qwen 2.5 14B")
        ftype = str(gpu_props.get("model_ftype") or "")
        slots = str(gpu_props.get("total_slots") or 2)
        table.add_row(
            "GPU Master Server",
            gpu_server_url,
            "[bold green]ONLINE[/bold green]",
            f"{model_name} ({ftype}, {slots} slots, {inference_config.HARDWARE_GPU_LABEL})",
        )
    else:
        table.add_row("GPU Master Server", gpu_server_url, "[bold red]OFFLINE[/bold red]", "—")

    # 2. CPU Worker Pool
    cpu_props = _probe_llama_server(cpu_server_url)
    if cpu_props is not None:
        model_name = str(cpu_props.get("model_alias") or cpu_props.get("model_path") or "Qwen 2.5 3B")
        ftype = str(cpu_props.get("model_ftype") or "Q8_0")
        slots = str(cpu_props.get("total_slots") or 4)
        table.add_row(
            "CPU Worker Pool",
            cpu_server_url,
            "[bold green]ONLINE[/bold green]",
            f"{model_name} ({ftype}, {slots} slots, {inference_config.HARDWARE_RAM_LABEL})",
        )
    else:
        table.add_row("CPU Worker Pool", cpu_server_url, "[dim]OFFLINE[/dim]", "—")

    # 3. Synap Cognitive Gateway
    gw_info = _gateway_json("/health", url=gateway_url)
    gw_state = _read_gateway_state()
    gw_pid = gw_state.get("pid") if isinstance(gw_state, dict) else None
    if isinstance(gw_info, dict) and gw_info.get("status") == "ok":
        univs = gw_info.get("active_universes", 0)
        pid_str = f" · PID {gw_pid}" if gw_pid and _process_alive(gw_pid) else ""
        table.add_row(
            "Synap API Gateway",
            gateway_url,
            "[bold green]ONLINE[/bold green]",
            f"Dual-Memory + ReAct Loop ({univs} active universes{pid_str})",
        )
    else:
        table.add_row("Synap API Gateway", gateway_url, "[bold red]OFFLINE[/bold red]", "—")

    # 4. SearXNG Search Engine
    searxng_online = False
    try:
        with urllib.request.urlopen(f"{searxng_url.rstrip('/')}/healthz", timeout=0.5) as resp:
            searxng_online = int(resp.status) in {200, 302}
    except Exception:
        try:
            with urllib.request.urlopen(searxng_url, timeout=0.5) as resp:
                searxng_online = int(resp.status) in {200, 302}
        except Exception:
            searxng_online = False

    if searxng_online:
        table.add_row(
            "SearXNG Web Search",
            searxng_url,
            "[bold green]ONLINE[/bold green]",
            "SearXNG + Cognitive Reranker (CPU Cross-Encoder)",
        )
    else:
        table.add_row("SearXNG Web Search", searxng_url, "[dim]OFFLINE[/dim]", "SearXNG container not answering")

    # 5. Local Docker Daemon
    docker_status = "unavailable"
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=1.0)
        if proc.returncode == 0:
            docker_status = "online (python, alpine, node)"
    except Exception:
        pass
    table.add_row(
        "Docker Sandbox",
        "unix:///var/run/docker.sock",
        "[bold green]ONLINE[/bold green]" if "online" in docker_status else "[dim]OFFLINE[/dim]",
        docker_status,
    )

    # 6. Cognitive Storage
    # The KùzuDB database is a single file (or a directory in some versions),
    # so the probe must accept both shapes instead of reporting "absent".
    db_exists = os.path.exists(db_path)
    wal_exists = os.path.isfile(DEFAULT_WAL_PATH)
    storage_desc = f"KùzuDB: {'present' if db_exists else 'absent'} | DuckDB WAL: {'present' if wal_exists else 'absent'}"
    table.add_row("Cognitive Storage", db_path, "[bold green]READY[/bold green]", storage_desc)

    console.print(table)

def status(
    gateway_url: str = typer.Option(DEFAULT_GATEWAY_URL, help="Synap Gateway URL."),
    gpu_server_url: str = typer.Option(DEFAULT_SERVER_URL, help="GPU llama-server URL."),
    cpu_server_url: str = typer.Option(DEFAULT_CPU_SERVER_URL, help="CPU llama-server URL."),
    searxng_url: str = typer.Option(DEFAULT_SEARXNG_URL, help="SearXNG URL."),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
) -> None:
    """Report the comprehensive status of the Synap cognitive cluster."""
    _render_status(
        gateway_url=gateway_url,
        gpu_server_url=gpu_server_url,
        cpu_server_url=cpu_server_url,
        searxng_url=searxng_url,
        db_path=db_path,
    )

def tui(
    gateway_url: str = typer.Option(
        DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."
    ),
    profile: str = typer.Option("synap", help="Hermes profile name."),
    yolo: bool = typer.Option(
        False, "--yolo", help="Run Hermes in auto-approval mode."
    ),
) -> None:
    """Launch the Hermes interactive TUI integrated with Synap Gateway."""
    launch_hermes_tui(gateway_url=gateway_url, profile=profile, yolo=yolo)


def identity(
    name: str = typer.Option(
        "", "--set", help="Store this name as your local CLI identity."
    ),
    clear: bool = typer.Option(
        False, "--clear", help="Forget the stored local CLI identity."
    ),
) -> None:
    """Show, set or clear the optional local CLI identity.

    The name is never required: without one the CLI stays anonymous. When you
    provide one it is stored in the CLI state directory (see
    ``DEFAULT_IDENTITY_PATH``) and ``--clear`` forgets it.
    """
    from cli.prompt import (
        DEFAULT_IDENTITY_PATH,
        clear_stored_user_name,
        load_stored_user_name,
        save_stored_user_name,
    )

    console = get_console()
    if clear:
        removed = clear_stored_user_name()
        if removed:
            console.print("[green]Identidad local olvidada.[/green]")
        else:
            console.print("[dim]No había una identidad local guardada.[/dim]")
        return
    if name.strip():
        saved = save_stored_user_name(name)
        console.print(f"[green]Identidad local guardada:[/green] {saved}")
        return
    stored = load_stored_user_name()
    if stored:
        console.print(
            f"Identidad local: [bold]{stored}[/bold] ({DEFAULT_IDENTITY_PATH})"
        )
        console.print("Para olvidarla: [bold]synap identity --clear[/bold]")
    else:
        console.print(
            "[dim]Sin identidad local: las sesiones siguen como usuario anónimo.[/dim]"
        )
        console.print('Para guardar una: [bold]synap identity --set "Tu Nombre"[/bold]')
