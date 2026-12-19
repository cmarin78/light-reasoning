"""Server supervision commands: llama-server and Synap Gateway processes."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cli.display import get_console
from cli.runtime import (
    DEFAULT_CPU_SERVER_URL,
    DEFAULT_CTX_SIZE,
    DEFAULT_DRAFT_MODEL,
    DEFAULT_MODEL,
    DEFAULT_SERVER_URL,
    _clear_gateway_state,
    _clear_server_state,
    _gateway_json,
    _process_alive,
    _probe_llama_server,
    _read_gateway_state,
    _read_server_state,
    _write_gateway_state,
    _write_server_state,
)
from inference.llama_server_manager import LlamaServerError, LlamaServerManager


def register_server_commands(app: typer.Typer) -> None:
    """Register the ``server`` command on ``app``."""
    app.command()(server)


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
    ctx_size: int = DEFAULT_CTX_SIZE,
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
        ctx_size=ctx_size,
        log_file_path="./data/synap_server.log",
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
            "ctx_size": ctx_size,
            "ready": ready,
            "started_at": int(time.time()),
        }
    )
    if ready:
        console.print(
            Text(f"llama-server ready on http://{host}:{port} (pid {manager.pid})", style="green")
        )
        return
    if not manager.is_running():
        recent_logs = manager.logs(5)
        err_detail = ("\nLast log lines:\n" + "\n".join(recent_logs)) if recent_logs else ""
        console.print(
            Text(
                f"llama-server exited unexpectedly on startup — see ./data/synap_server.log{err_detail}",
                style="red",
            )
        )
        _clear_server_state()
        return
    console.print(
        Text(
            f"llama-server started (pid {manager.pid}) but not ready after {timeout:.0f}s — "
            "see ./data/synap_server.log",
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


def _gateway_start(
    host: str = "127.0.0.1",
    port: int = 8000,
    timeout: float = 15.0,
    server_url: str = DEFAULT_SERVER_URL,
    console: Console | None = None,
) -> bool:
    """Launch the Synap Cognitive Gateway in the background and record its state."""
    if console is None:
        console = get_console()

    gw_url = f"http://{host}:{port}"
    gw_info = _gateway_json("/health", url=gw_url)
    if isinstance(gw_info, dict) and gw_info.get("status") == "ok":
        console.print(Text(f"Synap Gateway already running on {gw_url}", style="yellow"))
        return True

    state = _read_gateway_state()
    old_pid = state.get("pid")
    if isinstance(old_pid, int) and _process_alive(old_pid):
        console.print(Text(f"Synap Gateway already running (pid {old_pid}) on {gw_url}", style="yellow"))
        return True

    log_path = Path("./data/synap_gateway.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")

    project_root = str(Path(__file__).resolve().parents[3])
    src_dir = str(Path(__file__).resolve().parents[2])
    current_pythonpath = os.environ.get("PYTHONPATH", "")
    new_pythonpath = f"{src_dir}:{current_pythonpath}" if current_pythonpath else src_dir
    env = {
        **os.environ,
        "PYTHONPATH": new_pythonpath,
        "SYNAP_SERVER_URL": server_url,
    }

    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "gateway.server:create_app",
                "--factory",
                "--host",
                host,
                "--port",
                str(port),
            ],
            cwd=project_root,
            env=env,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )
        log_file.close()
    except Exception as exc:
        console.print(Text(f"Failed to start Synap Gateway: {exc}", style="red"))
        return False

    deadline = time.monotonic() + timeout
    ready = False
    while time.monotonic() < deadline:
        if not _process_alive(proc.pid):
            break
        info = _gateway_json("/health", url=gw_url)
        if isinstance(info, dict) and info.get("status") == "ok":
            ready = True
            break
        time.sleep(0.3)

    _write_gateway_state(
        {
            "pid": proc.pid,
            "host": host,
            "port": port,
            "ready": ready,
            "started_at": int(time.time()),
        }
    )

    if ready:
        console.print(
            Text(f"Synap Gateway ready on {gw_url} (pid {proc.pid})", style="green")
        )
        return True

    if not _process_alive(proc.pid):
        console.print(
            Text(f"Synap Gateway crashed on startup — check {log_path}", style="red")
        )
        _clear_gateway_state()
        return False

    console.print(
        Text(f"Synap Gateway started (pid {proc.pid}) — health check pending, see {log_path}", style="yellow")
    )
    return True


def _gateway_stop(console: Console | None = None) -> None:
    """Stop the supervised Synap Gateway process."""
    if console is None:
        console = get_console()

    state = _read_gateway_state()
    pid = state.get("pid")
    if not isinstance(pid, int) or not _process_alive(pid):
        _clear_gateway_state()
        console.print(Text("no running Synap Gateway process found", style="dim"))
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as err:
        console.print(Text(f"failed to stop Synap Gateway: {err}", style="red"))
        _clear_gateway_state()
        return

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _process_alive(pid):
        time.sleep(0.1)
    if _process_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    _clear_gateway_state()
    console.print(Text(f"stopped Synap Gateway (pid {pid})", style="green"))


def _server_status(console: Console) -> None:
    """Report the state of the supervised llama-server process and live endpoints."""
    gpu_props = _probe_llama_server(DEFAULT_SERVER_URL)
    cpu_props = _probe_llama_server(DEFAULT_CPU_SERVER_URL)

    if gpu_props is not None or cpu_props is not None:
        table = Table(title="llama-server live cluster", header_style="bold cyan", expand=False)
        table.add_column("Tier", style="bold")
        table.add_column("Endpoint")
        table.add_column("Status")
        table.add_column("Loaded Model", style="yellow")
        table.add_column("Format")
        table.add_column("Slots")

        if gpu_props is not None:
            model = str(gpu_props.get("model_alias") or gpu_props.get("model_path") or "Qwen 2.5 14B")
            ftype = str(gpu_props.get("model_ftype") or "Q4_K_M")
            slots = str(gpu_props.get("total_slots") or 2)
            table.add_row("GPU Master", DEFAULT_SERVER_URL, "[bold green]running[/bold green]", model, ftype, slots)
        else:
            table.add_row("GPU Master", DEFAULT_SERVER_URL, "[bold red]stopped[/bold red]", "—", "—", "—")

        if cpu_props is not None:
            model = str(cpu_props.get("model_alias") or cpu_props.get("model_path") or "Qwen 2.5 3B")
            ftype = str(cpu_props.get("model_ftype") or "Q8_0")
            slots = str(cpu_props.get("total_slots") or 4)
            table.add_row("CPU Worker", DEFAULT_CPU_SERVER_URL, "[bold green]running[/bold green]", model, ftype, slots)
        else:
            table.add_row("CPU Worker", DEFAULT_CPU_SERVER_URL, "[dim]stopped[/dim]", "—", "—", "—")

        console.print(table)
        return

    state = _read_server_state()
    if not state:
        console.print(Text("llama-server is not supervised and no live endpoint answered on 8081/8082", style="dim"))
        return
    pid = state.get("pid")
    alive = isinstance(pid, int) and _process_alive(pid)
    table = Table(title="llama-server (supervisor state)", header_style="bold cyan", expand=False)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Process", "running" if alive else "stopped")
    table.add_row("PID", str(pid))
    table.add_row("Endpoint", f"http://{state.get('host', '127.0.0.1')}:{state.get('port', 8081)}")
    table.add_row("Model", str(state.get("model", "")))
    table.add_row("Draft model", str(state.get("draft_model", "")))
    console.print(table)
