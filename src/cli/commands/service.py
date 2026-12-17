"""Service commands: OMP/API launchers, worker pool and process lifecycle."""

from __future__ import annotations

import os
import signal
import time

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from cli.display import (
    get_console,
)
from cli.runtime import (
    DEFAULT_CTX_SIZE,
    DEFAULT_DRAFT_MODEL,
    DEFAULT_MODEL,
    DEFAULT_WORKER_MODEL,
    DEFAULT_DB_PATH,
    DEFAULT_GATEWAY_URL,
    DEFAULT_SERVER_URL,
    DEFAULT_WAL_PATH,
    _clear_worker_state,
    _process_alive,
    _read_worker_state,
    _write_worker_state,
)
from inference.llama_server_manager import LlamaServerError, LlamaServerManager

from cli.agents import launch_omp
from cli.commands.server import (
    _gateway_start,
    _gateway_stop,
    _server_start,
    _server_stop,
)
from cli.commands.status import _render_status

def omp(
    gateway_url: str = typer.Option(
        DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."
    ),
    profile: str = typer.Option("synap", help="Oh My Pi profile name."),
    message: str = typer.Option(
        "", "-m", "--message", help="Send a single prompt and exit."
    ),
) -> None:
    """Launch the Oh My Pi (omp) coding agent integrated with Synap Gateway."""
    extra_args: list[str] = []
    if message:
        extra_args.extend(["-p", message])
    launch_omp(gateway_url=gateway_url, profile=profile, extra_args=extra_args)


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


def _worker_start(
    model: str = DEFAULT_WORKER_MODEL,
    host: str = "127.0.0.1",
    port: int = 8082,
    ctx_size: int = 32768,
    timeout: float = 30.0,
    console: Console | None = None,
) -> None:
    """Launch the CPU-only llama-server worker pool (0 MB VRAM, DDR5 RAM)."""
    if console is None:
        console = get_console()
    state = _read_worker_state()
    pid = state.get("pid")
    if isinstance(pid, int) and _process_alive(pid):
        console.print(Text(f"CPU worker pool already running (pid {pid})", style="yellow"))
        return
    if not os.path.isfile(model):
        console.print(Text(f"CPU worker model not found: {model}", style="red"))
        raise typer.Exit(code=1)
    manager = LlamaServerManager(
        model_path=model,
        draft_model_path=None,
        host=host,
        port=port,
        ctx_size=ctx_size,
        threads=16,
        gpu_layers=0,
        parallel=4,
        log_file_path="./data/synap_worker.log",
    )
    try:
        manager.start()
    except LlamaServerError as error:
        console.print(Text(str(error), style="red"))
        raise typer.Exit(code=1) from error
    ready = manager.wait_until_ready(timeout_sec=timeout)
    _write_worker_state(
        {
            "pid": manager.pid,
            "host": host,
            "port": port,
            "model": model,
            "ready": ready,
            "started_at": int(time.time()),
        }
    )
    if ready:
        console.print(
            Text(f"CPU worker pool ready on http://{host}:{port} (pid {manager.pid}, 0 MB VRAM)", style="green")
        )
        return
    if not manager.is_running():
        recent_logs = manager.logs(5)
        err_detail = ("\nLast log lines:\n" + "\n".join(recent_logs)) if recent_logs else ""
        console.print(
            Text(
                f"CPU worker exited unexpectedly on startup — see ./data/synap_worker.log{err_detail}",
                style="red",
            )
        )
        _clear_worker_state()
        return
    console.print(
        Text(
            f"CPU worker started (pid {manager.pid}) but not ready after {timeout:.0f}s — "
            "see ./data/synap_worker.log",
            style="yellow",
        )
    )


def _worker_stop(console: Console | None = None) -> None:
    """Stop the supervised CPU worker pool."""
    if console is None:
        console = get_console()
    state = _read_worker_state()
    pid = state.get("pid")
    if not isinstance(pid, int) or not _process_alive(pid):
        _clear_worker_state()
        console.print(Text("no running CPU worker pool", style="dim"))
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as error:
        console.print(Text(f"failed to stop CPU worker pool: {error}", style="red"))
        _clear_worker_state()
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _process_alive(pid):
        time.sleep(0.1)
    if _process_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    _clear_worker_state()
    console.print(Text(f"stopped CPU worker pool (pid {pid})", style="green"))


def start(
    target: str = typer.Argument("all", help="Target component to start: all | gateway | server | worker."),
    host: str = typer.Option("127.0.0.1", help="Host address for services."),
    api_port: int = typer.Option(8000, help="Synap Gateway port."),
    server_port: int = typer.Option(8081, help="GPU llama-server port."),
    worker_port: int = typer.Option(8082, help="CPU worker pool port."),
    model: str = typer.Option(DEFAULT_MODEL, help="Primary GGUF model path."),
    draft_model: str = typer.Option(DEFAULT_DRAFT_MODEL, help="Speculative draft GGUF model path."),
    worker_model: str = typer.Option(DEFAULT_WORKER_MODEL, help="CPU worker GGUF model path."),
    ctx_size: int = typer.Option(DEFAULT_CTX_SIZE, help="Context size in tokens."),
    timeout: float = typer.Option(60.0, help="Wait timeout in seconds for readiness."),
) -> None:
    """Start Synap cognitive services (gateway, server, worker, or all)."""
    console = get_console()
    normalised = target.strip().lower()
    if normalised not in {"all", "gateway", "server", "worker"}:
        console.print(Text(f"unknown target: '{target}' (valid: all | gateway | server | worker)", style="red"))
        raise typer.Exit(code=2)

    if normalised in {"server", "all"}:
        try:
            _server_start(
                model=model,
                draft_model=draft_model,
                host=host,
                port=server_port,
                ctx_size=ctx_size,
                timeout=timeout,
                console=console,
            )
        except (typer.Exit, Exception) as exc:
            if normalised == "server":
                raise
            console.print(Text(f"Warning: could not start llama-server ({exc}). Continuing...", style="yellow"))

    if normalised in {"worker", "all"}:
        try:
            _worker_start(
                model=worker_model,
                host=host,
                port=worker_port,
                ctx_size=ctx_size,
                timeout=min(timeout, 30.0),
                console=console,
            )
        except (typer.Exit, Exception) as exc:
            if normalised == "worker":
                raise
            console.print(Text(f"Warning: could not start CPU worker ({exc}). Continuing...", style="yellow"))

    if normalised in {"gateway", "all"}:
        server_url = f"http://{host}:{server_port}"
        _gateway_start(
            host=host,
            port=api_port,
            timeout=min(timeout, 15.0),
            server_url=server_url,
            console=console,
        )

    console.print()
    _render_status(
        gateway_url=f"http://{host}:{api_port}",
        gpu_server_url=f"http://{host}:{server_port}",
        cpu_server_url=f"http://{host}:{worker_port}",
        console=console,
    )


def stop(
    target: str = typer.Argument("all", help="Target component to stop: all | gateway | server | worker."),
) -> None:
    """Stop Synap cognitive services (gateway, server, worker, or all)."""
    console = get_console()
    normalised = target.strip().lower()
    if normalised not in {"all", "gateway", "server", "worker"}:
        console.print(Text(f"unknown target: '{target}' (valid: all | gateway | server | worker)", style="red"))
        raise typer.Exit(code=2)

    if normalised in {"gateway", "all"}:
        _gateway_stop(console=console)

    if normalised in {"server", "all"}:
        _server_stop(console=console)

    if normalised in {"worker", "all"}:
        _worker_stop(console=console)


def restart(
    target: str = typer.Argument("all", help="Target component to restart: all | gateway | server | worker."),
    host: str = typer.Option("127.0.0.1", help="Host address for services."),
    api_port: int = typer.Option(8000, help="Synap Gateway port."),
    server_port: int = typer.Option(8081, help="GPU llama-server port."),
    worker_port: int = typer.Option(8082, help="CPU worker pool port."),
    model: str = typer.Option(DEFAULT_MODEL, help="Primary GGUF model path."),
    draft_model: str = typer.Option(DEFAULT_DRAFT_MODEL, help="Speculative draft GGUF model path."),
    worker_model: str = typer.Option(DEFAULT_WORKER_MODEL, help="CPU worker GGUF model path."),
    ctx_size: int = typer.Option(DEFAULT_CTX_SIZE, help="Context size in tokens."),
    timeout: float = typer.Option(60.0, help="Wait timeout in seconds for readiness."),
) -> None:
    """Restart Synap cognitive services (gateway, server, worker, or all)."""
    stop(target=target)
    start(
        target=target,
        host=host,
        api_port=api_port,
        server_port=server_port,
        worker_port=worker_port,
        model=model,
        draft_model=draft_model,
        worker_model=worker_model,
        ctx_size=ctx_size,
        timeout=timeout,
    )


def register_service_commands(app: typer.Typer) -> None:
    """Register the ``omp``, ``api`` and lifecycle commands on ``app``."""
    app.command(name="omp")(omp)
    app.command(name="api")(api)
    app.command(name="start")(start)
    app.command(name="stop")(stop)
    app.command(name="restart")(restart)
