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
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final, Mapping

import typer
import rich.box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from core.session import SYSTEM_MANIFEST, ChatSession
from cli.display import (
    get_console,
    print_banner,
    print_metrics,
    render_markdown_stream,
    render_warning_banner,
    render_tool_call_start,
    render_tool_call_result,
    render_turn_telemetry,
    render_user_turn_header,
)
from cli.prompt import (
    create_interactive_prompt_session,
    print_command_help,
    read_user_input,
)
from inference.llama_server_manager import LlamaServerError, LlamaServerManager
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    GoalTask,
    SemanticSanityError,
    WorkerSlotState,
)
from storage.episodic_log import EpisodicWAL
from storage.kuzu_graph import KuzuGraphEngine

__all__ = ["app", "main"]

DEFAULT_DB_PATH: Final[str] = "./data/kuzu_reasoning_graph"
DEFAULT_WAL_PATH: Final[str] = "./data/episodic_wal.duckdb"
DEFAULT_SERVER_URL: Final[str] = "http://127.0.0.1:8081"
DEFAULT_CPU_SERVER_URL: Final[str] = "http://127.0.0.1:8082"
DEFAULT_SEARXNG_URL: Final[str] = "http://127.0.0.1:8088"
DEFAULT_MODEL: Final[str] = (
    "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
    if os.path.exists("models/Qwen2.5-14B-Instruct-Q4_K_M.gguf")
    else "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)
DEFAULT_WORKER_MODEL: Final[str] = "models/qwen2.5-3b-instruct-q8_0.gguf"
DEFAULT_DRAFT_MODEL: Final[str] = "models/Qwen2.5-0.5B-Instruct-Q8_0.gguf"
DEFAULT_CTX_SIZE: Final[int] = 32768
SERVER_STATE_PATH: Final[str] = "./data/synap_server.json"
WORKER_STATE_PATH: Final[str] = "./data/synap_worker.json"
GATEWAY_STATE_PATH: Final[str] = "./data/synap_gateway.json"

#: Default endpoint of the local Synap gateway (``synap api``).
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"

app = typer.Typer(
    name="synap",
    help="Synap: Universal Reasoning Graph & Infinite Context Orchestrator",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    tui: bool = typer.Option(
        False,
        "--tui",
        help="Launch the Hermes interactive TUI integrated with Synap.",
    ),
    omp: bool = typer.Option(
        False,
        "--omp",
        help="Launch Oh My Pi (omp) integrated with Synap.",
    ),
    gateway_url: str = typer.Option(
        DEFAULT_GATEWAY_URL,
        "--gateway-url",
        help="Synap Gateway base URL for external integrations.",
    ),
) -> None:
    """Synap: Universal Reasoning Graph & Infinite Context Orchestrator."""
    if tui:
        launch_hermes_tui(gateway_url=gateway_url)
        raise typer.Exit(0)
    if omp:
        launch_omp(gateway_url=gateway_url)
        raise typer.Exit(0)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _check_gateway_alive(gateway_url: str) -> bool:
    """Return True if the Synap Gateway is responding to health checks."""
    try:
        req = urllib.request.Request(f"{gateway_url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return bool(resp.status == 200)
    except Exception:
        return False


def ensure_hermes_synap_profile(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
) -> Path:
    """Ensure the Hermes profile for Synap is configured and aligned."""
    profile_dir = Path.home() / ".hermes" / "profiles" / profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    config_file = profile_dir / "config.yaml"

    api_base = f"{gateway_url.rstrip('/')}/v1"
    yaml_content = (
        f"model:\n"
        f"  default: synap-reasoning-engine\n"
        f"  provider: custom\n"
        f"  base_url: {api_base}\n"
        f"  api_key: synap-local\n"
        f"  streaming: true\n"
        f"  context_length: 32768\n"
        f"  max_tokens: 4096\n"
        f"_config_version: 52\n"
    )

    if not config_file.exists():
        if shutil.which("hermes") and not (profile_dir / "skills").exists():
            try:
                subprocess.run(
                    [
                        "hermes",
                        "profile",
                        "create",
                        profile,
                        "--no-alias",
                        "--description",
                        "Synap Cognitive Reasoning Engine",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except Exception:
                pass
        config_file.write_text(yaml_content, encoding="utf-8")
    else:
        content = config_file.read_text(encoding="utf-8", errors="replace")
        if "synap-reasoning-engine" not in content or api_base not in content:
            config_file.write_text(yaml_content, encoding="utf-8")

    return config_file


def launch_hermes_tui(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
    yolo: bool = False,
) -> None:
    """Launch the Hermes interactive TUI integrated with Synap Gateway."""
    console = get_console()

    hermes_bin = shutil.which("hermes")
    if not hermes_bin:
        console.print(
            Panel(
                Text(
                    "Hermes Agent is not installed on this system.\n\n"
                    "Install it via:\n"
                    "  curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash",
                    style="bold red",
                ),
                title="Hermes Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(1)

    alive = _check_gateway_alive(gateway_url)
    if not alive:
        console.print(
            Text(
                f"⚠ Warning: Synap Gateway is not responding at {gateway_url}.\n"
                f"Make sure to start it in another terminal: synap api\n",
                style="bold yellow",
            )
        )

    ensure_hermes_synap_profile(gateway_url, profile)
    console.print(
        Text(
            f"Launching Hermes TUI (Profile: '{profile}', Gateway: {gateway_url}/v1)...",
            style="bold cyan",
        )
    )

    cmd = [hermes_bin, "-p", profile, "--tui"]
    if yolo:
        cmd.append("--yolo")

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass


def ensure_omp_synap_profile(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
) -> Path:
    """Ensure the Oh My Pi (omp) profile and models catalog are configured for Synap."""
    omp_home = Path.home() / ".omp"
    profile_agent_dir = omp_home / "profiles" / profile / "agent"
    profile_agent_dir.mkdir(parents=True, exist_ok=True)

    api_base = f"{gateway_url.rstrip('/')}/v1"
    models_payload = {
        "providers": {
            "synap": {
                "baseUrl": api_base,
                "apiKey": "synap-local",
                "api": "openai-completions",
                "models": [
                    {
                        "id": "synap-reasoning-engine",
                        "name": "Synap Cognitive Reasoning Engine",
                        "contextWindow": 131072,
                        "maxTokens": 8192,
                    }
                ],
            }
        }
    }
    models_json_str = json.dumps(models_payload, indent=2)

    # 1. Profile models.json
    profile_models_file = profile_agent_dir / "models.json"
    profile_models_file.write_text(models_json_str, encoding="utf-8")

    # 2. Global agent models.json (so omp models find synap works everywhere)
    global_agent_dir = omp_home / "agent"
    global_agent_dir.mkdir(parents=True, exist_ok=True)
    global_models_file = global_agent_dir / "models.json"
    if not global_models_file.exists():
        global_models_file.write_text(models_json_str, encoding="utf-8")
    else:
        try:
            current_raw = global_models_file.read_text(encoding="utf-8")
            current_data = json.loads(current_raw)
            if isinstance(current_data, dict) and "providers" in current_data:
                current_data["providers"]["synap"] = models_payload["providers"]["synap"]
                global_models_file.write_text(json.dumps(current_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # 3. Profile config.yml setting default modelRole and disabling client-side compaction
    profile_config_file = profile_agent_dir / "config.yml"
    config_yaml_content = (
        "modelRoles:\n"
        "  default: synap/synap-reasoning-engine\n"
        "symbolPreset: unicode\n"
        "composer:\n"
        "  shape: band\n"
        "theme:\n"
        "  dark: titanium\n"
        "compaction:\n"
        "  enabled: false\n"
    )
    profile_config_file.write_text(config_yaml_content, encoding="utf-8")

    return profile_models_file


def launch_omp(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
    extra_args: list[str] | None = None,
) -> None:
    """Launch the Oh My Pi (omp) interactive CLI integrated with Synap Gateway."""
    console = get_console()

    omp_bin = shutil.which("omp")
    if not omp_bin:
        console.print(
            Panel(
                Text(
                    "Oh My Pi (omp) is not installed on this system.\n\n"
                    "Make sure omp is installed and available in PATH.",
                    style="bold red",
                ),
                title="omp Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(1)

    alive = _check_gateway_alive(gateway_url)
    if not alive:
        console.print(
            Text(
                f"⚠ Warning: Synap Gateway is not responding at {gateway_url}.\n"
                f"Make sure to start it in another terminal: synap api\n",
                style="bold yellow",
            )
        )

    ensure_omp_synap_profile(gateway_url, profile)
    console.print(
        Text(
            f"Launching Oh My Pi (Profile: '{profile}', Model: synap/synap-reasoning-engine, Gateway: {gateway_url}/v1)...",
            style="bold cyan",
        )
    )

    cmd = [omp_bin, "--profile", profile, *(extra_args or [])]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass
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


def _gateway_state_path() -> Path:
    return Path(GATEWAY_STATE_PATH)


def _read_gateway_state() -> dict[str, Any]:
    path = _gateway_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_gateway_state(state: dict[str, Any]) -> None:
    path = _gateway_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _clear_gateway_state() -> None:
    path = _gateway_state_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _worker_state_path() -> Path:
    return Path(WORKER_STATE_PATH)


def _read_worker_state() -> dict[str, Any]:
    path = _worker_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_worker_state(state: dict[str, Any]) -> None:
    path = _worker_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _clear_worker_state() -> None:
    path = _worker_state_path()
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


def _gateway_json(
    path: str,
    url: str = DEFAULT_GATEWAY_URL,
    timeout: float = 2.0,
    method: str = "GET",
    data: Mapping[str, Any] | None = None,
) -> Any:
    """Call the gateway and return its JSON document, or ``None`` when unreachable."""
    body_bytes = json.dumps(data).encode("utf-8") if data is not None else None
    request = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=body_bytes,
        headers={"Content-Type": "application/json"} if body_bytes else {},
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if int(response.status) != 200:
                return None
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _probe_llama_server(url: str, timeout: float = 0.5) -> dict[str, Any] | None:
    """Probe a llama-server endpoint (/props and /health) and return its metadata."""
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/props")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) == 200:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) == 200:
                return {"status": "ok"}
    except Exception:
        pass
    return None


def _stream_gateway_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Stream a completion from the Synap Gateway, handling ReAct tool events."""
    payload = {
        "model": "qwen2.5-14b-instruct",
        "messages": [{"role": "user", "content": message}],
        "stream": True,
        "deep_exploration": deep_exploration,
    }
    req = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Synap-Universe": universe_id,
        },
    )
    try:
        response = urllib.request.urlopen(req, timeout=180)
        last_synap_meta: dict[str, Any] = {}
        with render_markdown_stream(console) as streamer:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type")
                if event_type == "tool_call_start":
                    tool = event.get("tool") or ""
                    args = event.get("arguments", {})
                    render_tool_call_start(tool, args, console)
                elif event_type == "tool_call_result":
                    tool = event.get("tool") or ""
                    status = event.get("status") or "success"
                    dur = event.get("duration_ms") or 0.0
                    output = event.get("output")
                    render_tool_call_result(tool, status, dur, output, console)

                if "synap" in event and isinstance(event["synap"], dict):
                    last_synap_meta.update(event["synap"])

                choices = event.get("choices") or []
                for choice in choices:
                    delta = choice.get("delta") or {}
                    if delta.get("reset"):
                        streamer.reset()
                        continue
                    content = delta.get("content")
                    if content:
                        streamer.write(content)
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        console.print(Text(f"\n[Error en el stream del Gateway: {exc}]", style="bold red"))
        return

    if last_synap_meta:
        ttft = float(last_synap_meta.get("ttft_ms", 0.0))
        speed = float(last_synap_meta.get("tokens_per_sec", 0.0))
        cached = bool(last_synap_meta.get("prefix_cached", False))
        tokens = int(last_synap_meta.get("total_tokens", 0))
        render_turn_telemetry(
            ttft_ms=ttft,
            speed_tps=speed,
            total_tokens=tokens,
            universe_id=universe_id,
            prefix_cached=cached,
            model_name="Qwen 2.5 14B (GPU Master)",
            console=console,
        )


def _render_goal_live_monitor(snapshot: GoalProgressSnapshot) -> Group:
    """Render real-time visual monitor showing worker pool states, delegation, progress and tokens."""
    completed = snapshot.completed_tasks
    total = max(1, snapshot.total_tasks)
    pct = int((completed / total) * 100)
    bar_width = 28
    filled = int(bar_width * (pct / 100.0))
    bar_str = "█" * filled + "░" * (bar_width - filled)

    header_text = Text.assemble(
        ("🎯 Goal: ", "bold cyan"),
        (f"{snapshot.plan.topic}\n", "bold white"),
        ("📁 Target: ", "dim"),
        (f"{snapshot.plan.target_dir}\n", "dim white"),
        ("📊 Objective Progress: ", "bold yellow"),
        (
            f"[{bar_str}] {pct}% ({completed}/{total} tasks) | "
            f"{snapshot.total_words_written:,} words on disk\n",
            "bold green",
        ),
        ("⚡ Resource Telemetry: ", "bold magenta"),
        (
            f"{snapshot.total_tokens_consumed:,} tokens consumed | "
            f"Speed: {snapshot.current_speed_tok_s:.1f} tok/s avg | "
            f"4x CPU Slots active (0 MB VRAM)",
            "cyan",
        ),
        ("⚖️  Cluster Balance: ", "bold magenta"),
        (
            f"GPU absorbed {snapshot.gpu_tasks_absorbed} tasks | "
            f"CPU absorbed {snapshot.cpu_tasks_absorbed} tasks | "
            f"Effective speedup {snapshot.effective_speedup_ratio:.2f}x vs single worker | "
            f"Prefix cache hit {snapshot.prefix_cache_hit_rate * 100:.1f}%",
            "cyan",
        ),
    )
    header_panel = Panel(
        header_text,
        title="[bold yellow]Synap Autonomous Goal Monitor[/bold yellow]",
        border_style="cyan",
        box=rich.box.ROUNDED,
    )

    worker_table = Table(
        title="Execution Stack & Worker Pool Allocation",
        box=rich.box.ROUNDED,
        expand=True,
    )
    worker_table.add_column("Worker / Slot", style="bold cyan", width=22)
    worker_table.add_column("Status", justify="center", width=14)
    worker_table.add_column("Current Task / Delegation", style="white")
    worker_table.add_column("Tokens", justify="right", style="green", width=10)
    worker_table.add_column("Speed", justify="right", style="yellow", width=12)

    for slot in snapshot.worker_slots:
        if slot.state == "working":
            status_style = "[bold green]WORKING[/bold green]"
        elif slot.state in {"standby", "supervising"}:
            status_style = "[bold blue]STANDBY[/bold blue]"
        elif slot.state == "idle":
            status_style = "[dim yellow]WAITING[/dim yellow]"
        elif slot.state == "completed":
            status_style = "[bold cyan]DONE[/bold cyan]"
        else:
            status_style = f"[red]{slot.state.upper()}[/red]"

        speed_str = f"{slot.speed_tok_s:.1f} t/s" if slot.speed_tok_s > 0 else "-"
        tok_str = f"{slot.tokens_processed:,}" if slot.tokens_processed > 0 else "-"
        worker_table.add_row(
            slot.name,
            status_style,
            slot.current_task,
            tok_str,
            speed_str,
        )

    event_text = Text(f"Latest Event: {snapshot.latest_event}", style="dim italic")

    return Group(header_panel, worker_table, event_text)


def _execute_goal_command(
    objective: str,
    console: Console,
    master_url: str = DEFAULT_SERVER_URL,
    worker_url: str = DEFAULT_CPU_SERVER_URL,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> tuple[GoalPlan, GoalExecutionResult] | None:
    """Execute an autonomous long-running goal with live UI and deterministic audit."""
    console.print()
    console.print(
        Panel(
            Text.assemble(
                ("🎯 SYNAP AUTONOMOUS GOAL ORCHESTRATOR\n", "bold cyan"),
                ("Objective: ", "dim"),
                (f"{objective}\n", "white"),
                ("Execution Stack: ", "dim"),
                ("GPU Master (:8081) + 4x CPU Worker Pool (:8082, 0 MB VRAM)", "bold green"),
            ),
            border_style="cyan",
            title="[bold yellow]Goal Dispatch[/bold yellow]",
            box=rich.box.ROUNDED,
        )
    )

    orchestrator = GoalOrchestrator(
        master_url=master_url,
        worker_url=worker_url,
        gateway_url=gateway_url,
        max_workers=4,
    )

    console.print(Text("Decomposing objective into structured task plan...", style="dim cyan"))
    try:
        plan = orchestrator.decompose(objective)
    except SemanticSanityError as error:
        # The plan does not identify a real subject: nothing is dispatched.
        console.print(
            Panel(
                Text(str(error), style="bold red"),
                title="[bold red]Plan rejected by the semantic gate[/bold red]",
                border_style="red",
                box=rich.box.ROUNDED,
            )
        )
        return None

    # Show decomposition plan table
    plan_table = Table(title=f"Plan Decomposition: {plan.topic}", box=rich.box.ROUNDED)
    plan_table.add_column("#", style="dim", width=4)
    plan_table.add_column("Task / Chapter Title", style="cyan")
    plan_table.add_column("Filename", style="dim white")
    plan_table.add_column("Min Words", justify="right", style="green")

    for i, task in enumerate(plan.tasks, start=1):
        plan_table.add_row(str(i), task.title, task.filename, f"{task.min_words:,}")

    console.print(plan_table)
    console.print(
        Text(
            f"📁 Target Directory: {plan.target_dir}\n"
            f"📊 Tasks: {len(plan.tasks)} | Word Budget: {plan.min_total_words:,} words | Est. Volume: {plan.estimated_pages} pages",
            style="bold yellow",
        )
    )
    console.print()

    # Progress execution with Live progress monitor
    with Live(console=console, refresh_per_second=4) as live:
        def on_task_progress(snapshot_or_task: Any, *args: Any) -> None:
            if isinstance(snapshot_or_task, GoalProgressSnapshot):
                live.update(_render_goal_live_monitor(snapshot_or_task))

        try:
            result = orchestrator.execute(plan, progress_callback=on_task_progress)
        except SemanticSanityError as error:
            console.print(
                Panel(
                    Text(str(error), style="bold red"),
                    title="[bold red]Execution aborted by the semantic gate[/bold red]",
                    border_style="red",
                    box=rich.box.ROUNDED,
                )
            )
            return None

    console.print()

    # Verification Report Table
    ver = result.verification
    report_table = Table(title="Deterministic Verification Gate (Disk Evidence Audit)", box=rich.box.ROUNDED)
    report_table.add_column("File", style="cyan")
    report_table.add_column("Status", justify="center")
    report_table.add_column("Words", justify="right", style="bold green")
    report_table.add_column("Bytes", justify="right", style="dim")
    report_table.add_column("Est. Pages", justify="right", style="yellow")

    for item in ver.details:
        status_badge = "[bold green]PASS[/bold green]" if item["status"] == "ok" else f"[bold red]{item['status'].upper()}[/bold red]"
        pages = round(item["words"] / 250.0, 1) if item["words"] else 0.0
        report_table.add_row(
            item["filename"],
            status_badge,
            f"{item['words']:,}",
            f"{item['bytes']:,} B",
            f"{pages:.1f}",
        )

    console.print(report_table)

    summary_style = "bold green" if result.success else "bold red"
    status_label = "GOAL ACCOMPLISHED (Deterministic Assertions Verified)" if result.success else "GOAL INCOMPLETE"
    console.print(
        Panel(
            Text.assemble(
                (f"{status_label}\n", summary_style),
                ("Location: ", "dim"),
                (f"{plan.target_dir}\n", "white"),
                ("Files Created: ", "dim"),
                (f"{ver.files_present}/{ver.files_checked} (Empty: {len(ver.empty_files)})\n", "white"),
                ("Total Words: ", "dim"),
                (f"{ver.total_words:,} words\n", "white"),
                ("Total Pages: ", "dim"),
                (f"{ver.estimated_pages:.1f} pages\n", "white"),
                ("Total Tokens: ", "dim"),
                (
                    f"{result.total_tokens:,} tokens ({result.total_completion_tokens:,} completion / "
                    f"{result.total_prompt_tokens:,} prompt)\n",
                    "cyan",
                ),
                ("Average Speed: ", "dim"),
                (f"{result.avg_speed_tok_s:.1f} tok/s\n", "yellow"),
                ("Total Time: ", "dim"),
                (f"{result.elapsed_sec:.1f}s\n", "white"),
            ),
            border_style="green" if result.success else "red",
            title="[bold yellow]Goal Summary[/bold yellow]",
            box=rich.box.ROUNDED,
        )
    )
    return plan, result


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


def _run_gateway_single_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Send one message to the gateway and print the streamed reply with its telemetry."""
    _stream_gateway_turn(message, universe_id, console, gateway_url, deep_exploration)


def _run_gateway_repl(
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> None:
    """Run the interactive loop against the running Synap gateway."""
    console.print(
        Text(
            "Type a message and press enter. Commands: /goal, /think, /command, /fork, /stats, /reflect, /help, /exit (type '/' for menu)",
            style="dim",
        )
    )
    current_universe = universe_id
    prompt_session = create_interactive_prompt_session()
    while True:
        try:
            user_input = read_user_input(prompt_session, console, universe_id=current_universe)
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            # The session that ends is a completed trajectory: its lessons are
            # consolidated before the gateway keeps the session.
            _consolidate_via_gateway(current_universe, console, gateway_url)
            return
        if user_input in {"/abort", "/exit --drop", "/quit --drop"}:
            console.print(
                Text(
                    "\n  ⚠ Sesión abortada sin consolidación post-mortem. Trayectoria descartada.\n",
                    style="bold yellow",
                )
            )
            return
        if user_input.startswith("/purge"):
            parts = user_input.split(maxsplit=1)
            target_arg = parts[1].strip() if len(parts) > 1 else ""
            if not target_arg or target_arg == ":last":
                res = _gateway_json(
                    f"/api/universes/{current_universe}/rollback",
                    method="POST",
                    url=gateway_url,
                )
                removed = res.get("removed_turns", 0) if isinstance(res, dict) else 0
                console.print(
                    Text(
                        f"\n  ✓ Purgado el último intercambio ({removed} turnos) del buffer activo de '{current_universe}'.\n",
                        style="bold green",
                    )
                )
            else:
                res = _gateway_json(
                    "/api/experiences/purge",
                    method="POST",
                    data={"query": target_arg},
                    url=gateway_url,
                )
                count = res.get("purged_count", 0) if isinstance(res, dict) else 0
                console.print(
                    Text(
                        f"\n  ✓ Purgadas {count} heurística(s) que coincidían con '{target_arg}' de KùzuDB y USearch HNSW.\n",
                        style="bold green",
                    )
                )
            continue
        if user_input.startswith("/reject"):
            parts = user_input.split(maxsplit=1)
            reason = parts[1].strip() if len(parts) > 1 else "Respuesta rechazada explícitamente por el usuario"
            res = _gateway_json(
                f"/api/universes/{current_universe}/reject",
                method="POST",
                data={"reason": reason},
                url=gateway_url,
            )
            console.print(
                Text(
                    f"\n  ✓ Registrado callejón sin salida (FAILED_DEAD_END) con penalización: '{reason}'.\n"
                    f"  ✓ Último intercambio purgado del buffer para no repetir el error.\n",
                    style="bold green",
                )
            )
            continue
        if user_input.startswith("/curiosity"):
            parts = user_input.split(maxsplit=2)
            subcmd = parts[1].lower() if len(parts) > 1 else "status"
            if subcmd == "harvest":
                res = _gateway_json(
                    "/api/curiosity/harvest",
                    method="POST",
                    data={"universe_id": current_universe},
                    url=gateway_url,
                )
                harvested = int(res.get("harvested_count", 0))
                console.print(
                    Text(
                        f"\n  ✓ Cosechadas {harvested} nueva(s) semilla(s) de curiosidad a partir de brechas técnicas.\n",
                        style="bold green" if harvested > 0 else "dim",
                    )
                )
            elif subcmd == "explore":
                cue_id = parts[2].strip() if len(parts) > 2 else ""
                console.print(Text("\n  🔍 Explorando autónomamente en CPU Pool (:8082) y SearXNG...", style="bold cyan"))
                res = _gateway_json(
                    "/api/curiosity/explore",
                    method="POST",
                    data={"cue_id": cue_id} if cue_id else {},
                    url=gateway_url,
                )
                if res.get("status") == "ok":
                    elapsed = float(res.get("elapsed_ms", 0.0))
                    console.print(
                        Text(
                            f"\n  ✓ Exploración completada: '{res.get('topic')}'\n"
                            f"  ✓ Concepto destilado: {res.get('concept_id')} en KùzuDB\n"
                            f"  ✓ Heurística procedural indexada: {res.get('heuristic_id')} ({elapsed:.0f}ms)\n",
                            style="bold green",
                        )
                    )
                else:
                    msg = str(res.get("message") or res.get("error") or "No se pudo explorar la semilla")
                    console.print(Text(f"\n  ℹ {msg}\n", style="yellow"))
            else:
                res = _gateway_json("/api/curiosity/cues", method="GET", url=gateway_url)
                cues = res.get("cues") or []
                if not cues:
                    console.print(Text("\n  ℹ No hay semillas de curiosidad registradas. Usa '/curiosity harvest' para cosechar brechas.\n", style="dim"))
                else:
                    console.print(Text(f"\n  === Semillas de Curiosidad Epistémica ({len(cues)}) ===", style="bold cyan"))
                    for cue in cues[:10]:
                        state_style = "bold green" if cue.get("state") == "RESOLVED" else "bold yellow"
                        console.print(
                            Text(
                                f"  • [{cue.get('state')}] {cue.get('topic')} (prioridad: {cue.get('priority', 0.0):.2f}, dominio: {cue.get('domain')})\n"
                                f"    Razón: {cue.get('rationale')}\n",
                                style=state_style,
                            )
                        )
            continue
        if user_input.startswith("/dialectic"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(Text("\n  usage: /dialectic <problema o propuesta técnica para debatir internamente>\n", style="bold yellow"))
                continue
            prob = parts[1].strip()
            console.print(Text(f"\n  🧠 Iniciando debate dialéctico interno en universo efímero sobre: '{prob}'...", style="bold magenta"))
            res = _gateway_json(
                "/api/dialectic/debate",
                method="POST",
                data={"problem": prob, "universe_id": current_universe},
                url=gateway_url,
            )
            turns = res.get("turns") or []
            for t in turns:
                role = str(t.get("role", ""))
                content = str(t.get("content", ""))
                verdict = str(t.get("verdict", ""))
                style = "bold green" if role == "PROPOSER" else ("bold red" if role == "SKEPTIC" else "bold cyan")
                console.print(Text(f"\n  [{role} · {verdict}]:", style=style))
                console.print(Text(f"  {content}\n"))
            if res.get("dead_end_identified"):
                console.print(Text(f"  ⚠️ Callejón sin salida detectado y registrado: {res.get('dead_end_identified')}\n", style="bold red"))
            elapsed_ms = float(res.get("elapsed_ms", 0.0))
            console.print(Text(f"  ✓ Resolución destilada ({elapsed_ms:.0f}ms):\n  {res.get('distilled_resolution')}\n", style="bold yellow"))
            continue
        if user_input.startswith("/dream"):
            parts = user_input.split(maxsplit=1)
            subcmd = parts[1].lower() if len(parts) > 1 else "status"
            if subcmd == "cycle":
                console.print(Text("\n  🌙 Forzando ciclo autónomo de ensueño cognitivo...", style="bold cyan"))
                res = _gateway_json("/api/dream/cycle", method="POST", url=gateway_url)
                if res.get("status") == "ok":
                    topic_str = f" sobre '{res.get('topic')}'" if res.get("topic") else ""
                    elapsed_d = float(res.get("elapsed_ms", 0.0))
                    console.print(Text(f"\n  ✓ Ciclo completado{topic_str} en {elapsed_d:.0f}ms.\n", style="bold green"))
                else:
                    console.print(Text(f"\n  ℹ {res.get('message', 'Ciclo omitido')}\n", style="yellow"))
            else:
                res = _gateway_json("/api/dream/status", method="GET", url=gateway_url)
                console.print(
                    Text(
                        f"\n  === Estado del Autonomous Dream Loop ===\n"
                        f"  • Estado: {res.get('status')}\n"
                        f"  • En reposo (idle): {res.get('is_idle')} ({res.get('idle_seconds')}s sin tráfico)\n"
                        f"  • Umbral de reposo: {res.get('idle_threshold_sec')}s\n"
                        f"  • Ciclos completados: {res.get('cycles_completed')}\n",
                        style="bold cyan",
                    )
                )
            continue
        if user_input == "/reflect":
            _consolidate_via_gateway(current_universe, console, gateway_url)
            continue
        if user_input in {"/help", "/?"}:
            print_command_help(console)
            continue
        if user_input == "/clear":
            console.clear()
            continue
        if user_input.startswith(("/think:deep", "/think")):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    Text(
                        "\n  usage: /think <problema u objetivo para explorar profundamente>\n"
                        "  ejemplo: /think ¿cuál es la mejor arquitectura de base de datos para Synap?\n",
                        style="bold yellow",
                    )
                )
                continue
            query = parts[1].strip()
            _stream_gateway_turn(query, current_universe, console, gateway_url, deep_exploration=True)
            continue
        if user_input.startswith("/command"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    Text(
                        "\n  usage: /command <diagnóstico-cli>\n"
                        "  ejemplos: /command git status  ·  /command df -h  ·  /command free -m  ·  /command nvidia-smi\n",
                        style="bold yellow",
                    )
                )
                continue
            cmd = parts[1].strip()
            _execute_host_command(cmd, console)
            continue
        if user_input.startswith("/fork"):
            parts = user_input.split()
            if len(parts) < 2:
                console.print(Text("\n  usage: /fork <new-universe-id>\n", style="bold red"))
                continue
            current_universe = parts[1]
            console.print(Text(f"\n  ✓ switched active universe to '{current_universe}'\n", style="bold green"))
            continue
        if user_input == "/stats":
            console.print()
            payload = _gateway_json("/api/universes", url=gateway_url)
            console.print_json(json.dumps(payload or {}, default=str))
            console.print()
            continue
        if user_input.startswith("/goal"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print(Text("\n  usage: /goal <objective>\n", style="bold yellow"))
                continue
            objective = parts[1].strip()
            goal_res = _execute_goal_command(objective, console, gateway_url=gateway_url)
            if goal_res is not None:
                plan, result = goal_res
                if result.success and plan.target_dir:
                    try:
                        from workspace.indexer import default_workspace_indexer

                        default_workspace_indexer.index_workspace(plan.target_dir)
                    except Exception:
                        pass
                    try:
                        file_names = ", ".join(t.filename for t in plan.tasks)
                        ctx_text = (
                            f"[Objetivo completado: '{plan.topic}'. "
                            f"Directorio de trabajo activo: {plan.target_dir}. "
                            f"Archivos generados: {file_names}]"
                        )
                        _gateway_json(
                            f"/api/universes/{current_universe}/context",
                            method="POST",
                            data={"text": ctx_text, "role": "SYSTEM"},
                            url=gateway_url,
                        )
                    except Exception:
                        pass
            continue
        _stream_gateway_turn(user_input, current_universe, console, gateway_url)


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
    gateway_url: str = typer.Option(DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."),
    message: str = typer.Option(
        "", "--message", "-m", help="Send a single message and exit."
    ),
    tui: bool = typer.Option(
        False, "--tui", help="Launch Hermes interactive TUI connected to Synap."
    ),
    omp: bool = typer.Option(
        False, "--omp", help="Launch Oh My Pi (omp) connected to Synap."
    ),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="KùzuDB database path."),
    wal_path: str = typer.Option(DEFAULT_WAL_PATH, help="DuckDB episodic log path."),
    mcts: bool = typer.Option(
        False,
        "--mcts",
        help="Explore the turn in parallel branches (MCTS) instead of retrying linearly.",
    ),
) -> None:
    """Start the interactive chat REPL inside a universe."""
    if tui:
        launch_hermes_tui(gateway_url=gateway_url)
        return
    if omp:
        launch_omp(gateway_url=gateway_url)
        return

    console = get_console()
    print_banner(console)

    # When the Synap Gateway is already running, route through it to avoid
    # exclusive file lock collisions on KùzuDB and unlock the full MCP ReAct loop.
    if not simulated and _use_gateway(db_path, gateway_url):
        console.print(
            Text(
                f"Connected to live Synap Gateway at {gateway_url} (Universe: {universe_id})",
                style="bold green",
            )
        )
        if message:
            _run_gateway_single_turn(message, universe_id, console, gateway_url, mcts)
            return
        _run_gateway_repl(universe_id, console, gateway_url)
        return

    try:
        session = ChatSession(
            universe_id=universe_id,
            db_path=db_path,
            wal_path=wal_path,
            server_url=server_url,
            offline_simulation=simulated,
        )
    except RuntimeError as exc:
        if "lock on file" in str(exc).lower():
            console.print(
                Text(
                    f"Error: KùzuDB database at '{db_path}' is locked by another process.\n"
                    f"If 'synap api' is running, make sure the gateway is accessible on {gateway_url}.\n"
                    f"Otherwise, stop the conflicting process and try again.",
                    style="bold red",
                )
            )
            raise typer.Exit(code=1) from None
        raise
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
            _run_single_turn(session, message, console, mcts)
            return
        _run_repl(session, console)
    finally:
        session.close()


@app.command()
def goal(
    objective: str = typer.Argument(
        ..., help="Autonomous goal objective description."
    ),
    master_url: str = typer.Option(DEFAULT_SERVER_URL, help="GPU master model URL."),
    worker_url: str = typer.Option(DEFAULT_CPU_SERVER_URL, help="CPU worker pool URL."),
    gateway_url: str = typer.Option(DEFAULT_GATEWAY_URL, help="Synap Gateway base URL."),
) -> None:
    """Execute an autonomous multi-step goal with deterministic verification."""
    console = get_console()
    print_banner(console)
    _execute_goal_command(
        objective=objective,
        console=console,
        master_url=master_url,
        worker_url=worker_url,
        gateway_url=gateway_url,
    )


def _consolidate_session(session: ChatSession, console: Console) -> None:
    """Consolidate the trajectory of the session into reusable heuristics.

    The post-mortem reads the rolling buffer, mines the rectified errors, the
    success patterns and the corrections of the user, and stores the lessons
    in the procedural memory of the engine.
    """
    from reasoning.post_mortem_consolidator import PostMortemConsolidator

    consolidator = PostMortemConsolidator(session=session)
    try:
        report = consolidator.consolidate_sync()
    except Exception as exc:  # noqa: BLE001 - the exit path never fails
        console.print(Text(f"\n  x the consolidation failed: {exc}\n", style="bold red"))
        return
    if report.count:
        console.print(
            Text(
                f"\n  ✓ {report.count} consolidated experiences stored "
                f"({report.events_analysed} events analysed)\n",
                style="bold green",
            )
        )
    else:
        console.print(
            Text("\n  no experience to consolidate in this session\n", style="dim")
        )


def _consolidate_via_gateway(
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
) -> None:
    """Ask the gateway to consolidate the trajectory it owns."""
    payload = json.dumps({"universe_id": universe_id}).encode("utf-8")
    request = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/api/reflect",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        console.print(
            Text(f"\n  x the gateway could not consolidate: {exc}\n", style="bold red")
        )
        return
    count = int(body.get("count", 0) or 0)
    if count:
        console.print(
            Text(
                f"\n  ✓ {count} consolidated experiences stored "
                f"({body.get('events_analysed', 0)} events analysed)\n",
                style="bold green",
            )
        )
    else:
        console.print(
            Text("\n  no experience to consolidate in this session\n", style="dim")
        )


def _run_single_turn(
    session: ChatSession,
    message: str,
    console: Console,
    deep_exploration: bool = False,
) -> None:
    """Send one message and print the streamed reply with its telemetry."""
    if deep_exploration:
        _run_deep_exploration(session, message, console)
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


def _run_deep_exploration(
    session: ChatSession,
    message: str,
    console: Console,
) -> None:
    """Explore the message in parallel branches and record the winning one."""
    from mcp import default_registry
    from reasoning.mcts_planner import MCTSPlanner, tool_requirements

    planner = MCTSPlanner(
        session=session,
        tool_schemas=tool_requirements(default_registry.get_tool_schemas()),
    )
    console.print(
        Text("Exploracion profunda: forzando ramas paralelas...", style="dim cyan")
    )
    outcome = planner.explore_sync(message, trigger="cli")
    if outcome.ok and outcome.winner is not None:
        console.print(
            Text(
                f"Rama ganadora: {outcome.winner.universe_id} "
                f"(puntuacion {outcome.winner.score:.3f}, "
                f"{len(outcome.pruned_universes)} ramas podadas).",
                style="green",
            )
        )
    else:
        console.print(
            Text(
                "Ninguna rama produjo una respuesta; se continua por la via lineal.",
                style="yellow",
            )
        )


def _run_repl(session: ChatSession, console: Console) -> None:
    """Run the interactive loop until the user leaves."""
    console.print(
        Text(
            "Type a message and press enter. Commands: /goal, /think, /command, /fork, /stats, /warnings, /reflect, /help, /exit (type '/' for menu)",
            style="dim",
        )
    )
    prompt_session = create_interactive_prompt_session()
    while True:
        try:
            user_input = read_user_input(prompt_session, console, universe_id=session.universe_id)
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            # The session that ends is a completed trajectory: its lessons are
            # consolidated into the procedural memory before closing.
            _consolidate_session(session, console)
            return
        if user_input in {"/abort", "/exit --drop", "/quit --drop"}:
            console.print(
                Text(
                    "\n  ⚠ Sesión abortada sin consolidación post-mortem. Trayectoria descartada.\n",
                    style="bold yellow",
                )
            )
            return
        if user_input.startswith("/purge"):
            parts = user_input.split(maxsplit=1)
            target_arg = parts[1].strip() if len(parts) > 1 else ""
            if not target_arg or target_arg == ":last":
                removed = session.rollback_last_exchange(session.universe_id)
                console.print(
                    Text(
                        f"\n  ✓ Purgado el último intercambio ({len(removed)} turnos) del buffer activo de '{session.universe_id}'.\n",
                        style="bold green",
                    )
                )
            else:
                count = session.procedural.purge_heuristics(target_arg)
                console.print(
                    Text(
                        f"\n  ✓ Purgadas {count} heurística(s) que coincidían con '{target_arg}' de KùzuDB y USearch HNSW.\n",
                        style="bold green",
                    )
                )
            continue
        if user_input.startswith("/reject"):
            parts = user_input.split(maxsplit=1)
            reason = parts[1].strip() if len(parts) > 1 else "Respuesta rechazada explícitamente por el usuario"
            removed = session.rollback_last_exchange(session.universe_id)
            session.record_dead_end(reason, session.universe_id)
            console.print(
                Text(
                    f"\n  ✓ Registrado callejón sin salida (FAILED_DEAD_END) con penalización: '{reason}'.\n"
                    f"  ✓ Último intercambio ({len(removed)} turnos) purgado del buffer para no repetir el error.\n",
                    style="bold green",
                )
            )
            continue
        if user_input.startswith("/curiosity"):
            parts = user_input.split(maxsplit=2)
            subcmd = parts[1].lower() if len(parts) > 1 else "status"
            from reasoning.curiosity_engine import CuriosityEngine
            curiosity = CuriosityEngine(session.graph, session.procedural)
            if subcmd == "harvest":
                monitor = session.monitor_for(session.universe_id)
                turns = monitor.get_active_buffer()
                cues = curiosity.harvest_cues_from_turns(turns, universe_id=session.universe_id)
                console.print(
                    Text(
                        f"\n  ✓ Cosechadas {len(cues)} nueva(s) semilla(s) de curiosidad a partir de brechas técnicas.\n",
                        style="bold green" if len(cues) > 0 else "dim",
                    )
                )
            elif subcmd == "explore":
                cue_id = parts[2].strip() if len(parts) > 2 else ""
                console.print(Text("\n  🔍 Explorando autónomamente en CPU Pool (:8082) y SearXNG...", style="bold cyan"))
                report = curiosity.explore_cue(cue_id) if cue_id else curiosity.explore_next_pending_cue()
                if report and report.success:
                    console.print(
                        Text(
                            f"\n  ✓ Exploración completada: '{report.topic}'\n"
                            f"  ✓ Concepto destilado: {report.concept_id} en KùzuDB\n"
                            f"  ✓ Heurística procedural indexada: {report.heuristic_id} ({report.elapsed_ms:.0f}ms)\n",
                            style="bold green",
                        )
                    )
                else:
                    err = report.error if report else "No hay semillas pendientes para explorar."
                    console.print(Text(f"\n  ℹ {err}\n", style="yellow"))
            else:
                cues = session.graph.fetch_curiosity_cues(limit=20)
                if not cues:
                    console.print(Text("\n  ℹ No hay semillas de curiosidad registradas. Usa '/curiosity harvest' para cosechar brechas.\n", style="dim"))
                else:
                    console.print(Text(f"\n  === Semillas de Curiosidad Epistémica ({len(cues)}) ===", style="bold cyan"))
                    for cue in cues[:10]:
                        state_style = "bold green" if cue.get("state") == "RESOLVED" else "bold yellow"
                        console.print(
                            Text(
                                f"  • [{cue.get('state')}] {cue.get('topic')} (prioridad: {cue.get('priority', 0.0):.2f}, dominio: {cue.get('domain')})\n"
                                f"    Razón: {cue.get('rationale')}\n",
                                style=state_style,
                            )
                        )
            continue
        if user_input == "/reflect":
            _consolidate_session(session, console)
            continue
        if user_input in {"/help", "/?"}:
            print_command_help(console)
            continue
        if user_input == "/clear":
            console.clear()
            continue
        if user_input.startswith(("/think:deep", "/think")):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    Text(
                        "\n  usage: /think <problema u objetivo para explorar profundamente>\n"
                        "  ejemplo: /think ¿cuál es la mejor arquitectura de base de datos para Synap?\n",
                        style="bold yellow",
                    )
                )
                continue
            query = parts[1].strip()
            _run_single_turn(session, query, console, deep_exploration=True)
            continue
        if user_input.startswith("/command"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    Text(
                        "\n  usage: /command <diagnóstico-cli>\n"
                        "  ejemplos: /command git status  ·  /command df -h  ·  /command free -m  ·  /command nvidia-smi\n",
                        style="bold yellow",
                    )
                )
                continue
            cmd = parts[1].strip()
            _execute_host_command(cmd, console)
            continue
        if user_input.startswith("/fork"):
            parts = user_input.split()
            if len(parts) < 2:
                console.print(Text("\n  usage: /fork <new-universe-id> [name]\n", style="bold red"))
                continue
            new_id = parts[1]
            new_name = parts[2] if len(parts) > 2 else f"Session {new_id}"
            try:
                session.fork_universe(new_id, new_name)
            except ValueError as error:
                console.print(Text(f"\n  {error}\n", style="bold red"))
                continue
            console.print(Text(f"\n  ✓ forked into universe {new_id}\n", style="bold green"))
            continue
        if user_input == "/stats":
            console.print()
            console.print_json(json.dumps(session.get_session_stats(), default=str))
            console.print()
            continue
        if user_input == "/warnings":
            console.print()
            prepared = session.last_prepared
            if prepared is None:
                console.print(Text("no turn has been executed yet", style="dim"))
            else:
                render_warning_banner(prepared.warnings, console)
            console.print()
            continue
        if user_input.startswith("/goal"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print(Text("\n  usage: /goal <objective>\n", style="bold yellow"))
                continue
            objective = parts[1].strip()
            goal_res = _execute_goal_command(objective, console, master_url=session.server_url)
            if goal_res is not None:
                plan, result = goal_res
                if result.success and plan.target_dir:
                    try:
                        from workspace.indexer import default_workspace_indexer

                        default_workspace_indexer.index_workspace(plan.target_dir)
                    except Exception:
                        pass
                    try:
                        file_names = ", ".join(t.filename for t in plan.tasks)
                        session.record_turn(
                            "SYSTEM",
                            f"[Objetivo completado: '{plan.topic}'. "
                            f"Directorio de trabajo activo: {plan.target_dir}. "
                            f"Archivos generados: {file_names}]",
                            session.universe_id,
                        )
                    except Exception:
                        pass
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
    action: str = typer.Argument("stats", help="stats | dead-ends | audit | history"),
    domain: str = typer.Option("", help="Restrict the statistics to a domain."),
    universe_id: str = typer.Option("", help="Optional universe filter for audit/history."),
    valid_at_ms: int = typer.Option(0, help="Valid-time epoch ms for bi-temporal history (0 = now)."),
    recorded_at_ms: int = typer.Option(0, help="Recorded-at epoch ms for bi-temporal history (0 = now)."),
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

    project_root = str(Path(__file__).resolve().parents[2])
    src_dir = str(Path(__file__).resolve().parents[1])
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
            f"{model_name} ({ftype}, {slots} slots, RTX 4060 Ti)",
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
            f"{model_name} ({ftype}, {slots} slots, DDR5 RAM)",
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


@app.command(name="status")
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


@app.command(name="tui")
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


@app.command(name="omp")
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


@app.command(name="start")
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


@app.command(name="stop")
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


@app.command(name="restart")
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


def main() -> None:
    """Entry point of the ``synap`` console script."""
    app()


if __name__ == "__main__":
    main()
