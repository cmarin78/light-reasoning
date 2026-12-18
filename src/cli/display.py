"""Rich terminal rendering helpers for the Synap CLI.

Everything the user sees on the terminal is produced here: the banner, the
cross-universe dead-end warnings, the telemetry badge and the streaming
markdown surface.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any, Final, Iterator, Mapping

from inference import config as inference_config
from inference.client import InferenceMetrics
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

__all__ = [
    "get_console",
    "print_banner",
    "render_warning_banner",
    "render_metrics",
    "print_metrics",
    "render_markdown_stream",
    "MarkdownStreamer",
    "BANNER_TEXT",
    "render_tool_call_start",
    "render_tool_call_result",
    "render_turn_telemetry",
    "render_user_turn_header",
    "hardware_summary",
]

#: The Synap banner.
BANNER_TEXT: Final[str] = r"""
  ██████╗ ██╗   ██╗███╗   ██╗ █████╗ ██████╗ 
 ██╔════╝ ╚██╗ ██╔╝████╗  ██║██╔══██╗██╔══██╗
 ╚█████╗   ╚████╔╝ ██╔██╗ ██║███████║██████╔╝
  ╚═══██╗   ╚██╔╝  ██║╚██╗██║██╔══██║██╔═══╝ 
 ██████╔╝    ██║   ██║ ╚████║██║  ██║██║     
 ╚═════╝     ╚═╝   ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝     
"""

def hardware_summary() -> tuple[tuple[str, str], ...]:
    """Return the banner hardware lines from runtime configuration.

    The labels are configuration, not measurements: a deployment describes
    its own machine through ``SYNAP_HARDWARE_*`` instead of inheriting
    someone else's hardware baked into the source.
    """
    return (
        (
            "CPU",
            f"{inference_config.HARDWARE_CPU_LABEL} · {inference_config.WORKER_MODEL} "
            f"({inference_config.CPU_WORKER_URL})",
        ),
        (
            "GPU",
            f"{inference_config.HARDWARE_GPU_LABEL} · {inference_config.MAIN_MODEL} "
            f"({inference_config.GPU_MASTER_URL})",
        ),
        ("RAM", inference_config.HARDWARE_RAM_LABEL),
        ("Graph", "KùzuDB in-process · USearch HNSW · DuckDB WAL"),
        ("Engine", "Bitemporal Graph · Epistemic Grounding · Anti-Stall Guard"),
        ("Budget", "32,000 tokens (2,048 prefix / 8,192 subgraph / 17,664 buffer / 4,096 headroom)"),
    )


def get_console() -> Console:
    """Return the shared console."""
    return Console()


def print_banner(console: Console | None = None) -> None:
    """Render the Synap banner with the hardware allocation summary."""
    target = console if console is not None else get_console()
    
    hw_table = Table(box=None, show_header=False, padding=(0, 2), pad_edge=False)
    hw_table.add_column(style="bold cyan", justify="right")
    hw_table.add_column(style="dim white")
    for label, value in hardware_summary():
        hw_table.add_row(label, value)

    content_table = Table.grid(padding=(1, 0))
    content_table.add_row(Text(BANNER_TEXT.strip("\n"), style="bold cyan"))
    content_table.add_row(hw_table)

    target.print(
        Panel(
            content_table,
            title="[bold bright_white on blue] SYNAP [/] [bold cyan]Universal Reasoning Graph[/]",
            subtitle="[bold dim cyan]Autonomous Cognitive Engine · v0.1.0[/]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2),
            expand=False,
        )
    )
    target.print()


def render_warning_banner(
    warnings: list[dict[str, Any]],
    console: Console | None = None,
) -> Panel | None:
    """Render the cross-universe dead-end warnings as a high-priority panel."""
    if not warnings:
        return None
    table = Table(
        show_header=True,
        header_style="bold yellow",
        expand=False,
        box=None,
        pad_edge=False,
    )
    table.add_column("Concept", style="bold yellow", no_wrap=True)
    table.add_column("Origin", style="dim yellow", no_wrap=True)
    table.add_column("Penalty", justify="right", style="bold red", no_wrap=True)
    table.add_column("Verified Rationale", style="yellow")
    for warning in warnings:
        table.add_row(
            f"⚠ {warning.get('concept_id', '')}",
            str(warning.get("origin_universe_id", "")),
            f"{float(warning.get('penalty_weight', 0.0)):.2f}",
            str(warning.get("rationale", "")),
        )
    panel = Panel(
        table,
        title="[bold red]⚠️ KNOWN DEAD-ENDS — CROSS-UNIVERSE TRANSFER[/bold red]",
        border_style="red",
        expand=False,
    )
    if console is not None:
        console.print(panel)
    return panel


def render_metrics(
    metrics: InferenceMetrics,
    zone_counts: Mapping[str, int],
    universe_id: str = "",
) -> str:
    """Render the compact telemetry badge of a completed turn."""
    cache_state = "HIT" if metrics.prefix_cached else "MISS"
    total = int(zone_counts.get("total_tokens", 0))
    parts = [
        f"TTFT: {metrics.ttft_ms:.0f}ms",
        f"Speed: {metrics.tokens_per_sec:.0f} tok/s",
        f"Prefix Cache: {cache_state}",
    ]
    if universe_id:
        parts.append(f"Universe: {universe_id}")
    parts.append(f"Tokens: {total}")
    return " | ".join(parts)


def render_turn_telemetry(
    ttft_ms: float,
    speed_tps: float,
    total_tokens: int = 0,
    universe_id: str = "",
    prefix_cached: bool = False,
    model_name: str = "Qwen 2.5 14B",
    console: Console | None = None,
) -> None:
    """Render an aesthetic Hermes-style status pill for turn completion."""
    target = console if console is not None else get_console()
    cache_badge = "[bold green]HIT[/bold green]" if prefix_cached else "[dim]MISS[/dim]"

    parts = [
        f"[bold cyan]⚡ {speed_tps:.1f} tok/s[/bold cyan]",
        f"[dim white]⏱ TTFT: {ttft_ms:.0f}ms[/dim white]",
    ]
    if universe_id:
        parts.append(f"[bold magenta]🏷 Universe: {universe_id}[/bold magenta]")
    if total_tokens > 0:
        parts.append(f"[dim white]📊 Tokens: {total_tokens}[/dim white]")
    parts.append(f"[bold blue]🧠 {model_name}[/bold blue]")
    parts.append(f"[dim]🎯 Cache: {cache_badge}[/dim]")

    content = "  ·  ".join(parts)
    panel = Panel(
        content,
        box=box.ROUNDED,
        border_style="grey35",
        padding=(0, 1),
        expand=False,
    )
    target.print(panel)


def render_tool_call_start(
    tool: str,
    arguments: dict[str, Any] | str,
    console: Console | None = None,
) -> None:
    """Render a Hermes-grade tool execution start card."""
    target = console if console is not None else get_console()
    if isinstance(arguments, str):
        try:
            import json
            args_dict = json.loads(arguments)
        except Exception:
            args_dict = {"raw": arguments}
    else:
        args_dict = arguments or {}

    grid = Table.grid(padding=(0, 1))
    grid.add_column(style="dim cyan", no_wrap=True)
    grid.add_column(style="white")

    if tool in {"workspace_write", "write_file"}:
        path = args_dict.get("file_path") or args_dict.get("path") or "unknown"
        content = str(args_dict.get("content", ""))
        lines = len(content.splitlines()) if content else 0
        title = f"[bold #bd93f9]⚡ Tool:[/] [bold cyan]write[/] [bold bright_white]{path}[/]"
        grid.add_row("Path:", f"[bold white]{path}[/]")
        grid.add_row("Size:", f"[dim]{lines} lines, {len(content.encode('utf-8'))} bytes[/dim]")
        border_color = "#bd93f9"
    elif tool in {"workspace_read", "read_file"}:
        path = args_dict.get("file_path") or args_dict.get("path") or "unknown"
        title = f"[bold #bd93f9]⚡ Tool:[/] [bold cyan]read[/] [bold bright_white]{path}[/]"
        grid.add_row("Path:", f"[bold white]{path}[/]")
        border_color = "#bd93f9"
    elif tool in {"workspace_exec", "terminal", "host_cli"}:
        cmd = args_dict.get("command") or args_dict.get("cmd") or ""
        cwd = args_dict.get("workspace_path") or args_dict.get("cwd") or "."
        title = f"[bold #ffb86c]⚡ Shell:[/] [bold bright_white]terminal[/]"
        grid.add_row("Command:", f"[bold green]$ {cmd}[/]")
        if cwd != ".":
            grid.add_row("Cwd:", f"[dim]{cwd}[/dim]")
        border_color = "#ffb86c"
    elif tool in {"web_search"}:
        q = args_dict.get("query") or ""
        title = f"[bold #8be9fd]⚡ Tool:[/] [bold cyan]web_search[/]"
        grid.add_row("Query:", f"[italic white]\"{q}\"[/]")
        border_color = "#8be9fd"
    elif tool in {"deep_reasoning"}:
        obj = args_dict.get("objective") or args_dict.get("query") or ""
        title = f"[bold #ff79c6]🧠 Tool:[/] [bold cyan]deep_reasoning (DeepSeek-R1)[/]"
        grid.add_row("Goal:", f"[italic white]{obj}[/]")
        border_color = "#ff79c6"
    elif tool in {"spawn_subagent"}:
        role = args_dict.get("role") or ""
        goal = args_dict.get("goal") or ""
        title = f"[bold #50fa7b]👥 Tool:[/] [bold cyan]spawn_subagent[/]"
        grid.add_row("Role:", f"[bold white]{role}[/]")
        grid.add_row("Goal:", f"[italic white]{goal}[/]")
        border_color = "#50fa7b"
    else:
        title = f"[bold #bd93f9]⚡ Tool:[/] [bold cyan]{tool}[/]"
        border_color = "#6272a4"
        for k, v in list(args_dict.items())[:4]:
            val_str = str(v)
            if len(val_str) > 60:
                val_str = val_str[:57] + "..."
            grid.add_row(f"{k}:", val_str)

    target.print()
    target.print(
        Panel(
            grid,
            title=title,
            border_style=border_color,
            box=box.ROUNDED,
            padding=(0, 1),
            expand=False,
        )
    )


def render_tool_call_result(
    tool: str,
    status: str,
    duration_ms: float,
    output: Any = None,
    console: Console | None = None,
) -> None:
    """Render a clean tool completion badge with optional output preview."""
    target = console if console is not None else get_console()
    is_ok = str(status).lower() in {"success", "ok", "0", "true"}
    dur_str = f"{duration_ms:.1f}ms" if isinstance(duration_ms, (int, float)) else f"{duration_ms}ms"
    if is_ok:
        badge = f"[bold green]✓[/bold green] [bold cyan]{tool}[/bold cyan] [dim green]completó en {dur_str}[/dim green]"
    else:
        badge = f"[bold red]✗[/bold red] [bold cyan]{tool}[/bold cyan] [bold red]error en {dur_str} (status: {status})[/bold red]"

    target.print(f"  {badge}")
    if output and not is_ok:
        if isinstance(output, str):
            out_str = output
        elif isinstance(output, dict):
            err = output.get("error") or output.get("message") or output.get("stderr") or output.get("detail")
            if err:
                out_str = str(err)
            else:
                out_str = json.dumps(output, indent=2, ensure_ascii=False)
        else:
            out_str = str(output)

        preview = out_str.strip().splitlines()
        preview_text = "\n".join(preview[:4])
        if len(preview) > 4:
            preview_text += "\n[dim]... (salida truncada)[/dim]"
        target.print(
            Panel(
                preview_text,
                border_style="red",
                box=box.MINIMAL,
                padding=(0, 1),
                expand=False,
            )
        )
    target.print()


def render_user_turn_header(
    universe_id: str = "univ-default",
    console: Console | None = None,
) -> None:
    """Render a subtle user turn divider."""
    target = console if console is not None else get_console()
    target.print()
    target.print(f"[bold cyan]╭─  you[/bold cyan] [dim cyan]· {universe_id} ─╮[/dim cyan]")


def print_metrics(
    metrics: InferenceMetrics,
    zone_counts: Mapping[str, int],
    universe_id: str = "",
    console: Console | None = None,
) -> None:
    """Print the telemetry badge of a completed turn."""
    target = console if console is not None else get_console()
    render_turn_telemetry(
        ttft_ms=metrics.ttft_ms,
        speed_tps=metrics.tokens_per_sec,
        total_tokens=int(zone_counts.get("total_tokens", 0)),
        universe_id=universe_id,
        prefix_cached=metrics.prefix_cached,
        console=target,
    )


class MarkdownStreamer:
    """Accumulates streamed tokens and renders them as live markdown."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console if console is not None else get_console()
        self._buffer: list[str] = []
        self._live: Live | None = None

    # ------------------------------------------------------------------
    # Streaming surface
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the live rendering region."""
        if self._live is None:
            self._console.print()
            self._live = Live(
                Group(self._renderable()),
                console=self._console,
                refresh_per_second=12,
                transient=True,
            )
            self._live.start()

    def write(self, text: str) -> None:
        """Append a streamed token."""
        if not text:
            return
        self._buffer.append(text)
        if self._live is not None:
            self._live.update(self._renderable())

    def reset(self) -> None:
        """Clear accumulated buffer when speculative pre-tool text is wiped by the gateway."""
        self._buffer.clear()
        if self._live is not None:
            self._live.update(self._renderable())

    def flush(self) -> None:
        """Finish the live region and print the final markdown."""
        if self._live is not None:
            self._live.update(self._renderable())
            self._live.stop()
            self._live = None
        text = "".join(self._buffer)
        if text.strip():
            self._console.print(Markdown(text))
            self._console.print()
        self._buffer.clear()

    @property
    def text(self) -> str:
        """Return the accumulated text."""
        return "".join(self._buffer)

    def _renderable(self) -> Markdown:
        return Markdown("".join(self._buffer) or " ")


@contextlib.contextmanager
def render_markdown_stream(
    console: Console | None = None,
) -> Iterator[MarkdownStreamer]:
    """Stream markdown tokens into a live region of the console."""
    streamer = MarkdownStreamer(console)
    streamer.start()
    try:
        yield streamer
    finally:
        streamer.flush()
