"""Rich terminal rendering helpers for the Synap CLI.

Everything the user sees on the terminal is produced here: the banner, the
cross-universe dead-end warnings, the telemetry badge and the streaming
markdown surface.
"""

from __future__ import annotations

import contextlib
from typing import Any, Final, Iterator, Mapping

from inference.client import InferenceMetrics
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
]

#: The Synap banner.
BANNER_TEXT: Final[str] = r"""
  ____              _   _____
 / ___| _ __   __ _| |_|  _ \   _ __  _ __
 \___ \| '_ \ / _` | __| | | | | '_ \| '__|
  ___) | | | | (_| | |_| |_| | |_) | |
 |____/|_| |_|\__,_|\__|\__,_| .__/|_|
                            |_|
"""

#: Hardware allocation summary rendered under the banner.
HARDWARE_SUMMARY: Final[tuple[tuple[str, str], ...]] = (
    ("CPU", "AMD Ryzen 9 9950X (16C/32T)"),
    ("GPU", "NVIDIA RTX 4060 Ti 16 GB (Q8_0 KV cache)"),
    ("RAM", "128 GB DDR5 — 32 GB KùzuDB pool / 16 GB HNSW"),
    ("Graph", "KùzuDB in-process · USearch HNSW · DuckDB WAL"),
    ("Budget", "32,000 tokens (2,048 prefix / 8,192 subgraph / 17,664 buffer / 4,096 headroom)"),
)


def get_console() -> Console:
    """Return the shared console."""
    return Console()


def print_banner(console: Console | None = None) -> None:
    """Render the Synap banner with the hardware allocation summary."""
    target = console if console is not None else get_console()
    target.print(
        Panel(
            Text(BANNER_TEXT.strip("\n"), style="bold cyan"),
            title="[bold cyan]SYNAP[/bold cyan]",
            subtitle="[dim]Universal Reasoning Graph & Infinite Context Orchestrator[/dim]",
            border_style="cyan",
            expand=False,
        )
    )
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold magenta", justify="right")
    table.add_column(style="white")
    for label, value in HARDWARE_SUMMARY:
        table.add_row(label, value)
    target.print(table)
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


def print_metrics(
    metrics: InferenceMetrics,
    zone_counts: Mapping[str, int],
    universe_id: str = "",
    console: Console | None = None,
) -> None:
    """Print the telemetry badge of a completed turn."""
    target = console if console is not None else get_console()
    target.print(
        Text(
            render_metrics(metrics, zone_counts, universe_id),
            style="dim white on grey23",
        )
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

    def flush(self) -> None:
        """Finish the live region and print the final markdown."""
        if self._live is not None:
            self._live.update(self._renderable())
            self._live.stop()
            self._live = None
        text = "".join(self._buffer)
        if text.strip():
            self._console.print(Markdown(text))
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
