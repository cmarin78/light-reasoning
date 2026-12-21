"""Rich rendering glue for the interactive REPLs."""

from __future__ import annotations

import rich.box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from reasoning.goal_orchestrator import GoalProgressSnapshot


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
