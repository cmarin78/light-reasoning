"""Trajectory consolidation at the end of a REPL session."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from rich.console import Console
from rich.text import Text

from cli.runtime import DEFAULT_GATEWAY_URL
from core.session import ChatSession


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
