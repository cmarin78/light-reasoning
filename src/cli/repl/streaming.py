"""Streamed turn helpers shared by the gateway and local REPLs."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any, Final

from rich.console import Console
from rich.text import Text

from cli.display import (
    print_metrics,
    render_markdown_stream,
    render_tool_call_result,
    render_tool_call_start,
    render_turn_telemetry,
    render_warning_banner,
)
from cli.runtime import DEFAULT_GATEWAY_URL
from core.session import ChatSession
from inference import config as inference_config

_INTERRUPT_NOTICE = (
    "\n  ⚠ Generación interrumpida. Volviendo al prompt; la sesión sigue activa.\n"
)

#: The gateway owns the turn deadline, so the CLI stream waits exactly that
#: long: a shorter client timeout would cut a slow turn before the server
#: closes it and report a spurious error.
GATEWAY_STREAM_TIMEOUT_SEC: Final[float] = inference_config.DEFAULT_TURN_TIMEOUT_SEC


def _announce_interrupt(console: Console) -> None:
    """Report Ctrl+C as a stopped stream, not a closed session."""
    console.print(Text(_INTERRUPT_NOTICE, style="bold yellow"))


def _stream_gateway_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Stream a completion from the Synap Gateway, handling ReAct tool events."""
    payload = {
        "model": inference_config.MAIN_MODEL_REQUEST_ID,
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
        response = urllib.request.urlopen(req, timeout=GATEWAY_STREAM_TIMEOUT_SEC)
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
    except KeyboardInterrupt:
        # Ctrl+C stops the stream; the live region is closed by the
        # render_markdown_stream context manager before we get here.
        _announce_interrupt(console)
        return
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


def _run_gateway_single_turn(
    message: str,
    universe_id: str,
    console: Console,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    deep_exploration: bool = False,
) -> None:
    """Send one message to the gateway and print the streamed reply with its telemetry."""
    _stream_gateway_turn(message, universe_id, console, gateway_url, deep_exploration)


def _run_single_turn(
    session: ChatSession,
    message: str,
    console: Console,
    deep_exploration: bool = False,
) -> None:
    """Send one message and print the streamed reply with its telemetry."""
    if deep_exploration:
        try:
            _run_deep_exploration(session, message, console)
        except KeyboardInterrupt:
            _announce_interrupt(console)
            return
    prepared = session.prepare_turn(message)
    if prepared.warnings:
        render_warning_banner(prepared.warnings, console)

    async def _stream() -> None:
        with render_markdown_stream(console) as streamer:
            async for chunk in session.stream_prepared(prepared):
                streamer.write(chunk)

    try:
        asyncio.run(_stream())
    except KeyboardInterrupt:
        # The stream's context manager already closed the live region.
        _announce_interrupt(console)
        return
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
