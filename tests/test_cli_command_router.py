"""Tests for the shared REPL slash-command dispatcher.

Run with ``python -m pytest tests/test_cli_command_router.py``.
"""

from __future__ import annotations

import io
import os
import sys
from typing import Any

from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cli.commands.chat import (
    CommandOutcome,
    SlashCommandRouter,
    _build_gateway_command_router,
    _build_local_command_router,
    _make_curiosity_handler,
    _make_exit_handler,
    _make_purge_handler,
    _make_think_handler,
)


def _console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False)


class _FakeSession:
    """Only the attributes the router builders read while registering."""

    universe_id = "univ-test"
    server_url = "http://127.0.0.1:8081"


def test_dispatch_resolves_aliases_and_passes_arguments() -> None:
    router = SlashCommandRouter()
    seen: list[str] = []

    def handler(args: str, _console: Console) -> CommandOutcome:
        seen.append(args)
        return CommandOutcome.HANDLED

    router.register("/think", handler, "/t")
    assert router.dispatch("/t deep question", _console()) is CommandOutcome.HANDLED
    assert seen == ["deep question"]


def test_unregistered_command_falls_through_to_the_model() -> None:
    router = SlashCommandRouter()
    assert router.dispatch("/unknown x", _console()) is CommandOutcome.MESSAGE
    assert router.dispatch("plain text", _console()) is CommandOutcome.MESSAGE


def test_exact_registration_wins_over_the_parsed_prefix() -> None:
    router = SlashCommandRouter()
    router.register("/exit", lambda _args, _c: CommandOutcome.EXIT)
    router.register_exact("/exit --drop", lambda _args, _c: CommandOutcome.HANDLED)
    assert router.dispatch("/exit --drop", _console()) is CommandOutcome.HANDLED
    assert router.dispatch("/exit", _console()) is CommandOutcome.EXIT


def test_think_usage_never_runs_the_exploration() -> None:
    calls: list[str] = []
    handler = _make_think_handler(lambda query, _console: calls.append(query))
    assert handler("", _console()) is CommandOutcome.HANDLED
    assert calls == []
    assert handler("real question", _console()) is CommandOutcome.HANDLED
    assert calls == ["real question"]


def test_exit_handler_consolidates_before_leaving() -> None:
    consolidated: list[bool] = []
    handler = _make_exit_handler(lambda _console: consolidated.append(True))
    assert handler("", _console()) is CommandOutcome.EXIT
    assert consolidated == [True]


def test_purge_handler_renders_both_kinds() -> None:
    console = _console()
    with console.capture() as capture:
        _make_purge_handler(lambda _target: ("heuristics", 3, "univ-a"))(
            "pickle", console
        )
    assert "Purgadas 3 heurística(s)" in capture.get()
    assert "'pickle'" in capture.get()

    console = _console()
    with console.capture() as capture:
        _make_purge_handler(lambda _target: ("turns", 2, "univ-a"))("", console)
    assert "Purgado el último intercambio (2 turnos)" in capture.get()


def test_curiosity_handler_renders_an_exploration_report() -> None:
    class Backend:
        def harvest(self) -> int:
            return 0

        def explore(self, cue_id: str) -> dict[str, Any]:
            return {
                "ok": True,
                "topic": "topic",
                "concept_id": "concept",
                "heuristic_id": "heuristic",
                "elapsed_ms": 12.0,
            }

        def cues(self) -> list[dict[str, Any]]:
            return []

    console = _console()
    with console.capture() as capture:
        _make_curiosity_handler(Backend())("explore cue-1", console)
    output = capture.get()
    assert "Exploración completada" in output
    assert "heuristic" in output


def test_both_repls_share_the_grammar_and_keep_their_own_commands() -> None:
    gateway = _build_gateway_command_router(
        "http://127.0.0.1:8000", lambda: "univ-test", lambda _new: None
    )
    local = _build_local_command_router(_FakeSession())  # type: ignore[arg-type]

    assert set(gateway.commands) - set(local.commands) == {"/dialectic", "/dream"}
    assert set(local.commands) - set(gateway.commands) == {"/warnings"}

    common = {
        "/help",
        "/clear",
        "/command",
        "/think",
        "/goal",
        "/stats",
        "/reflect",
        "/purge",
        "/reject",
        "/curiosity",
        "/fork",
        "/exit",
        "/abort",
    }
    assert common <= set(gateway.commands)
    assert common <= set(local.commands)


def test_drop_aliases_abort_without_touching_the_session() -> None:
    for router in (
        _build_gateway_command_router(
            "http://127.0.0.1:8000", lambda: "univ-test", lambda _new: None
        ),
        _build_local_command_router(_FakeSession()),  # type: ignore[arg-type]
    ):
        assert router.dispatch("/exit --drop", _console()) is CommandOutcome.EXIT
        assert router.dispatch("/quit --drop", _console()) is CommandOutcome.EXIT


def test_local_repl_routes_commands_messages_and_exit(monkeypatch: Any) -> None:
    from cli.commands import chat

    inputs = iter(["/help", "hello model", "/exit"])
    monkeypatch.setattr(chat, "read_user_input", lambda *_a, **_k: next(inputs))
    monkeypatch.setattr(chat, "create_interactive_prompt_session", lambda: None)
    messages: list[str] = []
    consolidated: list[bool] = []
    monkeypatch.setattr(
        chat, "_run_single_turn", lambda _s, message, _c: messages.append(message)
    )
    monkeypatch.setattr(
        chat, "_consolidate_session", lambda _s, _c: consolidated.append(True)
    )

    chat._run_repl(_FakeSession(), _console())  # type: ignore[arg-type]

    assert messages == ["hello model"]
    assert consolidated == [True]


def test_gateway_repl_routes_commands_messages_and_exit(monkeypatch: Any) -> None:
    from cli.commands import chat

    inputs = iter(["hello model", "/exit"])
    monkeypatch.setattr(chat, "read_user_input", lambda *_a, **_k: next(inputs))
    monkeypatch.setattr(chat, "create_interactive_prompt_session", lambda: None)
    streamed: list[str] = []
    consolidated: list[bool] = []
    monkeypatch.setattr(
        chat,
        "_stream_gateway_turn",
        lambda message, _u, _c, _g, deep_exploration=False: streamed.append(message),
    )
    monkeypatch.setattr(
        chat, "_consolidate_via_gateway", lambda _u, _c, _g: consolidated.append(True)
    )

    chat._run_gateway_repl("univ-test", _console(), "http://127.0.0.1:8000")

    assert streamed == ["hello model"]
    assert consolidated == [True]
