"""Focused regression tests for the pure gateway helpers.

These pin the behavior of the universe routing and SSE frame builders before
and after they move out of ``gateway/server.py``.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from gateway.frames import (
    _content_frame,
    _openai_calls,
    _reset_frame,
    _tool_call_frame,
    _tool_frame,
)
from gateway.react import ToolCall
from gateway.routing import (
    DEFAULT_UNIVERSE,
    EXTERNAL_UNIVERSE_PREFIX,
    MAX_UNIVERSE_SLUG_CHARS,
    _tool_names,
    derive_universe,
)


def test_derive_universe_defaults_and_verbatim_universes() -> None:
    assert derive_universe(None) == DEFAULT_UNIVERSE
    assert derive_universe("   ") == DEFAULT_UNIVERSE
    assert derive_universe("univ-hermes-abc") == "univ-hermes-abc"


def test_derive_universe_slugifies_external_keys() -> None:
    assert (
        derive_universe("Hermes Session 42")
        == f"{EXTERNAL_UNIVERSE_PREFIX}hermes-session-42"
    )
    assert derive_universe("--Hello__World--") == f"{EXTERNAL_UNIVERSE_PREFIX}hello-world"
    # A punctuation-only key still gets its own isolated universe.
    assert derive_universe("!!!") == f"{EXTERNAL_UNIVERSE_PREFIX}session"


def test_derive_universe_bounds_long_keys_and_stays_deterministic() -> None:
    key = "a" * 400
    first = derive_universe(key)
    assert first == derive_universe(key)
    slug = first.removeprefix(EXTERNAL_UNIVERSE_PREFIX)
    assert len(slug) == MAX_UNIVERSE_SLUG_CHARS
    # Two long keys sharing a prefix must not collapse into one universe.
    assert derive_universe("a" * 399 + "b") != first


def test_tool_names_deduplicates_and_ignores_malformed_schemas() -> None:
    schemas: list[Mapping[str, Any]] = [
        {"function": {"name": "web_search"}},
        {"function": {"name": "web_search"}},
        {"function": {"name": "  git_tool  "}},
        {"function": {}},
        {"nope": 1},
    ]
    assert _tool_names(schemas) == ("web_search", "git_tool")
    assert _tool_names(None) == ()


def test_frames_are_openai_compatible_sse() -> None:
    frame = _content_frame("c1", 123, "m", "hola")
    assert frame.startswith("data: ") and frame.endswith("\n\n")
    event = json.loads(frame[6:])
    assert event["choices"][0]["delta"] == {"content": "hola"}

    reset = json.loads(_reset_frame("c1", 123, "m")[6:])
    assert reset["choices"][0]["delta"] == {"content": "", "reset": True}

    call = ToolCall(name="git_tool", arguments={"cmd": "status"}, raw="{}")
    tool = json.loads(_tool_call_frame("c1", 123, "m", [call], finish_reason="tool_calls")[6:])
    assert tool["choices"][0]["finish_reason"] == "tool_calls"
    assert tool["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "git_tool"

    telemetry = json.loads(_tool_frame("c1", 123, "m", {"tool_event": {"name": "git_tool"}})[6:])
    assert telemetry["choices"] == []
    assert telemetry["tool_event"] == {"name": "git_tool"}


def test_openai_calls_parses_mapping_and_json_strings() -> None:
    calls = _openai_calls(
        [
            {"name": "a", "arguments": {"x": 1}},
            {"name": "b", "arguments": '{"y": 2}'},
            {"name": "c", "arguments": "not json"},
            {"arguments": {"z": 3}},
            {"name": "  "},
            "not a mapping",
        ]
    )
    assert [call.name for call in calls] == ["a", "b", "c"]
    assert calls[0].arguments == {"x": 1}
    assert calls[1].arguments == {"y": 2}
    assert calls[2].arguments == {"input": "not json"}


def test_default_known_tools_match_the_registry() -> None:
    """The bare-call catalogue is derived from the registry, not a copy."""
    from gateway.react import DEFAULT_KNOWN_TOOLS
    from mcp.registry import MCPRegistry

    assert set(DEFAULT_KNOWN_TOOLS) == set(MCPRegistry().tool_names)
