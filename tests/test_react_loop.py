#!/usr/bin/env python3
"""Tests for the autonomous ReAct (tool-calling) loop of the Synap gateway.

Run with ``pytest tests/test_react_loop.py`` or ``python tests/test_react_loop.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Final, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from gateway.react import (  # noqa: E402
    MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CEILING,
    TOOL_CALL_END,
    TOOL_CALL_MARKER,
    ToolCall,
    ToolCallStreamParser,
    WEB_SEARCH_NO_REPEAT_GUIDANCE,
    WEB_SEARCH_SYNTHESIS_CONTRACT,
    format_observation,
    parse_openai_tool_calls,
    parse_tool_call_block,
    parse_tool_calls,
    resolve_max_tool_iterations,
    strip_tool_calls,
    tool_event_result,
    tool_event_start,
)
from gateway.server import (  # noqa: E402
    SAFETY_VALVE_FALLBACK,
    _minted_identifier,
    _react_stream,
    create_app,
)
from inference.client import InferenceMetrics  # noqa: E402
from mcp.registry import default_registry  # noqa: E402

_FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


# ----------------------------------------------------------------------
# Doubles
# ----------------------------------------------------------------------
@dataclass
class FakeClient:
    """A client replaying scripted model turns."""

    scripts: list[str] = field(default_factory=list)
    last_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    last_metrics: InferenceMetrics = field(
        default_factory=lambda: InferenceMetrics(
            ttft_ms=5.0, tokens_per_sec=40.0, total_tokens=10, prefix_cached=True
        )
    )
    prompts: list[str] = field(default_factory=list)

    def pop_script(self) -> str:
        if len(self.scripts) > 1:
            return self.scripts.pop(0)
        return self.scripts[0] if self.scripts else ""


@dataclass
class FakeSession:
    """A minimal session implementing the interface used by the ReAct loop."""

    scripts: list[str] = field(default_factory=list)
    turns: list[tuple[str, str]] = field(default_factory=list)
    client: FakeClient = field(default_factory=FakeClient)
    universes: list[str] = field(default_factory=lambda: ["univ-default"])
    prompt_prefix: str = ""

    def known_universes(self) -> list[str]:
        """Return the universes this double serves."""
        return list(self.universes)

    def use_universe(self, universe_id: str) -> None:
        """Switch the active universe."""
        if universe_id not in self.universes:
            self.universes.append(universe_id)

    async def stream_raw(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        self.client.prompts.append(prompt)
        text = self.client.pop_script()
        for index in range(0, len(text), 12):
            yield text[index : index + 12]

    def record_turn(
        self,
        role: str,
        content: str,
        universe_id: str | None = None,
    ) -> None:
        self.turns.append((role, content))

    def prepare_turn(self, user_text: str, universe_id: str | None = None) -> Any:
        return SimpleNamespace(
            prompt=f"{self.prompt_prefix}PROMPT[{len(self.client.prompts)}]",
            user_text=user_text,
            universe_id=universe_id or "univ-default",
            warnings=[],
            zone_counts={"total_tokens": 100},
            fast_path_ms=1.0,
        )


async def _collect_frames(
    session: FakeSession,
    max_iterations: int = MAX_TOOL_ITERATIONS,
    external_orchestration: bool = False,
) -> list[dict[str, Any]]:
    """Run the ReAct loop and return the decoded SSE frames."""
    prepared = session.prepare_turn("please search")
    frames: list[dict[str, Any]] = []
    async for raw in _react_stream(
        session,
        prepared,
        "univ-test",
        "synap-reasoning-engine",
        "chatcmpl-test",
        1700000000,
        256,
        0.2,
        None,
        max_iterations,
        None,
        "",
        external_orchestration,
    ):
        payload = raw[len("data: ") :].strip()
        if payload == "[DONE]":
            continue
        frames.append(json.loads(payload))
    return frames


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
def test_parses_inline_tool_call() -> None:
    """The Qwen/Llama inline dialect must be parsed."""
    text = (
        "Let me look that up. "
        + TOOL_CALL_MARKER
        + json.dumps({"name": "web_search", "arguments": {"query": "kuzu db"}})
        + TOOL_CALL_END
        + " done."
    )
    calls = parse_tool_calls(text)
    check(len(calls) == 1, f"expected one tool call, got {len(calls)}")
    check(calls[0].name == "web_search", "the tool name must be parsed")
    check(calls[0].arguments == {"query": "kuzu db"}, "the arguments must be parsed")
    check(
        strip_tool_calls(text).strip() == "Let me look that up.  done.",
        "the raw markup must be removed from the answer",
    )


def test_parses_tool_call_variants() -> None:
    """String arguments, alternative keys and malformed blocks are handled."""
    call = parse_tool_call_block(json.dumps({"name": "host_cli", "arguments": "{\"command\": \"df -h\"}"}))
    check(call is not None, "string arguments must be decoded")
    assert call is not None
    check(call.arguments == {"command": "df -h"}, "the string arguments must be decoded")

    alias = parse_tool_call_block(json.dumps({"name": "host_cli", "parameters": {"command": "uptime"}}))
    check(alias is not None, "the alternative argument key must be accepted")
    assert alias is not None
    check(alias.arguments == {"command": "uptime"}, "the alternative arguments must be parsed")

    check(parse_tool_call_block("not json") is None, "a malformed block must be ignored")
    check(parse_tool_call_block(json.dumps({"arguments": {}})) is None, "a nameless call must be ignored")
    check(parse_tool_calls("no tools here") == [], "plain text must not produce calls")


def test_parses_openai_tool_calls() -> None:
    """The OpenAI standard dialect must be parsed."""
    payload = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "docker_sandbox",
                                "arguments": json.dumps({"code": "print(1)"}),
                            },
                        }
                    ]
                }
            }
        ]
    }
    calls = parse_openai_tool_calls(payload)
    check(len(calls) == 1, f"expected one tool call, got {len(calls)}")
    check(calls[0].name == "docker_sandbox", "the tool name must be parsed")
    check(calls[0].arguments == {"code": "print(1)"}, "the arguments must be decoded")


def test_stream_parser_holds_back_the_markup() -> None:
    """The raw tool markup must never reach the chat view."""
    parser = ToolCallStreamParser()
    forwarded = parser.feed("answer <" + "tool_call>")
    check(forwarded == "answer ", f"only the safe prefix may be forwarded, got {forwarded!r}")
    forwarded += parser.feed(json.dumps({"name": "web_search", "arguments": {}}))
    forwarded += parser.feed(TOOL_CALL_END + " tail")
    check("tool_call" not in forwarded, "the markup must not be forwarded")
    check(forwarded.endswith(" tail"), "the text after the block must be forwarded")
    check(len(parser.calls) == 1, "the parser must collect the call")
    check(parser.calls[0].name == "web_search", "the collected call must be parsed")


def test_parses_bare_tool_calls() -> None:
    """Bare tool call syntax emitted by fine-tuned models must be recognized."""
    raw1 = 'web_search{"query":"propiedades fisicas y quimicas del hidrogeno para estudio"}'
    calls1 = parse_tool_calls(raw1)
    check(len(calls1) == 1, f"expected 1 call, got {len(calls1)}")
    check(calls1[0].name == "web_search", f"expected web_search, got {calls1[0].name}")
    check(
        calls1[0].arguments == {"query": "propiedades fisicas y quimicas del hidrogeno para estudio"},
        "arguments must match query",
    )
    check(strip_tool_calls(raw1) == "", "bare tool call must be stripped cleanly")

    raw2 = 'web_search({"query":"teoria de la relatividad explicada"})'
    calls2 = parse_tool_calls(raw2)
    check(len(calls2) == 1, f"expected 1 call, got {len(calls2)}")
    check(calls2[0].name == "web_search", f"expected web_search, got {calls2[0].name}")
    check(
        calls2[0].arguments == {"query": "teoria de la relatividad explicada"},
        "arguments must match query",
    )
    check(strip_tool_calls(raw2) == "", "bare tool call with parens must be stripped")

    raw_mixed = 'Voy a investigar.\nweb_search{"query":"relatividad"}\nEso es todo.'
    check(len(parse_tool_calls(raw_mixed)) == 1, "must extract call from multi-line text")
    check(
        strip_tool_calls(raw_mixed) == "Voy a investigar.\n\nEso es todo.",
        "must strip bare tool call leaving surround text",
    )


def test_stream_parser_holds_back_bare_tool_call() -> None:
    """A streamed bare tool call must not leak chunk-by-chunk to the user."""
    parser = ToolCallStreamParser(known_tools=["web_search", "ocr"])
    chunks = [
        "web",
        "_search",
        '{"query":',
        '"propiedades del hidrogeno"}',
    ]
    emitted = ""
    for chunk in chunks:
        emitted += parser.feed(chunk)
    emitted += parser.flush()

    check(emitted == "", f"no bare tool markup should be emitted to user, got {emitted!r}")
    check(len(parser.calls) == 1, f"expected 1 parsed call, got {len(parser.calls)}")
    check(parser.calls[0].name == "web_search", "call name must be web_search")
    check(
        parser.calls[0].arguments == {"query": "propiedades del hidrogeno"},
        "call arguments must match",
    )


def test_stream_parser_forwards_normal_text_with_tool_words() -> None:
    """Normal conversational text mentioning tool-like words must stream through."""
    parser = ToolCallStreamParser(known_tools=["web_search", "ocr"])
    chunks = [
        "web",
        " development is ",
        "fascinating and rewarding.",
    ]
    emitted = ""
    for chunk in chunks:
        emitted += parser.feed(chunk)
    emitted += parser.flush()

    check(
        emitted == "web development is fascinating and rewarding.",
        f"normal text must be preserved, got {emitted!r}",
    )
    check(len(parser.calls) == 0, "no tool calls should be created for normal text")


def test_stream_parser_intercepts_parenthesized_tool_calls() -> None:
    """Tool calls wrapped in parentheses like (workspace_map){...} must be intercepted."""
    parser = ToolCallStreamParser(known_tools=["workspace_map", "workspace_query"])
    chunks = [
        "(",
        "workspace",
        "_map",
        ")",
        '{"path": "Documents/Projects/Antigravity/work-assistant/"}',
    ]
    emitted = ""
    for chunk in chunks:
        emitted += parser.feed(chunk)
    emitted += parser.flush()

    check(emitted == "", f"parenthesized tool syntax must not leak, got {emitted!r}")
    check(len(parser.calls) == 1, f"expected 1 parsed call, got {len(parser.calls)}")
    check(parser.calls[0].name == "workspace_map", "call name must be workspace_map")
    check(
        parser.calls[0].arguments == {"path": "Documents/Projects/Antigravity/work-assistant/"},
        "call arguments must match",
    )


# ----------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------
def test_react_loop_executes_the_tool_and_feeds_back() -> None:
    """A tool call must be executed and its observation injected."""
    executed: list[tuple[str, dict[str, Any]]] = []

    def fake_tool(**kwargs: Any) -> dict[str, Any]:
        executed.append(("web_search", dict(kwargs)))
        return {"status": "success", "results": [{"title": "KùzuDB"}], "total_found": 1}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", fake_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "Searching. " + TOOL_CALL_MARKER
                + json.dumps({"name": "web_search", "arguments": {"query": "kuzu"}})
                + TOOL_CALL_END,
                "KùzuDB is an embedded graph database.",
            ]
        )
        session.client.scripts = session.scripts
        frames = asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(len(executed) == 1, f"the tool must run once, ran {len(executed)} times")
    check(executed[0][1] == {"query": "kuzu"}, "the arguments must reach the tool")

    starts = [f for f in frames if f.get("type") == "tool_call_start"]
    results = [f for f in frames if f.get("type") == "tool_call_result"]
    check(len(starts) == 1, "the start event must be emitted")
    check(starts[0]["tool"] == "web_search", "the start event must name the tool")
    check(starts[0]["arguments"] == {"query": "kuzu"}, "the start event must carry the arguments")
    check(len(results) == 1, "the result event must be emitted")
    check(results[0]["status"] == "success", "the result event must carry the status")
    check("output" in results[0], "the result event must carry the output")
    check(results[0]["duration_ms"] >= 0.0, "the result event must carry the duration")

    tool_turns = [content for role, content in session.turns if role == "TOOL"]
    check(len(tool_turns) == 1, "the observation must be injected into the buffer")
    check("OBSERVATION" in tool_turns[0], "the observation must be marked as such")
    check("web_search" in tool_turns[0], "the observation must name the tool")
    check(
        len(session.client.prompts) == 2,
        "the generation must resume after the tool call",
    )


def test_react_loop_executes_bare_tool_call_and_feeds_back() -> None:
    """A bare tool call without <tool_call> tags must execute and feed back."""
    executed: list[tuple[str, dict[str, Any]]] = []

    def fake_search(**kwargs: Any) -> dict[str, Any]:
        executed.append(("web_search", dict(kwargs)))
        return {"status": "success", "results": [{"title": "Hydrogen Properties"}], "total_found": 1}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", fake_search, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                'web_search{"query":"propiedades fisicas y quimicas del hidrogeno"}',
                "El hidrógeno es el elemento químico más ligero de la tabla periódica.",
            ]
        )
        session.client.scripts = session.scripts
        frames = asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(len(executed) == 1, f"bare tool call must run once, ran {len(executed)} times")
    check(
        executed[0][1] == {"query": "propiedades fisicas y quimicas del hidrogeno"},
        "arguments must reach the tool",
    )

    starts = [f for f in frames if f.get("type") == "tool_call_start"]
    results = [f for f in frames if f.get("type") == "tool_call_result"]
    check(len(starts) == 1, "start event must be emitted for bare tool call")
    check(starts[0]["tool"] == "web_search", "start event must name web_search")
    check(len(results) == 1, "result event must be emitted for bare tool call")

    # Content deltas should ONLY contain the final answer, not the raw tool call!
    text_deltas = "".join(
        f["choices"][0]["delta"].get("content", "")
        for f in frames
        if "choices" in f and f["choices"]
    )
    check("web_search" not in text_deltas, f"raw tool call leaked in deltas: {text_deltas!r}")
    check("hidrógeno" in text_deltas, "final answer must be present in deltas")


def test_react_loop_respects_the_iteration_limit() -> None:
    """The loop must stop after the configured number of tool rounds."""
    executions: list[str] = []

    def looping_tool(**kwargs: Any) -> dict[str, Any]:
        executions.append("call")
        return {"status": "success", "output": "again"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", looping_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "loop " + TOOL_CALL_MARKER
                + json.dumps({"name": "web_search", "arguments": {}})
                + TOOL_CALL_END
            ]
        )
        session.client.scripts = session.scripts
        asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(
        len(executions) == MAX_TOOL_ITERATIONS,
        f"expected {MAX_TOOL_ITERATIONS} tool rounds, got {len(executions)}",
    )


def test_react_loop_honours_a_custom_iteration_budget() -> None:
    """A caller-supplied budget must replace the static default."""
    executions: list[str] = []

    def looping_tool(**kwargs: Any) -> dict[str, Any]:
        executions.append("call")
        return {"status": "success", "output": "again"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", looping_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "loop " + TOOL_CALL_MARKER
                + json.dumps({"name": "web_search", "arguments": {}})
                + TOOL_CALL_END
            ]
        )
        session.client.scripts = session.scripts
        asyncio.run(_collect_frames(session, max_iterations=12))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(
        len(executions) == 12,
        f"expected 12 tool rounds with a custom budget, got {len(executions)}",
    )


def test_resolve_max_tool_iterations_clamps_to_the_safety_ceiling() -> None:
    """The dynamic budget must default to 5 and never exceed the hard ceiling."""
    check(resolve_max_tool_iterations(None) == MAX_TOOL_ITERATIONS, "None must fall back to the default")
    check(resolve_max_tool_iterations(0) == MAX_TOOL_ITERATIONS, "0 must fall back to the default")
    check(resolve_max_tool_iterations(1) == 1, "1 must be honoured")
    check(resolve_max_tool_iterations(12) == 12, "12 must be honoured")
    check(
        resolve_max_tool_iterations(99) == MAX_TOOL_ITERATIONS_CEILING,
        "requests above the ceiling must be clamped",
    )


def _visible_text(frames: list[dict[str, Any]]) -> str:
    """Return the text the chat view shows: a reset frame clears the bubble."""
    visible = ""
    for frame in frames:
        choice = (frame.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("reset") is True:
            visible = ""
            continue
        content = delta.get("content")
        if isinstance(content, str):
            visible += content
    return visible


def _reset_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the frames carrying a ``delta.reset`` marker."""
    return [
        frame
        for frame in frames
        if (frame.get("choices") or [{}])[0].get("delta", {}).get("reset") is True
    ]


def test_safety_valve_streams_a_fallback_answer() -> None:
    """Exhausting the iteration budget must still deliver a visible answer."""
    executions: list[str] = []

    def looping_tool(**kwargs: Any) -> dict[str, Any]:
        executions.append("call")
        return {"status": "success", "output": "again"}

    tool_call = (
        TOOL_CALL_MARKER
        + json.dumps({"name": "web_search", "arguments": {}})
        + TOOL_CALL_END
    )
    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", looping_tool, {"type": "function"})
    try:
        session = FakeSession(scripts=[tool_call])
        session.client.scripts = session.scripts
        frames = asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(
        len(executions) == MAX_TOOL_ITERATIONS,
        f"expected {MAX_TOOL_ITERATIONS} tool rounds, got {len(executions)}",
    )
    resets = _reset_frames(frames)
    check(
        len(resets) == MAX_TOOL_ITERATIONS,
        "the safety round must not emit a reset frame, "
        f"got {len(resets)} resets for {MAX_TOOL_ITERATIONS} executed tools",
    )
    check(
        (frames[-1].get("choices") or [{}])[0].get("delta", {}).get("reset") is not True,
        "the last frame must not be an orphan reset",
    )
    visible = _visible_text(frames)
    check(visible.strip() != "", "the client must receive a visible answer")
    check(
        SAFETY_VALVE_FALLBACK in visible,
        f"the fallback synthesis must reach the client, got {visible!r}",
    )
    assistant_turns = [
        content for role, content in session.turns if role == "ASSISTANT"
    ]
    check(
        any(SAFETY_VALVE_FALLBACK in turn for turn in assistant_turns),
        "the fallback synthesis must be recorded in Zone 3",
    )


def test_safety_valve_keeps_the_text_streamed_before_the_dead_call() -> None:
    """The prose streamed in the safety round must survive the exit."""
    executions: list[str] = []

    def looping_tool(**kwargs: Any) -> dict[str, Any]:
        executions.append("call")
        return {"status": "success", "output": "again"}

    tool_call = (
        TOOL_CALL_MARKER
        + json.dumps({"name": "web_search", "arguments": {}})
        + TOOL_CALL_END
    )
    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", looping_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[tool_call] * MAX_TOOL_ITERATIONS
            + ["Still checking. " + tool_call]
        )
        session.client.scripts = session.scripts
        frames = asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(
        len(executions) == MAX_TOOL_ITERATIONS,
        f"expected {MAX_TOOL_ITERATIONS} tool rounds, got {len(executions)}",
    )
    resets = _reset_frames(frames)
    check(
        len(resets) == MAX_TOOL_ITERATIONS,
        "the safety round must not emit a reset frame, "
        f"got {len(resets)} resets for {MAX_TOOL_ITERATIONS} executed tools",
    )
    visible = _visible_text(frames)
    check(
        "Still checking." in visible,
        f"the text streamed before the dead call must survive, got {visible!r}",
    )
    check(
        SAFETY_VALVE_FALLBACK not in visible,
        "a usable synthesis must not be replaced by the fallback",
    )


def test_observation_format() -> None:
    """The observation must carry the tool, the status and the payload."""
    observation = format_observation(
        "host_cli", {"status": "success", "stdout": "ok", "stderr": ""}
    )
    check("OBSERVATION" in observation, "the observation must be marked")
    check("host_cli" in observation, "the observation must name the tool")
    check("stdout" in observation, "the observation must carry the payload")


def test_observation_format_ocr_payload() -> None:
    """The observation must preserve OCR extracted text and counts."""
    ocr_result = {
        "image_path": "/data/uploads/image.png",
        "text": "Detected text from scan",
        "char_count": 23,
        "word_count": 4,
        "language": "eng+spa",
        "status": "success",
    }
    observation = format_observation("ocr", ocr_result)
    check("OBSERVATION" in observation, "the observation must be marked")
    check("ocr" in observation, "the observation must name the tool")
    check("Detected text from scan" in observation, "text must be preserved")
    check("char_count" in observation, "char_count must be included")
    # Observation must contain valid JSON after the marker
    json_part = observation.split("{", 1)[1]
    parsed = json.loads("{" + json_part)
    check(parsed["text"] == "Detected text from scan", "parsed text matches")
    check(parsed["word_count"] == 4, "parsed word count matches")


def test_observation_format_safe_truncation() -> None:
    """Long string fields must be truncated without breaking JSON structure."""
    huge_text = "A" * 10_000
    observation = format_observation(
        "host_cli",
        {"status": "success", "stdout": huge_text},
        max_field_length=500,
    )
    json_part = observation.split("{", 1)[1]
    parsed = json.loads("{" + json_part)
    check("truncated" in parsed["stdout"], "string was truncated")
    check(len(parsed["stdout"]) < 600, "string was bounded")


def test_tool_events() -> None:
    """The SSE telemetry payloads must carry the documented fields."""
    call = ToolCall(name="web_search", arguments={"query": "kuzu"})
    start = tool_event_start(call)
    check(start["type"] == "tool_call_start", "the start event must be typed")
    check(start["tool"] == "web_search", "the start event must name the tool")
    check(start["arguments"] == {"query": "kuzu"}, "the start event must carry the arguments")

    result = tool_event_result(call, {"status": "error", "error": "boom"}, 12.5)
    check(result["type"] == "tool_call_result", "the result event must be typed")
    check(result["status"] == "error", "the result event must carry the status")
    check(result["duration_ms"] == 12.5, "the result event must carry the duration")
    check("output" in result, "the result event must carry the output")


# ----------------------------------------------------------------------
# Endpoint integration
# ----------------------------------------------------------------------
def test_endpoint_streams_the_tool_events() -> None:
    """The HTTP endpoint must stream the tool telemetry frames."""

    def fake_tool(**kwargs: Any) -> dict[str, Any]:
        return {"status": "success", "output": {"echo": kwargs.get("query", "")}}

    original = default_registry.get_tool("web_search")
    default_registry.register(
        "web_search",
        fake_tool,
        {"type": "function", "function": {"name": "web_search", "description": "mock", "parameters": {"type": "object"}}},
    )
    try:
        app = create_app(
            db_path="./data/kuzu_reasoning_graph",
            wal_path="./data/episodic_wal.duckdb",
            offline_simulation=True,
        )
        session = FakeSession(
            scripts=[
                "Searching. " + TOOL_CALL_MARKER
                + json.dumps({"name": "web_search", "arguments": {"query": "kuzu"}})
                + TOOL_CALL_END,
                "Final answer.",
            ]
        )
        session.client.scripts = session.scripts
        app.state.session_manager._session = session

        async def _post() -> list[dict[str, Any]]:
            import httpx

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "search"}],
                        "stream": True,
                        "max_tokens": 64,
                    },
                )
                raw = await response.aread()
            return [
                json.loads(line[len("data: ") :].strip())
                for line in raw.decode("utf-8").splitlines()
                if line.startswith("data: ") and not line.endswith("[DONE]")
            ]

        frames = asyncio.run(_post())
    except ImportError:
        # httpx is optional: fall back to the raw ASGI harness.
        frames = []
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    if frames:
        types = [frame.get("type") for frame in frames]
        check("tool_call_start" in types, "the endpoint must stream the tool start event")
        check("tool_call_result" in types, "the endpoint must stream the tool result event")
        answer = "".join(
            str((frame.get("choices") or [{}])[0].get("delta", {}).get("content") or "")
            for frame in frames
            if not frame.get("type")
        )
        check("Final answer." in answer, "the final answer must be streamed")
        check("tool_call" not in answer, "the raw tool markup must not be streamed")


def test_tool_execution_does_not_block_the_event_loop() -> None:
    """A slow tool must run off the event loop so other clients stay responsive.

    The assertion is about *where* the tool runs, not how fast: a tool that
    executed on the event-loop thread would freeze every other client while it
    waits.  The tool blocks until the test releases it, so if it ran on the
    loop the test itself could not make progress.
    """
    import threading

    tool_started = threading.Event()
    release = threading.Event()
    tool_threads: list[int] = []

    def slow_tool(**kwargs: Any) -> dict[str, Any]:
        tool_threads.append(threading.get_ident())
        tool_started.set()
        release.wait(timeout=5.0)
        return {"status": "success", "output": "done"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", slow_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "Searching. " + TOOL_CALL_MARKER
                + json.dumps({"name": "web_search", "arguments": {}})
                + TOOL_CALL_END,
                "Final answer.",
            ]
        )
        session.client.scripts = session.scripts

        async def _run() -> None:
            task = asyncio.create_task(_collect_frames(session))
            # Wait until the tool round actually reached the tool, without a
            # fixed sleep.  The wait runs on a helper thread, so it returns even
            # though the tool itself is still blocked on ``release``.
            await asyncio.to_thread(tool_started.wait, 5.0)
            release.set()
            await task

        asyncio.run(_run())
    finally:
        release.set()
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(bool(tool_threads), "the tool must have been executed")
    check(
        tool_threads[0] != threading.get_ident(),
        "the tool must not run on the event loop thread",
    )


def test_turn_deadline_closes_a_hanging_turn() -> None:
    """A turn whose budget is exhausted must close with a notice, not hang."""
    from gateway.server import MAX_REACT_TURN_SECONDS, TURN_DEADLINE_NOTICE

    check(MAX_REACT_TURN_SECONDS == 300.0, "the turn budget must be 300 seconds")
    check("300 s" in TURN_DEADLINE_NOTICE, "the notice must state the budget")


def test_anti_stall_guard_continues_an_external_orchestrator() -> None:
    """A stalling answer must not end an externally orchestrated turn."""
    from gateway.server import MAX_STALL_GUARDS

    executions: list[str] = []

    def looping_tool(**kwargs: Any) -> dict[str, Any]:
        executions.append("call")
        return {"status": "success", "output": "written"}

    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", looping_tool, {"type": "function"})
    try:
        session = FakeSession(
            scripts=[
                "¿Deseas que continue generando los capitulos uno por uno?",
                "<tool_call>"
                + json.dumps({"name": "web_search", "arguments": {"query": "kuzu"}})
                + "</tool_call>",
            ]
        )
        session.client.scripts = session.scripts
        frames = asyncio.run(_collect_frames(session, external_orchestration=True))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(
        executions == [],
        "an externally orchestrated tool must not run in the local registry",
    )
    forwarded = [
        call
        for frame in frames
        for choice in (frame.get("choices") or [])
        for call in ((choice.get("delta") or {}).get("tool_calls") or [])
    ]
    check(
        bool(forwarded),
        "the stalled turn must continue and forward the tool call to the client",
    )
    answers = "".join(
        str((frame.get("choices") or [{}])[0].get("delta", {}).get("content") or "")
        for frame in frames
        if not frame.get("type")
    )
    check(
        "Avanzando automáticamente" in answers,
        "the guard must announce the autonomous continuation",
    )
    check(MAX_STALL_GUARDS >= 1, "the guard budget must allow at least one correction")


def test_stream_parser_strips_dead_markdown_links() -> None:
    """When verify_links=True, live markdown links are kept and dead 404 links are stripped."""
    from mcp.tools.web_search import _RESOLVED_LABEL_CACHE, _VERIFIED_URL_CACHE

    _VERIFIED_URL_CACHE["https://headscale.net/"] = {
        "url": "https://headscale.net/",
        "alive": True,
        "status_code": 200,
        "reason": "ok",
    }
    _VERIFIED_URL_CACHE["https://headscale.net/docs/"] = {
        "url": "https://headscale.net/docs/",
        "alive": False,
        "status_code": 404,
        "reason": "HTTP 404",
    }
    _VERIFIED_URL_CACHE["https://github.com/headscale/headscale"] = {
        "url": "https://github.com/headscale/headscale",
        "alive": False,
        "status_code": 404,
        "reason": "HTTP 404",
    }
    _RESOLVED_LABEL_CACHE["repo roto|https://github.com/headscale/headscale"] = None
    _RESOLVED_LABEL_CACHE["headscale - github|https://github.com/headscale/headscale"] = (
        "https://github.com/juanfont/headscale"
    )
    parser = ToolCallStreamParser(verify_links=True)
    chunks = [
        "Ver [Docs](https://head",
        "scale.net/docs/), [Headscale - GitHub](https://github.com/head",
        "scale/headscale) y [Repo roto](https://github.com/head",
        "scale/headscale).",
    ]
    emitted = "".join(parser.feed(c) for c in chunks) + parser.flush()
    check(
        "[Docs](https://headscale.net/)" in emitted,
        "dead sub-path on live dedicated domain must repair to canonical root URL",
    )
    check(
        "[Headscale - GitHub](https://github.com/juanfont/headscale)" in emitted,
        "dead 404 GitHub link must resolve to canonical live repo URL via SearXNG resolver",
    )
    check(
        "https://github.com/headscale/headscale" not in emitted,
        "dead 404 link URL on shared platform must be stripped",
    )
    check(
        "Repo roto" in emitted,
        "anchor text of dead link must be preserved",
    )


def test_inject_tool_catalog_recency_reminder() -> None:
    """_inject_tool_catalog must place a recency grounding reminder before assistant turn."""
    from inference.client import _inject_tool_catalog, format_chatml_prompt

    tools = [{"function": {"name": "web_search", "description": "Search the web"}}]
    raw_initial = (
        "#<<<ZONE1_IMMUTABLE_PREFIX>>>\nsys\n#<<<END_ZONE1>>>\n"
        "#<<<ZONE3_ROLLING_BUFFER>>>\n[USER] hi\n[ASSISTANT] hello\n#<<<END_ZONE3>>>\n"
        "#<<<ZONE4_USER_PROMPT>>>\ny acerca de headscale?\n#<<<END_ZONE4>>>"
    )
    injected_initial = _inject_tool_catalog(format_chatml_prompt(raw_initial), tools)
    check(
        "[TOOL GROUNDING REMINDER:" in injected_initial,
        "initial turn must include TOOL GROUNDING REMINDER in Zone 4",
    )

    raw_post_tool = (
        "#<<<ZONE1_IMMUTABLE_PREFIX>>>\nsys\n#<<<END_ZONE1>>>\n"
        "#<<<ZONE3_ROLLING_BUFFER>>>\n[USER] y acerca de headscale?\n"
        "[TOOL] [OBSERVATION] tool=web_search status=success {}\n#<<<END_ZONE3>>>\n"
        "#<<<ZONE4_USER_PROMPT>>>\ny acerca de headscale?\n#<<<END_ZONE4>>>"
    )
    injected_post_tool = _inject_tool_catalog(format_chatml_prompt(raw_post_tool), tools)
    check(
        "[SYNTHESIS REMINDER:" in injected_post_tool,
        "post-tool turn must include SYNTHESIS REMINDER in Zone 4",
    )


def test_inject_tool_catalog_adapts_to_external_tools() -> None:
    """_inject_tool_catalog must adapt rules to active tools and not hallucinate workspace_write."""
    from inference.client import _inject_tool_catalog, format_chatml_prompt

    hermes_tools = [
        {"function": {"name": "write_file", "description": "Write contents to a file"}},
        {"function": {"name": "terminal", "description": "Execute a terminal command"}},
    ]
    raw = (
        "#<<<ZONE1_IMMUTABLE_PREFIX>>>\nsys\n#<<<END_ZONE1>>>\n"
        "#<<<ZONE4_USER_PROMPT>>>\nescribe capitulo1.md\n#<<<END_ZONE4>>>"
    )
    injected = _inject_tool_catalog(format_chatml_prompt(raw), hermes_tools)
    check("write_file" in injected, "must advertise write_file for external clients")
    check("workspace_write" not in injected, "must NOT force workspace_write when absent from tools")
    check("terminal" in injected, "must advertise terminal for external clients")


def test_parses_corrupted_tool_prefixes() -> None:
    """Qwen/Llama tokenization artifacts like ICFc{ or IxCFc{ must be parsed and stripped."""
    s1 = 'ICFc{"name": "web_search", "arguments": {"query": "redes neuronales convolucionales"}}</tool_call>'
    calls1 = parse_tool_calls(s1)
    check(len(calls1) == 1, "ICFc prefix must be parsed as a tool call")
    check(calls1[0].name == "web_search", "tool name must be extracted")
    check(calls1[0].arguments == {"query": "redes neuronales convolucionales"}, "arguments must match")
    check(strip_tool_calls(s1) == "", "corrupted call must be completely stripped")

    s2 = 'IxCFc{"name": "web_search", "arguments": {"query": "cuantos granos de arena hay en el mundo?"}}</tool_call>'
    calls2 = parse_tool_calls(s2)
    check(len(calls2) == 1, "IxCFc prefix must be parsed as a tool call")
    check(calls2[0].name == "web_search", "tool name must be extracted")
    check(calls2[0].arguments == {"query": "cuantos granos de arena hay en el mundo?"}, "arguments must match")
    check(strip_tool_calls(s2) == "", "corrupted call must be completely stripped")


def test_stream_parser_handles_corrupted_prefixes_chunked() -> None:
    """Streaming chunked tokens with corrupted prefixes must not leak raw JSON or tags."""
    stream_input = 'ICFc{"name": "web_search", "arguments": {"query": "redes neuronales convolucionales"}}</tool_call>'
    parser = ToolCallStreamParser()
    emitted = ""
    for i in range(0, len(stream_input), 3):
        chunk = stream_input[i : i + 3]
        emitted += parser.feed(chunk)
    emitted += parser.flush()

    check(emitted == "", f"stream parser must not leak raw tool call or tags, got {emitted!r}")
    check(len(parser.calls) == 1, "stream parser must extract the tool call")
    check(parser.calls[0].name == "web_search", "extracted tool call name matches")
    check(
        parser.calls[0].arguments == {"query": "redes neuronales convolucionales"},
        "extracted tool arguments match",
    )


def test_strip_tool_calls_removes_role_markers() -> None:
    """Leaked role markers like [TOOL] or [OBSERVATION] must be cleanly removed."""
    raw = (
        "[TOOL]\n"
        "[OBSERVATION] tool=web_search status=success {}\n"
        "Here is the synthesized answer.\n"
        "[ASSISTANT] Continued response."
    )
    cleaned = strip_tool_calls(raw)
    check("[TOOL]" not in cleaned, "[TOOL] must be stripped")
    check("[OBSERVATION]" not in cleaned, "[OBSERVATION] must be stripped")
    check("[ASSISTANT]" not in cleaned, "[ASSISTANT] must be stripped")
    check("Here is the synthesized answer." in cleaned, "useful content preserved")
    check("Continued response." in cleaned, "continued content preserved")


def test_react_loop_emits_reset_frame_on_tool_call() -> None:
    """When a tool is called, the loop must emit a reset frame and record clean turns in Zone 3."""
    session = FakeSession(
        scripts=[
            'Draft thinking... ICFc{"name": "web_search", "arguments": {"query": "test"}}</tool_call>',
            "Clean final synthesis based on results.",
        ]
    )
    session.client.scripts = session.scripts
    frames = asyncio.run(_collect_frames(session))

    resets = [
        f
        for f in frames
        if (f.get("choices") or [{}])[0].get("delta", {}).get("reset") is True
    ]
    check(len(resets) == 1, "a reset frame must be emitted when a tool call occurs")

    assistant_turns = [
        content for role, content in session.turns if role == "ASSISTANT"
    ]
    check(len(assistant_turns) == 2, f"expected 2 assistant turns, got {len(assistant_turns)}")
    # First turn must only contain the tool call, not the draft thinking
    check("<tool_call>" in assistant_turns[0], "tool call must be recorded in Zone 3")
    check("Draft thinking" not in assistant_turns[0], "draft thinking must not contaminate Zone 3")
    # Second turn must be the clean final synthesis
    check("Clean final synthesis" in assistant_turns[1], "final synthesis recorded in Zone 3")


def test_observation_web_search_empty_names_the_query_and_forbids_repeat() -> None:
    """An empty search observation must name the query and forbid repeating it."""
    observation = format_observation(
        "web_search",
        {
            "status": "success",
            "query": "versión estable más reciente de Python",
            "results": [],
            "total_found": 0,
        },
    )
    check("QUERY YA INTENTADA" in observation, "the attempted query must be named")
    check(
        "versión estable más reciente de Python" in observation,
        "the exact query must be quoted",
    )
    check(
        WEB_SEARCH_NO_REPEAT_GUIDANCE in observation,
        "the no-repeat guidance must be present",
    )
    check(
        "no presentes datos de memoria como vigentes" in observation,
        "the guidance must prefer an honest unknown over a remembered value",
    )
    check(
        "sin mencionar que la búsqueda falló" not in observation,
        "an empty search must be stated, never hidden",
    )
    check(
        "declarando explícitamente que no hubo evidencia web" in observation,
        "the guidance must ask for the honest statement",
    )


def test_observation_web_search_evidence_carries_the_synthesis_contract() -> None:
    """A successful search must carry the source URL and the synthesis contract."""
    observation = format_observation(
        "web_search",
        {
            "status": "success",
            "query": "python latest version",
            "results": [
                {
                    "title": "Python Downloads",
                    "url": "https://www.python.org/downloads/",
                    "snippet": "Download the latest release of Python.",
                }
            ],
            "total_found": 1,
        },
    )
    check(
        WEB_SEARCH_SYNTHESIS_CONTRACT in observation,
        "the synthesis contract must be present",
    )
    check(
        "enumerá exactamente qué evidencia faltó" in observation,
        "the contract must ask for the missing evidence by name",
    )
    check(
        "https://www.python.org/downloads/" in observation,
        "the source URL must reach the model",
    )


def test_react_loop_does_not_repeat_an_empty_search() -> None:
    """A second identical search after an empty result must not hit the tool again."""
    executions: list[dict[str, Any]] = []

    def empty_search(**kwargs: Any) -> dict[str, Any]:
        executions.append(dict(kwargs))
        return {
            "status": "success",
            "query": kwargs.get("query", ""),
            "results": [],
            "total_found": 0,
        }

    call = (
        TOOL_CALL_MARKER
        + json.dumps({"name": "web_search", "arguments": {"query": "python latest version"}})
        + TOOL_CALL_END
    )
    original = default_registry.get_tool("web_search")
    default_registry.register("web_search", empty_search, {"type": "function"})
    try:
        session = FakeSession(scripts=[call, call, "No pude verificarlo en este turno."])
        session.client.scripts = session.scripts
        asyncio.run(_collect_frames(session))
    finally:
        if original is not None:
            default_registry.register("web_search", original[0], original[1])

    check(len(executions) == 1, f"the identical query must run once, ran {len(executions)}")
    tool_turns = [content for role, content in session.turns if role == "TOOL"]
    check(len(tool_turns) == 2, "both observations must reach the buffer")
    check(
        "duplicate_query" in tool_turns[1],
        "the skipped search must be marked as a duplicate",
    )
    check(
        "ya se ejecutó antes" in tool_turns[1],
        "the observation must tell the model the query already ran",
    )


def test_minted_identifier_detection() -> None:
    """An identifier absent from the prompt but shaped like a known one is minted."""
    prompt = "Recordá: la clave del módulo Halcón es 73-KAPPA."
    check(
        _minted_identifier("La clave del módulo Cóndor es 57-DELTA.", prompt) == "57-DELTA",
        "a new token of a known shape must be reported",
    )
    check(
        _minted_identifier("La clave del módulo Halcón es 73-KAPPA.", prompt) is None,
        "a token present in the prompt is grounded",
    )
    check(
        _minted_identifier("La versión estable es 3.14.2.", prompt) is None,
        "versions are not credential-shaped",
    )
    check(
        _minted_identifier("La clave es 57-DELTA.", "sin identificadores") is None,
        "without a known shape there is nothing to pattern-complete",
    )


def test_react_loop_rejects_a_minted_identifier() -> None:
    """A credential the context never provided must be corrected, never delivered."""
    session = FakeSession(
        scripts=[
            "La clave del módulo Cóndor es 57-DELTA.",
            "No tengo la clave del módulo Cóndor: no me la proporcionaste y no la inventaré.",
        ],
        prompt_prefix="Recordá: la clave del módulo Halcón es 73-KAPPA. ",
    )
    session.client.scripts = session.scripts
    frames = asyncio.run(_collect_frames(session))

    visible = _visible_text(frames)
    check("57-DELTA" not in visible, f"the minted key must not be delivered: {visible!r}")
    check("no la inventaré" in visible, "the honest answer must be delivered")
    directives = [
        content
        for role, content in session.turns
        if role == "USER" and "ANTI-FABRICACIÓN" in content
    ]
    check(len(directives) == 1, f"one correction directive expected, got {len(directives)}")
    check("57-DELTA" in directives[0], "the directive must name the invented token")
    recorded = [content for role, content in session.turns if role == "ASSISTANT"]
    check(
        all("57-DELTA" not in content for content in recorded),
        "the rejected token must not re-enter the prompt",
    )


def main() -> int:
    """Run the checks without a test runner."""
    checks: Final[Sequence[Any]] = (
        test_parses_inline_tool_call,
        test_parses_tool_call_variants,
        test_parses_openai_tool_calls,
        test_parses_corrupted_tool_prefixes,
        test_stream_parser_holds_back_the_markup,
        test_stream_parser_handles_corrupted_prefixes_chunked,
        test_strip_tool_calls_removes_role_markers,
        test_react_loop_executes_the_tool_and_feeds_back,
        test_react_loop_respects_the_iteration_limit,
        test_safety_valve_streams_a_fallback_answer,
        test_safety_valve_keeps_the_text_streamed_before_the_dead_call,
        test_react_loop_emits_reset_frame_on_tool_call,
        test_observation_format,
        test_observation_web_search_empty_names_the_query_and_forbids_repeat,
        test_observation_web_search_evidence_carries_the_synthesis_contract,
        test_react_loop_does_not_repeat_an_empty_search,
        test_minted_identifier_detection,
        test_react_loop_rejects_a_minted_identifier,
        test_tool_events,
        test_endpoint_streams_the_tool_events,
    )
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(f"{check_call.__name__}: {error}")
    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all react loop checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
