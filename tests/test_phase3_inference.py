#!/usr/bin/env python3
"""Unit tests for the Synap Phase 3 context engine and inference orchestrator.

Run with ``python tests/test_phase3_inference.py`` (no test runner required).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from typing import Callable, Any

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cli.chat_session import ChatSession  # noqa: E402
from inference.client import (  # noqa: E402
    WARM_TTFT_BUDGET_MS,
    InferenceClient,
    SimulatedTransport,
    _inject_tool_catalog,
    _last_turn_is_tool_observation,
    format_chatml_prompt,
)
from inference.context_assembler import (  # noqa: E402
    DEAD_END_MARKER,
    ContextAssembler,
    ContextBudgetError,
    extract_zone,
    prefix_digest,
)
from inference.llama_server_manager import LlamaServerManager  # noqa: E402
from pipeline.eviction_monitor import EvictionMonitor  # noqa: E402

_FAILURES: list[str] = []

MANIFEST = (
    "AGY SYSTEM PROTOCOL v1\n"
    "Zones: prefix(4096) subgraph(16384) buffer(31520) headroom(8000)\n"
    "Contract: MiniMaxTripleExtractionResponse"
)


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface both in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


def _subgraph(count: int = 12) -> list[dict[str, Any]]:
    return [
        {
            "id": f"concept_{index:03d}",
            "name": f"Concept {index}",
            "domain": "engineering",
            "state": "FAILED_DEAD_END" if index % 5 == 0 else "VALIDATED",
            "score": round(0.95 - index * 0.05, 3),
            "hops": index % 3,
            "penalty": 1.2 if index % 5 == 0 else 0.0,
        }
        for index in range(count)
    ]


def _turns(count: int = 8) -> list[dict[str, Any]]:
    monitor = EvictionMonitor(token_limit=100_000)
    turns: list[dict[str, Any]] = []
    for index in range(count):
        evicted = monitor.add_turn(
            f"turn_{index:02d}",
            "USER" if index % 2 == 0 else "ASSISTANT",
            f"Turn {index}: the reasoning graph ingests evicted turns into the columnar store.",
            1_700_000_000_000 + index,
        )
        turns.extend(evicted if evicted else [])
        turns.append(
            {
                "id": f"turn_{index:02d}",
                "role": "USER" if index % 2 == 0 else "ASSISTANT",
                "content": f"Turn {index}: the reasoning graph ingests evicted turns into the columnar store.",
                "tokens": monitor.count_tokens(
                    f"Turn {index}: the reasoning graph ingests evicted turns into the columnar store."
                ),
                "timestamp": 1_700_000_000_000 + index,
            }
        )
    return turns


# ----------------------------------------------------------------------
# Zone 1: byte invariance
# ----------------------------------------------------------------------
def test_prefix_invariance() -> None:
    assembler = ContextAssembler()
    first = assembler.assemble_context(MANIFEST, _subgraph(), _turns(), "query one")
    second = assembler.assemble_context(MANIFEST, _subgraph(3), [], "a completely different query")

    zone_one_first = extract_zone(first, 1)
    zone_one_second = extract_zone(second, 1)
    check(zone_one_first == zone_one_second, "Zone 1 must be byte-identical across turns")
    check(
        zone_one_first.startswith("#<<<ZONE1_IMMUTABLE_PREFIX>>>"),
        "Zone 1 must start with its marker",
    )
    check(first.startswith(zone_one_first), "Zone 1 must be a byte-identical prefix of the prompt")
    check(second.startswith(zone_one_second), "Zone 1 must prefix every prompt")
    check(
        prefix_digest(first) == prefix_digest(second),
        "the prefix digest must be identical across turns",
    )
    check(
        prefix_digest(first) != prefix_digest("different manifest"),
        "a different manifest must produce a different prefix digest",
    )

    # The rolling buffer must not depend on the size of the current prompt:
    # a shifting Zone 3 would invalidate the resident KV prefix every turn.
    short = assembler.assemble_context(MANIFEST, _subgraph(), _turns(10), "hi")
    long = assembler.assemble_context(
        MANIFEST, _subgraph(), _turns(10), "a much longer user prompt " * 200
    )
    check(
        extract_zone(short, 3) == extract_zone(long, 3),
        "Zone 3 must stay byte-identical regardless of the prompt size",
    )
    check(
        extract_zone(short, 2) == extract_zone(long, 2),
        "Zone 2 must stay byte-identical regardless of the prompt size",
    )


def _common_prefix(first: str, second: str) -> str:
    limit = min(len(first), len(second))
    index = 0
    while index < limit and first[index] == second[index]:
        index += 1
    return first[:index]


def test_tool_catalog_does_not_shift_the_prefix() -> None:
    """A change of tool set must not invalidate the Zone 1 KV prefix."""
    assembler = ContextAssembler()
    prompt = assembler.assemble_context(MANIFEST, _subgraph(), _turns(), "query one")
    chatml = format_chatml_prompt(prompt)

    def catalog(name: str, description: str) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    search_only = _inject_tool_catalog(chatml, catalog("web_search", "Search the web."))
    writer = _inject_tool_catalog(chatml, catalog("workspace_write", "Write a file."))

    check("web_search" in search_only, "the first tool set must be advertised")
    check("workspace_write" in writer, "the second tool set must be advertised")

    # Zone 1 is unchanged...
    check(
        extract_zone(search_only, 1) == extract_zone(prompt, 1),
        "the tool catalogue must not change Zone 1 bytes",
    )
    check(
        prefix_digest(search_only) == prefix_digest(writer) == prefix_digest(prompt),
        "the prefix digest must not depend on the tool set",
    )
    # ...and, because the KV cache is sequential, it must also live inside the
    # longest common prefix of the two prompts: a catalogue at the head would
    # invalidate everything after it even though Zone 1 itself is unchanged.
    common = _common_prefix(search_only, writer)
    for zone in (1, 2, 3):
        check(
            extract_zone(prompt, zone) in common,
            f"Zone {zone} must survive inside the shared KV prefix",
        )


# ----------------------------------------------------------------------
# Zone 2: deterministic ordering and dead-end markers
# ----------------------------------------------------------------------
def test_subgraph_ordering_and_markers() -> None:
    assembler = ContextAssembler()
    rows = _subgraph()
    ordered = assembler.sort_activated(rows)
    keys = [
        (int(row["hops"]), -float(row["score"]), str(row["id"])) for row in ordered
    ]
    check(keys == sorted(keys), "the subgraph must be sorted by (hops, -score, id)")

    shuffled = list(reversed(rows))
    check(
        assembler.sort_activated(shuffled) == ordered,
        "the subgraph order must not depend on the input order",
    )

    prompt_a = assembler.assemble_context(MANIFEST, rows, _turns(), "q")
    prompt_b = assembler.assemble_context(MANIFEST, shuffled, _turns(), "q")
    check(
        extract_zone(prompt_a, 2) == extract_zone(prompt_b, 2),
        "Zone 2 bytes must be deterministic for the same graph state",
    )

    zone_two = extract_zone(prompt_a, 2)
    check(DEAD_END_MARKER in zone_two, "dead-end concepts must carry the warning marker")
    check("⚠️ KNOWN DEAD-ENDS" in zone_two, "the dead-end block must be present")
    dead_end_ids = {
        str(row["id"]) for row in rows if row["state"] == "FAILED_DEAD_END"
    }
    check(bool(dead_end_ids), "the fixture must contain dead ends")
    for identifier in dead_end_ids:
        check(
            f"`{identifier}`" in zone_two,
            f"dead end {identifier} must be listed in Zone 2",
        )

    table_lines = [
        line for line in zone_two.splitlines() if line.startswith("| `concept_")
    ]
    check(len(table_lines) == len(rows), "every activated concept must be rendered")
    first_row = table_lines[0]
    check(
        "`concept_001`" in first_row or "`concept_000`" in first_row,
        "the first table row must follow the deterministic ordering",
    )


# ----------------------------------------------------------------------
# Zone budgets
# ----------------------------------------------------------------------
def test_budget_compliance() -> None:
    assembler = ContextAssembler()
    prompt = assembler.assemble_context(MANIFEST, _subgraph(50), _turns(20), "what next?")
    report = assembler.validate_budget(prompt)
    check(report["within_budget"] == 1, "a normal context must fit the input budget")
    check(
        report["total_tokens"] <= assembler.budget.input_tokens,
        "the total must not exceed the 27,904 token input budget",
    )
    check(
        report["zone2_tokens"] <= assembler.budget.subgraph_tokens,
        "Zone 2 must respect its nominal allocation",
    )
    check(
        report["zone3_tokens"] <= assembler.budget.buffer_tokens,
        "Zone 3 must respect its nominal allocation",
    )
    check(report["total_budget_tokens"] == 32_000, "the working budget is 32,000 tokens")
    check(
        report["generation_headroom_tokens"] == 4_096,
        "the generation headroom is 4,096 tokens",
    )
    for zone in (1, 2, 3, 4):
        check(
            report[f"zone{zone}_tokens"] > 0,
            f"Zone {zone} must be present in the rendered prompt",
        )

    # A pathological subgraph must be truncated deterministically.
    huge = _subgraph(400)
    truncated = assembler.assemble_context(MANIFEST, huge, _turns(4), "q")
    truncated_again = assembler.assemble_context(MANIFEST, list(reversed(huge)), _turns(4), "q")
    check(
        extract_zone(truncated, 2) == extract_zone(truncated_again, 2),
        "the truncation must be deterministic",
    )
    truncated_report = assembler.validate_budget(truncated)
    check(
        truncated_report["within_budget"] == 1,
        "a truncated context must still fit the input budget",
    )

    # The buffer must never exceed its watermark.
    many_turns = [
        {
            "id": f"t{index}",
            "role": "USER",
            "content": "word " * 200,
            "tokens": 200,
            "timestamp": index,
        }
        for index in range(400)
    ]
    buffered = assembler.assemble_context(MANIFEST, [], many_turns, "q")
    buffered_report = assembler.validate_budget(buffered)
    check(
        buffered_report["zone3_tokens"] <= assembler.budget.buffer_tokens,
        "Zone 3 must stay inside the 31,520 token watermark",
    )

    raised = False
    try:
        oversized = assembler.assemble_context(
            MANIFEST + ("\n" + "x" * 400_000), [], [], "q"
        )
        assembler.validate_budget(oversized)
    except ContextBudgetError:
        raised = True
    check(raised, "an oversized prompt must raise ContextBudgetError")


# ----------------------------------------------------------------------
# llama-server command line
# ----------------------------------------------------------------------
def test_server_command() -> None:
    manager = LlamaServerManager(
        model_path="models/qwen2.5-14b-instruct-q4_k_m.gguf",
        executable="llama-server",
    )
    command = manager.build_command()
    check(command[0] == "llama-server", "the executable must be the first argument")
    required_pairs = [
        ("--model", "models/qwen2.5-14b-instruct-q4_k_m.gguf"),
        ("--ctx-size", "32768"),
        ("--cache-type-k", "q8_0"),
        ("--cache-type-v", "q8_0"),
        ("--threads", "16"),
        ("--n-gpu-layers", "99"),
        ("--host", "127.0.0.1"),
        ("--port", "8081"),
    ]
    for flag, value in required_pairs:
        check(flag in command, f"{flag} must be part of the argument vector")
        check(
            command[command.index(flag) + 1] == value,
            f"{flag} must be {value}",
        )
    for flag in ("--flash-attn", "--cont-batching"):
        check(flag in command, f"{flag} must be part of the argument vector")
    check(command[command.index("--flash-attn") + 1] == "on", "--flash-attn must be followed by on")
    check("--model-draft" not in command, "no draft model may be passed when unconfigured")
    check("--spec-draft-n-max" not in command, "no speculative flags may be passed when unconfigured")

    with_draft = LlamaServerManager(
        model_path="models/main.gguf",
        draft_model_path="models/draft.gguf",
        executable="llama-server",
        ctx_size=65536,
        threads=16,
    ).build_command()
    for flag, value in [
        ("--model-draft", "models/draft.gguf"),
        # llama.cpp defaults --spec-type to none: the draft must actually speculate.
        ("--spec-type", "draft-simple"),
        ("--spec-draft-n-max", "5"),
        ("--spec-draft-n-min", "1"),
        ("--spec-draft-p-min", "0.75"),
    ]:
        check(flag in with_draft, f"{flag} must be part of the speculative argument vector")
        check(
            with_draft[with_draft.index(flag) + 1] == value,
            f"{flag} must be {value}",
        )

    check(manager.is_running() is False, "a manager without a process must not be running")
    check(
        manager.health_url == f"http://{manager.host}:{manager.port}/health",
        "the health URL is derived from the host and port",
    )


# ----------------------------------------------------------------------
# Inference client telemetry
# ----------------------------------------------------------------------
def test_inference_client() -> None:
    assembler = ContextAssembler()
    transport = SimulatedTransport(time_scale=0.01)
    client = InferenceClient(transport=transport)

    prompt = assembler.assemble_context(MANIFEST, _subgraph(), _turns(), "first question")

    async def _run() -> tuple[str, Any]:
        return await client.complete(prompt, max_tokens=64)

    text, metrics = asyncio.run(_run())
    check(len(text) > 0, "the simulated completion must produce text")
    check(metrics.ttft_ms > 0.0, "TTFT must be measured")
    check(metrics.total_tokens > 0, "the generated tokens must be counted")
    check(metrics.prefix_cached is False, "the first request cannot hit the prefix cache")
    check(
        30.0 <= metrics.tokens_per_sec <= 45.0,
        f"the generation rate must be within the 30-45 tok/s envelope, got {metrics.tokens_per_sec:.1f}",
    )

    second_prompt = assembler.assemble_context(
        MANIFEST, _subgraph(), _turns(), "second question"
    )
    _text2, metrics2 = asyncio.run(client.complete(second_prompt, max_tokens=64))
    check(
        metrics2.prefix_cached is True,
        "an unchanged immutable prefix must hit the prefix cache",
    )

    changed = assembler.assemble_context("A DIFFERENT MANIFEST", _subgraph(), _turns(), "q")
    _text3, metrics3 = asyncio.run(client.complete(changed, max_tokens=64))
    check(
        metrics3.prefix_cached is False,
        "a modified immutable prefix must invalidate the prefix cache",
    )

    check(client.last_metrics is not None, "the client must expose the last metrics")


# ----------------------------------------------------------------------
# Zone 3: ordinal question indexing
# ----------------------------------------------------------------------
def _indexed_turns() -> list[dict[str, Any]]:
    """Return a dialogue with interleaved tool rounds and question ordinals."""
    script: list[tuple[str, str, int | None]] = [
        ("USER", "¿Cuál fue la primera pregunta que te hice?", 1),
        ("ASSISTANT", "La primera pregunta fue sobre el grafo de razonamiento.", None),
        ("TOOL", "[OBSERVATION] tool=web_search status=success {}", None),
        ("ASSISTANT", "Buscando la segunda pregunta en el historial.", None),
        ("USER", "¿Cuál fue la segunda pregunta que te hice?", 2),
        ("ASSISTANT", "La segunda pregunta fue sobre el búfer rodante.", None),
        ("TOOL", "[OBSERVATION] tool=workspace_map status=success {}", None),
        ("USER", "¿Y la tercera?", 3),
    ]
    monitor = EvictionMonitor(token_limit=100_000)
    turns: list[dict[str, Any]] = []
    for index, (role, content, question_index) in enumerate(script):
        monitor.add_turn(
            f"t{index}",
            role,
            content,
            1_700_000_000_000 + index,
            question_index,
        )
        turn: dict[str, Any] = {
            "id": f"t{index}",
            "role": role,
            "content": content,
            "tokens": monitor.count_tokens(content),
            "timestamp": 1_700_000_000_000 + index,
        }
        if question_index is not None:
            turn["question_index"] = question_index
        turns.append(turn)
    return turns


def _questions_by_ordinal(zone_three: str) -> dict[int, str]:
    """Return the user questions of a rendered Zone 3, keyed by their ordinal."""
    questions: dict[int, str] = {}
    pattern = re.compile(r"^\[USER q=(?P<ordinal>\d+)\] (?P<text>.*)$")
    for line in zone_three.splitlines():
        match = pattern.match(line)
        if match is not None:
            questions[int(match.group("ordinal"))] = match.group("text")
    return questions


def test_zone3_renders_the_question_ordinals() -> None:
    """The user turns of Zone 3 must carry their 1-based question ordinal."""
    assembler = ContextAssembler()
    text, _tokens, dropped = assembler.render_buffer(_indexed_turns(), 10_000)
    check(dropped == 0, "no turn must be dropped inside the budget")

    check("[USER q=1]" in text, "the first question must be rendered as [USER q=1]")
    check("[USER q=2]" in text, "the second question must be rendered as [USER q=2]")
    check("[USER q=3]" in text, "the third question must be rendered as [USER q=3]")
    check(
        "[ASSISTANT] " in text,
        "the assistant turns must keep the plain role marker",
    )
    check("[TOOL] " in text, "the tool observations must keep the plain role marker")
    check(
        "[ASSISTANT q=" not in text and "[TOOL q=" not in text,
        "only the user turns may carry an ordinal",
    )
    check(
        "q=N marks the Nth question" in text,
        "Zone 3 must explain the ordinal convention",
    )


def test_zone3_ordinal_lookup_with_tool_rounds() -> None:
    """The ordinals must survive the interleaved tool rounds of the ReAct loop."""
    assembler = ContextAssembler()
    text, _tokens, _dropped = assembler.render_buffer(_indexed_turns(), 10_000)
    questions = _questions_by_ordinal(text)

    check(
        sorted(questions) == [1, 2, 3],
        f"the buffer must expose the three questions, got {sorted(questions)}",
    )
    check(
        questions[1] == "¿Cuál fue la primera pregunta que te hice?",
        f"the first question must resolve to its own text, got {questions.get(1)!r}",
    )
    check(
        questions[2] == "¿Cuál fue la segunda pregunta que te hice?",
        f"the second question must resolve to its own text, got {questions.get(2)!r}",
    )
    check(
        questions[3] == "¿Y la tercera?",
        f"the third question must resolve to its own text, got {questions.get(3)!r}",
    )


def test_zone3_ordinals_are_absolute_across_evictions() -> None:
    """The ordinals must not be renumbered when the older turns are evicted."""
    monitor = EvictionMonitor(token_limit=3)
    turns: list[dict[str, Any]] = []
    for index, content in enumerate(["pregunta uno", "pregunta dos", "pregunta tres"]):
        monitor.add_turn(
            f"turn_{index}",
            "USER",
            content,
            1_700_000_000_000 + index,
            index + 1,
        )
    resident = monitor.get_active_buffer()
    assembler = ContextAssembler()
    text, _tokens, _dropped = assembler.render_buffer(resident, 10_000)
    questions = _questions_by_ordinal(text)

    check(
        1 not in questions,
        "the evicted question must not reappear in the buffer",
    )
    check(
        questions.get(3) == "pregunta tres",
        f"the surviving question must keep its absolute ordinal, got {questions}",
    )


def test_zone3_ordinals_preserve_the_budget_and_the_prefix() -> None:
    """The index metadata must not break the accounting nor the prefix cache."""
    assembler = ContextAssembler()
    indexed = _indexed_turns()
    plain = [{key: value for key, value in turn.items() if key != "question_index"} for turn in indexed]

    with_index, tokens_with_index, _dropped = assembler.render_buffer(indexed, 10_000)
    without_index, tokens_without_index, _dropped = assembler.render_buffer(plain, 10_000)

    exact = assembler.count_tokens(with_index)
    check(
        tokens_with_index >= exact,
        f"the estimate must never under-count: {tokens_with_index} < {exact}",
    )
    check(
        tokens_with_index > tokens_without_index,
        "the ordinal metadata must be accounted for",
    )
    check(
        assembler.count_tokens(without_index) <= tokens_without_index,
        "the estimate must never under-count without the metadata",
    )

    # Zone 1 is the cached prefix: it must stay byte-identical.
    with_manifest = assembler.assemble_context(MANIFEST, _subgraph(), indexed, "q")
    plain_manifest = assembler.assemble_context(MANIFEST, _subgraph(), plain, "q")
    check(
        extract_zone(with_manifest, 1) == extract_zone(plain_manifest, 1),
        "Zone 1 must be byte-identical with and without the ordinal metadata",
    )
    check(
        prefix_digest(with_manifest) == prefix_digest(plain_manifest),
        "the prefix digest must not change with the ordinal metadata",
    )

    # The whole context must still fit the deterministic budget.
    zones = assembler.validate_budget(with_manifest)
    check(
        zones["within_budget"] == 1,
        f"the indexed context must stay inside the budget: {zones}",
    )


def test_tool_observation_detection_survives_the_ordinals() -> None:
    """The synthesis reminder must still fire with the indexed role markers."""
    tool_last = "\n".join(
        [
            "#<<<ZONE3_ROLLING_BUFFER>>>",
            "# q=N marks the Nth question asked by the user.",
            "[USER q=1] primera pregunta",
            "[ASSISTANT] respuesta",
            "[TOOL] [OBSERVATION] tool=web_search status=success",
            "#<<<END_ZONE3>>>",
        ]
    )
    check(
        _last_turn_is_tool_observation(tool_last) is True,
        "a tool observation must still be detected after an indexed user turn",
    )

    user_last = "\n".join(
        [
            "#<<<ZONE3_ROLLING_BUFFER>>>",
            "[TOOL] [OBSERVATION] tool=web_search status=success",
            "[USER q=2] segunda pregunta",
            "#<<<END_ZONE3>>>",
        ]
    )
    check(
        _last_turn_is_tool_observation(user_last) is False,
        "an indexed user turn must not be mistaken for a tool observation",
    )


def test_session_counts_only_the_questions_of_the_user(workdir: str = "") -> None:
    """The session must ordinal the user questions and nothing else."""
    directory = workdir or tempfile.mkdtemp(prefix="synap-ordinal-")
    session = ChatSession(
        universe_id="univ-ordinal",
        db_path=os.path.join(directory, "graph"),
        wal_path=os.path.join(directory, "wal.duckdb"),
        offline_simulation=True,
    )
    try:
        session.record_turn("USER", "primera pregunta", "univ-ordinal")
        session.record_turn("ASSISTANT", "primera respuesta", "univ-ordinal")
        session.record_turn("TOOL", "[OBSERVATION] tool=web_search status=success", "univ-ordinal")
        session.record_turn("ASSISTANT", "<tool_call>{\"name\": \"web_search\"}</tool_call>", "univ-ordinal")
        session.record_turn("USER", "segunda pregunta", "univ-ordinal")
        session.record_turn("USER", "tercera pregunta", "univ-ordinal")

        buffer = session.monitor_for("univ-ordinal").get_active_buffer()
        indexed = [
            (turn["role"], turn.get("question_index"))
            for turn in buffer
        ]
        check(
            indexed
            == [
                ("USER", 1),
                ("ASSISTANT", None),
                ("TOOL", None),
                ("ASSISTANT", None),
                ("USER", 2),
                ("USER", 3),
            ],
            f"only the user turns must carry an ordinal, got {indexed}",
        )

        text, _tokens, _dropped = session.retrieval.assembler.render_buffer(buffer, 10_000)
        questions = _questions_by_ordinal(text)
        check(
            questions == {1: "primera pregunta", 2: "segunda pregunta", 3: "tercera pregunta"},
            f"the rendered ordinals must match the questions, got {questions}",
        )

        # A new conversation restarts the ordinals.
        session.reset_universe("univ-ordinal")
        session.record_turn("USER", "nueva conversación", "univ-ordinal")
        buffer = session.monitor_for("univ-ordinal").get_active_buffer()
        check(
            buffer[0].get("question_index") == 1,
            "a reset universe must restart the question ordinals at one",
        )
    finally:
        session.close()
        if not workdir:
            shutil.rmtree(directory, ignore_errors=True)


def _run_checks(checks: "list[Callable[[], None]]") -> None:
    """Run the checks, collecting the failures for the script-mode summary."""
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(str(error))


def main() -> int:
    _run_checks(
        [
            test_prefix_invariance,
            test_tool_catalog_does_not_shift_the_prefix,
            test_subgraph_ordering_and_markers,
            test_budget_compliance,
            test_server_command,
            test_inference_client,
            test_zone3_renders_the_question_ordinals,
            test_zone3_ordinal_lookup_with_tool_rounds,
            test_zone3_ordinals_are_absolute_across_evictions,
            test_zone3_ordinals_preserve_the_budget_and_the_prefix,
            test_tool_observation_detection_survives_the_ordinals,
            test_session_counts_only_the_questions_of_the_user,
        ]
    )

    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all phase 3 inference checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def test_runtime_config_env_override(monkeypatch: Any) -> None:
    """The runtime configuration reads env overrides and ignores blanks."""
    from inference.config import _env

    monkeypatch.setenv("SYNAP_TEST_ENDPOINT", "http://example:9999")
    assert _env("SYNAP_TEST_ENDPOINT", "http://default") == "http://example:9999"
    assert _env("SYNAP_TEST_ENDPOINT_MISSING", "http://default") == "http://default"
    monkeypatch.setenv("SYNAP_TEST_ENDPOINT", "   ")
    assert _env("SYNAP_TEST_ENDPOINT", "http://default") == "http://default"


# ----------------------------------------------------------------------
# Warm TTFT against the live llama-server (a REAL measurement)
# ----------------------------------------------------------------------
#: Target size of the pre-warmed prefix: nearly the whole 32k working
#: context, leaving room for the new turn and the generated token.
_WARM_CONTEXT_TARGET_TOKENS: int = 30_000
_WARM_CONTEXT_HEADROOM_TOKENS: int = 2_048
_WARM_CONTEXT_MIN_TOKENS: int = 8_192
_WARM_CONTEXT_SENTENCE: str = (
    "The reasoning graph ingests evicted turns into the columnar store, "
    "keeps the immutable prefix byte-identical, and advances the KV "
    "pointer instead of re-evaluating the cached context. "
)


def _live_get(url: str) -> dict[str, Any]:
    """GET a JSON document from the live server."""
    with urllib.request.urlopen(url, timeout=10.0) as response:
        payload: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        return payload


def _live_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST a JSON document to the live server and decode its answer."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60.0) as response:
        answer: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        return answer


def _live_count_tokens(base_url: str, text: str) -> int:
    """Count the exact tokens of ``text`` with the server tokenizer."""
    payload = _live_post(f"{base_url}/tokenize", {"content": text})
    tokens = payload.get("tokens")
    assert isinstance(tokens, list), f"/tokenize returned no token list: {payload}"
    return len(tokens)


@pytest.mark.load_sensitive
def test_warm_ttft_of_a_32k_prefix_is_under_800ms(llama_server_url: str) -> None:
    """Measure a REAL warm TTFT: a ~32k prefix must answer in under 800 ms.

    This is a measurement against the local llama-server, not the formula
    simulation of ``tests/stress/test_prefix_cache_latency.py``. The first
    request fills the KV cache with the prefix; the second one shares it and
    only evaluates its own turn, so its time to first token is the warm TTFT.
    """
    import pytest

    props = _live_get(f"{llama_server_url}/props")
    settings = props.get("default_generation_settings") or {}
    n_ctx = int(settings.get("n_ctx") or 0)
    if n_ctx <= 0:
        pytest.skip("llama-server did not report a context size")
    target_tokens = min(_WARM_CONTEXT_TARGET_TOKENS, n_ctx - _WARM_CONTEXT_HEADROOM_TOKENS)
    if target_tokens < _WARM_CONTEXT_MIN_TOKENS:
        pytest.skip(f"llama-server context window ({n_ctx}) is too small for the probe")

    per_sentence = _live_count_tokens(llama_server_url, _WARM_CONTEXT_SENTENCE)
    context = _WARM_CONTEXT_SENTENCE * max(1, target_tokens // per_sentence)
    context_tokens = _live_count_tokens(llama_server_url, context)
    assert context_tokens >= _WARM_CONTEXT_MIN_TOKENS, (
        f"the probe context is only {context_tokens} tokens"
    )

    client = InferenceClient(base_url=llama_server_url, timeout_sec=300.0)

    async def _run() -> float:
        # Prime the KV cache with the immutable prefix and a first turn.
        await client.complete(
            context + "\n\n[USER] first turn\n[ASSISTANT]",
            max_tokens=1,
            temperature=0.0,
        )
        # The warm request shares that prefix and only evaluates its own turn.
        _text, metrics = await client.complete(
            context + "\n\n[USER] second turn\n[ASSISTANT]",
            max_tokens=1,
            temperature=0.0,
        )
        return metrics.ttft_ms

    warm_ttft_ms = asyncio.run(_run())
    assert warm_ttft_ms < WARM_TTFT_BUDGET_MS, (
        f"warm TTFT over a {context_tokens}-token prefix was {warm_ttft_ms:.1f} ms "
        f"(budget {WARM_TTFT_BUDGET_MS} ms)"
    )
