#!/usr/bin/env python3
"""Unit tests for the Synap Phase 3 context engine and inference orchestrator.

Run with ``python tests/test_phase3_inference.py`` (no test runner required).
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import Callable, Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from inference.client import (  # noqa: E402
    InferenceClient,
    SimulatedTransport,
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
        "the total must not exceed the 52,000 token input budget",
    )
    check(
        report["zone2_tokens"] <= assembler.budget.subgraph_tokens,
        "Zone 2 must respect its nominal allocation",
    )
    check(
        report["zone3_tokens"] <= assembler.budget.buffer_tokens,
        "Zone 3 must respect its nominal allocation",
    )
    check(report["total_budget_tokens"] == 60_000, "the working budget is 60,000 tokens")
    check(
        report["generation_headroom_tokens"] == 8_000,
        "the generation headroom is 8,000 tokens",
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
        ("--ctx-size", "65536"),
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
            test_subgraph_ordering_and_markers,
            test_budget_compliance,
            test_server_command,
            test_inference_client,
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
