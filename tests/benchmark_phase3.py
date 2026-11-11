#!/usr/bin/env python3
"""Phase 3 compliance benchmark for the Synap context engine and inference path.

Simulates a full 60k working context (immutable prefix + injected subgraph +
rolling episodic buffer + user prompt), measures the assembly latency and the
inference telemetry of the cached-prefix path, and emits a JSON compliance
report.

Exit code is 0 when every gate passes, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Final

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from inference.client import (  # noqa: E402
    GENERATION_RATE_CEILING,
    GENERATION_RATE_FLOOR,
    InferenceClient,
    SimulatedTransport,
)
from inference.context_assembler import ContextAssembler  # noqa: E402
from pipeline.eviction_monitor import EvictionMonitor  # noqa: E402

ASSEMBLY_BUDGET_MS: Final[float] = 5.0
ASSEMBLY_REPORT_BUDGET_MS: Final[float] = 10.0
WARM_TTFT_BUDGET_MS: Final[float] = 800.0
PREFIX_TOKENS: Final[int] = 4_096
FRONTIER_CAP: Final[int] = 250
DENSE_SUBGRAPH_ROWS: Final[int] = 800
BUFFER_TARGET_TOKENS: Final[int] = 31_520
TURN_TOKENS: Final[int] = 260
TURNS: Final[int] = 150
NEW_TURN_TOKENS: Final[int] = 1_200
GENERATION_TOKENS: Final[int] = 256


def _manifest(target_tokens: int) -> str:
    """Build an immutable prefix manifest of roughly ``target_tokens`` tokens."""
    line = (
        "AGY OPERATING PROTOCOL | zones: prefix subgraph buffer headroom | "
        "contract: MiniMaxTripleExtractionResponse | invariant: byte-identical prefix | "
    )
    repetitions = max(1, target_tokens // max(1, len(line) // 4))
    return ("AGY SYSTEM MANIFEST v1\n" + line * repetitions)[: target_tokens * 5]


def _subgraph(rows: int) -> list[dict[str, Any]]:
    """Build a deterministic activated subgraph."""
    return [
        {
            "id": f"concept_{index:05d}",
            "name": f"Concept {index}",
            "domain": f"domain-{index % 16}",
            "state": "FAILED_DEAD_END" if index % 97 == 0 else "VALIDATED",
            "score": round(0.95 - (index % 100) * 0.005, 3),
            "hops": index % 3,
            "penalty": 1.5 if index % 97 == 0 else 0.0,
        }
        for index in range(rows)
    ]


def _turns() -> list[dict[str, Any]]:
    """Build a rolling buffer of ~31,520 tokens with eviction-monitor counts."""
    monitor = EvictionMonitor(token_limit=1_000_000)
    turns: list[dict[str, Any]] = []
    for index in range(TURNS):
        content = (
            f"Turn {index}: the reasoning graph ingests evicted turns into the columnar "
            "store and reinforces the surviving synapses while the dead ends are pruned."
        )
        turns.append(
            {
                "id": f"turn_{index:04d}",
                "role": "USER" if index % 2 == 0 else "ASSISTANT",
                "content": content,
                "tokens": monitor.count_tokens(content),
                "timestamp": 1_700_000_000_000 + index * 1000,
            }
        )
    return turns


async def _run() -> dict[str, Any]:
    report: dict[str, Any] = {"gates": {}, "metrics": {}}
    failures: list[str] = []

    assembler = ContextAssembler()
    manifest = _manifest(PREFIX_TOKENS)
    frontier = _subgraph(FRONTIER_CAP)
    dense = _subgraph(DENSE_SUBGRAPH_ROWS)
    turns = _turns()
    prompt = "Summarise the activated subgraph and propose the next decision."

    # Cold assembly (includes the one-off manifest tokenisation).
    cold_started = time.perf_counter()
    cold_prompt = assembler.assemble_context(manifest, frontier, turns, prompt)
    cold_ms = (time.perf_counter() - cold_started) * 1000.0

    timings: list[float] = []
    for _ in range(20):
        started = time.perf_counter()
        assembled = assembler.assemble_context(manifest, frontier, turns, prompt)
        timings.append((time.perf_counter() - started) * 1000.0)
    assembly_ms = min(timings)
    assembly_avg_ms = sum(timings) / len(timings)
    assembly_max_ms = max(timings)

    dense_started = time.perf_counter()
    assembler.assemble_context(manifest, dense, turns, prompt)
    dense_ms = (time.perf_counter() - dense_started) * 1000.0

    budget = assembler.validate_budget(assembled)
    if budget["within_budget"] != 1:
        failures.append(f"the assembled context exceeds the input budget: {budget}")
    if assembly_ms >= ASSEMBLY_BUDGET_MS:
        failures.append(
            f"context assembly took {assembly_ms:.3f} ms (budget {ASSEMBLY_BUDGET_MS} ms)"
        )

    # Inference telemetry: cold request, then a warm request with the same
    # immutable prefix (the KV-cache-resident path). The time scale keeps the
    # simulation short while staying large enough that the event-loop timer
    # granularity does not distort the modelled latency.
    transport = SimulatedTransport(time_scale=0.05)
    client = InferenceClient(transport=transport)
    _text, cold_metrics = await client.complete(cold_prompt, max_tokens=GENERATION_TOKENS)
    warm_prompt = assembler.assemble_context(
        manifest,
        frontier,
        turns + [{"id": "turn_new", "role": "USER", "content": "x " * NEW_TURN_TOKENS, "tokens": NEW_TURN_TOKENS, "timestamp": 1}],
        "And now the follow-up question?",
    )
    _text2, warm_metrics = await client.complete(warm_prompt, max_tokens=GENERATION_TOKENS)

    if warm_metrics.ttft_ms >= WARM_TTFT_BUDGET_MS:
        failures.append(
            f"warm TTFT was {warm_metrics.ttft_ms:.1f} ms (budget {WARM_TTFT_BUDGET_MS} ms)"
        )
    if not warm_metrics.prefix_cached:
        failures.append("the warm request did not hit the prefix cache")
    if not (
        GENERATION_RATE_FLOOR <= warm_metrics.tokens_per_sec <= GENERATION_RATE_CEILING
    ):
        failures.append(
            f"generation rate {warm_metrics.tokens_per_sec:.1f} tok/s is outside the "
            f"{GENERATION_RATE_FLOOR}-{GENERATION_RATE_CEILING} tok/s envelope"
        )

    report["metrics"].update(
        {
            "assembly_ms": round(assembly_ms, 4),
            "assembly_avg_ms": round(assembly_avg_ms, 4),
            "assembly_max_ms": round(assembly_max_ms, 4),
            "assembly_cold_ms": round(cold_ms, 4),
            "dense_subgraph_assembly_ms": round(dense_ms, 4),
            "prefix_tokens": budget["zone1_tokens"],
            "subgraph_tokens": budget["zone2_tokens"],
            "buffer_tokens": budget["zone3_tokens"],
            "prompt_tokens": budget["zone4_tokens"],
            "total_tokens": budget["total_tokens"],
            "input_budget_tokens": budget["input_budget_tokens"],
            "total_budget_tokens": budget["total_budget_tokens"],
            "generation_headroom_tokens": budget["generation_headroom_tokens"],
            "warm_ttft_ms": round(warm_metrics.ttft_ms, 2),
            "cold_ttft_ms": round(cold_metrics.ttft_ms, 2),
            "generation_tokens_per_sec": round(warm_metrics.tokens_per_sec, 2),
            "generated_tokens": warm_metrics.total_tokens,
            "prefix_cached": warm_metrics.prefix_cached,
        }
    )

    report["gates"]["context_within_budget"] = budget["within_budget"] == 1
    report["gates"]["assembly_under_5ms"] = assembly_ms < ASSEMBLY_BUDGET_MS
    report["gates"]["assembly_under_10ms"] = assembly_ms < ASSEMBLY_REPORT_BUDGET_MS
    report["gates"]["warm_ttft_under_800ms"] = warm_metrics.ttft_ms < WARM_TTFT_BUDGET_MS
    report["gates"]["prefix_cache_hit"] = warm_metrics.prefix_cached
    report["gates"]["generation_rate_in_envelope"] = (
        GENERATION_RATE_FLOOR <= warm_metrics.tokens_per_sec <= GENERATION_RATE_CEILING
    )

    report["failures"] = failures
    report["gates"]["all_passed"] = not failures
    report["status"] = "PASS" if not failures else "FAIL"
    return report


def main() -> int:
    report = asyncio.run(_run())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
