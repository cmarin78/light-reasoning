#!/usr/bin/env python3
"""Synap CLI benchmark: measures the synchronous fast path of a turn.

The fast path is everything that happens before the first generated token:
prompt embedding, USearch retrieval, the two-hop spreading activation
traversal, the cross-universe warning check and the four-zone context
assembly. The architecture budget is < 50 ms.

Exit code is 0 when every gate passes, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any, Final

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cli.chat_session import ChatSession  # noqa: E402

FAST_PATH_BUDGET_MS: Final[float] = 50.0
ITERATIONS: Final[int] = 40
CONCEPT_COUNT: Final[int] = 2_000
EDGE_COUNT: Final[int] = 4_000
UNIVERSE_ID: Final[str] = "univ-benchmark"

PROMPTS: Final[tuple[str, ...]] = (
    "How does the spreading activation traversal decide which concepts to inject?",
    "Which dead ends should I avoid in this optimisation task?",
    "Summarise the canonical ontology and the validated decisions.",
    "Compare the KùzuDB buffer pool with the USearch index for this workload.",
    "What changed since the last turn in this universe?",
)


def _seed_graph(session: ChatSession) -> None:
    """Populate the graph with a synthetic ontology."""
    concepts = [
        {
            "id": f"concept:bench_{index:05d}",
            "name": f"Benchmark Concept {index}",
            "domain": f"domain-{index % 16}",
            "state": "ACTIVE",
            "penalty_weight": 0.0,
        }
        for index in range(CONCEPT_COUNT)
    ]
    session.graph.upsert_concepts_bulk(concepts)
    edges = [
        {
            "source_id": f"concept:bench_{index % CONCEPT_COUNT:05d}",
            "target_id": f"concept:bench_{(index * 7 + 3) % CONCEPT_COUNT:05d}",
            "weight": 0.5,
            "decay_lambda": 0.015,
        }
        for index in range(EDGE_COUNT)
    ]
    session.graph.link_concepts_bulk(edges)
    session.retrieval.reindex_concepts()


def _run() -> dict[str, Any]:
    workdir = tempfile.mkdtemp(prefix="synap_cli_bench_")
    report: dict[str, Any] = {"gates": {}, "metrics": {}}
    failures: list[str] = []

    session = ChatSession(
        universe_id=UNIVERSE_ID,
        db_path=os.path.join(workdir, "graph"),
        wal_path=os.path.join(workdir, "wal.duckdb"),
        offline_simulation=True,
    )
    try:
        _seed_graph(session)

        fast_path: list[float] = []
        retrieval: list[float] = []
        activation: list[float] = []
        transfer: list[float] = []
        context: list[float] = []
        first_token: list[float] = []

        for index in range(ITERATIONS):
            prompt = PROMPTS[index % len(PROMPTS)]
            prepared = session.prepare_turn(prompt)
            fast_path.append(prepared.fast_path_ms)
            retrieval.append(prepared.retrieval_ms)
            activation.append(prepared.activation_ms)
            transfer.append(prepared.transfer_ms)
            context.append(prepared.context_ms)

        # End-to-end latency until the first generated token.
        async def _first_token_latency() -> float:
            started = time.perf_counter()
            async for _chunk in session.send_message(PROMPTS[0]):
                return (time.perf_counter() - started) * 1000.0
            return (time.perf_counter() - started) * 1000.0

        for _ in range(5):
            first_token.append(asyncio.run(_first_token_latency()))

        max_fast_path = max(fast_path)
        avg_fast_path = statistics.fmean(fast_path)
        p95_fast_path = float(np.percentile(fast_path, 95))

        if max_fast_path >= FAST_PATH_BUDGET_MS:
            failures.append(
                f"the fast path took {max_fast_path:.2f} ms "
                f"(budget {FAST_PATH_BUDGET_MS} ms)"
            )

        report["metrics"].update(
            {
                "iterations": ITERATIONS,
                "concepts": CONCEPT_COUNT,
                "edges": EDGE_COUNT,
                "fast_path_max_ms": round(max_fast_path, 3),
                "fast_path_avg_ms": round(avg_fast_path, 3),
                "fast_path_p95_ms": round(p95_fast_path, 3),
                "retrieval_avg_ms": round(statistics.fmean(retrieval), 3),
                "activation_avg_ms": round(statistics.fmean(activation), 3),
                "transfer_avg_ms": round(statistics.fmean(transfer), 3),
                "context_avg_ms": round(statistics.fmean(context), 3),
                "first_token_avg_ms": round(statistics.fmean(first_token), 3),
            }
        )
        report["gates"]["fast_path_under_50ms"] = max_fast_path < FAST_PATH_BUDGET_MS
        report["gates"]["fast_path_p95_under_50ms"] = p95_fast_path < FAST_PATH_BUDGET_MS
    finally:
        session.close()
        shutil.rmtree(workdir, ignore_errors=True)

    report["failures"] = failures
    report["gates"]["all_passed"] = not failures
    report["status"] = "PASS" if not failures else "FAIL"
    return report


def main() -> int:
    report = _run()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
