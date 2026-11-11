"""Evaluation harness for Subgraph Retrieval Precision and Recall.

Tests that spreading activation retrieves canonical ground-truth concepts
while completely suppressing dead-ends from the active frontier.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from storage.kuzu_graph import KuzuGraphEngine

def evaluate_retrieval(dataset_path: str) -> dict[str, Any]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    workdir = tempfile.mkdtemp(prefix="synap_eval_retrieval_")
    try:
        db_path = os.path.join(workdir, "kuzu")
        graph = KuzuGraphEngine(db_path=db_path, buffer_pool_gb=2, num_threads=8)

        total_precision: float = 0.0
        total_recall: float = 0.0
        dead_end_leaks: int = 0

        for case in cases:
            # Seed graph with case topology
            target_query = case["target_query"]
            expected = set(target_query["expected_concepts"])

            # Insert ground truth concepts
            for cname in expected:
                graph.upsert_concept(f"c_{cname}", cname, "benchmark", "VALIDATED", 0.0)

            # Insert distractor concepts and a dead-end
            dead_end_id = f"de_{case['test_id']}"
            graph.upsert_concept(dead_end_id, f"DeadEnd_{case['test_id']}", "benchmark", "FAILED_DEAD_END", 1.8)
            distractor_id = f"dist_{case['test_id']}"
            graph.upsert_concept(distractor_id, "IrrelevantDistractor", "benchmark", "ACTIVE", 0.0)

            # Link ground truth chain
            expected_list = list(expected)
            if len(expected_list) > 1:
                graph.link_concepts(f"c_{expected_list[0]}", f"c_{expected_list[1]}", weight=0.85)
            # Link seed to dead-end and distractor
            graph.link_concepts(f"c_{expected_list[0]}", dead_end_id, weight=0.7)
            graph.link_concepts(f"c_{expected_list[0]}", distractor_id, weight=0.2)

            # Trigger spreading activation from first expected concept
            seed_scores = {f"c_{expected_list[0]}": 1.0}
            results = graph.traverse_spreading_activation(seed_scores, damping=0.65, max_hops=2, threshold=0.35)
            retrieved_ids = {r["node_id"] for r in results}

            # Check if dead end leaked
            if dead_end_id in retrieved_ids:
                dead_end_leaks += 1

            retrieved_expected = {f"c_{c}" for c in expected}.intersection(retrieved_ids)
            recall = len(retrieved_expected) / len(expected) if expected else 1.0
            precision = len(retrieved_expected) / len(retrieved_ids) if retrieved_ids else 0.0

            total_precision += precision
            total_recall += recall

        avg_precision = total_precision / len(cases) if cases else 0.0
        avg_recall = total_recall / len(cases) if cases else 0.0
        passed = avg_recall >= 0.95 and dead_end_leaks == 0

        return {
            "status": "PASS" if passed else "FAIL",
            "test_cases": len(cases),
            "average_precision": round(avg_precision, 4),
            "average_recall": round(avg_recall, 4),
            "dead_end_leaks": dead_end_leaks,
            "passed": passed
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Subgraph Retrieval Quality")
    parser.add_argument(
        "--dataset",
        type=str,
        default="tests/quality/datasets/multi_session_niah.json",
        help="Path to evaluation dataset"
    )
    parser.add_argument("--json", action="store_true", help="Output JSON results")
    args = parser.parse_args()

    results = evaluate_retrieval(args.dataset)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"=== Subgraph Retrieval Evaluation ===")
        print(f"Dataset: {args.dataset} ({results['test_cases']} cases)")
        print(f"Precision: {results['average_precision'] * 100:.1f}%")
        print(f"Recall: {results['average_recall'] * 100:.1f}% (Gate: >= 95.0%)")
        print(f"Dead-End Leaks: {results['dead_end_leaks']} (Gate: 0 leaks)")
        print(f"Overall Status: {results['status']}")

    assert results["passed"], f"Retrieval evaluation failed: {results}"
    return 0

if __name__ == "__main__":
    sys.exit(main())
