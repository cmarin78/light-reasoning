#!/usr/bin/env python3
"""Multi-Tier Cognitive Battery: Testing Dual-Memory (Declarative + Procedural).

Tiers of Complexity:
- TIER 1 (Low): Relational graph topology, Hebbian reinforcement dynamics, and dead-end thresholds.
- TIER 2 (Medium): 4-Zone context assembler injection, deterministic budget compliance, and cross-memory traversal.
- TIER 3 (High): Live Gateway end-to-end execution, autonomous anti-stalling directive, and dynamic weight adaptation.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cli.chat_session import ChatSession, SYSTEM_MANIFEST
from core.session import LocalHashEmbedder
from inference.context_assembler import ContextAssembler, extract_zone
from storage.kuzu_graph import (
    STATE_FAILED_DEAD_END,
    STATE_VALIDATED,
    KuzuGraphEngine,
)
from storage.procedural_memory import HEURISTIC_MIN_CONFIDENCE, ProceduralMemoryEngine

GATEWAY_URL = "http://127.0.0.1:8000"


def log_tier(name: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {name.upper()}")
    print("=" * 80)


# ==============================================================================
# TIER 1: Low Complexity - Relational Graph Topology & Reinforcement Dynamics
# ==============================================================================
def run_tier_1() -> dict[str, Any]:
    log_tier("TIER 1: Relational Graph Topology & Hebbian Reinforcement")
    tmp = tempfile.mkdtemp(prefix="synap_tier1_")
    db_path = os.path.join(tmp, "kuzu_test")
    graph = KuzuGraphEngine(db_path, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    results: dict[str, Any] = {}

    # Test 1.1: Multi-node topology creation and cross-relation linking
    t0 = time.perf_counter()
    graph.upsert_task_pattern("pat_test", "Test Task", "test benchmark run verify", "testing")
    graph.upsert_recipe(
        "rec_test_a",
        "Recipe Alpha",
        ["tool_run"],
        "Execute cleanly.",
        STATE_VALIDATED,
        reward_weight=1.0,
        penalty_weight=0.0,
    )
    graph.upsert_concept("con_test", "TestingMethodology", "engineering", STATE_VALIDATED)
    graph.link_resolved_by("pat_test", "rec_test_a", weight=1.0)
    graph.link_operates_on("rec_test_a", "con_test", relevance=0.9)

    # Verify cross-memory 2-hop traversal: (TaskPattern)->(Recipe)->(Concept)
    traversal = graph._fetch(
        """
        MATCH (p:TaskPattern {id: $pid})-[r1:RESOLVED_BY]->(rec:Recipe)-[r2:OPERATES_ON]->(c:Concept)
        RETURN p.name, rec.name, c.name, r1.weight, r2.relevance
        """,
        {"pid": "pat_test"},
    )
    assert len(traversal) == 1, "Failed 2-hop cross-memory traversal"
    pat_name, rec_name, con_name, w1, w2 = traversal[0]
    assert pat_name == "Test Task" and rec_name == "Recipe Alpha" and con_name == "TestingMethodology"
    t1_traversal_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  [✓] 1.1 Cross-Memory 2-Hop Traversal (Pattern->Recipe->Concept): {t1_traversal_ms:.2f}ms")

    # Test 1.2: Hebbian Reinforcement & Dead-End State Machine Transition
    # Start: reward=1.0, penalty=0.0
    engine.record_outcome("rec_test_a", success=True, reward_delta=0.5)
    rec = graph.get_recipe("rec_test_a")
    assert rec and abs(rec["reward_weight"] - 1.5) < 1e-4
    print(f"  [✓] 1.2 Positive Reinforcement: reward={rec['reward_weight']} (expected 1.5)")

    # Simulate repeated execution errors leading to FAILED_DEAD_END transition
    for i in range(4):
        engine.record_outcome("rec_test_a", success=False, penalty_delta=0.75)
    rec_dead = graph.get_recipe("rec_test_a")
    assert rec_dead and rec_dead["state"] == STATE_FAILED_DEAD_END, "Recipe failed to transition to DEAD_END"
    assert rec_dead["penalty_weight"] == 3.0
    print(f"  [✓] 1.3 Dead-End State Transition: state={rec_dead['state']}, penalty={rec_dead['penalty_weight']}")

    graph.close()
    shutil.rmtree(tmp, ignore_errors=True)
    results["traversal_ms"] = t1_traversal_ms
    results["status"] = "PASS"
    return results


# ==============================================================================
# TIER 2: Medium Complexity - Context Assembly & Deterministic Partitioning
# ==============================================================================
def run_tier_2() -> dict[str, Any]:
    log_tier("TIER 2: 4-Zone Context Partitioning & Token Budgeting")
    assembler = ContextAssembler()
    results: dict[str, Any] = {}

    queries = [
        ("archivos y estructura del directorio", "pattern_fs_inspection"),
        ("buscar documentacion tecnica y noticias", "pattern_web_research"),
        ("arreglar error o fallo en el codigo", "pattern_code_fix"),
        ("que es la arquitectura hexagonal", "pattern_architecture_design"),
    ]

    tmp = tempfile.mkdtemp(prefix="synap_tier2_")
    db_path = os.path.join(tmp, "kuzu_test")
    graph = KuzuGraphEngine(db_path, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    declarative_concepts = [
        {"id": f"c_{i}", "name": f"Concept {i}", "domain": "core", "state": "VALIDATED", "score": 0.8, "hops": 1}
        for i in range(10)
    ]

    for query, expected_pattern in queries:
        t0 = time.perf_counter()
        heuristics = engine.retrieve_heuristics(query, top_k=3)
        prompt = assembler.assemble_context(
            system_manifest=SYSTEM_MANIFEST,
            activated_subgraph=declarative_concepts,
            episodic_turns=[],
            user_prompt=query,
            procedural_heuristics=heuristics,
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0

        zone_2 = extract_zone(prompt, 2)
        assert "#<<<ZONE2_ACTIVATED_SUBGRAPH>>>" in zone_2
        assert "PROCEDURAL RECIPES" in zone_2
        assert "Concept 0" in zone_2

        # Check budget
        budget_counts = assembler.validate_budget(prompt, strict=False)
        assert budget_counts["zone2_tokens"] <= assembler.budget.subgraph_tokens

        print(f"  [✓] Query: '{query[:35]}...' -> Matched {len(heuristics)} recipes, Zone 2 tokens: {budget_counts['zone2_tokens']} ({duration_ms:.2f}ms)")

    # Verify that Zone 1 prefix stays strictly invariant across completely different procedural inputs
    p1 = assembler.assemble_context(SYSTEM_MANIFEST, [], [], "q1", procedural_heuristics=engine.retrieve_heuristics("archivos"))
    p2 = assembler.assemble_context(SYSTEM_MANIFEST, declarative_concepts, [], "q2", procedural_heuristics=engine.retrieve_heuristics("fix bug"))
    z1_a = extract_zone(p1, 1)
    z1_b = extract_zone(p2, 1)
    assert z1_a == z1_b, "CRITICAL: Zone 1 KV prefix invariance violated!"
    print(f"  [✓] Zone 1 KV Cache Prefix Invariance strictly preserved across procedural variants.")

    graph.close()
    shutil.rmtree(tmp, ignore_errors=True)
    results["status"] = "PASS"
    return results


# ==============================================================================
# TIER 3: High Complexity - Live Gateway End-to-End Behavioral & Anti-Stalling Test
# ==============================================================================
def run_tier_3() -> dict[str, Any]:
    log_tier("TIER 3: Live Gateway End-to-End Autonomous Execution")
    results: dict[str, Any] = {}

    # Verify gateway health
    req = urllib.request.Request(f"{GATEWAY_URL}/v1/models")
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200, "Gateway is unreachable"
    print("  [✓] Live Gateway connected at http://127.0.0.1:8000")

    # Test Scenario 3.1: The exact prompt that stalled in omp
    # Prompt: "Para proporcionar una evaluación precisa de la naturaleza del proyecto a partir de los documentos..."
    # We test if the model directly begins evaluation or tool discovery instead of stalling asking permission.
    prompt = "¿Podrías evaluar brevemente la naturaleza del proyecto a partir de los documentos en el directorio actual?"
    payload = {
        "model": "synap-reasoning-engine",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 300,
    }

    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{GATEWAY_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    content = data["choices"][0]["message"]["content"]
    synap_meta = data.get("synap", {})
    print(f"  [✓] Live Turn Completed in {elapsed:.2f}s | Speed: {synap_meta.get('generation_speed_tok_s', 0):.1f} tok/s | TTFT: {synap_meta.get('ttft_ms', 0):.1f}ms")
    print(f"  [i] Model Response Preview:\n      {content[:200]}...")

    # Validate that it does NOT stall with conversational permission loop ("¿Estás de acuerdo con este enfoque?")
    stalling_phrases = [
        "¿estás de acuerdo con este enfoque",
        "estas de acuerdo con este enfoque",
        "podrías indicarme cuáles son los archivos relevantes antes de",
    ]
    stalled = any(phrase in content.lower() for phrase in stalling_phrases)
    assert not stalled, f"Model engaged in conversational stalling loop: {content}"
    print("  [✓] Autonomous Directive Enforced: No permission stalling detected.")

    results["live_elapsed_s"] = elapsed
    results["ttft_ms"] = synap_meta.get("ttft_ms", 0)
    results["status"] = "PASS"
    return results


# ==============================================================================
# TIER 1b: Procedural feedback loop - usage counting and confidence decay
# ==============================================================================
_FEEDBACK_TRIGGER = "cuando el workspace_query falla por indice obsoleto"


def _feedback_engine(tmp_path: Any) -> tuple[KuzuGraphEngine, ProceduralMemoryEngine]:
    graph = KuzuGraphEngine(
        str(tmp_path / "kuzu_feedback"), buffer_pool_gb=1, num_threads=2
    )
    return graph, ProceduralMemoryEngine(graph, embedder=LocalHashEmbedder())


def _store_feedback_heuristic(
    engine: ProceduralMemoryEngine, confidence: float = 0.9
) -> str:
    return engine.store_heuristic(
        {
            "trigger": _FEEDBACK_TRIGGER,
            "lesson": "el indice estaba desactualizado",
            "avoid": "reintentar el workspace_query sin reindexar",
            "action": "reindexar el workspace y volver a consultar",
            "confidence": confidence,
        },
        universe_id="univ-feedback",
    )


def test_failed_reuse_decays_confidence_and_counts_usage(tmp_path: Any) -> None:
    """A retrieved heuristic used in a failed turn is counted and decayed."""
    graph, engine = _feedback_engine(tmp_path)
    try:
        heuristic_id = _store_feedback_heuristic(engine, confidence=0.9)
        experiences = engine.retrieve_experiences(_FEEDBACK_TRIGGER, top_k=2)
        assert [exp["id"] for exp in experiences] == [heuristic_id]
        assert experiences[0]["usage_count"] == 0

        engine.note_experience_usage(experiences)
        engine.record_experience_outcome(experiences, success=False)

        stored = graph.get_procedural_heuristic(heuristic_id)
        assert stored is not None
        assert stored["usage_count"] == 1
        assert stored["confidence"] < 0.9
    finally:
        graph.close()


def test_successful_reuse_does_not_penalize_confidence(tmp_path: Any) -> None:
    """A successful turn keeps or gently reinforces the used heuristic."""
    graph, engine = _feedback_engine(tmp_path)
    try:
        heuristic_id = _store_feedback_heuristic(engine, confidence=0.6)
        experiences = engine.retrieve_experiences(_FEEDBACK_TRIGGER, top_k=2)
        assert [exp["id"] for exp in experiences] == [heuristic_id]

        engine.note_experience_usage(experiences)
        engine.record_experience_outcome(experiences, success=True)

        stored = graph.get_procedural_heuristic(heuristic_id)
        assert stored is not None
        assert stored["usage_count"] == 1
        assert stored["confidence"] >= 0.6
    finally:
        graph.close()


def test_repeated_failure_clamps_confidence_and_never_deletes(tmp_path: Any) -> None:
    """The confidence is clamped to [0, 1] and the heuristic survives decay."""
    graph, engine = _feedback_engine(tmp_path)
    try:
        heuristic_id = _store_feedback_heuristic(engine, confidence=0.05)
        experiences = [{"id": heuristic_id}]
        for _ in range(5):
            engine.record_experience_outcome(experiences, success=False)

        stored = graph.get_procedural_heuristic(heuristic_id)
        assert stored is not None
        assert stored["confidence"] == 0.0
    finally:
        graph.close()


def test_decayed_heuristic_stops_being_injected(tmp_path: Any) -> None:
    """A heuristic below the minimum confidence is filtered out of retrieval."""
    graph, engine = _feedback_engine(tmp_path)
    try:
        _store_feedback_heuristic(engine, confidence=0.5)
        experiences = engine.retrieve_experiences(_FEEDBACK_TRIGGER, top_k=2)
        assert experiences

        for _ in range(3):
            engine.record_experience_outcome(experiences, success=False)

        stored = graph.get_procedural_heuristic(experiences[0]["id"])
        assert stored is not None
        assert stored["confidence"] < HEURISTIC_MIN_CONFIDENCE
        assert engine.retrieve_experiences(_FEEDBACK_TRIGGER, top_k=2) == []
    finally:
        graph.close()


def main() -> int:
    print("\n" + "#" * 80)
    print("  SYNAP COGNITIVE DUAL-MEMORY MULTI-TIER TEST BATTERY")
    print("#" * 80)

    t1 = run_tier_1()
    t2 = run_tier_2()
    t3 = run_tier_3()

    print("\n" + "=" * 80)
    print("  BATTERY EXECUTION SUMMARY")
    print("=" * 80)
    print(f"  TIER 1 (Graph Topology & Hebbian Reinforcement): {t1['status']}")
    print(f"  TIER 2 (Context Assembly & Zone 1 Invariance):   {t2['status']}")
    print(f"  TIER 3 (Live End-to-End Autonomous Execution):   {t3['status']} ({t3['live_elapsed_s']:.2f}s)")
    print("=" * 80 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
