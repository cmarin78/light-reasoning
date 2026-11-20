#!/usr/bin/env python3
"""Tests for the Dual-Memory (Declarative + Procedural) Cognitive Architecture."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from typing import Any, Generator

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cli.chat_session import ChatSession, SYSTEM_MANIFEST
from inference.context_assembler import ContextAssembler, extract_zone
from storage.kuzu_graph import (
    STATE_FAILED_DEAD_END,
    STATE_VALIDATED,
    KuzuGraphEngine,
)
from storage.procedural_memory import (
    BASELINE_PATTERNS,
    BASELINE_RECIPES,
    ProceduralMemoryEngine,
)


@pytest.fixture
def temp_graph_dir() -> Generator[str, None, None]:
    tmp = tempfile.mkdtemp(prefix="synap_procedural_test_")
    db_path = os.path.join(tmp, "kuzu_test")
    yield db_path
    shutil.rmtree(tmp, ignore_errors=True)


def test_kuzu_procedural_tables(temp_graph_dir: str) -> None:
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)

    # 1. Upsert TaskPattern
    graph.upsert_task_pattern(
        pattern_id="pat_1",
        name="Pattern One",
        signature="code inspect fix",
        domain="engineering",
        success_count=2,
        failure_count=1,
    )
    pat = graph.get_task_pattern("pat_1")
    assert pat is not None
    assert pat["name"] == "Pattern One"
    assert pat["signature"] == "code inspect fix"
    assert pat["domain"] == "engineering"

    # 2. Upsert Recipe
    graph.upsert_recipe(
        recipe_id="rec_1",
        name="Recipe One",
        tool_sequence=["host_cli", "read_file"],
        guidelines="Inspect files directly without asking permission.",
        state=STATE_VALIDATED,
        reward_weight=2.0,
        penalty_weight=0.0,
    )
    rec = graph.get_recipe("rec_1")
    assert rec is not None
    assert rec["name"] == "Recipe One"
    assert rec["tool_sequence"] == ["host_cli", "read_file"]
    assert rec["reward_weight"] == 2.0

    # 3. Link pattern to recipe via RESOLVED_BY
    graph.link_resolved_by("pat_1", "rec_1", weight=1.5, success_rate=1.0)
    pattern_recipes = graph.get_recipes_for_pattern("pat_1")
    assert len(pattern_recipes) == 1
    assert pattern_recipes[0]["id"] == "rec_1"
    assert pattern_recipes[0]["name"] == "Recipe One"

    # 4. Link recipe to concept via OPERATES_ON (Procedural -> Declarative cross-link)
    graph.upsert_concept("c_fs", "FileSystem", "system", STATE_VALIDATED)
    graph.link_operates_on("rec_1", "c_fs", relevance=1.0)
    assert graph.count_rows("OPERATES_ON") == 1
    assert graph.count_rows("RESOLVED_BY") == 1

    # 5. Reinforce recipe
    graph.reinforce_recipe("rec_1", success=True, reward_delta=0.5)
    rec_after = graph.get_recipe("rec_1")
    assert rec_after is not None
    assert rec_after["reward_weight"] == 2.5
    assert rec_after["execution_count"] == 1

    # Penalize recipe to dead end
    for _ in range(5):
        graph.reinforce_recipe("rec_1", success=False, penalty_delta=1.0)
    rec_dead = graph.get_recipe("rec_1")
    assert rec_dead is not None
    assert rec_dead["state"] == STATE_FAILED_DEAD_END

    graph.close()


def test_procedural_memory_engine(temp_graph_dir: str) -> None:
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    # Check baseline recipes are automatically seeded
    assert graph.count_rows("TaskPattern") >= 4
    assert graph.count_rows("Recipe") >= 4
    assert graph.count_rows("RESOLVED_BY") >= 4

    # Query matching
    heuristics = engine.retrieve_heuristics("Necesito listar los archivos del proyecto", top_k=3)
    assert len(heuristics) > 0
    names = [h["name"] for h in heuristics]
    assert any("File" in n or "Inspection" in n for n in names)

    # Cross-memory linking
    graph.upsert_concept("c_code", "SourceCode", "engineering", STATE_VALIDATED)
    engine.link_recipe_to_concepts("recipe_autonomous_fs_inspection", ["c_code"])
    assert graph.count_rows("OPERATES_ON") >= 1

    graph.close()


def test_bulk_data_prompt_retrieves_generator_and_deadend(temp_graph_dir: str) -> None:
    """A bulk CSV request must surface the procedural generator and its antipattern."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    heuristics = engine.retrieve_heuristics(
        "Genera una tabla en formato CSV de 5000 filas", top_k=4
    )
    # The bulk pattern must drive the retrieval (not the generic fallback).
    assert "pattern_bulk_data_generation" in engine.match_patterns(
        "Genera una tabla en formato CSV de 5000 filas"
    )
    assert len(heuristics) == 2
    ids = {h["id"] for h in heuristics}
    assert "recipe_procedural_bulk_generator" in ids
    assert "recipe_bulk_data_hardcode_deadend" in ids

    generator = next(h for h in heuristics if h["id"] == "recipe_procedural_bulk_generator")
    assert generator["state"] == STATE_VALIDATED
    assert generator["reward_weight"] == 2.5
    assert "docker_sandbox" in generator["tool_sequence"]
    assert "workspace_exec" in generator["tool_sequence"]
    assert "NEVER stream raw rows" in generator["guidelines"]

    dead_end = next(h for h in heuristics if h["id"] == "recipe_bulk_data_hardcode_deadend")
    assert dead_end["state"] == STATE_FAILED_DEAD_END
    assert dead_end["penalty_weight"] == 3.0
    assert "Antipattern" in dead_end["guidelines"]

    graph.close()


def test_long_form_prompt_retrieves_stateful_authoring(temp_graph_dir: str) -> None:
    """A multi-chapter authoring request must surface the checkpointed recipe."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    heuristics = engine.retrieve_heuristics(
        "Escribe un documento exhaustivo de 100 capítulos sobre computación", top_k=4
    )
    # The accented prompt must match the long-form pattern and nothing else.
    assert engine.match_patterns(
        "Escribe un documento exhaustivo de 100 capítulos sobre computación"
    ) == ["pattern_long_form_authoring"]
    ids = {h["id"] for h in heuristics}
    assert "recipe_stateful_long_form_authoring" in ids

    recipe = next(h for h in heuristics if h["id"] == "recipe_stateful_long_form_authoring")
    assert recipe["state"] == STATE_VALIDATED
    assert recipe["reward_weight"] == 2.5
    assert "checkpoint" in recipe["guidelines"].lower()
    assert "append to disk" in recipe["guidelines"]

    graph.close()


def test_baseline_patterns_and_recipes_are_seeded_idempotently(temp_graph_dir: str) -> None:
    """Seeding the baseline twice must not duplicate patterns, recipes, or links."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    engine = ProceduralMemoryEngine(graph)

    engine.ensure_baseline_recipes()
    engine.ensure_baseline_recipes()

    assert graph.count_rows("TaskPattern") == len(BASELINE_PATTERNS)
    assert graph.count_rows("Recipe") == len(BASELINE_RECIPES)
    expected_links = sum(1 for r in BASELINE_RECIPES if r.get("pattern_id"))
    assert graph.count_rows("RESOLVED_BY") == expected_links

    bulk_recipes = {
        rec["id"] for rec in graph.get_recipes_for_pattern("pattern_bulk_data_generation")
    }
    assert bulk_recipes == {
        "recipe_procedural_bulk_generator",
        "recipe_bulk_data_hardcode_deadend",
    }
    authoring_recipes = {
        rec["id"] for rec in graph.get_recipes_for_pattern("pattern_long_form_authoring")
    }
    assert authoring_recipes == {"recipe_stateful_long_form_authoring"}

    graph.close()


def test_operating_manifest_declares_scale_triage() -> None:
    """Zone 1 must formalize the scale triage rule for bulk and long-form work."""
    assert "Scale triage:" in SYSTEM_MANIFEST
    assert "bulk data (>100 rows)" in SYSTEM_MANIFEST
    assert "long-form works (>10 pages/chapters)" in SYSTEM_MANIFEST


def test_dual_memory_context_assembly() -> None:
    assembler = ContextAssembler()
    declarative_concepts = [
        {
            "id": "concept_bayes",
            "name": "Bayesian Reasoning",
            "domain": "statistics",
            "state": "VALIDATED",
            "score": 0.95,
            "hops": 0,
            "penalty": 0.0,
        },
        {
            "id": "concept_dead",
            "name": "Dead End Hypothesis",
            "domain": "failure",
            "state": "FAILED_DEAD_END",
            "score": 0.1,
            "hops": 1,
            "penalty": 1.5,
        },
    ]
    procedural_heuristics = [
        {
            "id": "rec_active",
            "name": "Active Verification Strategy",
            "guidelines": "Execute tests to prove hypothesis before claiming completion.",
            "state": STATE_VALIDATED,
            "reward_weight": 2.5,
            "penalty_weight": 0.0,
        },
        {
            "id": "rec_dead",
            "name": "Conversational Stalling",
            "guidelines": "Asking permission before read-only discovery freezes progress.",
            "state": STATE_FAILED_DEAD_END,
            "reward_weight": 0.0,
            "penalty_weight": 3.0,
        },
    ]

    prompt = assembler.assemble_context(
        system_manifest=SYSTEM_MANIFEST,
        activated_subgraph=declarative_concepts,
        episodic_turns=[],
        user_prompt="¿Cómo resolvemos esto?",
        procedural_heuristics=procedural_heuristics,
    )

    zone_2 = extract_zone(prompt, 2)
    # Check procedural block
    assert "PROCEDURAL MEMORY" in zone_2 or "PROCEDURAL RECIPES" in zone_2
    assert "Active Verification Strategy" in zone_2
    assert "Conversational Stalling" in zone_2
    assert "PROCEDURAL DEAD-END" in zone_2

    # Check declarative block
    assert "Bayesian Reasoning" in zone_2
    assert "Dead End Hypothesis" in zone_2
    assert "KNOWN DEAD-ENDS" in zone_2


def test_chat_session_integration(temp_graph_dir: str) -> None:
    tmp_wal = os.path.join(os.path.dirname(temp_graph_dir), "wal.duckdb")
    session = ChatSession(
        universe_id="univ-dual-mem-test",
        db_path=temp_graph_dir,
        wal_path=tmp_wal,
        offline_simulation=True,
    )

    # Prepare turn
    prepared = session.prepare_turn("Por favor inspeccionar los archivos del proyecto")
    assert len(prepared.procedural_heuristics) > 0
    assert any("Inspection" in h["name"] or "File" in h["name"] for h in prepared.procedural_heuristics)

    # Check that session stats report procedural rows
    stats = session.get_session_stats()
    assert stats["task_patterns"] >= 4
    assert stats["procedural_recipes"] >= 4

    session.close()
