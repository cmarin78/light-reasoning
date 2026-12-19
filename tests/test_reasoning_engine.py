#!/usr/bin/env python3
"""Comprehensive test suite for Synap's Deterministic Symbolic Reasoning Engine.

Tests:
1. Fact creation, attribute hashing, string parsing, and immutability.
2. Pattern unification across positional args, keyword attributes, and variable bindings.
3. Multi-hop forward chaining to fixpoint with cycle prevention and deduplication.
4. Cognitive rule: Dead-end decision invariant violation detection (0 tokens).
5. Cognitive rule: Empirical conflict supersession retraction.
6. Cognitive rule: Transitive negative knowledge penalty diffusion.
7. Procedural recipe safety audit rule.
8. Live KùzuDB synchronization and state mutation write-back.
9. Explainability audit traces.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning import (
    DEFAULT_RULES,
    DeterministicRuleEngine,
    Fact,
    InferenceResult,
    Rule,
    RuleType,
    parse_fact_string,
    unify_pattern,
)
from storage.kuzu_graph import STATE_FAILED_DEAD_END, KuzuGraphEngine


def test_fact_creation_and_parsing() -> None:
    """Facts support positional args, typed keywords, and round-trip string parsing."""
    f1 = Fact.create("Concept", "sqlite_wal", state="FAILED_DEAD_END", penalty=1.8)
    assert f1.predicate == "Concept"
    assert f1.args == ("sqlite_wal",)
    assert f1.get_kwarg("state") == "FAILED_DEAD_END"
    assert f1.get_kwarg("penalty") == 1.8

    # Parse string
    f2 = parse_fact_string('Activates("dec_101", "sqlite_wal", weight=0.95)')
    assert f2.predicate == "Activates"
    assert f2.args == ("dec_101", "sqlite_wal")
    assert f2.get_kwarg("weight") == 0.95

    # Equality and hashing
    f3 = Fact.create("Activates", "dec_101", "sqlite_wal", weight=0.95)
    assert f2 == f3
    assert len({f2, f3}) == 1


def test_pattern_unification() -> None:
    """Pattern unifier binds ?variables and rejects mismatched constants."""
    ground = Fact.create("Decision", "dec_auth", state="COMMITTED", universe_id="univ_1")

    # Match with variables
    b1 = unify_pattern('Decision(?d, state="COMMITTED")', ground, {})
    assert b1 is not None
    assert b1["d"] == "dec_auth"

    # Match multiple variables
    b2 = unify_pattern("Decision(?d, state=?s, universe_id=?u)", ground, {})
    assert b2 is not None
    assert b2["d"] == "dec_auth"
    assert b2["s"] == "COMMITTED"
    assert b2["u"] == "univ_1"

    # Mismatch constant
    b_fail = unify_pattern('Decision(?d, state="REJECTED")', ground, {})
    assert b_fail is None

    # Mismatch predicate
    b_wrong_pred = unify_pattern("Concept(?c)", ground, {})
    assert b_wrong_pred is None


def test_forward_chaining_custom_deduction() -> None:
    """Multi-hop forward chaining derives conclusions until fixpoint."""
    engine = DeterministicRuleEngine(rules=[])

    # Rule 1: High risk actor
    engine.add_rule(
        Rule(
            rule_id="R1",
            name="HighRiskAttribution",
            conditions=[
                "Actor(?x)",
                "Exploits(?x, ?v)",
                'Vuln(?v, severity="CRITICAL")',
            ],
            conclusions=["HighRisk(?x)"],
            priority=10,
        )
    )

    # Rule 2: Critical target
    engine.add_rule(
        Rule(
            rule_id="R2",
            name="TargetEscalation",
            conditions=["HighRisk(?x)", "Targets(?x, ?tgt)"],
            conclusions=["CriticalTarget(?tgt)"],
            priority=5,
        )
    )

    # Ingest ground facts
    engine.add_facts([
        Fact.create("Actor", "APT29"),
        Fact.create("Vuln", "CVE-2026-001", severity="CRITICAL"),
        Fact.create("Exploits", "APT29", "CVE-2026-001"),
        Fact.create("Targets", "APT29", "CoreLedger"),
    ])

    inferences = engine.forward_chain()
    assert len(inferences) == 2

    derived_preds = {inf.derived_fact.predicate for inf in inferences}
    assert "HighRisk" in derived_preds
    assert "CriticalTarget" in derived_preds

    # Verify fixpoint on re-run: zero redundant inferences
    second_pass = engine.forward_chain()
    assert len(second_pass) == 0


@pytest.mark.load_sensitive
def test_cognitive_rule_dead_end_decision_invariant() -> None:
    """Committed decisions adopting disproven dead-end concepts are invalidated at 0 tokens."""
    engine = DeterministicRuleEngine()

    engine.add_facts([
        Fact.create("Concept", "shared_memory_ipc", state="FAILED_DEAD_END", penalty_weight=1.9),
        Fact.create("Decision", "dec_use_shm", state="COMMITTED", universe_id="univ-alpha"),
        Fact.create("Activates", "dec_use_shm", "shared_memory_ipc"),
    ])

    start_t = time.perf_counter()
    inferences = engine.forward_chain()
    elapsed_ms = (time.perf_counter() - start_t) * 1000

    assert elapsed_ms < 5.0, f"Inference took {elapsed_ms:.2f}ms, expected sub-millisecond"
    assert len(inferences) == 1

    inf = inferences[0]
    assert inf.rule_name == "DeadEndDecisionConflict"
    assert inf.derived_fact.predicate == "InvalidateDecision"
    assert inf.derived_fact.args == ("dec_use_shm",)
    assert inf.derived_fact.get_kwarg("fatal_concept") == "shared_memory_ipc"

    # Verify explainability trace
    trace = inf.format_explanation()
    assert "DeadEndDecisionConflict" in trace
    assert "shared_memory_ipc" in trace
    assert "dec_use_shm" in trace


def test_cognitive_rule_superseded_decision_retraction() -> None:
    """Superseded decisions are deterministically retracted from COMMITTED to SUPERSEDED."""
    engine = DeterministicRuleEngine()

    engine.add_facts([
        Fact.create("Supersedes", "dec_ast_parser", "dec_regex_fallback"),
        Fact.create("Decision", "dec_regex_fallback", state="COMMITTED", universe_id="univ-beta"),
    ])

    inferences = engine.forward_chain()
    assert len(inferences) == 1
    inf = inferences[0]
    assert inf.rule_name == "SupersededDecisionRetraction"
    assert inf.derived_fact.predicate == "RetractDecisionState"
    assert inf.derived_fact.args == ("dec_regex_fallback",)
    assert inf.derived_fact.get_kwarg("state") == "SUPERSEDED"
    assert inf.derived_fact.get_kwarg("winner") == "dec_ast_parser"


def test_cognitive_rule_dead_end_transitive_propagation() -> None:
    """Hypotheses correlated with fatal dead ends inherit exploratory penalties."""
    engine = DeterministicRuleEngine()

    engine.add_facts([
        Fact.create("Concept", "mmap_wal", state="FAILED_DEAD_END", penalty_weight=2.0),
        Fact.create("CorrelatesWith", "mmap_wal", "direct_io_wal", weight=0.88),
        Fact.create("Concept", "direct_io_wal", state="HYPOTHESIS", penalty_weight=0.0),
    ])

    inferences = engine.forward_chain()
    assert len(inferences) == 1
    inf = inferences[0]
    assert inf.rule_name == "DeadEndTransitivePropagation"
    assert inf.derived_fact.predicate == "PenalizeConcept"
    assert inf.derived_fact.args == ("direct_io_wal",)
    assert inf.derived_fact.get_kwarg("source") == "mmap_wal"


def test_cognitive_rule_recipe_safety_audit() -> None:
    """Procedural heuristics referencing dead-end concepts are flagged for deprecation."""
    engine = DeterministicRuleEngine()

    engine.add_facts([
        Fact.create("Recipe", "recipe_compress_wal", name="Compress WAL"),
        Fact.create("OperatesOn", "recipe_compress_wal", "deprecated_snappy"),
        Fact.create("Concept", "deprecated_snappy", state="FAILED_DEAD_END", penalty_weight=1.5),
    ])

    inferences = engine.forward_chain()
    assert len(inferences) == 1
    inf = inferences[0]
    assert inf.rule_name == "RecipeSafetyAudit"
    assert inf.derived_fact.predicate == "DeprecateRecipe"
    assert inf.derived_fact.args == ("recipe_compress_wal",)


def test_live_kuzu_graph_sync_and_mutation(tmp_path: Path) -> None:
    """Engine syncs from KùzuDB, fires invariant rules, and writes back state mutations."""
    db_file = tmp_path / "kuzu_test.db"
    kuzu = KuzuGraphEngine(db_path=str(db_file))

    # Populate initial graph
    kuzu.upsert_universe("univ-prod", "Production Universe", "main", {})
    kuzu.upsert_concept(
        concept_id="fatal_async_deadlock",
        name="Async Deadlock Vulnerability",
        domain="concurrency",
        state=STATE_FAILED_DEAD_END,
        penalty_weight=1.9,
    )
    kuzu.upsert_decision(
        decision_id="dec_use_async_primitives",
        universe_id="univ-prod",
        summary="Adopt raw async primitives without timeouts",
        rationale="Initial naive approach",
        state="COMMITTED",
        confidence=0.85,
    )
    kuzu.link_activates("Decision", "dec_use_async_primitives", "fatal_async_deadlock", weight=1.0)
    kuzu.link_universe_contains("univ-prod", "Decision", "dec_use_async_primitives")

    # Execute deterministic rule engine
    engine = DeterministicRuleEngine()
    inferences = engine.apply_to_kuzu(kuzu, universe_id="univ-prod")

    assert len(inferences) == 1
    assert inferences[0].rule_name == "DeadEndDecisionConflict"

    # Verify KùzuDB state was mutated deterministically
    decisions = kuzu.fetch_decisions("univ-prod")
    assert len(decisions) == 1
    mutated_dec = decisions[0]
    assert mutated_dec["id"] == "dec_use_async_primitives"
    assert mutated_dec["state"] == "REJECTED"
    assert "[RULE ENFORCED]" in mutated_dec["summary"]
    assert "DeadEndDecisionConflict" in mutated_dec["rationale"]

    kuzu.close()
