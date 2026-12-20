#!/usr/bin/env python3
"""Unit tests for the Synap Phase 4 multiverse engine.

Run with ``python tests/test_phase4_multiverse.py`` (no test runner required).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from typing import Callable, Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from multiverse.conflict_arbitration import EvidenceTier  # noqa: E402
from multiverse.cross_universe_bridge import canonical_key  # noqa: E402
from multiverse.engine import MultiverseEngine  # noqa: E402
from inference.config import (  # noqa: E402
    ENVIRONMENT_FINGERPRINT_KEYS,
    environment_fingerprint,
)
from reasoning.post_mortem_consolidator import PostMortemConsolidator  # noqa: E402
from storage.graph.dead_ends import classify_dead_end  # noqa: E402
from storage.episodic_log import EpisodicWAL  # noqa: E402
from storage.kuzu_graph import (  # noqa: E402
    STATE_FAILED_DEAD_END,
    STATE_VALIDATED,
    KuzuGraphEngine,
)
from storage.vector_index import VectorIndex  # noqa: E402

_FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface both in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


def _embedding(seed: int, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


# ----------------------------------------------------------------------
# Universe isolation
# ----------------------------------------------------------------------
def test_universe_isolation(
    graph: KuzuGraphEngine,
    wal: EpisodicWAL,
    engine: MultiverseEngine,
) -> None:
    engine.start_session("univ-alpha", "Alpha")
    engine.start_session("univ-beta", "Beta")

    alpha_hash = wal.append_event("alpha-1", "univ-alpha", 0, "USER", "alpha secret plan")
    beta_hash = wal.append_event("beta-1", "univ-beta", 0, "USER", "beta secret plan")
    check(alpha_hash != beta_hash, "the WAL must hash the contents independently")

    alpha_events = [
        {
            "id": "alpha-1",
            "universe_id": "univ-alpha",
            "turn_index": 0,
            "role": "USER",
            "content_hash": alpha_hash,
            "raw_ref": "wal://univ-alpha/0",
        }
    ]
    graph.upsert_episodic_events_bulk(alpha_events)
    graph.link_universe_contains_bulk("univ-alpha", "EpisodicEvent", ["alpha-1"])

    alpha_visible = engine.episodic_events("univ-alpha")
    beta_visible = engine.episodic_events("univ-beta")
    check(len(alpha_visible) == 1, "Universe Alpha must see its own event")
    check(len(beta_visible) == 0, "Universe Beta must not see Universe Alpha's events")

    beta_turns = wal.fetch_turns("univ-beta", limit=50)
    check(len(beta_turns) == 1, "the WAL must return the universe's own turns")
    check(
        beta_turns[0]["content"] == "beta secret plan",
        "Universe Beta must never read Universe Alpha's transcript",
    )
    check(
        "alpha secret plan" not in [turn["content"] for turn in beta_turns],
        "episodic content must never leak across universes",
    )

    alpha_turns = wal.fetch_turns("univ-alpha", limit=50)
    check(
        [turn["content"] for turn in alpha_turns] == ["alpha secret plan"],
        "Universe Alpha must only read its own transcript",
    )


# ----------------------------------------------------------------------
# Canonical concept bridging
# ----------------------------------------------------------------------
def test_canonical_bridging(engine: MultiverseEngine) -> None:
    engine.start_session("univ-alpha", "Alpha")
    engine.start_session("univ-beta", "Beta")

    check(canonical_key("KV-Cache Quantization") == "kv_cache_quantization", "symbols are stripped")
    check(canonical_key("KV-Cache") == "kv_cache_management", "the alias table is applied")
    check(canonical_key("key-value cache") == "kv_cache_management", "aliases are case insensitive")

    base = _embedding(1)
    alpha_id = engine.resolve_concept(
        "univ-alpha", "FlashAttention-2", "inference", base
    )
    check(alpha_id == "concept:flash_attention_2", "the canonical id follows the ontology key")

    # Same embedding, different spelling and universe: the vector similarity
    # (1.0) must alias to the existing canonical concept.
    beta_id = engine.resolve_concept(
        "univ-beta", "flash attention 2", "inference", base.copy()
    )
    check(beta_id == alpha_id, "a vector-identical concept must not be duplicated")

    # A different embedding must create a new canonical concept.
    other_id = engine.resolve_concept(
        "univ-beta", "Totally Different Concept", "misc", _embedding(99)
    )
    check(other_id != alpha_id, "an unrelated concept must get its own canonical id")
    check(
        other_id.startswith("concept:"),
        "every canonical concept must use the canonical prefix",
    )

    activated = engine.kuzu_engine.fetch_query(
        """
        MATCH (u:Universe {id: $universe_id})-[r:ACTIVATES]->(c:Concept)
        RETURN c.id
        """,
        {"universe_id": "univ-beta"},
    )
    activated_ids = {str(row[0]) for row in activated}
    check(alpha_id in activated_ids, "the canonical bridge must link the universe")
    check(other_id in activated_ids, "the new canonical concept must be linked too")


# ----------------------------------------------------------------------
# Dead-end transfer
# ----------------------------------------------------------------------
def test_dead_end_transfer(
    graph: KuzuGraphEngine,
    wal: EpisodicWAL,
    engine: MultiverseEngine,
) -> None:
    engine.start_session("univ-alpha", "Alpha")
    engine.start_session("univ-beta", "Beta")

    concept_id = engine.resolve_concept(
        "univ-alpha", "Quantization Q2_K on 14B", "inference", _embedding(7)
    )
    engine.record_failure(
        "univ-alpha",
        concept_id,
        "Apply Quantization Q2_K to the main model",
        "Severe perplexity explosion (>15.4) observed on coding benchmarks.",
        penalty_weight=1.8,
    )

    concept = graph.get_concept(concept_id)
    check(concept is not None, "the concept must exist")
    assert concept is not None
    check(
        concept["state"] == STATE_FAILED_DEAD_END,
        "the failed concept must be marked FAILED_DEAD_END",
    )
    check(
        abs(float(concept["penalty_weight"]) - 1.8) < 1e-9,
        "the penalty weight must be recorded",
    )

    decisions = graph.fetch_decisions("univ-alpha")
    rejected = [d for d in decisions if d["state"] == "REJECTED"]
    check(len(rejected) == 1, "the failure must create a REJECTED decision")
    check(
        "perplexity explosion" in rejected[0]["rationale"],
        "the rejected decision must carry the verified rationale",
    )

    resulted = graph.fetch_query(
        """
        MATCH (d:Decision)-[r:RESULTED_IN]->(e:EpisodicEvent)
        WHERE r.outcome_status = $status
        RETURN d.id, e.id
        """,
        {"status": "DEAD_END"},
    )
    check(len(resulted) == 1, "the failure must be linked with a DEAD_END outcome")

    # Universe Beta approaches the same concept: it must receive the warning.
    transfer = engine.transfer_context("univ-beta", [concept_id])
    check(len(transfer.warnings) == 1, "Universe Beta must receive the dead-end warning")
    warning = transfer.warnings[0]
    check(warning["origin_universe_id"] == "univ-alpha", "the warning names its origin universe")
    check(warning["cross_universe"] is True, "the warning must be flagged as cross-universe")
    check(
        "perplexity explosion" in warning["rationale"],
        "the warning must carry the verified rationale",
    )
    check(
        "⚠️ KNOWN DEAD-ENDS" in transfer.warning_block,
        "the warning block must be ready for Zone 2 injection",
    )
    check(
        "univ-alpha" in transfer.warning_block,
        "the warning block must name the origin universe",
    )

    # The transfer must not pollute the episodic history of Universe Beta.
    check(
        engine.episodic_events("univ-beta") == [],
        "the transfer must not copy episodic events into the target universe",
    )
    beta_turns = wal.fetch_turns("univ-beta", limit=50)
    check(
        all("perplexity explosion" not in turn["content"] for turn in beta_turns),
        "the transfer must not write the origin's rationale into the target transcript",
    )
    alpha_events = engine.episodic_events("univ-alpha")
    check(
        any(event["id"] == f"univ-alpha:dead_end:{concept_id}" for event in alpha_events),
        "the failure event must stay inside the origin universe",
    )

    # A universe never warns about its own failures (they are not transfers).
    local = engine.transfer_context("univ-alpha", [concept_id])
    check(local.warnings == [], "a universe must not receive its own failures as transfers")
    local_with_flag = engine.transfer_context(
        "univ-alpha", [concept_id], include_local=True
    )
    check(len(local_with_flag.warnings) == 1, "local warnings are available on request")


def test_dead_end_topological_bridging(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    engine.start_session("univ-bench", "Bench")
    engine.start_session("univ-probe", "Probe")

    from mcp.tools.record_dead_end import record_dead_end

    class DummySession:
        def __init__(self, g: KuzuGraphEngine, m: MultiverseEngine) -> None:
            self.graph = g
            self.multiverse = m
            self.embedder = None
            self.vector_index = None

    session = DummySession(graph, engine)
    res = record_dead_end(
        concept_name="pickle",
        rationale="La librería pickle tiene vulnerabilidades de seguridad de deserialización RCE.",
        penalty_weight=2.0,
        session=session,
        universe_id="univ-bench",
    )
    check(res["status"] == "success", "record_dead_end must succeed")
    check("serializar" in res["triggers"], "triggers must include serializar")

    # 1. Topological neighbour test: univ-probe looks up candidate 'serializar'
    transfer = engine.transfer_context("univ-probe", ["serializar"])
    check(
        len(transfer.warnings) == 1,
        "univ-probe must receive warning for pickle via serializar neighbour",
    )
    check(transfer.warnings[0]["concept_id"] == "pickle", "warning concept must be pickle")
    check("RCE" in transfer.warning_block, "warning block must contain rationale")

    # 2. Text match test: prompt contains 'pickle' explicitly
    transfer_text = engine.transfer_context(
        "univ-probe", [], user_text="¿Por qué está prohibido pickle en producción?"
    )
    check(
        len(transfer_text.warnings) == 1,
        "univ-probe must catch explicit concept in user_text",
    )
    check(transfer_text.warnings[0]["concept_id"] == "pickle", "warning must match pickle")

    # 3. Unrelated query must NOT trigger warnings
    transfer_clean = engine.transfer_context(
        "univ-probe", [], user_text="¿Qué es la ciencia de datos?"
    )
    check(len(transfer_clean.warnings) == 0, "unrelated query must produce zero warnings")


def test_zero_penalty_dead_end_stays_informational(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """A dead end with no penalty carries no negative evidence.

    Semantic proximity alone must not raise it as a transfer warning; only an
    explicit mention of its id or name keeps it informative.
    """
    engine.start_session("univ-noise", "Noise")
    engine.start_session("univ-probe-zero", "Probe Zero")
    graph.upsert_concept(
        concept_id="dead_zero",
        name="Utilizar primitivas formales para el analisis",
        domain="dead_end",
        state=STATE_FAILED_DEAD_END,
    )

    proximity = engine.transfer_context("univ-probe-zero", ["dead_zero"])
    check(
        len(proximity.warnings) == 0,
        "a zero-penalty dead end must not transfer on semantic proximity alone",
    )

    named = engine.transfer_context(
        "univ-probe-zero", [], user_text="¿Sigue prohibido dead_zero?"
    )
    check(
        len(named.warnings) == 1,
        "an explicitly named zero-penalty dead end must still inform",
    )


def test_action_dead_end_needs_grounded_intent(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """An embedding-only dead-end hit warns only when the query is grounded."""
    engine.start_session("univ-intent", "Intent")
    engine.start_session("univ-seeker", "Seeker")
    graph.upsert_concept(
        concept_id="formal_primitives",
        name="Utilizar primitivas formales de analisis",
        domain="dead_end",
        state=STATE_FAILED_DEAD_END,
        penalty_weight=1.5,
    )

    # A candidate by embedding proximity only: the calculus question shares
    # no vocabulary with the dead end, so it must not inherit its warning.
    unrelated = engine.transfer_context(
        "univ-seeker",
        ["formal_primitives"],
        user_text="Explicame el teorema fundamental del calculo y derivadas parciales",
    )
    check(
        len(unrelated.warnings) == 0,
        "an ungrounded embedding hit must not warn",
    )

    # The same candidate with a query that speaks its vocabulary does warn.
    grounded = engine.transfer_context(
        "univ-seeker",
        ["formal_primitives"],
        user_text="Quiero usar primitivas formales de analisis en el parser",
    )
    check(len(grounded.warnings) == 1, "a grounded query must warn")

    # An explicitly named dead end always warns.
    named = engine.transfer_context(
        "univ-seeker", [], user_text="¿Por qué está prohibido formal_primitives?"
    )
    check(len(named.warnings) == 1, "an explicitly named dead end must warn")

    # A trigger concept reaches the dead end topologically, with no overlap.
    graph.upsert_concept("lock_primitive", "lock primitive", "test", "ACTIVE")
    graph.link_concepts("lock_primitive", "formal_primitives", weight=1.0)
    bridged = engine.transfer_context(
        "univ-seeker", ["lock_primitive"], user_text="otra consulta sin relacion"
    )
    check(
        any(w["concept_id"] == "formal_primitives" for w in bridged.warnings),
        "a trigger concept must reach the dead end topologically",
    )


# ----------------------------------------------------------------------
# Conflict arbitration
# ----------------------------------------------------------------------
def test_conflict_arbitration(graph: KuzuGraphEngine, engine: MultiverseEngine) -> None:
    engine.start_session("univ-alpha", "Alpha")
    engine.start_session("univ-beta", "Beta")

    concept_id = engine.resolve_concept(
        "univ-alpha", "Library X AVX support", "inference", _embedding(3)
    )
    graph.upsert_decision(
        "dec-alpha", "univ-alpha", "Library X supports AVX-512", "model reasoning", "PROPOSED", 0.5
    )
    graph.upsert_decision(
        "dec-beta", "univ-beta", "Library X lacks AVX-512", "compiler output", "PROPOSED", 0.9
    )

    resolution = engine.arbitrate(
        concept_id,
        {
            "universe_id": "univ-alpha",
            "decision_id": "dec-alpha",
            "evidence_tier": EvidenceTier.TIER_4_GENERATION,
            "assertion": "Library X supports AVX-512",
            "confidence": 1.0,
            "timestamp": 1,
        },
        {
            "universe_id": "univ-beta",
            "decision_id": "dec-beta",
            "evidence_tier": EvidenceTier.TIER_1_EXECUTION,
            "assertion": "Library X lacks AVX-512",
            "confidence": 1.0,
            "timestamp": 2,
        },
    )
    check(
        resolution["winner"]["decision_id"] == "dec-beta",
        "the execution evidence must win over a pure generation",
    )
    check(
        abs(float(resolution["winner"]["authority_weight"]) - 1.0) < 1e-9,
        "Tier 1 carries an authority weight of 1.0",
    )
    check(
        abs(float(resolution["loser"]["authority_weight"]) - 0.3) < 1e-9,
        "Tier 4 carries an authority weight of 0.3",
    )

    supersedes = graph.fetch_query(
        """
        MATCH (w:Decision)-[r:SUPERSEDES]->(l:Decision)
        RETURN w.id, l.id
        """
    )
    check(
        len(supersedes) == 1
        and str(supersedes[0][0]) == "dec-beta"
        and str(supersedes[0][1]) == "dec-alpha",
        "the winning decision must supersede the losing one",
    )

    alpha_decisions = {
        decision["id"]: decision for decision in graph.fetch_decisions("univ-alpha")
    }
    check(
        alpha_decisions["dec-alpha"]["state"] == "SUPERSEDED",
        "the stale assumption must be flagged as superseded",
    )

    concept = graph.get_concept(concept_id)
    assert concept is not None
    check(
        concept["state"] == "VALIDATED",
        "the canonical concept must be updated to the winning state",
    )

    # Equal authority: the older claim stays in force (deterministic).
    tie = engine.arbitrate(
        concept_id,
        {
            "universe_id": "univ-alpha",
            "decision_id": "dec-alpha",
            "evidence_tier": EvidenceTier.TIER_3_USER_INPUT,
            "assertion": "older claim",
            "timestamp": 10,
        },
        {
            "universe_id": "univ-beta",
            "decision_id": "dec-beta",
            "evidence_tier": EvidenceTier.TIER_3_USER_INPUT,
            "assertion": "newer claim",
            "timestamp": 20,
        },
    )
    check(
        tie["winner"]["decision_id"] == "dec-alpha",
        "an equal-authority conflict must keep the older claim",
    )

    raised = False
    try:
        engine.arbitrate(concept_id, {"universe_id": "univ-alpha"}, {})
    except ValueError:
        raised = True
    check(raised, "an incomplete assertion must be rejected")


def test_contradicting_universes_reconcile_into_a_superseding_state(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """A verified success arbitrates against a cross-universe dead end."""
    engine.start_session("univ-alpha", "Alpha")
    engine.start_session("univ-beta", "Beta")
    concept_id = "tool_workspace_query_missing_csv"
    graph.upsert_concept(
        concept_id=concept_id,
        name="workspace_query missing.csv",
        domain="tool_failure",
        state=STATE_FAILED_DEAD_END,
        penalty_weight=1.5,
    )
    # Universe Alpha proved the call fatal with a real tool failure.
    engine.record_failure(
        "univ-alpha",
        concept_id,
        "Tool workspace_query failed with args missing.csv",
        "no such file: missing.csv",
        penalty_weight=1.5,
    )

    # A success of another tool family says nothing about this dead end.
    check(
        engine.reconcile_tool_success("univ-beta", "web_search") == [],
        "a different tool family must not reconcile",
    )

    resolutions = engine.reconcile_tool_success("univ-beta", "workspace_query")
    check(len(resolutions) == 1, "the contradiction must be reconciled exactly once")
    resolution = resolutions[0]
    check(
        resolution["winner"]["universe_id"] == "univ-beta",
        "the verified success must win over the stale rejection",
    )
    check(
        resolution["loser"]["universe_id"] == "univ-alpha",
        "the stale rejection must be the loser",
    )

    supersedes = graph.fetch_query(
        """
        MATCH (w:Decision)-[r:SUPERSEDES]->(l:Decision)
        WHERE w.id = $winner AND l.id = $loser
        RETURN w.id, l.id
        """,
        {
            "winner": f"univ-beta:success:{concept_id}",
            "loser": f"univ-alpha:failure:{concept_id}",
        },
    )
    check(
        len(supersedes) == 1,
        "exactly one SUPERSEDES edge must be drawn from the success to the rejection",
    )
    check(
        str(supersedes[0][0]) == f"univ-beta:success:{concept_id}",
        "the success must be the winning decision",
    )
    check(
        str(supersedes[0][1]) == f"univ-alpha:failure:{concept_id}",
        "the dead-end decision must be the losing one",
    )

    concept = graph.get_concept(concept_id)
    check(concept is not None, "the concept must still exist")
    assert concept is not None
    check(
        concept["state"] == STATE_VALIDATED,
        "the arbitration must write the winning state back to the concept",
    )
    alpha_decisions = {
        decision["id"]: decision for decision in graph.fetch_decisions("univ-alpha")
    }
    check(
        alpha_decisions[f"univ-alpha:failure:{concept_id}"]["state"] == "SUPERSEDED",
        "the stale assumption must be flagged as superseded in its own universe",
    )

    # Idempotent-ish: the dead end is gone, so a second success reconciles nothing.
    check(
        engine.reconcile_tool_success("univ-beta", "workspace_query") == [],
        "a reconciled dead end must not be reconciled twice",
    )


# ----------------------------------------------------------------------
# Environment-aware negative knowledge
# ----------------------------------------------------------------------
def test_environment_fingerprint_is_deterministic() -> None:
    """The fingerprint is a pure, order-independent function of its mapping."""
    base = {key: f"value-{key}" for key in ENVIRONMENT_FINGERPRINT_KEYS}
    reordered = dict(reversed(list(base.items())))
    fingerprint = environment_fingerprint(base)
    check(
        fingerprint == environment_fingerprint(reordered),
        "the mapping order must not change the fingerprint",
    )
    check(len(fingerprint) == 16, "the fingerprint is a short fixed-width digest")
    changed = dict(base)
    changed["model"] = "another-model"
    check(
        fingerprint != environment_fingerprint(changed),
        "a different model must produce a different fingerprint",
    )
    partial = {"model": "m"}
    check(
        environment_fingerprint(partial) == environment_fingerprint(dict(partial)),
        "a partial environment must still be stable",
    )


def test_dead_end_classification_defaults_and_override() -> None:
    """Unknown rationale defaults to environmental; safety truths are durable."""
    check(
        classify_dead_end("the tool crashed on this GPU driver") == "environmental",
        "unknown rationale must default to environmental",
    )
    check(
        classify_dead_end("unsafe deserialization of untrusted pickle") == "durable",
        "a safety hazard must be durable",
    )
    check(
        classify_dead_end("the tool crashed", explicit="durable") == "durable",
        "an explicit override must win over the heuristic",
    )
    check(
        classify_dead_end("unsafe deserialization", explicit="environmental")
        == "environmental",
        "an explicit override must be able to downgrade a heuristic match",
    )
    try:
        classify_dead_end("anything", explicit="unknown-class")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown class must be rejected")


def test_stale_environmental_dead_end_reduces_penalty(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """A dead end learned in another runtime warns at a reduced penalty."""
    engine.start_session("univ-env-alpha", "Env Alpha")
    engine.start_session("univ-env-beta", "Env Beta")
    concept_id = "tool_workspace_query_old_runtime"
    graph.upsert_concept(
        concept_id,
        "workspace_query failed on the old runtime",
        "tool_failure",
        STATE_FAILED_DEAD_END,
        penalty_weight=2.0,
    )
    engine.record_failure(
        "univ-env-alpha",
        concept_id,
        "Tool workspace_query failed",
        "version-specific crash of the tool",
        penalty_weight=2.0,
    )
    graph.annotate_dead_end(
        concept_id,
        dead_end_class="environmental",
        environment_fingerprint="recorded-elsewhere",
    )

    transfer = engine.transfer_context("univ-env-beta", [concept_id])
    check(len(transfer.warnings) == 1, "the stale dead end must still warn")
    warning = transfer.warnings[0]
    check(warning["stale"] is True, "a differing fingerprint must mark it stale")
    check(
        abs(float(warning["penalty_weight"]) - 1.0) < 1e-9,
        "the stale penalty must be halved",
    )
    check(
        abs(float(warning["recorded_penalty_weight"]) - 2.0) < 1e-9,
        "the recorded penalty must remain visible",
    )
    check(
        "stale" in transfer.warning_block.lower(),
        "the warning block must explain the stale environment",
    )


def test_durable_dead_end_keeps_full_weight(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """A durable dead end is never downgraded when the fingerprint changes."""
    engine.start_session("univ-dur-alpha", "Dur Alpha")
    engine.start_session("univ-dur-beta", "Dur Beta")
    concept_id = "unsafe_deserialization"
    graph.upsert_concept(
        concept_id,
        "unsafe deserialization",
        "security",
        STATE_FAILED_DEAD_END,
        penalty_weight=3.0,
    )
    engine.record_failure(
        "univ-dur-alpha",
        concept_id,
        "Deserialize untrusted input",
        "unsafe deserialization enables remote code execution",
        penalty_weight=3.0,
    )
    graph.annotate_dead_end(
        concept_id,
        dead_end_class="durable",
        environment_fingerprint="recorded-elsewhere",
    )

    transfer = engine.transfer_context("univ-dur-beta", [concept_id])
    check(len(transfer.warnings) == 1, "the durable dead end must warn")
    warning = transfer.warnings[0]
    check(warning["stale"] is False, "a durable dead end is never stale")
    check(
        abs(float(warning["penalty_weight"]) - 3.0) < 1e-9,
        "a durable dead end keeps its full penalty",
    )


def test_bounded_revalidation_protects_durable_dead_ends(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """Revalidation is bounded, never deletes, and reconciles on verified success."""
    engine.start_session("univ-rev-origin", "Rev Origin")
    engine.start_session("univ-rev-target", "Rev Target")
    environmental_ids: list[str] = []
    for index in range(3):
        concept_id = f"tool_workspace_query_case_{index}"
        environmental_ids.append(concept_id)
        graph.upsert_concept(
            concept_id,
            f"case {index}",
            "tool_failure",
            STATE_FAILED_DEAD_END,
            penalty_weight=1.5,
        )
        engine.record_failure(
            "univ-rev-origin",
            concept_id,
            f"tool failed {index}",
            f"version-specific failure {index}",
            penalty_weight=1.5,
        )
        graph.annotate_dead_end(
            concept_id,
            dead_end_class="environmental",
            environment_fingerprint="old-environment",
        )
    durable_id = "durable_unsafe_deserialization"
    graph.upsert_concept(
        durable_id,
        "unsafe deserialization",
        "security",
        STATE_FAILED_DEAD_END,
        penalty_weight=3.0,
    )
    engine.record_failure(
        "univ-rev-origin",
        durable_id,
        "Deserialize untrusted input",
        "unsafe deserialization",
        penalty_weight=3.0,
    )
    graph.annotate_dead_end(
        durable_id,
        dead_end_class="durable",
        environment_fingerprint="old-environment",
    )

    stale = graph.fetch_stale_environmental_dead_ends("new-environment", limit=10)
    check(len(stale) == 3, "only the stale environmental dead ends are candidates")
    check(
        all(entry["concept_id"] != durable_id for entry in stale),
        "a durable dead end is never a revalidation candidate",
    )

    reconciled: list[str] = []

    def reconcile(concept_id: str) -> dict[str, Any] | None:
        reconciled.append(concept_id)
        return engine.record_success("univ-rev-target", concept_id)

    report = graph.revalidate_dead_ends(
        "new-environment",
        limit=1,
        verifier=lambda entry: True,
        reconcile=reconcile,
    )
    check(report["examined"] == 1, "revalidation must respect the limit")
    check(report["superseded"] == 1, "a verified success must be superseded")
    check(report["revalidated"] == 0, "a superseded dead end is not merely refreshed")
    check(len(reconciled) == 1, "exactly one concept must reach the reconciliation")
    superseded_concept = graph.get_concept(reconciled[0])
    check(
        superseded_concept is not None
        and superseded_concept["state"] == STATE_VALIDATED,
        "the superseded concept must be validated, never deleted",
    )
    supersedes = graph.fetch_query(
        "MATCH (:Decision)-[r:SUPERSEDES]->(:Decision) RETURN count(r)"
    )
    check(int(supersedes[0][0]) == 1, "the existing SUPERSEDES reconciliation must run")

    refreshed = graph.revalidate_dead_ends("new-environment", limit=5)
    check(refreshed["examined"] == 2, "the remaining stale dead ends are examined")
    check(refreshed["revalidated"] == 2, "a re-check without success refreshes them")
    check(
        graph.fetch_stale_environmental_dead_ends("new-environment", limit=10) == [],
        "refreshing must clear staleness",
    )
    for concept_id in environmental_ids:
        concept = graph.get_concept(concept_id)
        check(concept is not None, "revalidation must never delete a dead end")
        assert concept is not None
        if concept_id == reconciled[0]:
            check(
                concept["state"] == STATE_VALIDATED,
                "only the verified success may change the state",
            )
        else:
            check(
                concept["state"] == STATE_FAILED_DEAD_END,
                "an unverified re-check must keep the dead end",
            )

    durable = graph.get_concept(durable_id)
    check(durable is not None, "the durable dead end must still exist")
    assert durable is not None
    check(
        durable["environment_fingerprint"] == "old-environment",
        "a durable dead end's fingerprint is never rewritten",
    )
    check(
        abs(float(durable["penalty_weight"]) - 3.0) < 1e-9,
        "a durable dead end's penalty is never downgraded",
    )

    stats = graph.dead_end_environment_stats("new-environment")
    check(stats["durable"] == 1, "stats must count durable dead ends")
    check(stats["revalidated"] == 2, "stats must count revalidated dead ends")
    check(stats["superseded"] >= 1, "stats must count superseded dead ends")
    check(stats["stale"] == 0, "stats must count stale dead ends")



class _BufferMonitor:
    """A rolling buffer that only holds the resident turns."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self._turns = turns

    def get_active_buffer(self) -> list[dict[str, Any]]:
        """Return the resident turns."""
        return [dict(turn) for turn in self._turns]


class _WalSession:
    """A session whose buffer lost old turns but whose episodic WAL kept them."""

    def __init__(
        self,
        wal: EpisodicWAL,
        buffer: list[dict[str, Any]],
        universe_id: str = "univ-wal-post-mortem",
    ) -> None:
        self.universe_id = universe_id
        self.wal = wal
        self.procedural: Any = None
        self._buffer = buffer

    def monitor_for(self, universe_id: str) -> _BufferMonitor:
        """Return the rolling buffer of the universe."""
        return _BufferMonitor(self._buffer)


def _observation(tool: str, status: str, error: str = "") -> str:
    payload: dict[str, Any] = {"tool": tool, "status": status}
    if error:
        payload["error"] = error
    return f"[OBSERVATION] tool={tool} status={status} {json.dumps(payload)}"


def test_evicted_turns_are_mined_from_the_episodic_wal(wal: EpisodicWAL) -> None:
    """Turns evicted from the rolling buffer are still consolidated from the WAL."""
    universe = "univ-wal-post-mortem"
    wal.append_event(
        "evicted-1",
        universe,
        0,
        "TOOL",
        _observation("host_cli", "error", "permission denied"),
    )
    wal.append_event(
        "evicted-2", universe, 1, "TOOL", _observation("host_cli", "success")
    )
    wal.append_epoch_summary(
        "epoch-1", universe, 1, 0, 1, "El primer turno fallo por permisos."
    )
    resident = {
        "id": f"{universe}:turn-0002",
        "role": "USER",
        "content": "gracias",
    }
    consolidator = PostMortemConsolidator(session=_WalSession(wal, [resident]))

    turns = consolidator.collect_turns()
    contents = [str(turn["content"]) for turn in turns]
    check(
        any("permission denied" in content for content in contents),
        "the evicted failure must be read back from the WAL",
    )
    check(
        any("status=success" in content for content in contents),
        "the evicted success must be read back from the WAL",
    )
    check(
        any(str(turn.get("role")) == "EPOCH_SUMMARY" for turn in turns),
        "the epoch summaries of the WAL must be mined too",
    )
    check("gracias" in contents, "the resident buffer must still be mined")

    heuristics = consolidator.extract(turns)
    check(
        any("falla y hay que reintentarla" in h.trigger for h in heuristics),
        "the evicted failure/success pair must yield a rectified-error heuristic",
    )


def test_the_wal_and_the_buffer_are_deduplicated_by_turn_identity(
    wal: EpisodicWAL,
) -> None:
    """A turn present in both the buffer and the WAL is mined once."""
    universe = "univ-wal-dedup"
    # The ingestion pipeline stores the WAL id as ``universe:buffer-turn-id``,
    # so the same turn carries a doubled universe prefix in the log.
    wal.append_event(
        f"{universe}:{universe}:turn-0001", universe, 0, "USER", "primera pregunta"
    )
    wal.append_event(
        f"{universe}:{universe}:turn-0002", universe, 1, "USER", "segunda pregunta"
    )
    wal.append_event(
        f"{universe}:{universe}:turn-0003", universe, 2, "USER", "tercera pregunta"
    )
    buffer = [
        {"id": f"{universe}:turn-0001", "role": "USER", "content": "primera pregunta"},
        {"id": f"{universe}:turn-0002", "role": "USER", "content": "segunda pregunta"},
    ]
    consolidator = PostMortemConsolidator(
        session=_WalSession(wal, buffer, universe_id=universe)
    )

    contents = [str(turn["content"]) for turn in consolidator.collect_turns()]
    check(
        contents == ["primera pregunta", "segunda pregunta", "tercera pregunta"],
        f"each turn must be mined exactly once, got {contents!r}",
    )


# ----------------------------------------------------------------------
# Branching
# ----------------------------------------------------------------------
def test_universe_branching(graph: KuzuGraphEngine, engine: MultiverseEngine) -> None:
    parent = engine.start_session("univ-parent", "Parent")
    graph.upsert_decision(
        "dec-parent", "univ-parent", "adopt kuzu", "columnar scans", "COMMITTED", 0.9
    )

    child = parent.fork("univ-child", "Child")
    check(child.parent_universe_id == "univ-parent", "the child must record its parent")
    check(child.is_descendant_of("univ-parent"), "the child descends from the parent")
    check(
        not parent.is_descendant_of("univ-child"),
        "the parent does not descend from its child",
    )
    check(
        not parent.is_descendant_of("univ-parent"),
        "a universe is not a descendant of itself",
    )

    child_decisions = graph.fetch_decisions("univ-child")
    check(len(child_decisions) == 1, "the child must inherit the historical decisions")
    check(
        child_decisions[0]["summary"] == "adopt kuzu",
        "the inherited decision must keep its content",
    )
    check(
        child_decisions[0]["id"] != "dec-parent",
        "the inherited decision must be scoped to the child",
    )

    # Mutations after the fork stay inside the child.
    graph.upsert_decision(
        "dec-child", "univ-child", "explore alternative", "fork experiment", "PROPOSED", 0.4
    )
    parent_decisions = graph.fetch_decisions("univ-parent")
    check(
        all(decision["id"] != "dec-child" for decision in parent_decisions),
        "post-fork mutations must not leak into the parent",
    )

    snapshot = child.export_snapshot()
    check(snapshot["universe_id"] == "univ-child", "the snapshot identifies the universe")
    check(snapshot["parent_universe_id"] == "univ-parent", "the snapshot records the lineage")
    check(len(snapshot["decisions"]) >= 1, "the snapshot carries the decisions")


def test_fork_twice_into_the_same_child_is_idempotent(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """A retried fork must not duplicate the inherited decisions.

    The snapshot ids are ``{child}~{origin}``, so re-forking into the same
    child reuses primary keys. KùzuDB never reclaims a deleted key from its
    on-disk index, so touching an existing key again is what made the graph
    unopenable after a crash; the second fork must leave the rows untouched.
    """
    parent = engine.start_session("univ-retry-parent", "Parent")
    graph.upsert_decision(
        "dec-retry", "univ-retry-parent", "keep the snapshot", "idempotent copy", "COMMITTED", 0.7
    )

    first = parent.fork("univ-retry-child", "Child")
    first_ids = [decision["id"] for decision in graph.fetch_decisions("univ-retry-child")]
    second = parent.fork("univ-retry-child", "Child")
    second_ids = [decision["id"] for decision in graph.fetch_decisions("univ-retry-child")]

    check(len(first_ids) == 1, "the first fork inherits the parent decision")
    check(
        second_ids == first_ids,
        f"the retried fork must not duplicate the snapshot, got {second_ids!r}",
    )
    check(
        [decision["id"] for decision in second.export_snapshot()["decisions"]]
        == [decision["id"] for decision in first.export_snapshot()["decisions"]],
        "the retried snapshot reports the same child-scoped ids",
    )
    check(
        first_ids[0].startswith("univ-retry-child~"),
        "the snapshot id stays child-scoped",
    )


def test_multiverse_deterministic_reasoning_audit(
    graph: KuzuGraphEngine,
    engine: MultiverseEngine,
) -> None:
    """MultiverseEngine.audit_invariants catches dead-end adoptions and mutates Kùzu at 0 tokens."""
    engine.start_session("univ-audit", "Audit Session")
    graph.upsert_concept("c_bad_algo", "Flawed Algorithm", "math", STATE_FAILED_DEAD_END, 2.0)
    graph.upsert_decision(
        "dec_adopted_bad",
        "univ-audit",
        "Adopt Flawed Algorithm",
        "Initial proposal",
        "COMMITTED",
        0.9,
    )
    graph.link_activates("Decision", "dec_adopted_bad", "c_bad_algo")

    inferences = engine.audit_invariants(universe_id="univ-audit")
    check(len(inferences) == 1, "expected 1 rule violation detected")
    check(inferences[0].rule_name == "DeadEndDecisionConflict", "expected dead-end conflict rule")

    decisions = graph.fetch_decisions("univ-audit")
    matching = [d for d in decisions if d["id"] == "dec_adopted_bad"]
    check(len(matching) == 1, "expected decision present")
    check(matching[0]["state"] == "REJECTED", "expected decision state mutated to REJECTED")
    check("[RULE ENFORCED]" in matching[0]["summary"], "expected summary tag")


def _run_checks(checks: "list[Callable[[], None]]") -> None:
    """Run the checks, collecting the failures for the script-mode summary."""
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(str(error))


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="synap_phase4_tests_")
    graph = KuzuGraphEngine(os.path.join(workdir, "graph"), buffer_pool_gb=1, num_threads=4)
    wal = EpisodicWAL(os.path.join(workdir, "wal.duckdb"))
    vector_index = VectorIndex(dimensions=16, capacity=1_000)
    engine = MultiverseEngine(graph, vector_index)
    try:
        _run_checks(
            [
                lambda: test_universe_isolation(graph, wal, engine),
                lambda: test_canonical_bridging(engine),
                lambda: test_dead_end_transfer(graph, wal, engine),
                lambda: test_dead_end_topological_bridging(graph, engine),
                lambda: test_zero_penalty_dead_end_stays_informational(graph, engine),
                lambda: test_action_dead_end_needs_grounded_intent(graph, engine),
                lambda: test_conflict_arbitration(graph, engine),
                lambda: test_universe_branching(graph, engine),
                lambda: test_fork_twice_into_the_same_child_is_idempotent(graph, engine),
                lambda: test_multiverse_deterministic_reasoning_audit(graph, engine),
                lambda: test_contradicting_universes_reconcile_into_a_superseding_state(
                    graph, engine
                ),
                test_environment_fingerprint_is_deterministic,
                test_dead_end_classification_defaults_and_override,
                lambda: test_stale_environmental_dead_end_reduces_penalty(
                    graph, engine
                ),
                lambda: test_durable_dead_end_keeps_full_weight(graph, engine),
                lambda: test_bounded_revalidation_protects_durable_dead_ends(
                    graph, engine
                ),
                lambda: test_evicted_turns_are_mined_from_the_episodic_wal(wal),
                lambda: test_the_wal_and_the_buffer_are_deduplicated_by_turn_identity(
                    wal
                ),
            ]
        )
    finally:
        wal.close()
        graph.close()
        shutil.rmtree(workdir, ignore_errors=True)

    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all phase 4 multiverse checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
