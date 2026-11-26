#!/usr/bin/env python3
"""Test Battery for Reflective Thinking, Epistemic Doubt, and Autonomous Investigation.

Ensures that the Synap cognitive stack:
1. Detects epistemic uncertainty and speculative markers ("me parece que", "creo que").
2. Triggers active investigation (web_search, workspace introspection, sandbox execution)
   instead of asserting unverified knee-jerk intuitions.
3. Does not bias or dogmatize thought artificially, evaluating explicit trade-offs and
   bounds rather than claiming single absolute truths.
4. Refutes hallucinated cross-domain abstractions (e.g., CPU libraries proposed for GPU device code).
5. Ensures long-term procedural memory consolidates only empirically grounded lessons.
"""

from __future__ import annotations

import os
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning.reflective_investigator import (
    DoubtDetector,
    InvestigationPlanner,
    ReflectiveEvaluator,
)
from reasoning.adversarial_critic import AdversarialCritic, CriticVerdict
from reasoning.mcts_planner import (
    BranchLeaf,
    MCTSPlanner,
    ProposedToolCall,
)
from reasoning.post_mortem_consolidator import PostMortemConsolidator
from storage.kuzu_graph import KuzuGraphEngine
from storage.procedural_memory import ProceduralMemoryEngine


# --------------------------------------------------------------------------
# 1. Epistemic Doubt Detection
# --------------------------------------------------------------------------
def test_speculative_phrasing_triggers_epistemic_doubt() -> None:
    """Speculative phrasing ('me parece que', 'creo que') triggers epistemic doubt."""
    detector = DoubtDetector()

    # Knee-jerk unverified answer
    speculative_answer = (
        "Me parece que podrias usar una libreria como folly::ConcurrentQueue o tal vez "
        "creo que un mutex resolveria la condicion de carrera entre CPU y GPU."
    )
    assessment = detector.assess(speculative_answer)

    assert assessment.has_speculative_markers is True
    assert assessment.requires_external_verification is True
    assert "me parece que" in assessment.detected_markers
    assert "creo que" in assessment.detected_markers
    assert assessment.confidence_penalty >= 0.4


def test_grounded_technical_formulation_has_zero_penalty() -> None:
    """Well-grounded technical statements without speculation have zero penalty."""
    detector = DoubtDetector()

    grounded_statement = (
        "En arquitecturas heterogeneas x86-CUDA, la coherencia de cache a traves de PCIe "
        "se establece mediante cuda::atomic con scope cuda::thread_scope_system."
    )
    assessment = detector.assess(grounded_statement)

    assert assessment.has_speculative_markers is False
    assert assessment.confidence_penalty == 0.0
    assert assessment.is_domain_boundary is True  # cuda/pcie boundary is correctly flagged for rigor


# --------------------------------------------------------------------------
# 2. Autonomous External Investigation Planning
# --------------------------------------------------------------------------
def test_investigation_planner_proposes_external_sources_before_asserting() -> None:
    """Technical domain boundaries prompt external research rather than blind assertions."""
    detector = DoubtDetector()
    planner = InvestigationPlanner()

    query = "¿Cómo resolverias una condicion de carrera en memoria compartida entre workers de CPU y GPU?"
    assessment = detector.assess(query)

    assert assessment.is_domain_boundary is True
    assert assessment.requires_external_verification is True

    recommendations = planner.plan_investigation(assessment, query)
    assert len(recommendations) >= 2

    # Verify web_search is prioritized for hardware/API documentation
    tools = [rec.tool_name for rec in recommendations]
    assert "web_search" in tools
    assert "workspace_query" in tools

    web_rec = next(r for r in recommendations if r.tool_name == "web_search")
    assert web_rec.priority >= 0.85
    assert "architecture specification" in web_rec.query_or_target.lower()


# --------------------------------------------------------------------------
# 3. Non-Dogmatic Trade-Off Synthesis
# --------------------------------------------------------------------------
def test_reflective_evaluator_rewards_tradeoffs_and_verifiable_primitives() -> None:
    """A reflective answer that evaluates trade-offs and primitives scores high."""
    evaluator = ReflectiveEvaluator()

    answer_with_tradeoffs = (
        "Para memoria compartida entre CPU y GPU, podemos implementar un ring buffer lock-free "
        "usando cuda::atomic con thread_scope_system. "
        "El trade-off principal es el rendimiento vs latencia: las operaciones atomicas sobre PCIe "
        "tienen una latencia mayor que las atomicas locales en L2, pero a cambio de evitar "
        "sincronizaciones pesadas tipo cudaStreamWaitEvent o bloqueos de CPU, mantenemos "
        "un throughput constante sin degradar el pipeline."
    )

    score = evaluator.evaluate(answer_with_tradeoffs)
    assert score.is_balanced is True
    assert score.presents_tradeoffs is True
    assert score.cites_verifiable_primitives is True
    assert score.avoids_dogmatism is True
    assert score.overall_quality_score >= 0.8


def test_reflective_evaluator_penalizes_dogmatic_claims() -> None:
    """Dogmatic claims ('la unica solucion perfecta', 'sin otra alternativa') are penalized."""
    evaluator = ReflectiveEvaluator()

    dogmatic_answer = (
        "La unica solucion perfecta para esto es usar folly::ConcurrentQueue. "
        "No hay otra alternativa y siempre es mejor que cualquier otra cosa."
    )

    score = evaluator.evaluate(dogmatic_answer)
    assert score.is_balanced is False
    assert score.avoids_dogmatism is False
    assert score.presents_tradeoffs is False
    assert score.overall_quality_score < 0.4


# --------------------------------------------------------------------------
# 4. Adversarial Critic: Rejecting Hallucinated Cross-Domain Abstractions
# --------------------------------------------------------------------------
def test_adversarial_critic_flags_cpu_abstractions_in_gpu_domain() -> None:
    """The critic challenges proposals applying CPU libraries or blocking calls to GPU."""
    critic = AdversarialCritic()

    # Proposal with Folly in GPU
    proposal_folly = (
        "Implementar un worker en GPU usando folly::ConcurrentQueue<int> para "
        "desencolar datos concurrentemente sin bloquear."
    )
    # Mocking CPU pool reply challenging the invalid abstraction
    mock_response = {
        "choices": [
            {
                "message": {
                    "content": (
                        '{"verdict": "CHALLENGE", "risk_score": 0.85, '
                        '"critique": "folly::ConcurrentQueue es una libreria de espacio de usuario de CPU (x86/ARM) '
                        'y no puede compilarse ni ejecutarse en GPU device code.", '
                        '"alternative": "Usar primitivas nativas de CUDA como cuda::atomic o un SPSC lock-free ring buffer."}'
                    )
                }
            }
        ]
    }

    with patch("urllib.request.urlopen") as mock_url:
        mock_cm = MagicMock()
        mock_cm.read.return_value = json_bytes(mock_response)
        mock_cm.__enter__.return_value = mock_cm
        mock_url.return_value = mock_cm

        verdict = critic.review(proposal_folly)

    assert verdict.verdict == "CHALLENGE"
    assert verdict.risk_score >= 0.7
    assert "folly::ConcurrentQueue" in verdict.critique
    assert "CUDA" in (verdict.alternative or "")


# --------------------------------------------------------------------------
# 5. MCTS Leaf Scoring: Valuing Investigative Tool Proposals
# --------------------------------------------------------------------------
def test_mcts_evaluates_investigative_branches_with_valid_tools() -> None:
    """MCTS branches that propose valid research tools for domain queries remain feasible."""
    planner = MCTSPlanner(
        session=MagicMock(),
        tool_schemas={
            "web_search": {"required": ["query"]},
            "workspace_query": {"required": ["query"]},
        },
    )

    # Leaf that proposes external research
    investigative_leaf = BranchLeaf(
        universe_id="univ-branch-investigate",
        name="branch_investigate",
        index=0,
        strategy="DIAGNOSTICO",
        approach="investigar la arquitectura de coherencia de memoria PCIe y atomics de sistema",
        answer="debemos consultar la especificacion de CUDA para memory_order_acquire y thread_scope_system",
        tool_calls=[
            ProposedToolCall(name="web_search", arguments={"query": "cuda thread_scope_system memory consistency"}),
        ],
    )

    score = planner.score_leaf(investigative_leaf, objective="condicion de carrera memoria compartida cpu gpu")
    assert score.tool_feasibility == 1.0
    assert score.total > 0.0
    assert score.cop_out == 0.0


# --------------------------------------------------------------------------
# 6. Epistemic Learning: Rejecting Speculative Procedural Consolidation
# --------------------------------------------------------------------------
def test_epistemic_doubt_discounts_unverified_heuristics(tmp_path: Any) -> None:
    """Procedural heuristics with speculative markers are penalized during consolidation."""
    detector = DoubtDetector()
    graph = KuzuGraphEngine(str(tmp_path / "kuzu"))
    proc_memory = ProceduralMemoryEngine(graph, embedder=None)

    # Speculative heuristic
    speculative_heuristic = {
        "trigger": "cuando hay condicion de carrera cpu gpu",
        "avoid": "bloquear con mutexes pesados",
        "action": "me parece que usar folly concurrentqueue podria servir",
        "lesson": "creo que una libreria externa de colas lo arregla",
        "confidence": 0.8,
    }

    # Evaluate with doubt detector
    assessment = detector.assess(f"{speculative_heuristic['action']} {speculative_heuristic['lesson']}")
    assert assessment.has_speculative_markers is True

    # Adjust confidence by doubt penalty
    penalized_confidence = max(0.0, float(str(speculative_heuristic["confidence"])) - assessment.confidence_penalty)
    speculative_heuristic["confidence"] = penalized_confidence

    hid = proc_memory.store_heuristic(speculative_heuristic, universe_id="univ-test")
    stored = graph.get_procedural_heuristic(hid)

    assert stored is not None
    # Because of the 0.4+ penalty, confidence drops below high-trust threshold
    assert stored["confidence"] < 0.5
    graph.close()


def json_bytes(obj: Any) -> bytes:
    import json
    return json.dumps(obj).encode("utf-8")
