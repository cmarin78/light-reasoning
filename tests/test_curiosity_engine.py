#!/usr/bin/env python3
"""Tests for the Epistemic Curiosity Engine."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from reasoning.curiosity_engine import CuriosityEngine
from storage.kuzu_graph import (
    STATE_CURIOUS_PENDING,
    STATE_CURIOUS_RESOLVED,
    STATE_VALIDATED,
    KuzuGraphEngine,
)
from storage.procedural_memory import ProceduralMemoryEngine


def _worker_response(content: str) -> Any:
    """Build the urlopen context-manager mock for a chat-completions reply."""
    response = MagicMock()
    payload = {"choices": [{"message": {"content": content}}]}
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    return response


@pytest.fixture
def temp_graph_dir() -> Generator[str, None, None]:
    tmp = tempfile.mkdtemp(prefix="synap_curiosity_test_")
    db_path = os.path.join(tmp, "kuzu_test")
    yield db_path
    shutil.rmtree(tmp, ignore_errors=True)


def test_kuzu_curiosity_cue_crud(temp_graph_dir: str) -> None:
    """KùzuDB stores, fetches, resolves and links CuriosityCue nodes."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)

    # 1. Upsert
    graph.upsert_curiosity_cue(
        cue_id="cue_test_1",
        topic="Sincronización PCIe CPU-GPU",
        domain="concurrency",
        rationale="Falta información de primitivas de hardware",
        priority=0.85,
        state=STATE_CURIOUS_PENDING,
        source_universe="univ-test",
    )

    # 2. Get
    cue = graph.get_curiosity_cue("cue_test_1")
    assert cue is not None
    assert cue["topic"] == "Sincronización PCIe CPU-GPU"
    assert cue["priority"] == 0.85
    assert cue["state"] == STATE_CURIOUS_PENDING

    # 3. Fetch pending
    pending = graph.fetch_curiosity_cues(state=STATE_CURIOUS_PENDING)
    assert len(pending) == 1
    assert pending[0]["id"] == "cue_test_1"

    # 4. Upsert Concept and Link
    graph.upsert_concept("c_ring_buf", "LockFreeRingBuffer", "concurrency", STATE_VALIDATED)
    graph.link_grounded_by("c_ring_buf", "cue_test_1", relevance=1.0)

    # 5. Resolve
    assert graph.resolve_curiosity_cue("cue_test_1", state=STATE_CURIOUS_RESOLVED) is True
    updated = graph.get_curiosity_cue("cue_test_1")
    assert updated is not None
    assert updated["state"] == STATE_CURIOUS_RESOLVED
    assert updated["resolved_at"] > 0

    graph.close()


def test_harvest_cues_from_turns(temp_graph_dir: str) -> None:
    """The curiosity engine harvests gaps and technical doubts from conversation turns."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    engine = CuriosityEngine(graph=graph)

    turns = [
        {"role": "USER", "content": "Hola, ¿cómo estás?"},
        {
            "role": "USER",
            "content": "¿Cómo resolverías una condición de carrera en memoria compartida entre workers de CPU y GPU?",
        },
        {
            "role": "ASSISTANT",
            "content": "Me parece que tal vez una librería como folly::ConcurrentQueue podría servir.",
        },
    ]

    cues = engine.harvest_cues_from_turns(turns, universe_id="univ-test")
    assert len(cues) >= 1
    topics = [c["topic"].lower() for c in cues]
    assert any("gpu" in t or "condición de carrera" in t or "folly" in t for t in topics)

    # Re-harvesting does not duplicate existing cues
    cues_repeat = engine.harvest_cues_from_turns(turns, universe_id="univ-test")
    assert len(cues_repeat) == 0

    graph.close()


def test_curiosity_exploration_cycle(temp_graph_dir: str) -> None:
    """An autonomous exploration cycle queries web search, distills via CPU pool, and saves to graph."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    procedural = ProceduralMemoryEngine(graph, embedder=None)
    engine = CuriosityEngine(graph=graph, procedural=procedural)

    graph.upsert_curiosity_cue(
        cue_id="cue_gpu_race",
        topic="Sincronización PCIe CUDA thread_scope_system",
        domain="concurrency",
        priority=0.9,
    )

    mock_search_results = {
        "status": "success",
        "results": [
            {
                "title": "CUDA Atomic Operations Documentation",
                "snippet": "cuda::atomic with cuda::thread_scope_system enables memory synchronization across CPU and GPU.",
                "url": "https://docs.nvidia.com/cuda/atomic",
            }
        ],
    }

    mock_llm_json = {
        "concept": {
            "name": "SystemScopeAtomics",
            "domain": "concurrency",
            "definition": "Atomics coherentes a nivel de bus PCIe entre CPU y GPU.",
        },
        "heuristic": {
            "trigger": "cuando se comparte memoria entre CPU y GPU",
            "action": "usar cuda::atomic con thread_scope_system",
            "avoid": "asumir que atomicAdd clasico sincroniza con la CPU",
            "lesson": "thread_scope_system emite instrucciones atomicas de bus PCIe coherentes con la CPU.",
            "confidence": 0.9,
        },
    }

    def fake_post(req: Any, timeout: float = 20.0) -> Any:
        mock_response = MagicMock()
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(mock_llm_json),
                    }
                }
            ]
        }
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        return mock_response

    with patch("reasoning.curiosity_engine.web_search", return_value=mock_search_results), \
         patch("urllib.request.urlopen", side_effect=fake_post):
        report = engine.explore_cue("cue_gpu_race")

    assert report.success is True
    assert report.concept_id is not None
    assert report.heuristic_id is not None
    assert "https://docs.nvidia.com/cuda/atomic" in report.sources

    # Verify cue is resolved
    cue = graph.get_curiosity_cue("cue_gpu_race")
    assert cue is not None
    assert cue["state"] == STATE_CURIOUS_RESOLVED

    # Verify concept exists
    concept = graph.get_concept(report.concept_id)
    assert concept is not None
    assert concept["name"] == "SystemScopeAtomics"

    # Verify heuristic was stored
    heuristic = graph.get_procedural_heuristic(report.heuristic_id)
    assert heuristic is not None
    assert "thread_scope_system" in heuristic["action"]

    graph.close()


def test_explore_cue_without_grounding_writes_no_validated_concept(temp_graph_dir: str) -> None:
    """Empty web search plus a failed worker must not poison memory nor resolve the cue."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    procedural = ProceduralMemoryEngine(graph, embedder=None)
    engine = CuriosityEngine(graph=graph, procedural=procedural)
    graph.upsert_curiosity_cue(
        cue_id="cue_ungrounded",
        topic="Tema sin evidencia externa",
        domain="system",
        priority=0.5,
    )

    empty_search = {"status": "success", "results": []}
    with patch("reasoning.curiosity_engine.web_search", return_value=empty_search), \
         patch("urllib.request.urlopen", side_effect=OSError("worker unavailable")):
        report = engine.explore_cue("cue_ungrounded")

    assert report.success is False
    assert report.concept_id is None
    assert report.heuristic_id is None
    assert report.error
    # Neither declarative nor procedural memory receives self-generated text.
    assert graph.fetch_concepts(limit=10) == []
    assert graph.fetch_procedural_heuristics() == []

    cue = graph.get_curiosity_cue("cue_ungrounded")
    assert cue is not None
    # Pending, not resolved and not stuck in EXPLORING, so a later cycle retries.
    assert cue["state"] == STATE_CURIOUS_PENDING
    assert cue["resolved_at"] == 0

    graph.close()


def test_explore_cue_with_ungrounded_worker_output_writes_nothing(temp_graph_dir: str) -> None:
    """A worker reply without a grounded concept must not persist nor resolve."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    procedural = ProceduralMemoryEngine(graph, embedder=None)
    engine = CuriosityEngine(graph=graph, procedural=procedural)
    graph.upsert_curiosity_cue(
        cue_id="cue_partial",
        topic="Tema parcialmente sintetizado",
        domain="system",
        priority=0.6,
    )

    ungrounded = {
        "concept": {},
        "heuristic": {
            "trigger": "cuando algo pasa",
            "action": "hacer algo especulativo",
            "avoid": "nada",
            "lesson": "lección sin evidencia",
            "confidence": 0.9,
        },
    }
    empty_search = {"status": "success", "results": []}
    with patch("reasoning.curiosity_engine.web_search", return_value=empty_search), \
         patch("urllib.request.urlopen", return_value=_worker_response(json.dumps(ungrounded))):
        report = engine.explore_cue("cue_partial")

    assert report.success is False
    assert report.concept_id is None
    assert report.heuristic_id is None
    assert graph.fetch_concepts(limit=10) == []
    assert graph.fetch_procedural_heuristics() == []

    cue = graph.get_curiosity_cue("cue_partial")
    assert cue is not None
    assert cue["state"] == STATE_CURIOUS_PENDING
    assert cue["resolved_at"] == 0

    graph.close()


def test_explore_cue_with_search_evidence_and_worker_failure_reports_failure(temp_graph_dir: str) -> None:
    """Search evidence alone is not knowledge: a failed synthesis neither validates nor succeeds."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    procedural = ProceduralMemoryEngine(graph, embedder=None)
    engine = CuriosityEngine(graph=graph, procedural=procedural)
    graph.upsert_curiosity_cue(
        cue_id="cue_evidence",
        topic="Tema con evidencia",
        domain="system",
        priority=0.7,
    )

    search_results = {
        "status": "success",
        "results": [
            {
                "title": "Documentación",
                "snippet": "Evidencia técnica útil para destilar.",
                "url": "https://example.test/doc",
            }
        ],
    }
    with patch("reasoning.curiosity_engine.web_search", return_value=search_results), \
         patch("urllib.request.urlopen", side_effect=OSError("worker unavailable")):
        report = engine.explore_cue("cue_evidence")

    assert report.success is False
    assert report.concept_id is None
    assert report.heuristic_id is None
    assert report.error
    # The useful partial output (where the evidence came from) is preserved.
    assert report.sources == ["https://example.test/doc"]
    assert graph.fetch_concepts(limit=10) == []
    assert graph.fetch_procedural_heuristics() == []
    cue = graph.get_curiosity_cue("cue_evidence")
    assert cue is not None
    assert cue["state"] == STATE_CURIOUS_PENDING
    assert cue["resolved_at"] == 0

    graph.close()


def test_explore_cue_with_evidence_but_no_persistable_synthesis_reports_failure(temp_graph_dir: str) -> None:
    """A synthesis that yields neither a concept nor a heuristic is not a success."""
    graph = KuzuGraphEngine(temp_graph_dir, buffer_pool_gb=1, num_threads=2)
    procedural = ProceduralMemoryEngine(graph, embedder=None)
    engine = CuriosityEngine(graph=graph, procedural=procedural)
    graph.upsert_curiosity_cue(
        cue_id="cue_no_persist",
        topic="Tema sin síntesis persistible",
        domain="system",
        priority=0.6,
    )

    unstorable = {
        "concept": {},
        "heuristic": {"trigger": "cuando algo pasa", "confidence": 0.9},
    }
    search_results = {
        "status": "success",
        "results": [
            {
                "title": "Documentación",
                "snippet": "Evidencia técnica útil para destilar.",
                "url": "https://example.test/doc",
            }
        ],
    }
    with patch("reasoning.curiosity_engine.web_search", return_value=search_results), \
         patch("urllib.request.urlopen", return_value=_worker_response(json.dumps(unstorable))):
        report = engine.explore_cue("cue_no_persist")

    assert report.success is False
    assert report.concept_id is None
    assert report.heuristic_id is None
    assert report.error
    assert graph.fetch_concepts(limit=10) == []
    assert graph.fetch_procedural_heuristics() == []
    cue = graph.get_curiosity_cue("cue_no_persist")
    assert cue is not None
    assert cue["state"] == STATE_CURIOUS_PENDING
    assert cue["resolved_at"] == 0

    graph.close()
