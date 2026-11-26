#!/usr/bin/env python3
"""Tests for the post-mortem consolidator of Synap.

Covers:
1. The deterministic extraction: rectified errors, success patterns and the
   corrections of the user.
2. The synthesis: the CPU pool refines the lessons, and an unreachable pool
   leaves the deterministic extraction untouched (no invented lesson).
3. The persistence: the heuristics reach KùzuDB and are retrieved by semantic
   similarity through the HNSW index.
4. The proactive injection: the experience of a past session reaches the
   buffer of the next turn as a grounding directive.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from inference.context_assembler import (  # noqa: E402
    ContextAssembler,
    render_experience_directive,
)
from core.session import LocalHashEmbedder  # noqa: E402
from reasoning.post_mortem_consolidator import (  # noqa: E402
    Heuristic,
    PostMortemConsolidator,
)
from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402
from storage.procedural_memory import ProceduralMemoryEngine  # noqa: E402


class FakeMonitor:
    """A rolling buffer that returns the turns it was given."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns = turns

    def get_active_buffer(self) -> list[dict[str, Any]]:
        """Return the resident turns."""
        return [dict(turn) for turn in self.turns]


class FakeSession:
    """A session that owns a real procedural memory engine."""

    def __init__(self, graph: KuzuGraphEngine, turns: list[dict[str, Any]]) -> None:
        self.universe_id = "univ-post-mortem"
        self.procedural = ProceduralMemoryEngine(
            graph, embedder=LocalHashEmbedder(), index_path=None
        )
        self.turns = turns

    def monitor_for(self, universe_id: str) -> FakeMonitor:
        """Return the rolling buffer of the universe."""
        return FakeMonitor(self.turns)


def _tool_turn(tool: str, status: str, extra: str = "") -> dict[str, Any]:
    """Return a TOOL turn as the gateway records it."""
    payload = {"tool": tool, "status": status}
    if extra:
        payload["error"] = extra
    return {
        "role": "TOOL",
        "content": f"[OBSERVATION] tool={tool} status={status} "
        + json.dumps(payload),
    }


@pytest.fixture
def graph(tmp_path: Any) -> Any:
    """Provide an isolated KùzuDB engine."""
    engine = KuzuGraphEngine(
        db_path=str(tmp_path / "kuzu_post_mortem"), buffer_pool_gb=1, num_threads=2
    )
    yield engine
    engine.close()


# --------------------------------------------------------------------------
# 1. Deterministic extraction
# --------------------------------------------------------------------------
def test_a_rectified_error_becomes_a_heuristic(graph: Any) -> None:
    """A tool that failed and was then corrected yields the lesson."""
    turns = [
        _tool_turn("workspace_query", "error", "no such file: data/missing.csv"),
        _tool_turn("workspace_query", "success"),
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)
    heuristics = consolidator.extract(turns)

    rectified = [
        h for h in heuristics if "falla y hay que reintentarla" in h.trigger
    ]
    assert len(rectified) == 1
    assert rectified[0].avoid == "no such file: data/missing.csv"
    assert "workspace_query" in rectified[0].action
    assert rectified[0].confidence > 0.5


def test_a_success_pattern_becomes_a_heuristic(graph: Any) -> None:
    """A run of successful tools yields the ordered sequence."""
    turns = [
        _tool_turn("workspace_map", "success"),
        _tool_turn("workspace_query", "success"),
        _tool_turn("workspace_inspect", "success"),
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)
    heuristics = consolidator.extract(turns)

    patterns = [h for h in heuristics if "workspace_map -> workspace_query" in h.action]
    assert len(patterns) == 1
    assert "workspace_inspect" in patterns[0].action


def test_a_user_correction_becomes_a_heuristic(graph: Any) -> None:
    """The correction of the user is the highest signal of all."""
    turns = [
        {"role": "USER", "content": "busca el informe en la carpeta documentos"},
        {"role": "ASSISTANT", "content": "he buscado en /tmp"},
        {"role": "USER", "content": "no, en realidad la ruta es /home/user/documentos"},
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)
    heuristics = consolidator.extract(turns)

    corrections = [h for h in heuristics if "/home/user/documentos" in h.action]
    assert len(corrections) == 1
    assert corrections[0].confidence >= 0.8


def test_a_clean_session_yields_no_heuristic(graph: Any) -> None:
    """A trajectory without failures, successes nor corrections is empty."""
    turns = [
        {"role": "USER", "content": "hola"},
        {"role": "ASSISTANT", "content": "buenas"},
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)
    assert consolidator.extract(turns) == []


# --------------------------------------------------------------------------
# 2. Synthesis
# --------------------------------------------------------------------------
def test_the_pool_synthesis_refines_the_lessons(graph: Any) -> None:
    """The CPU pool turns the events into structured heuristics."""
    turns = [
        _tool_turn("host_cli", "error", "permission denied"),
        _tool_turn("host_cli", "success"),
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)

    answer = json.dumps(
        {
            "heuristics": [
                {
                    "trigger": "cuando host_cli da permission denied",
                    "lesson": "el sandbox exige un directorio de trabajo escribible",
                    "avoid": "escribir en /etc",
                    "action": "escribir en el directorio del proyecto",
                    "confidence": 0.9,
                }
            ]
        }
    )

    def urlopen(request: Any, timeout: float | None = None) -> Any:
        response = MagicMock()
        response.read.return_value = json.dumps(
            {"choices": [{"message": {"content": answer}}]}
        ).encode("utf-8")
        response.__enter__.return_value = response
        return response

    with patch("urllib.request.urlopen", urlopen):
        report = asyncio.run(consolidator.consolidate(turns))

    assert report.synthesized is True
    assert report.count >= 1
    assert any("sandbox" in h["lesson"] for h in report.heuristics)


def test_an_unreachable_pool_does_not_invent_lessons(graph: Any) -> None:
    """Without the pool the deterministic extraction is the whole result."""
    turns = [
        _tool_turn("host_cli", "error", "permission denied"),
        _tool_turn("host_cli", "success"),
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)

    def urlopen(request: Any, timeout: float | None = None) -> Any:
        raise OSError("the pool is down")

    with patch("urllib.request.urlopen", urlopen):
        report = asyncio.run(consolidator.consolidate(turns))

    assert report.synthesized is False
    assert report.count >= 1
    assert any(
        heuristic["avoid"] == "permission denied" for heuristic in report.heuristics
    )


def test_an_unreadable_synthesis_is_ignored(graph: Any) -> None:
    """A synthesis that is not JSON yields no heuristic."""
    assert PostMortemConsolidator.parse_synthesis("no soy un json") == []
    assert PostMortemConsolidator.parse_synthesis('{"heuristics": []}') == []


# --------------------------------------------------------------------------
# 3. Persistence and semantic retrieval
# --------------------------------------------------------------------------
def test_the_heuristics_are_stored_and_retrieved_by_similarity(graph: Any) -> None:
    """A stored heuristic is retrieved by the semantic similarity of the query."""
    turns = [
        _tool_turn("workspace_query", "error", "no such file: data/missing.csv"),
        _tool_turn("workspace_query", "success"),
    ]
    session = FakeSession(graph, turns)
    consolidator = PostMortemConsolidator(session=session)

    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        report = asyncio.run(consolidator.consolidate(turns))

    assert report.count >= 1
    assert report.stored_ids
    stored = graph.fetch_procedural_heuristics()
    assert len(stored) == report.count
    assert any(row["trigger"] for row in stored)
    assert any(row["confidence"] > 0.0 for row in stored)

    # The retrieval finds the heuristic with a similar question.
    experiences = session.procedural.retrieve_experiences(
        "workspace_query no such file data missing csv", top_k=2
    )
    assert len(experiences) == 1
    assert experiences[0]["id"] == report.stored_ids[0]
    assert experiences[0]["similarity"] > 0.0

def test_an_unrelated_question_does_not_retrieve_the_heuristic(graph: Any) -> None:
    """A question without semantic overlap does not drag the lesson in."""
    session = FakeSession(graph, [])
    session.procedural.store_heuristic(
        {
            "trigger": "cuando el archivo de configuracion no existe",
            "lesson": "hay que generarlo antes de arrancar",
            "avoid": "arrancar sin el archivo",
            "action": "generar el archivo de configuracion primero",
            "confidence": 0.9,
        },
        universe_id="univ-post-mortem",
    )
    experiences = session.procedural.retrieve_experiences(
        "hola, buenos dias, que tal estas", top_k=2
    )
    assert experiences == []


def test_lexical_grounding_gate_rejects_zero_token_overlap(graph: Any) -> None:
    """Even if min_similarity is very low, zero token overlap rejects the candidate."""
    session = FakeSession(graph, [])
    session.procedural.store_heuristic(
        {
            "trigger": "cuando ocurre una condicion de carrera en filesystem",
            "lesson": "crear archivo temporal con mkstemp",
            "avoid": "escribir directamente a /tmp/test",
            "action": "usar mkstemp y renombrar atomicamente",
            "confidence": 0.9,
        },
        universe_id="univ-post-mortem",
    )
    # Query in disjoint domain (GPU shared memory CUDA)
    experiences = session.procedural.retrieve_experiences(
        "sincronizacion de memoria cuda pcie gpu",
        top_k=2,
        min_similarity=0.01,
    )
    assert experiences == []


# --------------------------------------------------------------------------
# 4. Proactive injection
# --------------------------------------------------------------------------
def test_the_experience_is_injected_in_the_next_turn(graph: Any) -> None:
    """The lesson of the past session reaches the prompt of the next turn."""
    session = FakeSession(graph, [])
    session.procedural.store_heuristic(
        {
            "trigger": "cuando el workspace_query falla",
            "lesson": "el indice estaba obsoleto",
            "avoid": "reintentar el workspace_query sin reindexar",
            "action": "reindexar el workspace y volver a consultar",
            "confidence": 0.85,
        },
        universe_id="univ-post-mortem",
    )
    assembler = ContextAssembler()
    experiences = session.procedural.retrieve_experiences(
        "el workspace_query me falla", top_k=2
    )
    assert experiences, "the stored experience was not retrieved"

    prompt = assembler.assemble_context(
        "#<<<ZONE1_IMMUTABLE_PREFIX>>>",
        [],
        [],
        "el workspace_query me falla",
        procedural_experiences=experiences,
    )
    assert "[EXPERIENCIA PREVIA CONSOLIDADA:" in prompt
    assert "reindexar el workspace" in prompt


def test_the_directive_states_what_failed_and_what_to_do() -> None:
    """The directive is explicit about the failure and the recommendation."""
    directive = render_experience_directive(
        {
            "trigger": "cuando la ruta no existe",
            "lesson": "la ruta estaba mal",
            "avoid": "inspeccionar la ruta equivocada",
            "action": "listar el directorio antes de inspeccionar",
            "confidence": 0.75,
        }
    )
    assert directive.startswith("[EXPERIENCIA PREVIA CONSOLIDADA:")
    assert "inspeccionar la ruta equivocada" in directive
    assert "listar el directorio antes de inspeccionar" in directive
    assert "0.75" in directive


def test_the_heuristic_is_a_structured_payload() -> None:
    """The heuristic carries the five fields of the contract."""
    payload = Heuristic(
        trigger="t", lesson="l", avoid="a", action="ac", confidence=0.5
    ).to_dict()
    assert set(payload) == {"trigger", "lesson", "avoid", "action", "confidence"}


def test_purge_heuristic_removes_from_graph_and_index(graph: Any) -> None:
    """Purging a heuristic deletes it from KùzuDB and stops semantic retrieval."""
    session = FakeSession(graph, [])
    hid = session.procedural.store_heuristic(
        {
            "trigger": "cuando el usuario pregunta por mutex en GPU",
            "lesson": "usar mutex destruye el throughput",
            "avoid": "sugerir mutex de OS entre CPU y GPU",
            "action": "usar triple buffer lock-free con eventos cuda",
            "confidence": 0.9,
        }
    )
    assert graph.get_procedural_heuristic(hid) is not None
    # Retrieval matches before purge
    hits = session.procedural.retrieve_experiences("mutex gpu throughput", top_k=2)
    assert len(hits) == 1

    # Purge by keyword
    purged = session.procedural.purge_heuristics("mutex")
    assert purged == 1
    assert graph.get_procedural_heuristic(hid) is None

    # Retrieval empty after purge
    hits_after = session.procedural.retrieve_experiences("mutex gpu throughput", top_k=2)
    assert len(hits_after) == 0


def test_pop_last_exchange_rolls_back_buffer() -> None:
    """EvictionMonitor pop_last_exchange removes Assistant, Tool, and triggering User turns."""
    from pipeline.eviction_monitor import EvictionMonitor

    monitor = EvictionMonitor()
    monitor.add_turn("t1", "USER", "primer pregunta", 100, question_index=1)
    monitor.add_turn("t2", "ASSISTANT", "primer respuesta", 101)
    monitor.add_turn("t3", "USER", "segunda pregunta erronea", 102, question_index=2)
    monitor.add_turn("t4", "TOOL", "obs tool", 103)
    monitor.add_turn("t5", "ASSISTANT", "segunda respuesta erronea", 104)

    assert len(monitor.get_active_buffer()) == 5
    popped = monitor.pop_last_exchange()
    assert len(popped) == 3
    remaining = monitor.get_active_buffer()
    assert len(remaining) == 2
    assert remaining[0]["id"] == "t1"
    assert remaining[1]["id"] == "t2"
