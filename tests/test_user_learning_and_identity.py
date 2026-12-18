"""Unit tests for UserLearningEngine and Self-Model Identity."""

from typing import Any

import pytest
from core.session import SYSTEM_MANIFEST
from reasoning.user_learning import UserLearningEngine
from mcp.tools.web_search import web_search


class _FakeGraph:
    """The identity and procedural surfaces the learning engine reads."""

    def __init__(self) -> None:
        self.identities: dict[str, dict[str, Any]] = {}
        self.heuristics: list[dict[str, Any]] = []

    def get_user_identity(self, user_id: str) -> dict[str, Any] | None:
        return self.identities.get(user_id)

    def upsert_user_identity(
        self, user_id: str, name: str, metadata: dict[str, Any]
    ) -> None:
        self.identities[user_id] = {
            "user_id": user_id,
            "name": name,
            "metadata": metadata,
        }

    def fetch_procedural_heuristics(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.heuristics[:limit]


class _FakeProcedural:
    def __init__(self, graph: _FakeGraph) -> None:
        self.graph = graph

    def store_heuristic(
        self, heuristic: Any, universe_id: str = "", source: str = "post-mortem"
    ) -> str:
        heuristic_id = f"heur:{len(self.graph.heuristics)}"
        self.graph.heuristics.append(
            {**heuristic, "id": heuristic_id, "source": source}
        )
        return heuristic_id


class _FakeSession:
    def __init__(self) -> None:
        self.universe_id = "univ-test"
        self.graph = _FakeGraph()
        self.procedural = _FakeProcedural(self.graph)


def test_system_manifest_self_model_identity() -> None:
    """Verify that SYSTEM_MANIFEST contains explicit Synap identity and anti-deflection directives."""
    assert "Identity & Embodiment: You are SYNAP" in SYSTEM_MANIFEST
    assert "sovereign cognitive system" in SYSTEM_MANIFEST
    assert "run locally on the machine that hosts you" in SYSTEM_MANIFEST
    # The immutable prefix must stay portable: hardware is reported by the
    # status surfaces, never baked into the prompt.
    assert "RTX 4060 Ti" not in SYSTEM_MANIFEST
    assert "Ryzen 9 9950X" not in SYSTEM_MANIFEST
    assert "autonomous dream loop" in SYSTEM_MANIFEST
    assert "Radical Autonomy & Anti-Deflection" in SYSTEM_MANIFEST
    assert "NEVER tell the user to visit an external website" in SYSTEM_MANIFEST


def test_user_learning_extraction() -> None:
    """Test extracting behavioral corrections from natural language user input."""
    engine = UserLearningEngine()

    # 1. No X sino Y pattern
    text1 = "no debes recomendar consulta sino ser autogestivo y buscar en internet la informacion"
    c1 = engine.extract_corrections(text1)
    assert len(c1) == 1
    assert "ser autogestivo" in c1[0].action
    assert "recomendar consulta" in c1[0].avoid

    # 2. Debes ser más X pattern
    text2 = "debes ser mas expeditivo y entender que existe una zona climatica"
    c2 = engine.extract_corrections(text2)
    assert len(c2) == 1
    assert "ser más expeditivo" in c2[0].action

    # 3. Regular query (no correction)
    text3 = "cuanto es 2 + 2?"
    c3 = engine.extract_corrections(text3)
    assert len(c3) == 0


def test_user_correction_is_consolidated_into_procedural_memory() -> None:
    engine = UserLearningEngine()
    session = _FakeSession()

    persisted = engine.process_and_persist(
        "debes ser mas expeditivo", "cesar", "Cesar", session
    )

    assert len(persisted) == 1
    assert session.graph.heuristics[0]["source"] == "user_correction"
    assert "ser más expeditivo" in session.graph.identities["cesar"]["metadata"][
        "directives"
    ][0]


def test_directives_feed_back_from_both_stores() -> None:
    engine = UserLearningEngine()
    session = _FakeSession()
    engine.process_and_persist("debes ser mas expeditivo", "cesar", "Cesar", session)

    prompt = engine.get_user_directives_prompt("cesar", session)
    assert "ser más expeditivo" in prompt

    # Even if the durable identity list is lost, the procedural heuristic
    # still returns the directive to the prompt.
    session.graph.identities["cesar"]["metadata"]["directives"] = []
    prompt = engine.get_user_directives_prompt("cesar", session)
    assert "ser más expeditivo" in prompt


def test_repeated_corrections_consolidate_without_duplicates() -> None:
    engine = UserLearningEngine()
    session = _FakeSession()
    engine.process_and_persist("debes ser mas expeditivo", "cesar", "Cesar", session)
    engine.process_and_persist("debes ser mas expeditivo", "cesar", "Cesar", session)

    directives = engine.consolidate_directives("cesar", session)
    assert len(directives) == len({directive.lower() for directive in directives})


def test_no_directives_yields_an_empty_prompt() -> None:
    engine = UserLearningEngine()
    assert engine.get_user_directives_prompt("nobody", _FakeSession()) == ""

