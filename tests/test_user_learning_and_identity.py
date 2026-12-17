"""Unit tests for UserLearningEngine and Self-Model Identity."""

import pytest
from core.session import SYSTEM_MANIFEST
from reasoning.user_learning import UserLearningEngine
from mcp.tools.web_search import web_search


def test_system_manifest_self_model_identity() -> None:
    """Verify that SYSTEM_MANIFEST contains explicit Synap identity and anti-deflection directives."""
    assert "Identity & Embodiment: You are SYNAP" in SYSTEM_MANIFEST
    assert "sovereign cognitive system" in SYSTEM_MANIFEST
    assert "RTX 4060 Ti" in SYSTEM_MANIFEST
    assert "Ryzen 9 9950X" in SYSTEM_MANIFEST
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

