"""Unit tests for UserLearningEngine, Self-Model Identity, and Weather Fallback."""

import pytest
from core.session import SYSTEM_MANIFEST
from reasoning.user_learning import UserLearningEngine
from mcp.tools.web_search import _resolve_weather_or_direct_fallback, web_search


def test_system_manifest_self_model_identity():
    """Verify that SYSTEM_MANIFEST contains explicit Synap identity and anti-deflection directives."""
    assert "Identity & Embodiment: You are SYNAP" in SYSTEM_MANIFEST
    assert "sovereign cognitive system" in SYSTEM_MANIFEST
    assert "RTX 4060 Ti" in SYSTEM_MANIFEST
    assert "Ryzen 9 9950X" in SYSTEM_MANIFEST
    assert "autonomous dream loop" in SYSTEM_MANIFEST
    assert "Radical Autonomy & Anti-Deflection" in SYSTEM_MANIFEST
    assert "NEVER tell the user to visit an external website" in SYSTEM_MANIFEST


def test_user_learning_extraction():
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


def test_weather_fallback_resolution():
    """Test that weather queries resolve via the direct Open-Meteo fallback."""
    from unittest.mock import MagicMock, patch
    import json

    mock_data = {
        "daily": {
            "time": ["2026-11-27", "2026-11-28"],
            "temperature_2m_max": [29.5, 31.4],
            "temperature_2m_min": [19.5, 21.3],
            "precipitation_probability_max": [0, 0],
        }
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(mock_data).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        items = _resolve_weather_or_direct_fallback("clima caba belgrano buenos aires este fin de semana")
        assert len(items) == 1
        item = items[0]
        assert "Pronóstico Meteorológico" in item["title"]
        assert "open-meteo" in item["engine"]
        assert "https://open-meteo.com" in item["url"]
        assert "Mín" in item["snippet"]
        assert "Máx" in item["snippet"]
    assert "Mín" in item["snippet"]
    assert "Máx" in item["snippet"]
