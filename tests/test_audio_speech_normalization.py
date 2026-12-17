"""Unit tests for AudioEngine speech phonetic normalization."""

import pytest
from sensory.audio_engine import AudioEngine


def test_normalize_for_speech_urls() -> None:
    """Verify that bare URLs and markdown links are converted into natural spoken phrases."""
    norm = AudioEngine.normalize_for_speech

    # Bare SMN URL
    t1 = "El pronóstico se encuentra en https://www.smn.gob.ar/pronostico."
    out1 = norm(t1)
    assert "hache" not in out1
    assert "https" not in out1
    assert "Servicio Meteorológico" in out1

    # Bare Open-Meteo URL
    t2 = "Revisa https://open-meteo.com/v1 para los detalles."
    out2 = norm(t2)
    assert "reporte meteorológico" in out2

    # Markdown link
    t3 = "Accede al [Servicio Meteorológico Nacional](https://www.smn.gob.ar)."
    out3 = norm(t3)
    assert out3 == "Accede al Servicio Meteorológico Nacional."


def test_normalize_for_speech_units_and_bullets() -> None:
    """Verify that temperature, percentages, bullets, and slashes are humanized."""
    norm = AudioEngine.normalize_for_speech

    sample = (
        "Según el reporte para Belgrano, CABA:\n"
        "• Viernes: Mín 19.5°C / Máx 29.5°C (prob. lluvia 0%)\n"
        "• Sábado: Mín 21°C / Máx 31°C (prob. lluvia 10%)"
    )
    res = norm(sample)

    assert "•" not in res
    assert "°C" not in res
    assert "grados" in res
    assert "por ciento" in res
    assert "Caba" in res
    assert "mínima de" in res
    assert "máxima de" in res
    assert "probabilidad de lluvia 0 por ciento" in res


def test_normalize_for_speech_code_blocks() -> None:
    """Verify that code blocks are replaced with natural audio summaries."""
    norm = AudioEngine.normalize_for_speech

    sample = "Aquí está el script:\n```python\nimport os\nprint('hola')\n```\nEso es todo."
    res = norm(sample)
    assert "import os" not in res
    assert "pantalla" in res
