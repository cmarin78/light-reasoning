"""Tests for general Anti-Deflection Guard and Search Observation Guidance."""

from __future__ import annotations

import re
from gateway.react import format_observation
from gateway.guards import _is_deflective_surrender
from core.session import SYSTEM_MANIFEST


def test_is_deflective_surrender_positive_cases() -> None:
    # 1. The exact user failure case
    case1 = (
        "Lamentablemente, no encontré resultados específicos para un análisis geopolítico "
        "reciente de la región sudamericana, principalmente Argentina, en los últimos 10 años. "
        "Sin embargo, puedes visitar sitios web como El Economista o La Nación para obtener "
        "información y análisis sobre eventos geopolíticos recientes en Argentina."
    )
    assert _is_deflective_surrender(case1) is True

    # 2. General case in Spanish (science / tech domain)
    case2 = (
        "No se encontraron resultados para la arquitectura solicitada. "
        "Te recomiendo consultar sitios web como IEEE o arXiv para obtener más información."
    )
    assert _is_deflective_surrender(case2) is True

    # 3. General case in English
    case3 = (
        "No results were found for the query. You can visit external websites or forums "
        "for more information regarding this issue."
    )
    assert _is_deflective_surrender(case3) is True


def test_is_deflective_surrender_negative_on_substantive_responses() -> None:
    # A substantive response that mentions a website or link is NOT a deflection
    substantive = (
        "El análisis geopolítico de Sudamérica en la última década se articula en cuatro ejes centrales:\n"
        "1. Competencia hegemónica entre Estados Unidos y China por infraestructura crítica y litio.\n"
        "2. Ciclos políticos pendulares y acuerdos multilaterales con el FMI.\n"
        "3. Tensión en el Mercosur y demoras en el tratado con la Unión Europea.\n"
        "4. Desarrollo de Vaca Muerta como vector de soberanía energética y exportaciones.\n"
        "Para profundizar en estadísticas comerciales específicas, puedes visitar el portal de INDEC o CEPAL."
    )
    # Long substantive text (> 150 words or structured content without surrender preamble)
    long_substantive = substantive + " " + ("análisis detallado con datos empíricos y series históricas. " * 15)
    assert _is_deflective_surrender(long_substantive) is False


def test_format_observation_injects_guidance_on_empty_search() -> None:
    empty_result = {
        "status": "success",
        "output": "No results found for query 'supercomputing clusters'",
        "results": [],
        "count": 0,
    }
    obs = format_observation("web_search", empty_result)
    assert "[OBSERVATION]" in obs
    assert "_guidance" in obs
    assert "PROHIBIDO rendirse" in obs
    assert "sugerir al usuario visitar" in obs


def test_system_manifest_contains_anti_deflection_and_distillation() -> None:
    assert "Search distillation" in SYSTEM_MANIFEST
    assert "Anti-deflection" in SYSTEM_MANIFEST
    assert "Faceted decomposition" in SYSTEM_MANIFEST
