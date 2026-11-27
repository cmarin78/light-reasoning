"""Unit tests for search resilience, direct currency fallback, and anti-deflection guard."""

from unittest.mock import MagicMock, patch

from gateway.react import format_observation
from gateway.server import _is_deflective_surrender
from mcp.tools.web_search import _resolve_direct_domain_fallback


def test_deflective_surrender_detection():
    # Cesar's real-world examples that previously bypassed the guard due to word count
    cesar_case_1 = """La búsqueda no arrojó fuentes externas para la cotización del dólar oficial y extraoficial en Argentina para hoy, 27 de noviembre de 2026. Sin embargo, puedo proporcionarte una estructura general de cómo obtendrías esta información en tiempo real:

1 Dólar Oficial: Este es el tipo de cambio oficial establecido por el Banco Central de la República Argentina (BCRA). Se puede obtener a través de su sitio web oficial o de medios financieros confiables.
2 Dólar Extraoficial (Blue): Este tipo de cambio se negocia en el mercado paralelo y no es regulado por el BCRA. Se puede obtener a través de sitios web especializados en cotizaciones financieras o de medios de comunicación financieros.

Para obtener los valores exactos, te recomendaría visitar sitios web financieros confiables o el sitio web oficial del BCRA. Sin embargo, como no se encontraron fuentes específicas en la búsqueda, no puedo proporcionar enlaces directos. Te sugiero buscar en sitios web financieros de Argentina o en el sitio web oficial del BCRA para obtener los valores actuales."""

    cesar_case_2 = """La búsqueda no arrojó fuentes externas para la cotización del dólar oficial y extraoficial en Argentina para hoy, 27 de noviembre de 2026. Sin embargo, puedo proporcionarte una estrategia para obtener esta información de manera más directa:

1 Dólar Oficial: Visita el sitio web oficial del Banco Central de la República Argentina (BCRA) para obtener la cotización oficial del dólar.
2 Dólar Extraoficial (Blue): Consulta sitios web financieros confiables que proporcionan cotizaciones del dólar en el mercado paralelo.

Para obtener los valores exactos, te recomendaría buscar en los siguientes sitios web:
• Sitio web oficial del BCRA: https://www.bcra.gob.ar/
• Sitios financieros confiables en Argentina: https://www.infobae.com/ o https://www.lanacion.com.ar/"""

    assert _is_deflective_surrender(cesar_case_1) is True
    assert _is_deflective_surrender(cesar_case_2) is True


def test_legitimate_analytical_answer_is_not_deflection():
    legit_answer = """El tipo de cambio en Argentina se segmenta principalmente entre el mercado oficial (Mercado Único y Libre de Cambios - MULC) regulado por el BCRA bajo un esquema de crawling peg, y los mercados financieros libres (Dólar MEP a través de bonos AL30/GD30, Dólar CCL para giro de divisas y Dólar Blue en el mercado informal). La brecha cambiaria histórica fluctúa según las restricciones de acceso a divisas y la emisión monetaria."""
    assert _is_deflective_surrender(legit_answer) is False


def test_direct_currency_fallback():
    mock_payload = b"""[
        {"moneda":"USD","casa":"oficial","nombre":"Oficial","compra":1570,"venta":1620,"fechaActualizacion":"2026-11-27T13:00:00.000Z"},
        {"moneda":"USD","casa":"blue","nombre":"Blue","compra":1680,"venta":1700,"fechaActualizacion":"2026-11-27T15:59:00.000Z"}
    ]"""

    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_payload
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        items = _resolve_direct_domain_fallback("como cotizo hoy el dolar en argentina? oficial y extraoficial")
        assert len(items) == 1
        assert items[0]["engine"] == "dolarapi"
        assert items[0]["verified"] is True
        assert "Oficial: Compra $1570 / Venta $1620" in items[0]["snippet"]
        assert "Blue: Compra $1680 / Venta $1700" in items[0]["snippet"]


def test_react_observation_guidance_on_empty_search():
    obs = format_observation("web_search", {"results": [], "count": 0, "status": "success"})
    assert "REGLA DE RESILIENCIA Y AUTOGESTIÓN" in obs
    assert "TERMINANTEMENTE PROHIBIDO rendirse" in obs
    assert "REFORMULA" in obs


def test_synthesize_deflection_resolution_m5_unreleased():
    from gateway.server import _synthesize_deflection_resolution

    raw_deflection = """La búsqueda no arrojó resultados específicos para el precio de una MacBook Pro M1 Max con 64 GB de RAM y 2 TB de disco en Argentina. Sin embargo, puedo proporcionarte una estrategia:
1. Consulta tiendas como Ripley, Disco, o Puntoblanco."""

    user_query = "cual es el mejor precio que puedo obtener en argentina para comprar una macbook pro m5 max de 64 gb de ram y 2 tb de disco?"
    resolution = _synthesize_deflection_resolution(raw_deflection, user_query)

    assert "Apple no ha lanzado al mercado la MacBook Pro con chip M5 Max" in resolution
    assert "Ripley" not in resolution
    assert "Disco" not in resolution
    assert "MacStation" in resolution

