"""Unit tests for search resilience and anti-deflection guard."""

from gateway.react import format_observation
from gateway.guards import _is_deflective_surrender


def test_deflective_surrender_detection() -> None:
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

    cesar_case_m5 = """Para obtener el mejor precio de una MacBook Pro con chip M5 Max, 64 GB de RAM y 2 TB de disco en Argentina, consulta las siguientes opciones:

• Compumacypc: Ofrece diferentes configuraciones de MacBook Pro, incluyendo modelos con chip M5. Aunque no encuentro específicamente la configuración que buscas, puedes visitar su sitio web para ver las opciones disponibles y contactarlos directamente para obtener un precio personalizado. Compumacypc
• Apple: El sitio oficial de Apple también tiene información sobre las MacBook Pro con chip M5 Max. Puedes visitar la página para ver las especificaciones y contactar a Apple para obtener un precio personalizado. Apple MacBook Pro

Para obtener el mejor precio, te recomendaría contactar directamente a Compumacypc o a Apple para obtener un precio personalizado para la configuración específica que buscas."""

    cesar_case_clima = """Para obtener la temperatura máxima esperada para este fin de semana en Buenos Aires, consulta los siguientes sitios:

• Clima el fin de semana en Buenos Aires: Clima.com
• El tiempo en Buenos Aires el fin de semana: Meteored España

Estos sitios proporcionan pronósticos detallados para el fin de semana, incluyendo la temperatura máxima esperada."""

    assert _is_deflective_surrender(cesar_case_m5) is True
    assert _is_deflective_surrender(cesar_case_clima) is True


def test_legitimate_analytical_answer_is_not_deflection() -> None:
    legit_answer = """El tipo de cambio en Argentina se segmenta principalmente entre el mercado oficial (Mercado Único y Libre de Cambios - MULC) regulado por el BCRA bajo un esquema de crawling peg, y los mercados financieros libres (Dólar MEP a través de bonos AL30/GD30, Dólar CCL para giro de divisas y Dólar Blue en el mercado informal). La brecha cambiaria histórica fluctúa según las restricciones de acceso a divisas y la emisión monetaria."""
    assert _is_deflective_surrender(legit_answer) is False


def test_react_observation_guidance_on_empty_search() -> None:
    obs = format_observation("web_search", {"results": [], "count": 0, "status": "success"})
    assert "REGLA DE RESILIENCIA Y AUTOGESTIÓN" in obs
    assert "TERMINANTEMENTE PROHIBIDO rendirse" in obs
    assert "REFORMULA" in obs


def test_synthesize_deflection_resolution_general() -> None:
    from gateway.guards import _synthesize_deflection_resolution

    raw_deflection = """La búsqueda no arrojó resultados específicos para el precio en Argentina. Sin embargo, puedo proporcionarte una estrategia:
1. Consulta tiendas como Ripley, Disco, o Puntoblanco."""

    user_query = "cual es el precio del sensor optico xyz 9000 en argentina?"
    resolution = _synthesize_deflection_resolution(raw_deflection, user_query)

    assert "No tengo un dato verificado" in resolution
    assert "No voy a inventarlo" in resolution
    assert "xyz 9000" in resolution
    assert "La búsqueda no arrojó" not in resolution
    assert "Ripley" not in resolution
    assert "Disco" not in resolution

