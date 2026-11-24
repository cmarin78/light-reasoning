"""Tests for the premature conversational stall detector and autonomous continuation guard."""

from gateway.server import _is_premature_conversational_stall


def test_detects_spanish_conversational_stalls() -> None:
    stalls = [
        "Continuaré generando el contenido del libro en el directorio especificado. ¿Deseas que comience con el siguiente capítulo o tienes alguna otra solicitud?",
        "He terminado la primera parte. ¿Quieres que continúe con el capítulo 2?",
        "Ese fue el resumen inicial. ¿Te gustaría que revise algún otro archivo?",
        "¿Procedo con la siguiente sección del documento?",
        "Si necesitas ayuda para generar cualquier otra sección o tienes alguna pregunta específica, no dudes en preguntar. ¿Deseas que siga?",
        "Para continuar con la generación del contenido, puedes seguir el mismo proceso para cada sección.",
        "Si necesitas una revisión más detallada de algún otro archivo o componente específico, avísame.",
        "¿Comienzo con el paso 3?",
    ]
    for s in stalls:
        assert _is_premature_conversational_stall(s), f"Failed to detect stall in: {s}"


def test_ignores_genuine_answers_and_normal_text() -> None:
    legitimate = [
        "La respuesta final es 26 ovejas vivas en el corral.",
        "El resultado del cálculo de Bayes arroja un 9.05% de probabilidad.",
        "Se ha completado la generación del libro completo de Álgebra Lineal en ~/Documents/AlgebraLineal.",
        "Aquí está la lista de archivos encontrados en el repositorio.",
        "Hola, estoy bien, gracias por preguntar.",
        "No se encontraron los archivos capitulo_02.md y capitulo_04.md en el directorio actual. Asegúrate de que los nombres de los archivos sean correctos y que estén en el directorio adecuado. Si necesitas ayuda con la formateo de estos archivos, avísame y continuaré ayudándote.",
        "El archivo capitulo_02.md no existe en la ruta especificada. Por favor indícame la ruta correcta o avísame.",
        "File not found: 'capitulo_02.md'. Let me know where the file is stored.",
    ]
    for text in legitimate:
        assert not _is_premature_conversational_stall(text), f"False positive stall on: {text}"
