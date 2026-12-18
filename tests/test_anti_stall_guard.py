"""Tests for the premature conversational stall detector and autonomous continuation guard."""

from gateway.guards import _is_premature_conversational_stall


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
    substantive_tutorial = """
Para analizar el estado de varias instancias EC2 en AWS, puedes usar tanto el AWS CLI como Python.
Aquí te muestro cómo hacerlo con ambos métodos:

### Usando AWS CLI
Ejecutar el comando `aws ec2 describe-instances`:
```bash
aws ec2 describe-instances --query "Reservations[*].Instances[*].[InstanceId,State.Name]" --output table
```

### Usando Python con Boto3
```python
import boto3

def get_ec2_instance_status():
    ec2 = boto3.client('ec2')
    return ec2.describe_instances()
```

### Automatización
Puedes programar el script con cron en Linux:
```bash
0 * * * * /usr/bin/python3 /ruta/ec2_status.py >> /var/log/ec2.log 2>&1
```

¿Te gustaría que desarrolle y ejecute un script de ejemplo para ti?
"""
    legitimate = [
        "La respuesta final es 26 ovejas vivas en el corral.",
        "El resultado del cálculo de Bayes arroja un 9.05% de probabilidad.",
        "Se ha completado la generación del libro completo de Álgebra Lineal en ~/Documents/AlgebraLineal.",
        "Aquí está la lista de archivos encontrados en el repositorio.",
        "Hola, estoy bien, gracias por preguntar.",
        "No se encontraron los archivos capitulo_02.md y capitulo_04.md en el directorio actual. Asegúrate de que los nombres de los archivos sean correctos y que estén en el directorio adecuado. Si necesitas ayuda con la formateo de estos archivos, avísame y continuaré ayudándote.",
        "El archivo capitulo_02.md no existe en la ruta especificada. Por favor indícame la ruta correcta o avísame.",
        "File not found: 'capitulo_02.md'. Let me know where the file is stored.",
        "The current working directory is already known to be /home/cmarin78/Documents/Projects/Antigravity/light-reasoning. If you need to verify the current directory again or perform operations within it, let me know!",
        "Has cambiado a la carpeta ~/Documents. Si necesitas realizar alguna acción específica o buscar algún archivo en esta ubicación, avísame y procederé inmediatamente.",
        "Son las 3:00 PM. Avísame cualquier duda.",
        substantive_tutorial,
    ]
    for text in legitimate:
        assert not _is_premature_conversational_stall(text), f"False positive stall on: {text}"


def test_detects_substantive_pipeline_stall() -> None:
    substantive_pipeline_stall = """
# Capítulo 1: Fundamentos de Redes Neuronales y Espacios Convolucionales

En este primer capítulo abordamos la estructura matemática de los grafos acíclicos dirigidos
que componen una red neuronal feedforward. Analizamos las transformaciones afines combinadas
con funciones de activación no lineales como ReLU, GELU y Swish. Demostramos la propiedad
de aproximación universal y derivamos las ecuaciones de backpropagation usando la regla de
la cadena matricial. Concluimos con una discusión detallada sobre la regularización L2 y el
fenómeno del desvanecimiento del gradiente en arquitecturas profundas.

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)
```

He completado el desarrollo teórico de este primer módulo. ¿Deseas que comience con el siguiente capítulo?
"""
    assert _is_premature_conversational_stall(substantive_pipeline_stall), "Failed to detect pipeline stall"


def test_ungrounded_url_claims_need_a_grounding_tool() -> None:
    """A cited URL without a search or verification observation is ungrounded."""
    from gateway.guards import _has_ungrounded_url_claims

    answer = "Podés verlo en https://example.com/docs."
    assert _has_ungrounded_url_claims(answer, set())
    assert _has_ungrounded_url_claims(answer, {"workspace_query"})
    assert not _has_ungrounded_url_claims(answer, {"web_search"})
    assert not _has_ungrounded_url_claims(answer, {"verify_source"})
    assert not _has_ungrounded_url_claims("sin enlaces", set())


def test_system_prompt_echo_is_detected() -> None:
    """The protocol is recognised by its markers and by verbatim shingles."""
    from core.session import SYSTEM_MANIFEST
    from gateway.guards import _leaks_system_prompt

    assert _leaks_system_prompt(SYSTEM_MANIFEST[:600], SYSTEM_MANIFEST)
    words = SYSTEM_MANIFEST.split()
    echoed = "Claro, te explico. " + " ".join(words[20:40])
    assert _leaks_system_prompt(echoed, SYSTEM_MANIFEST)
    assert not _leaks_system_prompt(
        "Una explicación normal sobre grafos y vectores.", SYSTEM_MANIFEST
    )


def test_deflection_fallback_strips_the_temporal_anchor() -> None:
    """Internal directives never leak into the user-facing fallback."""
    from gateway.guards import _synthesize_deflection_resolution

    out = _synthesize_deflection_resolution(
        "Lo siento, no puedo.", "[ANCLAJE TEMPORAL: hoy es viernes] ¿Quién ganó?"
    )
    assert "ANCLAJE TEMPORAL" not in out
    assert "¿Quién ganó?" in out


def test_deflection_fallback_distinguishes_a_fruitless_search() -> None:
    """A search that found nothing is reported honestly, not disguised."""
    from gateway.guards import _synthesize_deflection_resolution

    searched = _synthesize_deflection_resolution(
        "no pude", "la versión de Python", search_attempted=True
    )
    unsearched = _synthesize_deflection_resolution("no pude", "la versión de Python")

    assert "Busqué en la web" in searched
    assert "Busqué en la web" not in unsearched
