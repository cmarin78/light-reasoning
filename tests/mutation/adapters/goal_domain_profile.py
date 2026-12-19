"""MutantQA adapter for ``reasoning.goal.planning.detect_domain_profile``.

Run from the repository root:

    PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/goal_domain_profile.py --search anneal --budget 300
"""

import string
from typing import Any, Sequence

SUBJECT = "../../../src/reasoning/goal/planning.py"
FUNCTION = "detect_domain_profile"

_MARKERS = [
    "python", "api", "software", "base de datos", "docker",
    "historia", "literatura", "filosofía", "novela",
    "matemática", "teorema", "álgebra", "física", "genética",
]
_FILLER = ["de", "la", "un", "libro", "sobre", "para", "con", "muy", "buen"]

TESTS = {
    "software_marker": lambda f: f("escribe una api en python").key == "software",
    "software_beats_humanities": lambda f: f("historia de un microservicio").key == "software",
    "software_beats_stem": lambda f: f("teorema de álgebra con python").key == "software",
    "humanities_marker": lambda f: f("una novela de historia").key == "humanities",
    "humanities_beats_stem": lambda f: f("filosofía de la física").key == "humanities",
    "stem_marker": lambda f: f("demostración del teorema").key == "stem",
    "stem_accented": lambda f: f("álgebra lineal").key == "stem",
    "default_is_general": lambda f: f("receta de cocina").key == "general",
    "empty_is_general": lambda f: f("").key == "general",
    "topic_is_counted": lambda f: f("", "python").key == "software",
    "topic_and_text_merge": lambda f: f("novela", "python").key == "software",
    "case_insensitive": lambda f: f("PYTHON").key == "software",
    "unaccented_variant": lambda f: f("programacion").key == "software",
    "deterministic": lambda f: f("teorema").key == f("teorema").key,
    "returns_profile_with_label": lambda f: bool(f("python").label)
    and bool(f("python").directives),
}

_ALPHABET = string.ascii_letters + string.digits + " áéíóúñ_-,.;"


def generate(rng: Any) -> list[str]:
    words = rng.choices(_MARKERS + _FILLER, k=rng.choice([0, 1, 2, 3, 5, 8]))
    text = " ".join(words)
    topic = " ".join(rng.choices(_MARKERS + _FILLER, k=rng.choice([0, 0, 1, 2])))
    return [text, topic]


def mutate(case: Sequence[str], rng: Any) -> list[str]:
    text, topic = case
    choice = rng.random()
    if choice < 0.4:
        text = text + " " + rng.choice(_MARKERS)
    elif choice < 0.6 and text:
        text = text[: rng.randrange(len(text))]
    elif choice < 0.8:
        topic = topic + " " + rng.choice(_MARKERS)
    else:
        text = "".join(rng.choice(_ALPHABET) for _ in range(rng.choice([1, 5, 20])))
    return [text, topic]
