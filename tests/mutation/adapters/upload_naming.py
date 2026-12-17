"""MutantQA adapter for ``gateway.uploads.safe_upload_name`` (pure function).

Run from the repository root:

    PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/upload_naming.py --search anneal --budget 300
"""

import string
from typing import Any, Callable, Sequence

SUBJECT = "../../../src/gateway/uploads.py"
FUNCTION = "safe_upload_name"

FALLBACK = "upload.bin"

TESTS: dict[str, Callable[[Callable[..., str]], bool]] = {
    "plain_name_is_kept": lambda f: f("report.pdf") == "report.pdf",
    "allowed_punctuation_is_kept": lambda f: f("a-b_c.d") == "a-b_c.d",
    "directories_are_stripped": lambda f: f("../../etc/passwd") == "passwd",
    "unsafe_chars_are_replaced": lambda f: f("my file (1).txt") == "my_file_1_.txt",
    "empty_falls_back": lambda f: f("") == FALLBACK and f(None) == FALLBACK,
    "no_basename_falls_back": lambda f: f("/") == FALLBACK,
}

_ALPHABET = string.ascii_letters + string.digits + " _-./:()?áñ\t\\"


def generate(rng: Any) -> list[Any]:
    length = rng.choice([0, 1, 3, 8, 20, 60])
    return ["".join(rng.choice(_ALPHABET) for _ in range(length))]


def mutate(case: Sequence[Any], rng: Any) -> list[Any]:
    text = str(case[0])
    choice = rng.random()
    if choice < 0.3:
        return [text + rng.choice(_ALPHABET)]
    if choice < 0.6 and text:
        i = rng.randrange(len(text))
        return [text[:i] + rng.choice(_ALPHABET) + text[i + 1 :]]
    if choice < 0.8:
        return [rng.choice(["../", "/", "dir/", ""]) + text]
    return [text.replace(".", "", 1)]
