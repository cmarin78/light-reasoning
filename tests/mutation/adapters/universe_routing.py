"""MutantQA adapter for ``gateway.routing.derive_universe`` (pure function).

Run from the repository root:

    python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/universe_routing.py --search anneal --budget 300
"""

import string
from typing import Any, Sequence

SUBJECT = "../../../src/gateway/routing.py"
FUNCTION = "derive_universe"

PREFIX = "univ-hermes-"
MAX_SLUG = 48

TESTS = {
    "empty_is_default": lambda f: f(None) == "univ-default" and f("   ") == "univ-default",
    "verbatim_universe": lambda f: f("univ-x") == "univ-x",
    "slugifies": lambda f: f("Hello World!") == PREFIX + "hello-world",
    "punctuation_only_gets_session": lambda f: f("!!!") == PREFIX + "session",
    "long_is_bounded": lambda f: len(f("a" * 400).removeprefix(PREFIX)) == MAX_SLUG,
    "deterministic": lambda f: f("abc def") == f("abc def"),
    "different_keys_stay_distinct": lambda f: f("a" * 400) != f("a" * 399 + "b"),
}

_ALPHABET = string.ascii_letters + string.digits + " -_./:¿?áéíóúñ"


def generate(rng: Any) -> list[str]:
    length = rng.choice([0, 1, 2, 5, 12, 30, 60, 120, 400])
    return ["".join(rng.choice(_ALPHABET) for _ in range(length))]


def mutate(case: Sequence[str], rng: Any) -> list[str]:
    text = case[0]
    choice = rng.random()
    if choice < 0.4:
        return [text + rng.choice(_ALPHABET)]
    if choice < 0.7 and text:
        i = rng.randrange(len(text))
        return [text[:i] + rng.choice(_ALPHABET) + text[i + 1 :]]
    return [rng.choice(["univ-", "  ", "!!!", "ñ", ""]) + text]
