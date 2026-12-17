"""MutantQA adapter for ``workspace.indexing.parsing._prefilter_candidates``.

Run from the repository root:

    PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/workspace_prefilter.py --search anneal --budget 300
"""

import string
from typing import Any, Sequence

SUBJECT = "../../../src/workspace/indexing/parsing.py"
FUNCTION = "_prefilter_candidates"

_VOCAB = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    "database query vector graph index python kernel tensor memory"
).split()


def _snippets(words: list[str]) -> list[str]:
    return [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)]


TESTS = {
    "empty_pool": lambda f: f("alpha", [], 3) == [],
    "zero_limit": lambda f: f("alpha", ["alpha beta"], 0) == [],
    "limit_is_respected": lambda f: len(f("alpha", [f"alpha {w}" for w in _VOCAB], 2)) <= 2,
    "no_long_terms_falls_back_to_order": lambda f: f(
        "ab cd", ["x", "y", "z"], 5
    ) == [0, 1, 2] and f("a b", ["x", "y"], 1) == [0],
    "limit_larger_than_pool": lambda f: sorted(f("alpha", ["a", "b"], 10)) == [0, 1],
    "rare_term_wins": lambda f: f(
        "gamma", ["alpha beta", "gamma delta", "alpha beta"], 1
    ) == [1],
    "term_frequency_helps": lambda f: f(
        "alpha", ["alpha", "alpha alpha", "beta"], 1
    ) == [1],
    "case_insensitive": lambda f: f("ALPHA", ["Alpha beta", "gamma"], 1) == [0],
    "ties_keep_index_order": lambda f: f("zzz", ["aaa", "bbb", "ccc"], 3) == [0, 1, 2],
    "deterministic": lambda f: f("alpha beta", ["alpha", "beta", "gamma"], 2)
    == f("alpha beta", ["alpha", "beta", "gamma"], 2),
    "short_terms_ignored": lambda f: f("a ab abc", ["a ab abc", "zzz"], 2)
    == f("abc", ["a ab abc", "zzz"], 2),
    "returns_indexes_in_range": lambda f: all(
        0 <= i < 3 for i in f("alpha", ["alpha", "beta", "gamma"], 3)
    ),
}

EQUIVALENT = {
    "m011": {
        "mutated": "score = 1.0",
        "evidence": (
            "Every document starts from the same constant, so a uniform offset "
            "cannot change the sort key (-score, index) or the returned indexes."
        ),
    },
    "m012": {
        "mutated": "score = -1.0",
        "evidence": (
            "Same uniform-offset argument as m011: the ordering among documents "
            "is invariant under adding a constant to every score."
        ),
    },
}

_ALPHABET = string.ascii_letters + string.digits + "_ "


def generate(rng: Any) -> list[Any]:
    terms = rng.choices(_VOCAB, k=rng.choice([0, 1, 2, 3, 5]))
    query = " ".join(terms)
    pool = [" ".join(rng.choices(_VOCAB, k=rng.choice([0, 1, 2, 4, 6]))) for _ in range(rng.choice([0, 1, 2, 3, 5, 8]))]
    limit = rng.choice([0, 1, 2, 3, 5, 10])
    return [query, pool, limit]


def mutate(case: Sequence[Any], rng: Any) -> list[Any]:
    query, pool, limit = case
    choice = rng.random()
    if choice < 0.3:
        query = query + " " + rng.choice(_VOCAB)
    elif choice < 0.5 and query:
        query = query[: rng.randrange(len(query))]
    elif choice < 0.7 and pool:
        i = rng.randrange(len(pool))
        pool = pool[:i] + [pool[i] + " " + rng.choice(_VOCAB)] + pool[i + 1 :]
    elif choice < 0.85:
        pool = pool + [" ".join(rng.choices(_VOCAB, k=2))]
    else:
        limit = max(0, limit + rng.choice([-1, 1, 2]))
    return [query, pool, limit]
