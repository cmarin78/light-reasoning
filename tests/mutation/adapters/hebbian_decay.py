"""MutantQA adapter for Synap's Hebbian weight law (pure function).

Run from the repository root with the MutantQA ``kill-mutants`` skill:

    PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/hebbian_decay.py --search anneal --budget 300

The three search-generated cases of the first run were folded into
``tests/test_phase2_pipeline.py::test_hebbian_weight_law_clamps_and_gates_the_bonus``;
``m001`` is recorded as equivalent below.
"""

import math
from typing import Any, Callable, Sequence

SUBJECT = "../../../src/pipeline/hebbian_decay.py"
FUNCTION = "updated_weight"

EQUIVALENT = {
    "m001": {
        "mutated": "delta_hours >= 0.0",
        "evidence": (
            "At delta_hours == 0.0 both branches yield elapsed = 0.0, so the "
            "computed weight is identical; for every other value the comparison "
            "agrees with >."
        ),
    }
}


def _formula(
    weight: float, decay_lambda: float, co: int, delta: float, alpha: float
) -> float:
    elapsed = delta if delta > 0.0 else 0.0
    return weight * math.exp(-decay_lambda * elapsed) + alpha * math.log(1.0 + max(co, 0))


TESTS: dict[str, Callable[[Callable[..., float]], bool]] = {
    "matches_the_architectural_formula": lambda f: abs(
        f(0.5, 0.015, 1, 1.0, 0.12) - _formula(0.5, 0.015, 1, 1.0, 0.12)
    ) < 1e-12,
    "older_synapses_decay_further": lambda f: f(0.5, 0.015, 1, 0.0, 0.12) > f(0.5, 0.015, 1, 10.0, 0.12),
    "hebbian_bonus_requires_coactivation": lambda f: f(0.5, 0.015, 1, 10.0, 0.12, reinforced=False)
    < f(0.5, 0.015, 1, 10.0, 0.12),
    "negative_elapsed_is_clamped": lambda f: f(0.5, 0.015, 1, -5.0, 0.12) == f(0.5, 0.015, 1, 0.0, 0.12),
    # Any negative elapsed must clamp, including the (-1, 0) window: a clock
    # skew must never amplify an edge instead of freezing its decay.
    "small_negative_elapsed_is_clamped": lambda f: f(0.5, 0.015, 1, -0.5, 0.12) == f(0.5, 0.015, 1, 0.0, 0.12),
    "negative_cooccurrences_are_clamped": lambda f: f(0.5, 0.015, -3, 1.0, 0.12) == f(0.5, 0.015, 0, 1.0, 0.12),
    "monotone_in_weight": lambda f: f(0.9, 0.015, 2, 3.0, 0.12) > f(0.4, 0.015, 2, 3.0, 0.12),
    "no_reinforcement_is_pure_decay": lambda f: abs(
        f(0.8, 0.02, 5, 4.0, 0.1, reinforced=False) - 0.8 * math.exp(-0.02 * 4.0)
    ) < 1e-12,
}


def generate(rng: Any) -> list[Any]:
    return [
        rng.uniform(0.01, 2.0),
        rng.uniform(0.0, 0.1),
        rng.randrange(0, 11),
        rng.uniform(-2.0, 48.0),
        rng.uniform(0.0, 0.3),
        rng.random() < 0.7,
    ]


def mutate(case: Sequence[Any], rng: Any) -> list[Any]:
    out = list(case)
    i = rng.randrange(len(out))
    if i == 5:
        out[5] = not out[5]
    elif i == 2:
        out[i] = max(0, out[i] + rng.choice([-1, 1]))
    elif i == 3:
        out[i] = out[i] + rng.choice([-0.5, 0.5, 2.0])
    else:
        out[i] = max(0.0, out[i] * rng.choice([0.5, 1.5]))
    return out
