"""Find a smaller test suite that kills exactly the same mutants, with a genetic algorithm.

Input is a kill matrix: the format kill-mutants writes (its "before" or "after" object) and
matrix.py reads. Each individual is a subset of tests. Fitness counts the mutants the subset
no longer kills, then the number of tests. A repair step adds the test that kills the most
uncovered mutants and drops redundant tests, so every individual keeps the full kill set.
The greedy set-cover answer seeds the population and is reported for comparison.

The result is a suggestion for review, not an instruction to delete tests: mutants measure
only part of what a test protects, such as documentation value or coverage of other code.

Exit codes: 0 minimized, 2 the matrix has unclassified rows, 3 tool or input error.
"""
import argparse
import json
from pathlib import Path
import random
import sys


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def fail(message):
    print(json.dumps(dict(status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def load(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        fail(f"cannot read {path}: {exc}")
    if isinstance(data, dict) and isinstance(data.get("after"), dict):
        data = data["after"]  # a full kill-mutants report
    if not isinstance(data, dict) or data.get("baseline_ok") is not True:
        fail("expected a kill matrix with baseline_ok true")
    tests, rows = data.get("tests"), data.get("rows")
    if not isinstance(tests, list) or not tests or not all(text(t) for t in tests) or len(set(tests)) != len(tests):
        fail("tests must be a nonempty list of unique IDs")
    if not isinstance(rows, dict) or not rows:
        fail("rows must be a nonempty object")
    kills, incomplete = {t: set() for t in tests}, []
    for mutant, row in rows.items():
        if not isinstance(row, dict) or not text(row.get("status")):
            fail("row needs a status: " + mutant)
        if row["status"] in ("equivalent", "duplicate") and text(row.get("evidence")):
            continue
        if row["status"] not in ("killed", "survived"):
            incomplete.append(mutant)
            continue
        k = row.get("kills")
        if (not isinstance(k, list) or not all(text(t) for t in k) or len(k) != len(set(k))
                or not set(k) <= set(tests) or bool(k) != (row["status"] == "killed")):
            fail("inconsistent row: " + mutant)
        for t in k:
            kills[t].add(mutant)
    return tests, kills, incomplete


def greedy(tests, kills, target):
    chosen, covered = [], set()
    while covered != target:
        best = max(tests, key=lambda t: (len(kills[t] - covered), -tests.index(t)))
        chosen.append(best)
        covered |= kills[best]
    return prune(chosen, kills, target, tests)


def prune(chosen, kills, target, order, rng=None):
    """Drop tests whose kills are covered by the others, trying the weakest first."""
    chosen = list(dict.fromkeys(chosen))
    candidates = sorted(chosen, key=lambda t: (len(kills[t]), order.index(t)))
    if rng:
        rng.shuffle(candidates)
    for t in candidates:
        rest = [x for x in chosen if x != t]
        if set().union(*(kills[x] for x in rest)) >= target:
            chosen = rest
    return sorted(chosen, key=order.index)


def repair(genes, tests, kills, target, rng):
    chosen = [t for t, g in zip(tests, genes) if g]
    covered = set().union(*(kills[t] for t in chosen))
    while covered != target:
        gain = max(len(kills[t] - covered) for t in tests)
        best = rng.choice([t for t in tests if len(kills[t] - covered) == gain])
        chosen.append(best)
        covered |= kills[best]
    chosen = prune(chosen, kills, target, tests, rng)
    return tuple(t in chosen for t in tests)


def evolve(tests, kills, target, seed, population_size, generations, start):
    rng = random.Random(seed)
    n = len(tests)
    population = {tuple(t in start for t in tests)}
    for _ in range(population_size * 3):  # repaired covers often repeat, so cap the attempts
        if len(population) >= population_size:
            break
        population.add(repair(tuple(rng.random() < 0.5 for _ in tests), tests, kills, target, rng))
    population = sorted(population, key=lambda g: (sum(g), g))
    best = population[0]
    for _ in range(generations):
        children = population[:2]
        while len(children) < len(population):
            pa = min(rng.sample(population, min(3, len(population))), key=sum)
            pb = min(rng.sample(population, min(3, len(population))), key=sum)
            child = tuple(a if rng.random() < 0.5 else b for a, b in zip(pa, pb))
            child = tuple(not g if rng.random() < 1 / n else g for g in child)
            children.append(repair(child, tests, kills, target, rng))
        population = sorted(children, key=lambda g: (sum(g), g))
        if sum(population[0]) < sum(best):
            best = population[0]
    return [t for t, g in zip(tests, best) if g]


def main():
    p = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("matrix", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--population", type=int, default=30)
    p.add_argument("--generations", type=int, default=60)
    a = p.parse_args()
    if a.population < 2 or a.generations < 0:
        fail("population must be at least 2 and generations nonnegative")
    tests, kills, incomplete = load(a.matrix)
    target = set().union(*kills.values())
    if incomplete:
        print(json.dumps(dict(status="BLOCKED", incomplete=incomplete, tests_before=len(tests),
                              mutants_killed=len(target), removable=[])))
        return 2
    if not target:
        fail("no test kills any mutant, so there is nothing to preserve")
    baseline = greedy(tests, kills, target)
    keep = evolve(tests, kills, target, a.seed, a.population, a.generations, baseline)
    if len(baseline) < len(keep):
        keep = baseline
    assert set().union(*(kills[t] for t in keep)) == target
    sole = {t: sorted(m for m in kills[t] if all(m not in kills[o] for o in tests if o != t)) for t in tests}
    report = dict(status="MINIMIZED", tests_before=len(tests), tests_after=len(keep),
                  greedy_size=len(baseline), mutants_killed=len(target), keep=keep,
                  removable=[t for t in tests if t not in keep],
                  essential={t: m for t, m in sole.items() if m}, incomplete=incomplete, seed=a.seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
