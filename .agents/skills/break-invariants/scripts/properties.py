"""Search for an input that breaks one property from a trusted local adapter.

The adapter defines generate(rng) and check(case). check returns True when the
property holds, False when it is violated and None to discard an invalid case.
An exception raised by check also counts as a violation.

Optional hooks:
  shrink(case)        yields simpler candidates for a failing case
  score(case)         a number >= 0, lower meaning closer to a violation
  mutate(case, rng)   a neighboring case

With score and mutate the search uses simulated annealing instead of plain random
sampling: it moves toward cases with lower scores, sometimes accepts a worse case
to escape local minima, and cools down over the evaluation budget.

Exit codes: 0 PASS, 1 FAIL (counterexample), 2 BLOCKED (unstable or too many
discards), 3 tool or adapter error.
"""
import argparse
import hashlib
import itertools
import json
import math
import random
import runpy
import sys
from pathlib import Path


def fail(message, **extra):
    print(json.dumps(dict(extra, status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def encode(x):
    try:
        return json.dumps(x, allow_nan=False, sort_keys=True, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        fail(f"cases must be JSON-compatible: {exc}")


def main():
    p = Parser(description=__doc__)
    p.add_argument("adapter", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cases", type=int, default=200, help="evaluation budget")
    p.add_argument("--search", choices=("auto", "random", "anneal"), default="auto")
    p.add_argument("--max-shrinks", type=int, default=100)
    a = p.parse_args()
    if a.cases < 1 or a.max_shrinks < 0:
        fail("cases must be positive and max-shrinks nonnegative")
    sys.path.insert(0, str(a.adapter.resolve().parent))
    try:
        m = runpy.run_path(str(a.adapter))
    except Exception as exc:  # the adapter is trusted local code, but report its errors as data
        fail(f"cannot load adapter: {type(exc).__name__}: {exc}")
    for hook in ("generate", "check"):
        if not callable(m.get(hook)):
            fail(f"adapter must define {hook}()")
    search = a.search
    if search == "auto":
        search = "anneal" if callable(m.get("score")) and callable(m.get("mutate")) else "random"
    if search == "anneal" and not (callable(m.get("score")) and callable(m.get("mutate"))):
        fail("anneal search needs score(case) and mutate(case, rng)")
    rng = random.Random(a.seed)

    def hook(name, *args):
        try:
            return m[name](*args)
        except Exception as exc:
            fail(f"{name} raised {type(exc).__name__}: {exc}")

    def shrink_candidates(raw, remaining):
        try:
            yield from itertools.islice(hook("shrink", json.loads(raw)), remaining)
        except Exception as exc:
            fail(f"shrink raised {type(exc).__name__}: {exc}")

    def verdict(raw):
        """True holds, False violated, None discarded; plus the error name when check raised."""
        try:
            result = m["check"](json.loads(raw))
        except Exception as exc:
            return False, type(exc).__name__
        if result is not None and type(result) is not bool:
            fail("check must return True, False or None")
        return result, None

    def energy(raw):
        value = hook("score", json.loads(raw))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
            fail("score must return a finite number >= 0")
        return math.log1p(value)

    seen = set()
    out = dict(search=search, seed=a.seed, requested=a.cases, discarded=0, shrink_attempts=0)
    current = current_energy = best_energy = None
    for i in range(a.cases):
        if search == "anneal" and current is not None and rng.random() < 0.9:
            case = encode(hook("mutate", json.loads(current), rng))
        else:
            case = encode(hook("generate", rng))
        seen.add(case)
        out.update(executed=i + 1, distinct=len(seen))
        holds, error = verdict(case)
        if holds is None:
            out["discarded"] += 1
            continue
        if not holds:
            best, best_error, tried = case, error, {case}
            if callable(m.get("shrink")):
                improved = True
                while improved and out["shrink_attempts"] < a.max_shrinks:
                    improved = False
                    for x in shrink_candidates(best, a.max_shrinks - out["shrink_attempts"]):
                        out["shrink_attempts"] += 1
                        raw = encode(x)
                        if raw in tried or (len(raw), raw) >= (len(best), best):
                            continue
                        tried.add(raw)
                        held, err = verdict(raw)
                        if held is False and err == error:
                            best, best_error, improved = raw, err, True
                            break
            unstable = verdict(best) != (False, best_error)
            out.update(status="BLOCKED" if unstable else "FAIL", index=i, reduced_case=json.loads(best),
                       original_sha256=hashlib.sha256(case.encode()).hexdigest())
            if best_error:
                out["raised"] = best_error
            if unstable:
                out["reason"] = "the reduced case did not reproduce the same failure"
            print(json.dumps(out))
            return 2 if unstable else 1
        if search == "anneal":
            e = energy(case)
            best_energy = e if best_energy is None else min(best_energy, e)
            temperature = 2.0 * (0.01 / 2.0) ** (i / max(1, a.cases - 1))
            if current is None or e <= current_energy or rng.random() < math.exp((current_energy - e) / temperature):
                current, current_energy = case, e
    if out["discarded"] * 2 > a.cases:
        print(json.dumps(dict(out, status="BLOCKED", reason="more than half of the cases were discarded")))
        return 2
    if best_energy is not None:
        out["best_score"] = round(math.expm1(best_energy), 6)
    print(json.dumps(dict(out, status="PASS")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
