"""Run tests against every mutant, then search for inputs that kill the survivors.

The adapter is trusted local Python that defines:
  SUBJECT = "module.py"          path relative to the adapter
  FUNCTION = "name"              top-level function under test
  TESTS = {"id": callable}       each receives the function and returns True/None to pass,
                                 or returns False or raises to fail (optional but recommended)
  generate(rng)                  a random input: a list of positional arguments
  mutate(case, rng)              a neighboring input, needed by anneal and genetic search
  crossover(a, b, rng)           optional, mixes two inputs for genetic search
  EQUIVALENT = {"m032": {"mutated": "return max(result, -1)", "evidence": "why"}}
                                 optional: survivors you have shown to be equivalent. The
                                 mutated snippet or line guards against IDs that moved.
                                 They are still hunted: a kill refutes the claim.

Survivors that a full search could execute and change but never expose are reported under
dead_code_hints ("no_effect"), and lines no input reached as "unreachable". They are hints
to review, not proofs.

The search uses the mutant schema from the sibling create-mutants skill. Its energy, lower
is better, follows the reach, infect and propagate model of weak mutation testing:
  100            the mutated code was not executed
  1 + ln(1 + d)  executed, but the mutated expression gave the same value; d measures how
                 far the operands are from the point where it would differ
  0.5            the mutated expression differed, but the output did not
  0              the output differed: the input kills the mutant

Every mutant runs in its own process with a timeout. Killing inputs become generated
regression tests, and the matrix is recomputed with them as "after".

Exit codes: 0 every mutant killed after adding generated tests, 1 survivors remain,
2 incomplete (red baseline, timeouts or errors), 3 tool or adapter error.
"""
import argparse
import ast
import keyword
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
import json
import math
import random
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent.parent / "create-mutants" / "scripts" / "mutate.py"


def dna():
    """The DNA symbol for progress lines, or a plain fallback on consoles that cannot print it."""
    try:
        "\U0001F9EC".encode(sys.stderr.encoding or "ascii")
        return "\U0001F9EC"
    except (LookupError, UnicodeEncodeError):
        return "[DNA]"


def progress(message):
    """Progress goes to stderr, so stdout stays pure JSON for agents."""
    print(f"{dna()} {message}", file=sys.stderr, flush=True)


def fail(message):
    print(json.dumps(dict(status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def engine():
    if not ENGINE.is_file():
        fail("install the create-mutants skill next to kill-mutants; it provides the mutant schema")
    spec = importlib.util.spec_from_file_location("mutantqa_mutate", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_adapter(path):
    sys.path.insert(0, str(path.resolve().parent))
    try:
        adapter = runpy.run_path(str(path))
    except Exception as exc:
        fail(f"cannot load adapter: {type(exc).__name__}: {exc}")
    for name in ("SUBJECT", "FUNCTION"):
        if not isinstance(adapter.get(name), str):
            fail(f"adapter must define {name} as text")
    if not callable(adapter.get("generate")):
        fail("adapter must define generate(rng)")
    tests = adapter.get("TESTS", {})
    if not isinstance(tests, dict) or not all(isinstance(k, str) and callable(v) for k, v in tests.items()):
        fail("TESTS must map test IDs to callables")
    subject = (path.resolve().parent / adapter["SUBJECT"]).resolve()
    sys.path.insert(0, str(subject.parent))
    return adapter, subject


# Worker side -----------------------------------------------------------------

def outcome(fn, case):
    try:
        return ("ok", fn(*case) if isinstance(case, list) else fn(case))
    except Exception as exc:
        return ("raise", type(exc).__name__)


def same(x, y):
    if x[0] != y[0]:
        return False
    if x[0] == "raise":
        return x[1] == y[1]
    try:
        return bool(x[1] == y[1])
    except Exception:
        return repr(x[1]) == repr(y[1])


def passes(test, fn):
    try:
        return test(fn) is not False
    except Exception:
        return False


def source_literal(value):
    """Only emit complete Python literals that can round-trip without executing code."""
    text = repr(value)
    try:
        json.dumps(value, allow_nan=False)
        if ast.literal_eval(text) == value:
            return text
    except (ValueError, SyntaxError, TypeError, RecursionError):
        pass
    fail(f"cannot render {type(value).__name__} as a replayable Python literal")


def preview(value):
    text = repr(value)
    return text if len(text) <= 200 else text[:197] + "..."


def worker(a):
    adapter, subject = load_adapter(a.adapter)
    eng = engine()
    source = subject.read_text(encoding="utf-8-sig")
    _, sites, code = eng.build(source, a.function or adapter["FUNCTION"])
    original_ns, _ = eng.load(sites, code, None, path=subject)
    mutant_ns, runtime = eng.load(sites, code, a.worker if a.worker != "-" else None, path=subject)
    name = adapter["FUNCTION"]
    if not callable(original_ns.get(name)):
        fail(f"{name} is not a top-level function in {subject.name}")
    original, mutant = original_ns[name], mutant_ns[name]
    tests = dict(adapter.get("TESTS", {}))
    for g in json.loads(a.generated.read_text()) if a.generated else []:
        if g["id"] in tests:
            fail(f"generated test ID conflicts with existing test: {g['id']}")
        expected = ast.literal_eval(g["expected_literal"])
        tests[g["id"]] = lambda fn, case=g["case"], expected=expected: same(outcome(fn, case), expected)
    if a.worker == "-":
        failing = [t for t, test in tests.items() if not passes(test, original)]
        return dict(baseline_ok=not failing, failing=failing)
    runtime.reset()
    kills = [t for t, test in tests.items() if not passes(test, mutant)]
    reached_by_tests = runtime.reached or runtime.import_probe["reached"]
    result = dict(id=a.worker, status="killed" if kills else "survived", kills=kills,
                  reached_by_tests=reached_by_tests)
    if kills or a.search == "none":
        return result

    search = a.search
    if search in ("anneal", "genetic") and not callable(adapter.get("mutate")):
        search = "random"
        result["note"] = "adapter has no mutate(case, rng); used random search"
    rng = random.Random(f"{a.seed}:{a.worker}")
    evaluations = 0
    seen = dict(reached=0, infected=0)
    best = dict(fitness=math.inf)
    started = time.perf_counter()

    def fitness(case):
        nonlocal evaluations, best
        evaluations += 1
        expected = outcome(original, case)
        runtime.reset()
        got = outcome(mutant, case)
        probe = runtime.snapshot()
        reached = probe["reached"] or runtime.import_probe["reached"]
        infected = probe["infected"] or runtime.import_probe["infected"]
        seen["reached"] += bool(reached)
        seen["infected"] += bool(infected)
        if not same(expected, got):
            f = 0.0
        elif not reached:
            f = 100.0
        elif not infected:
            d = probe["distance"]
            f = 1 + (math.log1p(d) if math.isfinite(d) else 50)
        else:
            f = 0.5
        if f < best["fitness"]:
            best = dict(fitness=f, case=case, expected=expected, got=got, evaluation=evaluations)
        return f

    def generate():
        case = adapter["generate"](rng)
        json.dumps(case)
        return case

    def neighbor(case):
        new = adapter["mutate"](json.loads(json.dumps(case)), rng)
        json.dumps(new)
        return new

    try:
        if search == "random":
            while evaluations < a.budget and best["fitness"] > 0:
                fitness(generate())
        elif search == "anneal":
            current = generate()
            energy = fitness(current)
            while evaluations < a.budget and best["fitness"] > 0:
                t = 2.0 * (0.01 / 2.0) ** (evaluations / max(1, a.budget - 1))
                candidate = generate() if rng.random() < 0.1 else neighbor(current)
                e = fitness(candidate)
                if e <= energy or rng.random() < math.exp((energy - e) / t):
                    current, energy = candidate, e
        else:  # genetic
            size = max(4, min(20, a.budget // 10))
            population = []
            while len(population) < size and evaluations < a.budget and best["fitness"] > 0:
                case = generate()
                population.append((fitness(case), case))
            cross = adapter.get("crossover")
            while evaluations < a.budget and best["fitness"] > 0:
                population.sort(key=lambda x: x[0])
                children = population[:2]  # elitism
                while len(children) < size and evaluations < a.budget and best["fitness"] > 0:
                    pa = min(rng.sample(population, 3), key=lambda x: x[0])[1]
                    pb = min(rng.sample(population, 3), key=lambda x: x[0])[1]
                    child = cross(pa, pb, rng) if callable(cross) and rng.random() < 0.7 else pa
                    if rng.random() < 0.9:
                        child = neighbor(child)
                    children.append((fitness(child), child))
                population = children
    except (TypeError, ValueError) as exc:
        if "JSON" in str(exc) or "serializable" in str(exc):
            fail(f"inputs must be JSON-compatible: {exc}")
        raise
    result.update(search=search, evaluations=evaluations, seconds=round(time.perf_counter() - started, 4),
                  best_energy=round(best["fitness"], 6), reached_in=seen["reached"], infected_in=seen["infected"])
    if best["fitness"] == 0:
        expected = best["expected"]
        case = best["case"]
        if json.loads(json.dumps(case)) != case:
            fail("generated input changes during JSON replay")
        values = case if isinstance(case, list) else [case]
        args = ", ".join(source_literal(v) for v in values)
        call = f"{name}({args})"
        expected_literal = source_literal(expected)
        if expected[0] == "ok":
            test = f"assert {call} == {source_literal(expected[1])}"
        else:
            if not expected[1].isidentifier() or keyword.iskeyword(expected[1]):
                fail("cannot render exception name in suggested test")
            test = f"with pytest.raises({expected[1]}): {call}"
        result.update(killing_case=case, found_at=best["evaluation"],
                      original_output=[expected[0], preview(expected[1])],
                      mutant_output=[best["got"][0], preview(best["got"][1])], suggested_test=test,
                      expected_literal=expected_literal)
    else:
        f = best["fitness"]
        result["diagnosis"] = ("not_reached" if f >= 100 else "not_infected" if f >= 1 else "not_propagated"
                               if f > 0 else None)
    return result


# Parent side -----------------------------------------------------------------

def spawn(a, mutant_id, generated=None):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), str(a.adapter), "--worker", mutant_id,
               "--search", a.search, "--budget", str(a.budget), "--seed", str(a.seed)]
    if a.function:
        command += ["--function", a.function]
    if generated:
        command += ["--generated", str(generated)]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=a.timeout)
    except subprocess.TimeoutExpired:
        return dict(id=mutant_id, status="timeout")
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return dict(id=mutant_id, status="error", detail=(proc.stderr or proc.stdout)[-500:])
    if proc.returncode == 3 or data.get("status") == "ERROR":
        fail(data.get("error", "worker failed"))
    return data


def matrix(test_ids, rows):
    def row(r):
        if r["status"] in ("killed", "survived"):
            return dict(status=r["status"], kills=r.get("kills", []))
        if r["status"] == "equivalent":
            return dict(status="equivalent", evidence=r["evidence"])
        return dict(status=r["status"])
    return dict(baseline_ok=True, tests=test_ids, rows={r["id"]: row(r) for r in rows})


def dead_code_hints(before, after_rows, mutants):
    """Flag code that a whole search could not make matter: a hint to review, not a proof.

    no_effect: the search executed the mutated code and changed the value of the mutated
    expression, yet the output never changed. The expression is probably redundant, like a
    clamp that never clamps, and its mutant is probably equivalent.
    unreachable: no input reached the mutated line. The code may be unreachable, or the
    generator may be too narrow to reach it.
    """
    final = {r["id"]: r["status"] for r in after_rows}
    source = {m["id"]: m for m in mutants}
    hints = []
    for r in before:
        if final.get(r["id"]) not in ("survived", "equivalent") or not r.get("evaluations"):
            continue
        if r.get("diagnosis") == "not_propagated" and r.get("infected_in"):
            kind = "no_effect"
            why = (f"the mutated expression changed value in {r['infected_in']} of {r['evaluations']} "
                   f"evaluations, but the output never changed")
        elif r.get("diagnosis") == "not_reached":
            kind = "unreachable"
            why = f"no input reached this line in {r['evaluations']} evaluations"
        else:
            continue
        hints.append(dict(id=r["id"], kind=kind, line=r["line"], source_line=source[r["id"]]["source_line"],
                          mutated_line=r["mutated_line"], detail=why))
    # One hint per line is enough; keep the first mutant that revealed it.
    return list({(h["line"], h["kind"]): h for h in reversed(hints)}.values())[::-1]


def equivalences(adapter, describe):
    """Validate the adapter's EQUIVALENT claims against the mutants built now."""
    claims = adapter.get("EQUIVALENT", {})
    if not isinstance(claims, dict):
        fail("EQUIVALENT must map mutant IDs to a reason")
    result = {}
    for mid, claim in claims.items():
        if isinstance(claim, str):
            claim = dict(evidence=claim)
        if not isinstance(claim, dict) or not isinstance(claim.get("evidence"), str) or not claim["evidence"].strip():
            fail(f"EQUIVALENT {mid} needs a written evidence string")
        if mid not in describe:
            fail(f"EQUIVALENT names {mid}, which is not a mutant of this subject")
        if "mutated" in claim and claim["mutated"] not in (describe[mid]["mutated"], describe[mid]["mutated_line"]):
            fail(f"EQUIVALENT {mid} expected {claim['mutated']!r} but the mutant is now "
                 f"{describe[mid]['mutated_line']!r}; the code changed, so review the claim again")
        result[mid] = claim["evidence"].strip()
    return result


def settle(rows, claims):
    """A surviving mutant with a claim becomes equivalent; a killed one refutes its claim."""
    settled = []
    for r in rows:
        if r["id"] in claims and r["status"] == "survived":
            r = dict(r, status="equivalent", evidence=claims[r["id"]])
        elif r["id"] in claims and r["status"] == "killed":
            r = dict(r, equivalence_refuted=True)
        settled.append(r)
    return settled


def emit(report, path):
    text = json.dumps(report, indent=2)
    if path:
        path.write_text(text + "\n", encoding="utf8")
    print(text)
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[report["status"]]


def main():
    p = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adapter", type=Path)
    p.add_argument("--search", choices=("anneal", "genetic", "random", "none"), default="anneal")
    p.add_argument("--budget", type=int, default=500, help="fitness evaluations per surviving mutant")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=20, help="seconds per mutant process")
    p.add_argument("--function", help="restrict mutants to this function or class (default: FUNCTION)")
    p.add_argument("--only", help="comma-separated mutant IDs")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="mutant processes in parallel")
    p.add_argument("--out", type=Path, help="also write the full report to this JSON file")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--generated", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.budget < 1 or not 0 < a.timeout < math.inf or a.jobs < 1:
        fail("budget, timeout and jobs must be positive")
    if a.worker:
        print(json.dumps(worker(a)))
        return 0

    adapter, subject = load_adapter(a.adapter)
    eng = engine()
    try:
        source = subject.read_text(encoding="utf-8-sig")
        mutants, _, _ = eng.build(source, a.function or adapter["FUNCTION"])
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        fail(f"cannot build mutants for {subject}: {exc}")
    describe = {m["id"]: dict(operator=m["operator"], line=m["line"], original=m["original"],
                              mutated=m["mutated"], mutated_line=m["mutated_line"]) for m in mutants}
    claims = equivalences(adapter, describe)

    if a.only is not None:
        wanted = {mid.strip() for mid in a.only.split(",")}
        missing = wanted.difference(m["id"] for m in mutants)
        if missing:
            fail("unknown mutant IDs in --only: " + ", ".join(repr(mid) for mid in sorted(missing)))
        mutants = [m for m in mutants if m["id"] in wanted]
    if not mutants:
        fail("no mutants to run")
    baseline = spawn(a, "-")
    test_ids = list(adapter.get("TESTS", {}))
    report = dict(subject=subject.name, function=adapter["FUNCTION"], search=a.search, budget=a.budget,
                  seed=a.seed, mutants=len(mutants), tests=test_ids, baseline=baseline)
    if not baseline.get("baseline_ok"):
        report["status"] = "BLOCKED"
        return emit(report, a.out)
    progress(f"breeding {len(mutants)} mutants of {subject.name}; hunting survivors with {a.search} search")
    def run_all(args, generated=None):
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            rows = pool.map(lambda m: spawn(args, m["id"], generated), mutants)
            return [dict(r, **describe[r["id"]]) for r in rows]

    before = run_all(a)
    generated = [dict(id="gen_" + r["id"], case=r["killing_case"], expected_literal=r["expected_literal"],
                      kills_target=r["id"],
                      suggested_test=r["suggested_test"]) for r in before if "killing_case" in r]
    for row in before:
        if "expected_literal" in row:
            # Preserve the public JSON field. Replay uses the lossless literal above.
            row["expected"] = ast.literal_eval(row.pop("expected_literal"))
    after_rows = before
    if generated:
        with tempfile.TemporaryDirectory(prefix="mutantqa-") as temp:
            gen_file = Path(temp) / "generated.json"
            gen_file.write_text(json.dumps(generated), encoding="utf8")
            quiet = argparse.Namespace(**dict(vars(a), search="none"))
            replay = spawn(quiet, "-", gen_file)
            if not replay.get("baseline_ok"):
                progress("incomplete matrix: generated baseline failed, no additional kills verified")
                report.update(status="BLOCKED", generated_baseline=replay, before=matrix(test_ids, before))
                return emit(report, a.out)
            after_rows = run_all(quiet, gen_file)
    after_tests = test_ids + [g["id"] for g in generated]
    before, after_rows = settle(before, claims), settle(after_rows, claims)
    refuted = [r["id"] for r in after_rows if r.get("equivalence_refuted")]
    if claims:
        progress(f"{sum(r['status'] == 'equivalent' for r in after_rows)} marked equivalent"
                 + (f"; refuted by a kill: {', '.join(refuted)}" if refuted else ""))
    incomplete = [r["id"] for r in after_rows if r["status"] not in ("killed", "survived", "equivalent")]
    initial = {r["id"] for r in before if r["status"] == "killed"}
    additional = {r["id"] for r in after_rows if r["status"] == "killed"} - initial
    suffix = " (incomplete matrix)" if incomplete else ""
    case_label = "case" if len(generated) == 1 else "cases"
    mutant_label = "mutant" if len(additional) == 1 else "mutants"
    progress(f"{len(initial)} killed by existing tests, {len(generated)} generated {case_label}, "
             f"{len(additional)} additional {mutant_label} killed{suffix}")
    survivors = [r["id"] for r in after_rows if r["status"] == "survived"]
    hints = dead_code_hints(before, after_rows, mutants)
    for h in hints:
        progress(f"possible dead code, line {h['line']}: {h['source_line']} ({h['kind'].replace('_', ' ')})")
    report.update(status="BLOCKED" if incomplete else "FAIL" if survivors else "PASS",
                  killed_before=sum(r["status"] == "killed" for r in before),
                  killed_after=sum(r["status"] == "killed" for r in after_rows),
                  found_by_search=len(generated), survivors_after=survivors, incomplete=incomplete,
                  equivalent=[dict(id=r["id"], mutated_line=r["mutated_line"], evidence=r["evidence"])
                              for r in after_rows if r["status"] == "equivalent"],
                  equivalence_refuted=refuted, dead_code_hints=hints,
                  generated_tests=[{k: g[k] for k in ("id", "kills_target", "case", "suggested_test")}
                                   for g in generated],
                  results=before, before=matrix(test_ids, before), after=matrix(after_tests, after_rows))
    return emit(report, a.out)


if __name__ == "__main__":
    sys.exit(main())
