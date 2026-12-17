---
name: kill-mutants
description: "Use for mutation testing: run tests against mutants, find survivors, search for killing inputs with simulated annealing or a genetic algorithm, and analyze kill matrices, subsumption and equivalence."
---

# Kill Mutants

**Objective:** Find defects the test suite misses and turn each one into the smallest regression test that catches it.

1. Record the revision, runtime, scope and stable test IDs. Require a green baseline. Work on disposable copies or the mutant schema; never edit the live target to execute a mutant.
2. For a pure Python function, write a trusted adapter next to the code. It names the subject and function, maps test IDs to callables that receive the function, and explains how to create and perturb inputs:

    SUBJECT = "pricing.py"; FUNCTION = "total"
    TESTS = {"empty_cart": lambda total: total([]) == 0}
    def generate(rng): return [[rng.randrange(1, 500) for _ in range(rng.randrange(4))]]
    def mutate(case, rng): ...   # a nearby input: small and large steps

    python <skill>/scripts/hunt.py adapter.py --search anneal --budget 500 --out kill-report.json

   The helper needs the sibling create-mutants skill. Each mutant runs in its own process with a timeout. Survivors are hunted with simulated annealing (`anneal`), a genetic algorithm (`genetic`) or `random` as a control. The energy follows reach, infection and propagation: it falls as inputs approach the point where the mutated expression changes the result. Every killing input becomes a generated test. The helper replays the serialized cases on the original before computing `after`. A failed replay blocks the result. `found_by_search` counts generated cases. Count new kills by comparing the two matrices, since a single case can kill several mutants.
3. Read each survivor's `diagnosis`: `not_reached` means no input executed the code, so the generator is too narrow; `not_infected` means the search never made the mutated expression differ; `not_propagated` means it differed but the output hid it. A survivor that resists a larger budget may be equivalent. Compare it with the original:

    python <skill>/scripts/compiler_check.py original.py mutant.py

   A `compiler_identical` match ignores line numbers and comments and is only a candidate for equivalence. When you can prove that no input distinguishes a survivor, record it in the adapter so the proof travels with the code:

    EQUIVALENT = {"m032": {"mutated": "return max(result, -1)", "evidence": "result is never negative because ..."}}

   Check `dead_code_hints` first. `no_effect` means the search changed the mutated expression without ever changing the output, often a redundant clamp or a condition whose outcome is fixed; `unreachable` means no input reached the line. Verify a hint by reasoning about the code, then offer the user the choice to remove the dead code, which removes the equivalent mutant too, or to keep it as a deliberate guard and record the claim.

   The run stops if the mutated line no longer matches, and a claimed mutant is still hunted: a kill lists it under `equivalence_refuted`. In a hand-made matrix, mark a row `equivalent` or `duplicate` only with a written reason in `evidence`. Point out dead code that an equivalent mutant reveals, and leave the decision to the user.
4. For other languages, run a native mutation tool or the emitted mutants from create-mutants. Run the full suite per mutant without early exit, record the failing test IDs, and classify syntax errors, timeouts and infrastructure failures separately. Then analyze the matrix:

    {"baseline_ok":true,"tests":["a","b"],"rows":{"m1":{"status":"killed","kills":["a"]},"m2":{"status":"survived","kills":[]}}}

    python <skill>/scripts/matrix.py results.json --budget 2

   It groups identical kill sets, reports strict subsumption (A subsumes B when the tests killing A are a proper subset of those killing B), and selects diverse representatives by Jaccard distance.
5. Turn each `suggested_test` into a real test in the project's framework, with a name that states the rule it protects. Check that the expected value matches the documented behavior, not just the current code: a search can also reveal a bug in the original. Report kills divided by kills plus survivors, raw counts, exclusions and reasons. Never present a targeted sample as proof of full coverage.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. When part of a gate, return the stage name `kill-mutants`, status, criterion, command, evidence path and metrics. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
