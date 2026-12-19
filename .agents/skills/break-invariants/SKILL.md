---
name: break-invariants
description: "Use for property-based testing: invariants, metamorphic checks, generated boundary cases, simulated-annealing search toward violations and shrinking counterexamples."
---

# Break Invariants

**Objective:** Find input combinations that violate a rule even when hand-picked examples pass.

1. Read the contract and run a healthy baseline. Define a falsifiable property independently of the implementation. Examples include lossless round trips, idempotent normalization and monotonic fees.
2. Generate valid cases by construction. Break one constraint at a time for invalid cases. Cover boundaries, empty inputs, duplicates, Unicode and sequences where relevant. Distinguish deterministic properties from claims that require statistical testing.
3. Prefer native frameworks such as Hypothesis, fast-check or proptest. For a dependency-free Python check, create a trusted adapter with `generate(rng)` and `check(case)`. `check` returns True when the property holds, False when it fails and None to discard an invalid case; an exception also counts as a failure. Optionally add `shrink(case)` to reduce counterexamples.
4. When violations are likely near a documented boundary, add `score(case)` (a number of at least 0, lower meaning closer to the boundary) and `mutate(case, rng)`. The helper then uses simulated annealing: it walks toward low scores and sometimes accepts a worse case to escape local minima. Derive the score from the specification, never from the implementation.

    python <skill>/scripts/properties.py adapter.py --seed 42 --cases 200 --search auto

5. Record the search, requested, executed, distinct and discarded cases. Reproduce failures with the seed and keep a small regression. Reduction is bounded and cannot guarantee a global minimum. Do not include sensitive samples.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. When part of a gate, return the stage name `break-invariants`, status, criterion, command, evidence path and metrics. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
