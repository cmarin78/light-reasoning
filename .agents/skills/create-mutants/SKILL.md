---
name: create-mutants
description: "Use to generate mutants of Python code: deliberate one-token defects (relational, arithmetic, constant, negated condition) for mutation testing with any test runner."
---

# Create Mutants

**Objective:** Produce small, realistic defects in the code under test so that kill-mutants can measure which ones the tests notice.

1. Pick a narrow scope: one module or one function. Work on a disposable copy or let the helper write mutants into a new folder. Never edit the live source to run a mutant.
2. Generate the mutants. The helper parses the file with the standard `ast` module and applies four operators: ROR (`>=` becomes `>` and `<`), AOR (`+` and `-`, `*` and `/`), CRP (each number ±1) and NEG (negate an `if`, `while` or conditional test). Comments and formatting outside the changed token are preserved.

    python <skill>/scripts/mutate.py src/pricing.py --function total --emit mutants/

3. Each mutant has a stable ID, line, original and mutated snippet, and a `valid` flag. Add `# mutantqa: skip` to a line that must never change, such as logging or a version string. Comparisons with `__name__` are skipped automatically.
4. For Python functions, hand the subject to kill-mutants, which uses the same engine as a mutant schema and needs no emitted files. For other runners, run the native suite once per emitted file, in isolation.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
