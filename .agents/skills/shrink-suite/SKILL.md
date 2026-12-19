---
name: shrink-suite
description: "Use to find redundant tests: minimize a test suite while keeping every killed mutant killed, with a genetic algorithm seeded by greedy set cover."
---

# Shrink Suite

**Objective:** Show which tests add unique defect detection and which overlap, so the suite stays fast without losing strength.

1. Start from a complete kill matrix: a kill-mutants report or any file in the matrix.py format. Unclassified rows block the result.
2. Run the genetic search. Individuals are test subsets, a repair step keeps every killed mutant covered, and the greedy set cover seeds the population and serves as the comparison.

    python <skill>/scripts/minimize.py kill-report.json --seed 42

3. Report `keep`, `removable`, the sizes before and after, and `essential` tests that are the only killer of some mutant. Present removals as candidates for review. Mutants measure only part of what a test protects; documentation value, other code paths and slow-path coverage still matter. Never delete tests without the user's approval.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
