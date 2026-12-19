---
name: gate-release
description: "Use for test this project, full QA reviews, pre-merge validation or resuming an interrupted release gate. Coordinates break-invariants, inject-faults, create-mutants, kill-mutants and measure-cost into an evidence-backed GO, NO-GO or BLOCKED. Respect narrower requests."
---

# Gate Release

**Objective:** Turn one project review request into an evidence-backed decision. Run the steps yourself in order. Continue automatically through independent safe tasks unless the user explicitly requests guided mode.

## Prepare the review

Read project instructions, scope, relevant local changes and existing acceptance criteria. Use synthetic fixtures, temporary directories and local doubles. Avoid external charges, production access, secrets and unattended execution of untrusted code. Preserve user changes. Never treat a report as deployment authorization.

Locate the sibling SKILL.md files by name: break-invariants, inject-faults, create-mutants, kill-mutants, measure-cost and, optionally, shrink-suite. Apply each in its own stage. Mark missing capabilities BLOCKED and continue safe independent work. Use Python 3.11+ for helpers and the project's native tools for the actual tests. Create a separate evidence folder per revision. Include relevant uncommitted changes in the revision fingerprint.

    python <skill>/scripts/gate.py init evidence/gate.json --scope module --revision fingerprint

## Run the stages

1. **preflight** — Identify languages, modules, package managers and CI commands. Inspect configuration, build, lint, types and available local dependency diagnostics. Record omissions and criteria.
2. **baseline** — Run the native tests and confirm actual discovery. Record passing, failed, skipped and unstable tests. A failing baseline blocks mutation scoring in that scope.
3. **break-invariants** — Apply the sibling skill to key contracts. Record seeds, actual case counts and reproducible counterexamples.
4. **inject-faults** — Confirm the stimulus, persisted state, recovery and cleanup. Recheck healthy behavior.
5. **kill-mutants** — Create mutants with create-mutants, freeze test and mutant IDs, and hunt survivors with simulated annealing. Compare original and expanded suites over the same variants. Record survivors with their diagnosis, invalid variants, exclusions and distinct kill patterns. Preserve evidence of real defects. Optionally run shrink-suite and report redundant tests as suggestions.
6. **integration** — Test a relevant end-to-end path and an error path. Exercise module boundaries, persistence, UI or API contracts as applicable. Label all simulated dependencies.
7. **measure-cost** — Measure a clean workload after removing faults. Compare against agreed budgets or a comparable reference. Avoid invented thresholds.
8. **regression** — Repeat the suite and critical cases on the original product. Inspect processes, temporary artifacts and working-tree changes. Remove only your own disposable resources. Start a new record if product code changes.

## Record and resume

Update the next row of gate.json with the criterion, command, actual metrics and a nonempty evidence file relative to the report directory. Keep sealed rows intact. Example:

    {"name":"baseline","status":"PASS","command":"python -m unittest","criterion":"All discovered tests pass","evidence":"base.txt","metrics":{"tests":12,"failures":0}}

    python <skill>/scripts/gate.py seal evidence/gate.json --revision fingerprint
    python <skill>/scripts/gate.py check evidence/gate.json --revision fingerprint

Inspect each result. A valid partial report returns exit 2 with a next step. Exit 3 means a usage, parsing or integrity error: investigate it before resuming, and never read it as a verdict. Running init on an existing receipt is refused; resume it with check or seal instead. For BLOCKED record the attempted or intended command, diagnosis and missing requirement. Preserve the original report if evidence changes. Local hashes detect changes and do not authenticate the author.

Lead with GO for eight evidence-backed passes, NO-GO for any failure or BLOCKED for missing evidence. Link the Markdown report and JSON record. Explain scope, risks, reproducible failures and next actions. Do not extrapolate from one module to an entire project.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Keep private data out of reports.
