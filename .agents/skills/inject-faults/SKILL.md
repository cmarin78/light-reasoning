---
name: inject-faults
description: "Use for timeouts, unavailable dependencies, partial writes, rollback, retries, recovery or idempotency checks in isolated test environments."
---

# Inject Faults

**Objective:** Verify that the system preserves its invariants and returns to a usable state after a dependency fails.

1. Describe the expected state before failure, after interruption and after recovery. Use disposable fixtures, in-process doubles and a healthy control. Never interrupt real services or change host permissions.
2. Plan one stimulus per case. Consider timeouts, malformed data, failures before and after a write, and exhausted retries. Inject at the point where the dependency is consumed. Track activation separately from the application's response.
3. Remove the fault in a cleanup block. Verify the exact error or fallback, durable state, number of attempts and recovery. Check that retries produce no duplicate side effects.
4. Export measured observations following this example. The helper checks evidence supplied by your tests. It does not inject faults itself.

    {"baseline_ok":true,"plan":["timeout"],"observations":[{"id":"timeout","injected":true,"expected":"TimeoutError","actual":"TimeoutError","state_ok":true,"recovered":true,"attempts":2,"limit":2}]}

    python <skill>/scripts/check_faults.py observations.json

Distinguish missed stimuli and missing observations from failed recovery. Report both the immediate effect and the result of the next healthy operation.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. When part of a gate, return the stage name `inject-faults`, status, criterion, command, evidence path and metrics. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
