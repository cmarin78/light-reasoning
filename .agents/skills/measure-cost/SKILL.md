---
name: measure-cost
description: "Use to profile resource costs, latency percentiles, memory retention, resource leaks or performance regressions under repeatable workloads."
---

# Measure Cost

**Objective:** Determine whether a workload meets an agreed resource budget and identify trends worth investigating.

1. Define the workload, runtime, hardware, concurrency, cache state and acceptance criteria. Compare like with like. Use a trusted adapter with a repeatable operation() callable. Verify correctness before timing. Avoid paid calls or irreversible effects.
2. Measure warm-up separately. The Python helper runs timed samples first, then repeats the load with tracemalloc. Count both passes.

    python <skill>/scripts/profile_operation.py adapter.py --warmup 5 --batches 5 --iterations 100

3. Report median and nearest-rank p95 latency, total timed process CPU, traced peak bytes and retained bytes after garbage collection per batch. Repeat in independent processes for comparisons. Use an empty-operation control when measurement noise matters.
4. Investigate sustained growth using longer runs, snapshots and cache controls. Measure RSS, native allocations, connections, file handles or GPU memory separately where relevant. One peak cannot establish a leak. If no comparable baseline or accepted budget exists, report observations and leave acceptance unresolved.

## Output

Use the absolute skill directory for `<skill>`. Record the scope, revision, exact command, runtime, observed metrics and limitations. When part of a gate, return the stage name `measure-cost`, status, criterion, command, evidence path and metrics. Use PASS for demonstrated acceptance, FAIL for a reproducible violation and BLOCKED for insufficient evidence. Helpers exit 0 for PASS, 1 for FAIL, 2 for BLOCKED or incomplete and 3 for a tool or input error; read the JSON on stdout, never the exit code alone. Keep private data out of reports.
