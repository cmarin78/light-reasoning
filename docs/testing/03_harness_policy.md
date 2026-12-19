# Harness Policy: What Runs, What Is Marked, What Is Script-Mode

This document is the contract for the verification harness. Its goal is that a
green run means the code is correct, not that the machine happened to be idle.

## 1. The default run

```bash
.venv/bin/python -m pytest tests --ignore=tests/stress -q
```

`pyproject.toml` sets `addopts = "-m 'not load_sensitive'"`, so the default run
deselects every wall-clock test. It collects `tests/**/test_*.py` and
`tests/**/*_test.py`; files named `benchmark_*.py`, `stress_*.py` and
`eval_*.py` are **not** collected (see §3).

CI runs the same selection with coverage:

```bash
pytest tests -q --ignore=tests/stress --cov=src --cov-report=term --cov-fail-under=73
```

The coverage floor is 73% (current: ~81%). Never lower it and never delete a
meaningful test to keep it green.

## 2. Markers

| Marker | Meaning | Default |
|---|---|---|
| `load_sensitive` | The assertion is inherently wall-clock (a latency budget or a live-model measurement). | **Deselected.** Run with `-m load_sensitive`. |
| `live` | Drives a running Synap Gateway on `http://127.0.0.1:8000`. | Runs when the gateway answers, auto-skipped otherwise (`tests/conftest.py`). |

The reachability probes use a 2 s timeout on purpose: a 0.3 s probe was
observed to flip a whole default run between `646 passed` and
`631 passed, 15 skipped` while the gateway was up under load.

### Marked `load_sensitive` tests

| Test | Why it is wall-clock |
|---|---|
| `test_exhaustive_battery.py::TestGatewayHealthAndDiscovery::test_health_endpoint` | Live HTTP round-trip latency. |
| `test_gateway.py::test_health_endpoint` | Live gateway health latency. |
| `test_phase2_pipeline.py::test_verbatim_search_scales_past_the_legacy_scan` | Compares two wall-clock scans over an 8 000-row corpus. |
| `test_phase3_inference.py::test_warm_ttft_of_a_32k_prefix_is_under_800ms` | Real warm TTFT from a live llama-server. |
| `test_reranker.py::test_latency_budget`, `test_production_scale_latency_budget` | Cross-encoder latency. |
| `test_symbolic_guardrails.py::test_pre_validator_latency_budget`, `test_output_validator_latency_budget` | Microsecond-scale validator budgets. |
| `test_reasoning_engine.py::test_cognitive_rule_dead_end_decision_invariant` | 5 ms inference micro-benchmark. |
| `test_epistemic_grounding.py::test_introspection_latency_budget`, `test_scan_latency_budget` | Microsecond-scale stdlib introspection budgets. |
| `test_adversarial_critic.py::test_slow_pool_approves_on_timeout`, `test_async_review_is_bounded` | Timeout enforcement is measured by elapsed time. |

Run the whole marked set (needs the live gateway/llama-server for the live
entries; the rest run standalone):

```bash
.venv/bin/python -m pytest -m load_sensitive -q
```

## 3. Script-mode harnesses

These are executable programs, not pytest tests. Run them explicitly; do not
add them to the default selection (some need hours or a live model).

| Script | Purpose |
|---|---|
| `tests/benchmark_phase1.py` … `benchmark_phase4.py` | Per-phase micro-benchmarks (storage, ingestion, assembly, universes). |
| `tests/benchmark_cli.py` | CLI / TUI latency probe. |
| `tests/benchmark_live_capabilities.py` | Live gateway capability probe. |
| `tests/benchmark_grounding_battery.py` | Tool-calling precision against the public API (see `02_grounding_battery.md`). |
| `tests/stress_cognitive_battery.py` | Eviction, recall and latency profiling. |
| `tests/stress/*.py` | Long-running stress and hardware tests (`.venv/bin/python -m pytest tests/stress` or directly). |
| `tests/quality/eval_*.py` | Hallucination-rate and retrieval-precision evaluations. |

## 4. Live stack

The live entries need a running stack:

- Synap Gateway on `http://127.0.0.1:8000` (the `live` marker).
- llama-server on `http://127.0.0.1:8081` (the `llama_server_url` fixture).

When they are absent the tests skip with an explicit reason. To force a run
with both markers:

```bash
.venv/bin/python -m pytest -m "live or load_sensitive" -q
```

To probe a live gateway manually, `curl -s http://127.0.0.1:8000/health`; the
conftest probes the same URL before running `live` tests.

## 5. Mutation adapters

`tests/mutation/adapters/*.py` are MutantQA adapter specs consumed by the
`kill-mutants` skill, not by pytest. Each adapter names a subject file, a pure
function, and equivalence evidence. CI runs the Hebbian sample manually
(`workflow_dispatch`):

```bash
PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
    tests/mutation/adapters/hebbian_decay.py --search anneal --budget 300
```

## 6. Flakiness rules

1. **Assert work, not time.** Prefer counts, events, barriers, thread identity
   and bounded waits. Example: "the tool ran on a non-loop thread" instead of
   "the loop resumed in <50 ms".
2. **A bounded wait is allowed; a tight stopwatch is not.** `asyncio.wait_for(…,
   5)` against work that is deliberately blocked for 30 s proves independence
   without measuring a latency.
3. **Only inherently wall-clock assertions get `load_sensitive`**, with the
   reason documented next to the marker or in this table.
4. **Wall-clock assertions that stay in the default run must be generous**
   (e.g. the 1 500 ms per-turn pipeline budget) and must report the measured
   samples on failure.
5. **Robust statistics, not one sample.** Marked latency tests assert a median
   or p95 and include all samples in the failure message, so one scheduler
   hiccup is noise but a regression moves the distribution.
6. **Live reachability uses a generous timeout** and skips with a reason.

## 7. Measured cost (loaded machine, 2026-12)

| Selection | Duration |
|---|---|
| Default suite (`--ignore=tests/stress`) | 88–100 s |
| `load_sensitive` set | 28–50 s (dominated by the 32k warm-TTFT probe, up to ~36 s, and the verbatim scan, 5–20 s) |
| Slowest default tests | `test_react_loop_emits_reset_frame_on_tool_call`, `test_web_search_live_or_mock`, `test_speech_synthesis_and_transcription_roundtrip`, `test_live_delegation_to_the_cpu_worker`, `test_exhaustive_battery` concurrency/retrieval cases |

The former 15–32 s module teardown in `test_gateway_goal.py` was a trailing goal
worker; the SSE test now stubs execution (the SSE protocol is what it asserts)
and the module runs in ~2 s. No test was removed.

## 8. Repeatability evidence

Three consecutive default runs after the harness changes:

```
646 passed, 13 deselected in 99.84s
646 passed, 13 deselected in 94.46s
646 passed, 13 deselected in 87.80s
```
