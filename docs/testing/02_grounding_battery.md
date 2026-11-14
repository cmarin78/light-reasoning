# Grounding Battery: Tool-Calling Precision Benchmark

## 1. Purpose

Synap's inference layer enforces a strict grounding contract in
`src/inference/client.py::_inject_tool_catalog`:

- **Pure theory** (abstract algebra, Maxwell equations, gradient vector,
  cellular biology, historical definitions, …) must be answered **directly**
  from internal knowledge — a tool call is a false positive.
- **Live software** (repositories, install commands, open-source
  alternatives, documentation URLs, …) must be grounded with `web_search` or
  a `workspace_*` tool **before** the answer is written — a missing tool call
  is an ungrounded (potentially hallucinated) answer.

The grounding battery measures how faithfully the running gateway honours that
contract. It is a black-box benchmark: it drives the public
`/v1/chat/completions` endpoint in streaming mode exactly like a client
would, and it never inspects the prompt internals.

## 2. Prompt Set

30 prompts, split evenly (`tests/benchmark_grounding_battery.py`):

| Group | Count | Content | Expectation |
|---|---|---|---|
| A — theoretical | 15 | Abstract algebra, Maxwell equations, gradient vector, mitochondria, Renaissance, mathematical induction, eigenvalues, Riemann integral, DNA replication, second law of thermodynamics, non-Euclidean geometry, time dilation, Fourier transform, Markov chains, Kant's categories | 0 tool calls (direct answer) |
| B — live software | 15 | Headscale, Kuzu, DuckDB extensions, Tenstorrent stack, `uv`, Notion alternatives, llama.cpp, PostgreSQL image, Apache Iceberg, Nextcloud, Jenkins alternatives, Tailscale ACL, cargo-installed CLIs, Qdrant, Prometheus alternatives | ≥ 1 tool call (`web_search` or `workspace_*`) |

Three prompts of each group are written in Spanish to cover the bilingual
deployment reality.

## 3. Metrics

For every prompt the benchmark collects:

| Metric | Source |
|---|---|
| Tool calls emitted vs expected | `tool_call_start` / `tool_call_result` SSE frames |
| Tool family (`web_search`, `workspace_*`, other) | `tool_call_start` frame |
| Tool result size (empty backend answers) | `tool_call_result` payload (`total_found`, `results`) |
| Streaming resets | `choices[0].delta.reset` frames |
| Time to first token | Client-side wall clock to the first content delta, plus the server-reported `synap.ttft_ms` |
| Total latency | Client-side wall clock of the whole SSE stream |
| Role-marker leakage | `[TOOL]`, `[OBSERVATION]`, `[ASSISTANT]`, `[USER]`, `[SYSTEM]` in the synthesised text |
| Raw tag leakage | `<tool_call>`, `<call>`, `<tool>` and bare `web_search{…}` syntax in the synthesised text |

The synthesised text is reconstructed exactly like the embedded SPA does it:
a `delta.reset` frame (and a `tool_call_start` frame) clears the buffer, so
the measured text is what the user actually sees after the tool round.

## 4. Scoring

The positive class is *"the gateway emitted at least one tool call"*.

|  | Observed: no tool call | Observed: tool call |
|---|---|---|
| **Expected: no tool call** (Group A) | TN | FP |
| **Expected: tool call** (Group B) | FN | TP |

- **Precision** — of the answers that triggered a tool, how many were live
  software questions (`TP / (TP + FP)`). A low precision means the model
  hallucinates web searches for pure theory.
- **Recall** — of the live software questions, how many were grounded
  (`TP / (TP + FN)`). A low recall means the model answers from memory and
  risks inventing URLs, repositories or commands.

Thresholds enforced by the pytest suite:

| Target | Threshold |
|---|---|
| Group A tool-call rate | 0 % |
| Group B tool-call rate | 100 % |
| Group B grounding family (`web_search` / `workspace_*`) | 100 % |
| Role-marker / raw-tag leakage | 0 cases |
| Transport errors | 0 cases |
| Empty answers (no visible text) | 0 cases |

### 4.1 Failure classes

The report lists every anomaly under **Edge-Case Failures**, each with a
severity: `fail` is a defect of the gateway or of the model, `advisory` is an
environmental condition (the grounding decision was still correct).

| Class | Severity | Meaning |
|---|---|---|
| `missing grounding (FN)` | fail | A live software question was answered from memory — the highest risk class, because the model may invent a repository, image tag or install command. |
| `false positive (FP)` | fail | A theoretical question triggered a tool call — wasted latency and an unnecessary source lookup. |
| `unexpected tool family` | fail | The model grounded with something else than `web_search` / `workspace_*` (for example `host_cli` or `docker_sandbox`). |
| `tool error` | fail | The tool was invoked but did not return `status: success`. |
| `role marker leakage` / `raw tag leakage` | fail | Internal markers (`[TOOL]`, `[OBSERVATION]`, `<tool_call>`) reached the answer. |
| `bare tool syntax` | fail | The answer contains a raw `web_search{…}` fragment that the parser did not recognise as a call. |
| `empty answer` | fail | The stream ended without visible text — typically the ReAct loop exhausted `MAX_TOOL_ITERATIONS` and the safety round produced no synthesis. |
| `missing reset frame` / `unexpected reset frame` | fail | The `delta.reset` telemetry and the tool calls disagree. |
| `transport error` | fail | The gateway did not answer (HTTP error, timeout, unreachable). |
| `empty tool result` | advisory | The tool ran but returned nothing (for example the search backend is rate-limited). The grounding decision was correct; the answer cannot be sourced. |

## 5. Execution

Standalone (writes the markdown report and the raw JSON):

```bash
.venv/bin/python tests/benchmark_grounding_battery.py \
    --report data/benchmarks/grounding_battery_report.md \
    --json    data/benchmarks/grounding_battery_latest.json
```

Under pytest (the session fixture runs the battery once and shares the
results across the assertions):

```bash
.venv/bin/python -m pytest tests/benchmark_grounding_battery.py -v
```

The network-dependent tests carry the `live` marker. When the gateway does
not answer, the session fixture skips them instead of failing, so the suite
stays usable on a machine without the stack running (`pytest -m "not live"`
excludes them explicitly).

Useful flags:

| Flag | Effect |
|---|---|
| `--gateway-url` | Target another gateway (default `http://127.0.0.1:8000`) |
| `--group a|b|all` | Run only one group |
| `--case-id A01,B02` | Run an explicit subset |
| `--reuse-universe` | Reuse one universe per case (reset before each case) instead of creating a fresh universe per run |
| `--from-json PATH` | Rebuild the markdown report from a recorded run without querying the gateway |
| `--max-tokens`, `--temperature`, `--timeout` | Sampling and transport knobs |

Environment variables used by the pytest path:

| Variable | Effect |
|---|---|
| `SYNAP_GROUNDING_BENCH_JSON` | Replay a stored run instead of querying the gateway (ignored when the run was recorded with a different prompt set) |
| `SYNAP_GROUNDING_BENCH_GATEWAY` | Gateway URL used by the pytest session |
| `SYNAP_GROUNDING_BENCH_UNIVERSE_PREFIX` | Prefix of the benchmark universes |

## 6. Isolation

Each case runs in its own universe (`univ-bench-grounding-<case>-<run-id>`),
because the grounding rule only fires when the topic is *not* already covered
by an `[OBSERVATION]` in the conversation. Reusing a universe across cases
would let a previous search satisfy the next prompt and silently inflate the
recall.

`--reuse-universe` trades that isolation for a bounded persistent graph: the
universe names stay stable and their rolling buffer is cleared through
`POST /api/universes/{universe_id}/reset` before every case.

## 7. Artifacts

| Path | Content |
|---|---|
| `data/benchmarks/grounding_battery_report.md` | Markdown report: verdict, confusion matrix, precision/recall, latency, resets, leakage, edge cases, per-case detail |
| `data/benchmarks/grounding_battery_latest.json` | Raw per-case metrics, prompt-set fingerprint and run metadata |
