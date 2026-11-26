# Synap CLI: Interactive Console & Runtime Orchestrator

Status: **implemented** — `src/cli/` exposes the whole stack through the
`synap` console script (`synap = "cli.main:app"`).

---

## 1. Module Map

| Module | Responsibility |
| --- | --- |
| `src/cli/display.py` | Rich rendering: banner, dead-end warning panel, telemetry badge, live markdown streaming. |
| `src/cli/chat_session.py` | `ChatSession` binds the multiverse, storage, inference and pipeline layers into one conversational loop. |
| `src/cli/main.py` | Typer application: `chat`, `session`, `graph`, `server`. |

## 2. Commands

```bash
synap chat [--universe-id univ-001] [--simulated] [--server-url URL] [-m "message"]
synap session list
synap session fork <parent-universe-id> <new-universe-id>
synap graph stats [--domain engineering]
synap graph dead-ends
synap server start | stop | status
```

* **chat** — streams the reply token by token, prints the telemetry badge
  (`TTFT: 640ms | Speed: 38 tok/s | Prefix Cache: HIT | Universe: univ-001`)
  and the cross-universe dead-end panel. Inside the REPL, a rich predictive
  prompt layer (`src/cli/prompt.py`) provides real-time autocomplete and syntax
  highlighting for the complete slash command suite:
  - `/goal <objective>`: autonomous multi-task execution with disk audit.
  - `/think <query>` / `/think:deep <query>`: MCTS parallel universe branching.
  - `/command <cmd>`: safe host system diagnostics (`nvidia-smi`, `git`, `df`, `free`, `synap`, etc.).
  - `/fork <id> [name]`: fork active reasoning universe.
  - `/reflect`: manual procedural memory consolidation.
  - `/stats`, `/warnings`, `/help`, `/clear`, `/exit`.
  See [Interactive Slash Commands & System Diagnostics](21_interactive_slash_commands_and_diagnostics.md).
* **session** — lists the universes with their turn, event and decision counts
  and their lineage; forks a branch with snapshot inheritance.
* **graph** — reports the concept/edge/universe/dead-end counters (optionally
  scoped to a domain) and lists the recorded dead ends with their origin
  universe and verified rationale.
* **server** — supervises `llama-server`: `start` launches it detached and
  records its pid/port in `./data/synap_server.json`, `stop` terminates it
  (SIGTERM → SIGKILL) and `status` reports the process and its health.

## 3. The Turn Loop

```
user prompt
   │  embed (LocalHashEmbedder, 384-d)
   │  USearch top-10 retrieval                    ┐
   │  KùzuDB two-hop spreading activation         │ fast path < 50 ms
   │  cross-universe dead-end warnings            │
   │  four-zone context assembly (ContextAssembler)┘
   ▼
llama-server streaming  →  rich live markdown
   │
   ▼
turn recorded in the EvictionMonitor → evicted turns → AsyncExtractionPipeline (non-blocking)
```

* **Fast path** — everything before the first token is synchronous and
  budgeted at < 50 ms.
* **Streaming** — `InferenceClient.stream_completion` yields the chunks as
  they arrive; `render_markdown_stream` renders them in a `rich` live region.
* **Background** — the turn is appended to the rolling buffer; once the
  31,520-token watermark is exceeded, the evicted turns are handed to the
  asynchronous extraction pipeline with a non-blocking enqueue.
* **Question ordinals** — the session keeps a per-universe counter that only
  advances on `USER` turns and stores the value with the turn
  (`question_index`). Zone 3 renders it as `[USER q=N]`, which lets the model
  answer ordinal meta-questions ("¿cuál fue la segunda pregunta que te
  hice?") deterministically; the tool observations and the intermediate
  assistant turns never consume an ordinal. See
  [Phase 3 Context Engine](07_phase3_context_engine_implementation.md).
* **Offline fallback** — when `llama-server` does not answer on
  `/health`, the session transparently switches to `SimulatedTransport`
  (RTX 4060 Ti envelope: 2,200 tok/s prefill, 45 ms cached-prefix advance,
  38 tok/s generation), so the REPL works out of the box.

### Embeddings

`LocalHashEmbedder` is a deterministic, dependency-free hashed bag-of-tokens
encoder. It keeps the CLI fully functional offline and reproducible; a
production deployment swaps it for the ONNX `bge-small-en-v1.5` encoder of
the context architecture doc without touching the rest of the pipeline.

## 4. Compliance Numbers

Measured by `tests/benchmark_cli.py` (2,000 concepts, 4,000 correlation
edges, 40 iterations):

| Gate | Budget | Measured |
| --- | --- | --- |
| Fast path (max) | < 50 ms | **14.5 ms** (avg 4.8 ms, p95 7.8 ms) |
| — retrieval | — | 0.29 ms |
| — spreading activation | — | 2.23 ms |
| — cross-universe transfer | — | 2.03 ms |
| — context assembly | — | 0.17 ms |
| Latency until the first token | — | 9.5 ms avg (simulated server) |

```bash
.venv/bin/python tests/benchmark_cli.py   # JSON compliance report
.venv/bin/python tests/test_cli.py        # CLI regression checks
```

## 5. Packaging Note

The repository is a `src/`-layout project: `src/` is the import root, so the
packages are installed as `storage`, `pipeline`, `inference`, `multiverse` and
`cli`, and the console script entry point `cli.main:app` resolves. The
`mypy` configuration mirrors that layout (`mypy_path = "src"`).

The scripts under `tests/` add `src/` to `sys.path` themselves, so no
installation step is required to run the test suite.
