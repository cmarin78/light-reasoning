# Phase 3 Implementation: Context Engine & Inference Orchestration

Status: **implemented** — `src/inference/` implements the deterministic
working context and the local inference path described in
[Context Engine & UX Pipeline](02_context_engine_and_ux_pipeline.md).

---

## 1. Module Map

| Module | Responsibility |
| --- | --- |
| `src/inference/context_assembler.py` | Renders the four-zone 32k working context with byte-invariant Zone 1, deterministic Zone 2 and budget enforcement. |
| `src/inference/llama_server_manager.py` | Supervises the `llama-server` process (argument vector, health polling, graceful shutdown). |
| `src/inference/client.py` | Streaming client with TTFT / throughput / prefix-cache telemetry, plus an offline hardware simulator. |

## 2. `ContextAssembler`

```python
ContextAssembler(prefix_tokens=2048, subgraph_tokens=8192,
                 buffer_tokens=17664, headroom_tokens=4096,
                 prompt_reserve_tokens=2048)

assembler.assemble_context(system_manifest, activated_subgraph,
                           episodic_turns, user_prompt) -> str
assembler.validate_budget(full_prompt, strict=True) -> dict[str, int]
```

### 2.1 Zone layout

| Zone | Marker | Budget |
| --- | --- | --- |
| 1 — immutable prefix | `#<<<ZONE1_IMMUTABLE_PREFIX>>>` | 2,048 |
| 2 — activated subgraph | `#<<<ZONE2_ACTIVATED_SUBGRAPH>>>` | 8,192 |
| 3 — rolling buffer | `#<<<ZONE3_ROLLING_BUFFER>>>` | 17,664 (minus the prompt reserve) |
| 4 — user prompt | `#<<<ZONE4_USER_PROMPT>>>` | prompt reserve (2,048) |

The markers make the zones machine-readable: `extract_zone(prompt, n)` returns
a zone verbatim and `prefix_digest(prompt)` returns the SHA256 of Zone 1 —
the digest the inference client compares to decide whether the resident KV
cache can be reused.

### 2.2 Cache invariance

* Zone 1 is a pure function of the system manifest and is memoised, so it is
  byte-identical across every turn and always a byte-identical *prefix* of
  the rendered prompt.
* Zone 2 is sorted by `(hops, -score, id)` — a total order — so the same
  graph state always renders the same bytes; dead ends are additionally
  listed in a high-priority `⚠️ KNOWN DEAD-ENDS` block and badged in the
  table.
* **Zone 3 is allocated independently of the current prompt.** A buffer
  budget that shrank with the prompt size would shift the rolling content on
  every turn and invalidate the resident KV prefix, which is precisely what
  the cache-invariance rule forbids. The prompt draws from a reserved slice
  (2,048 tokens) instead.

### 2.3 Zone 3 — ordinal question indexing

Zone 3 renders the conversational turns with an explicit role marker. The user
turns additionally carry the 1-based ordinal of the question inside the
conversation, so the model can answer ordinal meta-questions (*"¿cuál fue la
segunda pregunta que te hice?"*) by reading the buffer instead of counting
the messages — a count that the ReAct tool rounds make ambiguous, because
every tool call adds an assistant turn and a `[TOOL]` observation.

```
#<<<ZONE3_ROLLING_BUFFER>>>

# q=N marks the Nth question asked by the user; assistant and tool turns are not questions.
[USER q=1] ¿Qué es el grafo de razonamiento de Synap?
[ASSISTANT] El grafo de razonamiento …
[TOOL] [OBSERVATION] tool=web_search status=success {"results": []}
[USER q=2] Ahora explícame qué es un búfer rodante de contexto.
[ASSISTANT] Un búfer rodante …
#<<<END_ZONE3>>>
```

Design rules:

* **The ordinal is assigned when the turn is recorded**, not when the buffer is
  rendered. `ChatSession` keeps a per-universe counter that only advances on
  `USER` turns, and the value is stored with the turn
  (`question_index`). A render-time counter would renumber the surviving
  questions after the eviction of the older ones (`q=1` would become the
  third question of the conversation), which is exactly the off-by-one the
  indexing is meant to remove.
* **Only the questions of the user consume an ordinal.** The assistant turns
  and the `[TOOL]` observations of the ReAct loop keep the plain role marker,
  so a tool round never shifts the numbering.
* The ordinals are **absolute**: after `reset_universe` (a new conversation)
  the counter restarts at one.
* The zone opens with a one-line legend. It is a `#` comment, not a role
  marker, so it never interferes with the role detection of the buffered
  turns.
* The role-marker parsers are tolerant of the attributes: the synthesis
  reminder of the inference client matches `[USER q=3]` exactly like
  `[USER]`, so the tool-observation detection keeps working.

### 2.4 Token accounting

The assembly path must stay under 5 ms for a full 32k context, so:

* Zone 1 is counted once and cached.
* Zone 2 is counted exactly (the frontier is capped at a few hundred rows).
* Zone 3 reuses the token counts computed by the eviction monitor and adds a
  conservative per-turn overhead; counting the Zone 3 dialogue directly
  costs ~8 ms, which alone would blow the budget. The question ordinal adds
  its own conservative overhead (`_QUESTION_INDEX_OVERHEAD_TOKENS`, 4 tokens
  per indexed user turn: the rendered prefix grows from `[USER] ` to
  `[USER q=123] `), and the legend is counted exactly. The estimate therefore
  never under-counts the rendered zone.
* `validate_budget` performs the exact, zone-by-zone accounting on the
  rendered prompt and raises `ContextBudgetError` above the 27,904-token
  input budget (32,000 total including the 4,096-token generation headroom).

The shared token counter (`pipeline.eviction_monitor.HeuristicTokenCounter`)
uses `re.findall` instead of `re.finditer` (~1.7x faster on 32k contexts).

## 3. `LlamaServerManager`

```python
LlamaServerManager(model_path, draft_model_path=None, host="127.0.0.1",
                   port=8081, ctx_size=32768, threads=16)
manager.build_command() -> list[str]
manager.start() -> None            # non-blocking, output pumped in a thread
manager.wait_until_ready(timeout_sec=30.0) -> bool
manager.stop() -> None              # SIGTERM, SIGKILL fallback
manager.is_running() -> bool
```

The argument vector matches the architecture document:

```
llama-server --model <main.gguf> --ctx-size 32768 --flash-attn
             --cache-type-k q4_0 --cache-type-v q4_0 --paged-attention
             --cont-batching --threads 16 --n-gpu-layers 99 --parallel 1
             --host 127.0.0.1 --port 8081 --metrics
             [--model-draft <draft.gguf> --draft-max 5 --draft-min 1
              --draft-p-min 0.75]
```

`Q4_0` KV cache keeps the 14B model inside the 16 GB VRAM envelope; the
speculative flags are only added when a draft model is configured.

## 4. `InferenceClient`

```python
InferenceClient(base_url="http://127.0.0.1:8080")
await client.stream_completion(prompt, max_tokens=2048, temperature=0.2)
text, metrics = await client.complete(prompt, max_tokens=2048)
client.last_metrics -> InferenceMetrics | None
```

`InferenceMetrics(ttft_ms, tokens_per_sec, total_tokens, prefix_cached)` is
recorded when the stream completes. The prefix-cache flag is derived from the
Zone 1 digest: an unchanged digest means the KV cache of the prefix is still
resident and the prefill only has to process the new tokens.

`SimulatedTransport` implements the same transport interface offline. It
models the RTX 4060 Ti envelope — ~2,200 tokens/s prefill, ~45 ms pointer
advance for a cached prefix, 30-45 tokens/s generation — and compresses the
wall clock with `time_scale`; the reported metrics are the modelled values.

## 5. Compliance Numbers

Measured by `tests/benchmark_phase3.py` (250-node frontier, 150-turn rolling
buffer, 4,888-token immutable prefix):

| Gate | Budget | Measured |
| --- | --- | --- |
| Context assembly (full context) | < 5 ms | **0.60 ms** (avg 0.80 ms, max 1.9 ms) |
| Context assembly (800-row dense subgraph) | — | 3.6 ms |
| Warm TTFT (cached prefix) | < 800 ms | **645 ms** |
| Cold TTFT (uncached) | telemetry | 6,646 ms |
| Generation throughput | 30-45 tok/s | **38.9 tok/s** |
| Prefix cache reuse | required | hit on the warm request |
| Input budget | ≤ 27,904 tokens | 17,208 tokens (within budget) |

```bash
.venv/bin/python tests/benchmark_phase3.py     # JSON compliance report
.venv/bin/python tests/test_phase3_inference.py  # behavioural regression checks
```

## 6. Out of Scope

The llama-server binary and the GGUF model weights are provided by the
operator; the manager only supervises the process. The LLM worker dispatch
that produces the extraction payloads stays in the orchestrator layer
(Phase 2 contract).
