# Phase 2 Implementation: Asynchronous Extraction & Ingestion Pipeline

Status: **implemented** — `src/pipeline/` implements the background digestion
path described in
[01_memory_and_graph_topology.md](01_memory_and_graph_topology.md) (§5),
[02_context_engine_and_ux_pipeline.md](02_context_engine_and_ux_pipeline.md) (§5.2)
and the extraction contract of
[04_agent_protocol_synap_minimax.md](04_agent_protocol_synap_minimax.md) (§2.2).

---

## 1. Module Map

| Module | Responsibility |
| --- | --- |
| `src/pipeline/eviction_monitor.py` | Zone 3 rolling buffer: token accounting, FIFO turn eviction at the 31,520-token watermark. |
| `src/pipeline/triple_extractor.py` | `MiniMaxTripleExtractionResponse` audit gate, extraction prompt builder, offline heuristic extractor. |
| `src/pipeline/hebbian_decay.py` | Temporal synaptic decay, Hebbian reinforcement and pruning/compaction. |
| `src/pipeline/async_worker.py` | Bounded queue + `ThreadPoolExecutor` background workers: WAL logging, extraction, graph ingest, periodic decay. |

## 2. Contracts

### 2.1 `EvictionMonitor`

```python
EvictionMonitor(token_limit=31_520, tokenizer_name="cl100k_base")
monitor.add_turn(turn_id, role, content, timestamp) -> list[dict]   # evicted turns
monitor.get_active_buffer() -> list[dict]
monitor.current_token_count() -> int
```

* Token counting uses `tiktoken` when it is installed **and** its BPE file is
  available offline; otherwise it falls back to a deterministic estimator
  (words charged `ceil(len / 4)` tokens, punctuation one token each) that
  tracks `cl100k_base` within ~10 % for English prose. The fallback never
  performs network I/O, so the inference loop never blocks on a tokenizer
  download.
* Eviction is FIFO: turns leave the buffer oldest-first until the watermark is
  satisfied again. Each evicted turn carries `id`, `role`, `content`, `tokens`
  and `timestamp`.

### 2.2 `TripleExtractor`

```python
extractor.parse_and_validate(payload) -> dict            # audit gate
extractor.build_extraction_prompt(evicted_turns, universe_id) -> str
extractor.heuristic_extract(turn_text, universe_id) -> dict
```

* `parse_and_validate` enforces the `MiniMaxTripleExtractionResponse` schema:
  required keys, concept/decision state enums, `penalty_weight ∈ [0, 2]`,
  relation type enum, relation `weight ∈ [0, 1]`, `outcome_status` enum. It
  normalises every identifier to snake_case, collapses duplicates and raises
  `ExtractionValidationError` listing *all* violations at once.
* `build_extraction_prompt` embeds the verbatim JSON schema, the state
  enums, the penalty semantics and the evicted turns.
* `heuristic_extract` is the offline fallback: it detects decisions (and
  reverts, which become `REJECTED`), code blocks, backticked identifiers,
  multi-word title-case entities and failure sentences (which become
  `FAILED_DEAD_END` concepts with `penalty_weight = 1.0`), and links entities
  that co-occur in the same sentence. It is deterministic: the same text
  always yields the same `task_id` (UUIDv5 over the content digest).

### 2.3 `HebbianDecayEngine`

```python
HebbianDecayEngine(kuzu_engine, default_lambda=0.015, alpha=0.12, prune_threshold=0.01)
engine.decay_cycle(universe_id, current_time) -> {"updated_edges": int, "pruned_edges": int}
```

The weight law of the architecture doc is applied per edge:

$$W_{ij}(t) = W_{ij}(0)\cdot e^{-\lambda\Delta t} + \alpha\cdot\ln(1 + \text{co\_occurrences}_{ij})$$

`Δt` is the elapsed time in hours since the last co-activation. The Hebbian
term is a bonus a pair *earns* by co-activating, so it is granted only when
the edge co-activated since the previous cycle (detected through the
`co_occurrences` counter); a synapse that has not co-activated decays purely
exponentially. Two consequences:

* the cycle is stable — an unconditional bonus would drive every edge to 1.0
  within a handful of cycles;
* stale synapses fall below the 0.01 prune threshold and are deleted by the
  compaction pass.

Updated weights are bounded to `[0.01, 1.0]`.

### 2.4 `AsyncExtractionPipeline`

```python
AsyncExtractionPipeline(kuzu_engine, episodic_wal, max_workers=8, queue_size=1000)
pipeline.enqueue_evicted_turns(universe_id, turns, raw_payload=None) -> None
pipeline.pending_tasks() -> int
pipeline.start() -> None
pipeline.shutdown(wait=True) -> None
```

* `enqueue_evicted_turns` only allocates and hands the batch to a bounded
  `queue.Queue` — it never touches the database, so the synchronous inference
  loop is unaffected (measured: **0.03 ms** per enqueue).
* Eight worker threads run `_worker_loop`: pop batch → write the raw turns to
  the episodic WAL → extract triples (worker payload, or the heuristic
  fallback) → validate against the audit gate → ingest concepts, decisions and
  relations → every `decay_interval_batches` batches run a Hebbian decay
  cycle.
* A saturated queue sheds the *oldest* batch (counted as
  `batches_dropped`) so the freshest context is always processed.
* A payload that violates the contract fails only its own batch
  (`batches_failed`); the worker pool survives and keeps draining.

## 3. Threading Model

KùzuDB permits a single write transaction at a time, so `KuzuGraphEngine`
was made thread-safe:

* writes run on one connection guarded by a re-entrant lock, and every
  transaction holds the lock for its whole duration (no interleaving);
* reads run on per-thread connections, so the Phase 1 spreading-activation
  path never queues behind a background commit;
* the DuckDB episodic log serialises its statements behind its own lock.

Extraction (the expensive, parallelisable part) happens outside the graph
lock; only the commits are serialised.

## 4. Compliance Numbers

Measured by `tests/benchmark_phase2.py` (500 simulated turns overflowing the
31,520-token Zone 3 buffer, 8 workers, embedded engines):

| Gate | Budget | Measured |
| --- | --- | --- |
| Background ingestion per turn (worker-side) | < 1,500 ms | **134 ms** max |
| Background ingestion per turn (end-to-end, eviction → commit) | < 1,500 ms | **372 ms** max |
| `enqueue_evicted_turns` | < 1.0 ms | **0.03 ms** max |
| Evicted turns ingested | 224 / 224 | **224 / 224** (0 failed batches) |
| Zone 3 overflow | must evict | **224 turns evicted**, buffer back under the watermark |

```bash
.venv/bin/python tests/benchmark_phase2.py     # JSON compliance report
.venv/bin/python tests/test_phase2_pipeline.py  # behavioural regression checks
```

Both scripts add `src/` to `sys.path` and import the packages as `storage.*`
and `pipeline.*`; no installation step is required.

## 5. KùzuDB Engine Constraints (inherited from Phase 1)

1. **`UNWIND` + `SET` writes only one row.** A statement of the form
   `UNWIND $rows AS row MATCH (...) SET r.weight = row.weight` updates a
   single edge (the last one), silently. Every weight update and every
   reinforcement therefore uses the staged hash-join formulation
   (`MATCH (p:stage), (s)-[r]->(t) WHERE p.src = s.id AND p.tgt = t.id SET
   ...`), which writes all rows.
2. **`UNWIND` + `MERGE` is correct** (node and rel tables) and is used for
   the bulk concept/event upserts and the `CONTAINS` links.
3. **DDL takes a catalog lock.** Staging tables are created once at engine
   initialisation and reused; creating and dropping them per batch
   serialised the workers and inflated the per-turn latency by an order of
   magnitude (22 s → 3 s for the same workload).
4. **Per-row primary-key lookups degrade into scans.** Bulk paths never
   resolve endpoints per row; they use the `COPY` bulk loader or a hash join.

## 6. Out of Scope

The LLM worker dispatch (a `MiniMax` client, the audit-gate retry loop and
the git rollback procedure of the agent protocol) belongs to the orchestrator
layer; the pipeline accepts an already-extracted payload through
`raw_payload` and validates it against the same contract.
