# Phase 1 Implementation: In-Process Storage Substrate

Status: **implemented** — `src/storage/` implements the substrate described in
[01_memory_and_graph_topology.md](01_memory_and_graph_topology.md).

This document records the delivered modules, their public contracts, the
measured compliance numbers and the KùzuDB engine constraints that shaped the
write paths.

---

## 1. Module Map

| Module | Engine | Responsibility |
| --- | --- | --- |
| `src/storage/kuzu_graph.py` | KùzuDB 0.11 (embedded, in-process) | Canonical property graph: node/rel DDL, parameterized upserts, two-hop spreading activation with dead-end suppression. |
| `src/storage/vector_index.py` | USearch 2.26 (HNSW, `cos`, 384-d, `f32`) | Concept embedding index with cosine similarity search and lossless save/load. |
| `src/storage/episodic_log.py` | DuckDB 2.0 (embedded) | Append-only raw conversational log; SHA256 content hashing. |

No client/server engine, socket or external service is involved: every engine
is loaded into the host process, so a query costs only the query.

## 2. Public Contracts

### 2.1 `KuzuGraphEngine`

```python
KuzuGraphEngine(db_path="./data/kuzu_reasoning_graph", buffer_pool_gb=32, num_threads=16)
```

* Schema is created idempotently from the exact DDL of the architecture doc:
  node tables `Universe`, `Concept`, `EpisodicEvent`, `Decision`; rel tables
  `CONTAINS`, `ACTIVATES`, `CORRELATES_WITH`, `RESULTED_IN`.
* Upserts (all Cypher parameters use `$parameter` notation):
  `upsert_universe`, `upsert_concept`, `upsert_episodic_event`,
  `upsert_decision`, `link_concepts`.
* Relation helpers: `link_universe_contains`, `link_activates`,
  `link_resulted_in`.
* Bulk paths: `upsert_concepts_bulk`, `link_concepts_bulk` (see §4).
* Traversal: `traverse_spreading_activation(seed_scores, damping=0.65,
  max_hops=2, threshold=0.42) -> list[dict]`.

The traversal implements the activation law of the architecture doc:

$$A_i^{(k+1)} = \sigma\!\left(A_i^{(k)} + d\sum_{j\in\mathcal{N}(i)}\frac{W_{ji}}{\sqrt{\deg(j)}}A_j^{(k)} - \gamma_i P_i\right)$$

with $\gamma_i = 1.5$ for `FAILED_DEAD_END` and $\gamma_i = 0.5$ for
`SUPERSEDED`. A node in state `FAILED_DEAD_END` is subtracted from the
propagated energy, is excluded from the returned frontier and never forwards
energy to its own neighbours.

### 2.2 `VectorIndex`

```python
VectorIndex(dimensions=384, metric="cos", capacity=100_000, connectivity=32)
index.add(key: str, vector: np.ndarray) -> None
index.search(query_vector: np.ndarray, top_k: int = 50) -> list[tuple[str, float]]
index.save(path: str) -> None
index.load(path: str) -> None
```

USearch's `cos` metric reports a *distance* ($1 - \cos$), so the module
converts every hit to a similarity in $[-1, 1]$ before returning it. String
keys are mapped onto USearch's native `uint64` key space; the reverse mapping
is persisted next to the index file (`<path>.keys.json`) so `save`/`load` is
lossless.

### 2.3 `EpisodicWAL`

```python
EpisodicWAL(db_path="./data/episodic_wal.duckdb")
wal.append_event(event_id, universe_id, turn_index, role, content) -> str  # SHA256
wal.fetch_turns(universe_id, limit=50) -> list[dict]
```

Schema: `events (id VARCHAR PRIMARY KEY, universe_id VARCHAR, turn_index
INTEGER, role VARCHAR, content TEXT, timestamp BIGINT)`. The log is
append-only; re-using an event id is rejected by the primary key. The graph
layer only stores a `content_hash` plus a `raw_storage_ref` pointer, so the
lossless transcript is never duplicated into the graph.

## 3. Compliance Numbers

Measured by `tests/benchmark_phase1.py` (10,000 concepts, 25,000 correlation
edges, embedded, 16 threads):

| Gate | Budget | Measured |
| --- | --- | --- |
| Bulk ingest (10k concepts + 25k edges) | < 2.0 s | **0.64 s** (0.33 s nodes / 0.31 s edges) |
| Two-hop spreading activation | < 20 ms | **8–12 ms** |
| `FAILED_DEAD_END` suppression | dead ends absent from the frontier | **pass** (dead end and everything behind it suppressed, healthy sibling activated) |
| USearch top-k search | < 15 ms | **0.4 ms** (2,000 × 384-d vectors) |
| HNSW save/load round-trip | lossless | **pass** |

Reproduce with:

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python tests/benchmark_phase1.py   # JSON compliance report
.venv/bin/python tests/test_phase1_storage.py  # behavioural regression checks
.venv/bin/python -m mypy                       # strict type check
```

`tests/benchmark_phase1.py` prints a JSON compliance report and exits non-zero
when a gate fails. `AGY_BUFFER_POOL_GB` (default `4`) and `AGY_NUM_THREADS`
(default `16`) override the runtime sizing used by the benchmark; the engine
itself defaults to the 32 GB buffer pool and 16 traversal threads of the
architecture doc.

## 4. KùzuDB Engine Constraints (and how the write paths react)

Measured on KùzuDB 0.11.3, these are properties of the engine, not of this
codebase, and they dictate the shape of the bulk APIs:

1. **`MERGE` + `ON CREATE` + `ON MATCH` on a rel table aborts the process**
   (segfault / `KU_UNREACHABLE` in `csr_node_group.cpp`) when the pattern is
   driven by `UNWIND` or by a join. `link_concepts` therefore performs the two
   clauses in separate statements, and `link_concepts_bulk` never combines
   them.
2. **`UNWIND` + primary-key lookup degrades into a per-row scan**: 25,000
   edge rows cost 9.7 s with 10,000 concepts in the table versus 0.8 s with
   100 concepts. Bulk ingestion therefore never resolves endpoints per row.
3. **The bulk loader is the fast path**: `COPY CORRELATES_WITH FROM '<csv>'`
   loads 25,000 edges in ~20 ms (≈1,200× faster than per-row `MERGE`) and
   resolves both endpoint primary keys in a single pass. `link_concepts_bulk`
   detects pre-existing edges first, loads only the new ones through `COPY`
   and reinforces the existing ones with the `ON MATCH` semantics of
   `link_concepts` (weight `+0.1`, capped at `1.0`; `co_occurrences + 1`).
4. **KùzuDB requires a primary key on node tables**, which is why staging
   tables cannot drop the index maintenance cost.

## 5. Out of Scope

Phase 2 owns the asynchronous extraction workers, the Hebbian decay daemon
and the multiverse bridging; the Phase 1 substrate only exposes the storage
contracts those workers will drive.
