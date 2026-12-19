# Development Roadmap & Milestone Deliverables

## 1. Roadmap Architecture

The engineering plan for Synap is organized into four sequential phases, progressing from the embedded data substrate to the full multi-session cognitive reasoning engine.

```mermaid
gantt
    title Synap Implementation Roadmap
    dateFormat  YYYY-MM-DD
    section Phase 1: Substrate
    KùzuDB Schema & In-Process DDL            :done,    p1_1, 2026-11-15, 7d
    USearch / HNSW In-Memory Vector Core      :active,  p1_2, after p1_1, 7d
    DuckDB WAL Episodic Logging               :         p1_3, after p1_2, 5d
    section Phase 2: Extraction
    Tokio / Ray Multi-Threaded Worker Pool    :         p2_1, after p1_3, 8d
    MiniMax Extraction Protocol Validation    :         p2_2, after p2_1, 6d
    Hebbian Synaptic Decay Engine             :         p2_3, after p2_2, 7d
    section Phase 3: KV & Inference
    llama-server Speculative Decoding Setup   :         p3_1, after p2_3, 7d
    Prefix-Cache Invariance Validation        :         p3_2, after p3_1, 5d
    Paging & FP8/Q4_0 KV Stress Testing       :         p3_3, after p3_2, 6d
    section Phase 4: Multiverse
    Universe Boundary Isolation Engine        :         p4_1, after p3_3, 8d
    Cross-Universe Canonical Entity Bridges   :         p4_2, after p4_1, 7d
    Dead-End Penalty Propagation & Benchmarks :         p4_3, after p4_2, 7d
```

---

## 2. Phase Breakdown

### Phase 1: Embedded Graph Substrate & Schema Foundation
- **Deliverables:**
  - Complete KùzuDB initialization modules (`src/storage/kuzu_graph.py`).
  - DDL creation scripts for `Universe`, `Concept`, `EpisodicEvent`, and `Decision`.
  - USearch HNSW integration for AVX-512 accelerated vector similarity search (`src/storage/vector_index.py`).
  - DuckDB WAL engine for append-only raw conversational transcripts (`src/storage/episodic_log.py`).
- **Verification Gates:**
  - 100,000 node creation benchmark executing in $< 2.5$ seconds.
  - 1-hop and 2-hop traversal query latency $< 20$ ms over 500,000 synthetic edges.
- **Status:** implemented — see [Phase 1 Storage Implementation](../architecture/05_phase1_storage_implementation.md).
  `tests/benchmark_phase1.py` measures 10,000 concepts + 25,000 edges in 0.64 s and a
  two-hop spreading activation in 8–12 ms.

### Phase 2: Async Extraction & Ingestion Pipeline
- **Deliverables:**
  - Multi-threaded CPU background worker pool utilizing the 32 threads of the Ryzen 9950X.
  - Turn eviction monitor tracking the 17,664-token Zone 3 boundary.
  - Structured extraction parser implementing the `MiniMaxTripleExtractionResponse` JSON contract.
  - Background Hebbian decay and reinforcement background daemon.
- **Verification Gates:**
  - Evicted turn processing time $< 1,500$ ms per turn.
  - Background extraction causes $0\%$ drop in concurrent LLM streaming generation rate.
- **Status:** implemented — see [Phase 2 Pipeline Implementation](../architecture/06_phase2_pipeline_implementation.md).
  `tests/benchmark_phase2.py` ingests 224 evicted turns with a 134 ms worst-case
  per-turn latency (budget 1,500 ms) and a 0.03 ms worst-case enqueue (budget 1 ms).

### Phase 3: KV-Cache Tuning & Prefix Cache Validation
- **Deliverables:**
  - Collocated `llama-server` runtime script running Qwen 2.5 14B `Q4_K_M` paired with Qwen 2.5 0.5B `Q8_0` speculative draft model.
  - FlashAttention-2 and PagedAttention configuration with `--cache-type-k q4_0` and `--cache-type-v q4_0`.
  - Static 2k-token Zone 1 prefix lock verification suite.
  - 32k dynamic context assembler with deterministic sorting for Zone 2 subgraphs.
- **Verification Gates:**
  - Time to First Token (TTFT) $< 800$ ms on 32k context turns.
  - VRAM ceiling strictly $\le 14.8$ GB during continuous 4k output generation.
  - Speculative decoding acceptance rate $\gamma \ge 0.65$, yielding $>30$ tok/s generation.
- **Status:** implemented — see [Phase 3 Context Engine Implementation](../architecture/07_phase3_context_engine_implementation.md).
  `tests/benchmark_phase3.py` assembles the full working context in 0.60 ms
  (budget 5 ms) with a 645 ms warm TTFT (budget 800 ms) and 38.9 tok/s
  generation. The VRAM ceiling and the speculative acceptance rate require the
  real `llama-server` and the GGUF weights, which stay operator-provided.
  Acceptance was measured on the real stack in
  [Speculative acceptance](../tasks/speculative-acceptance.md): 91.7-93.5% with
  the 0.5B draft, but the running master does not actually enable speculative
  decoding because `--spec-type` is never passed; see that report for the
  proposed one-line fix.

### Phase 4: Full Multi-Session Multiverse Engine
- **Deliverables:**
  - Multi-universe namespace partitioning and session branching mechanism.
  - Canonical cross-universe entity resolution and semantic linking.
  - Dead-end penalty propagation: negative activation spreading suppressing failed paths.
  - Comprehensive cognitive benchmark suite comparing Synap against standard naive long-context LLMs.
- **Verification Gates:**
  - Zero cross-talk or episodic leakage between isolated universes.
  - 100% prevention rate on repeating previously recorded `FAILED_DEAD_END` actions in subsequent universes.
- **Status:** implemented — see [Phase 4 Multiverse Implementation](../architecture/08_phase4_multiverse_implementation.md).
  `tests/benchmark_phase4.py` resolves cross-universe warnings in 11.1 ms over a
  25,000-concept ontology shared by 50 universes (budget 15 ms) with zero
  episodic leakage between universes.

### CLI Layer: Synap Interactive Console
- **Deliverables:**
  - `synap chat` — interactive streaming REPL inside a universe with live telemetry and cross-universe dead-end panels.
  - `synap session list|fork` — universe lifecycle, lineage and branch snapshots.
  - `synap graph stats|dead-ends` — inspection of the reasoning graph.
  - `synap server start|stop|status` — supervision of the `llama-server` process.
- **Verification Gates:**
  - Fast path (embed → retrieve → spreading activation → warnings → context assembly) $< 50$ ms.
  - The console works offline via the `SimulatedTransport` fallback.
- **Status:** implemented — see [Synap CLI Implementation](../architecture/09_synap_cli_implementation.md).
  `tests/benchmark_cli.py` measures a 14.5 ms worst-case fast path over a
  2,000-concept graph (budget 50 ms).

### Gateway Layer: Embedded Cognitive UI
- **Deliverables:**
  - `src/gateway/server.py` — OpenAI-compatible `/v1/chat/completions` with SSE streaming and `X-Synap-Universe` routing.
  - `src/gateway/static/index.html` — zero-build ChatGPT-style SPA with universe switcher, dead-end panels and live telemetry.
- **Verification Gates:**
  - `GET /` returns HTTP 200 with `text/html`.
  - `pytest tests/` passes 100 %; `mypy --strict src tests` reports no error.
- **Status:** implemented — see [Synap Gateway UI Implementation](../architecture/10_synap_gateway_ui_implementation.md).
  `pytest tests/` collects 37 tests, all passing.

### Retrieval Layer: CPU Cross-Encoder Reranker
- **Deliverables:**
  - `src/retrieval/reranker.py` — quantised ONNX cross-encoder on the CPU execution provider with a deterministic lexical fallback.
  - Wider SearXNG pool reranked before the results reach the model.
  - Associative retrieval (concepts and rolling buffer turns) reranked against the last user turn.
- **Verification Gates:**
  - Reranking latency $< 30$ ms for a batch of ten candidates; 0 MB of VRAM.
  - `mypy --strict src tests` reports no error.
- **Status:** implemented — see [CPU Reranker Implementation](../architecture/11_cpu_reranker_implementation.md).
  The lexical backend scores ten candidates in under a millisecond and the
  fast path stays at 1.5 ms; the ONNX backend activates with the optional
  `synap[rerank]` extra.

### Future Horizon: Multimodal Sensory Subsystems & Biometric Personalization
- **Concept:** Endow Synap with real-time bidirectional perceptual channels and persistent biometric identity recognition, allowing direct spoken dialogue, facial recognition, and continuous personalization from shared interaction history.
- **Subsystems:**
  - **Audition (STT & Audio Streaming):** Low-latency local transcription (e.g. Whisper.cpp / Moonshine ONNX on CPU) feeding episodic user turns directly into the gateway.
  - **Voice (TTS Synthesizer):** Expressive local neural text-to-speech (e.g. Piper / Kokoro ONNX) streaming audio tokens concurrent with text generation.
  - **Vision & Facial Recognition (Identity Grounding):** Lightweight edge biometric feature extraction (e.g. InsightFace / MobileFaceNet ONNX on CPU) mapping detected faces into persistent `User` nodes in KùzuDB.
  - **Continuous Personalization (Dialogue Learning):** Dialogue turns and extracted concepts/decisions linked directly to the identified `User` entity, applying Hebbian reinforcement to adapt to user preferences and idioms over time.
- **Design Constraint:** Biometric, audio, and visual preprocessing offloaded strictly to CPU / AVX-512 and peripheral threads, injecting concise declarative identity into Zone 2 while preserving the dedicated 14.8 GB GPU VRAM envelope and 100% of the Zone 1 KV cache prefix.
- **Status:** planned (future roadmap) — see [Multimodal Sensory & Biometric Identity Architecture](../architecture/13_multimodal_sensory_and_biometric_architecture.md).

### Future Horizon: Universal Workspace Indexer & Multi-Format Project Explorer
- **Concept:** Enable Synap to explore projects containing thousands of heterogeneous files (source code, `.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.parquet`, `.log`) without context saturation or VRAM overhead.
- **Subsystems:**
  - **Code AST & Symbol Skeletonizer:** Extracts class/function signatures, docstrings, and `DEPENDS_ON` / `INVOKES` edges into **KùzuDB**.
  - **DuckDB Zero-Copy Tabular Profiler:** Extracts column schemas, statistical summaries (`SUMMARIZE`), and executes analytical SQL queries directly over `.csv`, `.json`, and `.parquet` datasets without dumping rows into the LLM context.
  - **Offset-Indexed Semantic Chunker:** Splits unstructured `.txt`, `.md`, and `.log` files into 512-token windows indexed in **USearch HNSW** + **CPU Cross-Encoder Reranker** with byte-offset pointers.
  - **3-Tier Progressive Zoom MCP Protocol:** `workspace_map` (Atlas) $\rightarrow$ `workspace_query` (Compass: SQL / Cypher / Hybrid) $\rightarrow$ `workspace_inspect` (Microscope: surgical line slices), strictly bounding observations to $\le 1,200$ tokens per call.
- **Status:** implemented — see [Universal Workspace Indexer Architecture](../architecture/14_universal_workspace_indexer_architecture.md) (`src/workspace/indexer.py`, `src/mcp/tools/workspace.py`, `tests/test_workspace_indexer.py`).

---

## 3. Key Performance Indicators (KPIs) and Target Envelopes

| Metric | Target SLA | Benchmark Environment | Failure Threshold |
| :--- | :--- | :--- | :--- |
| **TTFT (Prefix Cached)** | **< 800 ms** | 32,000 active tokens, RTX 4060 Ti | > 1,500 ms |
| **TTFT (Cold Query)** | **< 2,200 ms** | Uncached query prefill (Zone 2+3 new) | > 4,000 ms |
| **Inference Throughput** | **30–45 tok/s** | Speculative Decoding (14B Main + 0.5B Draft) | < 20 tok/s |
| **Spreading Activation Latency** | **< 35 ms** | 2-hop traversal over 250k graph edges | > 80 ms |
| **Vector Similarity (Top-50)** | **< 15 ms** | USearch HNSW, 384-dim, 100k items | > 40 ms |
| **Background Turn Extraction** | **< 1,500 ms** | 8 worker threads on Ryzen 9950X | > 4,000 ms |
| **Peak GPU VRAM Utilization** | **≤ 14.5 GB** | Full 32k KV cache (27,904 input + 4,096 generation) | ≥ 15.6 GB (OOM) |
| **System DDR5 RAM Footprint** | **≤ 64 GB** | KùzuDB buffer (32 GB) + HNSW (16 GB) + OS | > 96 GB |
