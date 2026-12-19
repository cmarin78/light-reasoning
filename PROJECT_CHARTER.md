# PROJECT CHARTER: UNIVERSAL REASONING GRAPH & INFINITE CONTEXT ORCHESTRATOR ("SYNAP")

## 1. Executive Summary & Core Mission

The modern paradigm of large language model (LLM) reasoning relies on an unsustainable brute-force premise: expanding context windows indefinitely (128k to 2M tokens) and feeding unstructured chronological turns back into the model's self-attention layers. On workstation-class hardware, this approach causes severe prefill latencies (TTFT > 10s), explosive VRAM exhaustion, quadratic computational complexity, and cognitive dilution (attenuation of critical causal reasoning in long context).

**Synap** is chartered to solve this bottleneck. We engineer an **infinite-context reasoning engine** that models human cognitive architecture:
1. A lean, high-velocity **Prefrontal Working Context (32k tokens)** maintained at fixed boundaries to optimize GPU prefix caching and low Time to First Token (TTFT).
2. An **In-Process Universal Knowledge Graph** acting as long-term episodic and semantic memory, continuously populated by background relational extraction workers.
3. A **Spreading Activation Engine** that retrieves relevant subgraphs based on associative graph walks, Hebbian edge decay, and penalty-weighted dead ends.
4. A **Multiverse Branching Architecture** that treats each user session as an isolated universe while enabling cross-universe transfer of validated decisions and failure warnings.

---

## 2. Core Architectural Philosophy: Cognitive Abstraction vs. Brute-Force Stuffing

```
+----------------------------------------------------------------------------------------------------+
|                                    BRUTE-FORCE CONTEXT STUFFING                                    |
| [Turn 1] -> [Turn 2] -> [Turn 3] -> ... -> [Turn 500] (Linear Raw History: 200k+ Tokens)          |
| -> Quadratic TTFT Penalty (15-40s)                                                                 |
| -> Severe Attention Dilution (Lost in the Middle)                                                  |
| -> Inability to prune superseded hypotheses or flag disproven dead ends                            |
+----------------------------------------------------------------------------------------------------+
                                                  vs.
+----------------------------------------------------------------------------------------------------+
|                                SYNAP: COGNITIVE GRAPH ABSTRACTION                                  |
| [Active Window: Fixed 32k Tokens]                                                                  |
|  - Immutable Prefix (~2k) + Dynamic Injected Subgraph (~8k) + Rolling Buffer (~17.7k) + Scratchpad (~4k) |
|                                                  ^                                                 |
|                                       Spreading Activation (<50ms)                                 |
|                                                  |                                                 |
| [Universal Knowledge Graph (KùzuDB in DDR5)] <---+                                                 |
|  - Relational Triples & Invariants (Lossless extraction via background workers)                    |
|  - Dead-End & Penalty Weighted Edges (Never repeat proven failures)                                |
|  - Multi-Session Multiverse Bridges (Cross-universe concept transfer)                              |
+----------------------------------------------------------------------------------------------------+
```

### Guiding Principles:
1. **Never Summarize into Lossy Prose:** Standard recursive summarization produces blurry, hallucinated narrative summaries. Synap decomposes evicted history into typed, relational graph entities (`Concepts`, `Decisions`, `EpisodicEvents`) and strict causal relations (`RESULTED_IN`, `ACTIVATES`, `CORRELATES_WITH`).
2. **Failure is a First-Class Citizen:** In traditional context windows, past errors clutter attention or are erased. In Synap, a disproven hypothesis is explicitly recorded as `FAILED_DEAD_END` and assigned a negative activation weight, guiding the model away from dead ends.
3. **Hardware-Native Co-Design:** Every software contract is tailored to our exact silicon footprint. Zero client-server IPC overhead: embedded in-process C++ engines only.

---

## 3. Hardware Allocation & Operational Baseline

The architecture is tightly coupled to the asymmetric hardware configuration:

```mermaid
graph LR
    subgraph HostSilicon ["Workstation Hardware"]
        direction TB
        GPU["NVIDIA RTX 4060 Ti<br>16 GB VRAM<br>PCIe 4.0 x8"]
        CPU["AMD Ryzen 9 9950X<br>16 Cores / 32 Threads<br>Zen 5 / AVX-512"]
        RAM["128 GB DDR5-5600<br>Quad-Channel Bandwidth<br>ECC Unbuffered"]
        NVMe["PCIe 4.0 NVMe SSD<br>7,000 MB/s Read<br>Direct I/O"]
    end

    subgraph SoftwareMapping ["System Software Stack"]
        direction TB
        LLMRuntime["llama.cpp Master/Worker Cluster<br>• Master: Qwen 2.5 14B Q4_K_M (RTX 4060 Ti, 9.2 GB)<br>• Worker: Qwen 2.5 3B Q8_0 (Ryzen 9950X, 0 MB VRAM)<br>• Paged KV Cache: Q8_0 / FlashAttention-2"]
        AsyncPool["Multi-Threaded Worker Pool<br>• 8x Causal Graph Extraction (Tokio/Ray)<br>• 4x Spreading Activation Engine<br>• 4x ONNX / AVX-512 Vector Embedders"]
        StorageEngine["Embedded Storage Engines<br>• KùzuDB (Graph Buffer Pool: 32 GB)<br>• USearch / HNSW Index (16 GB)<br>• DuckDB Ephemeral WAL (16 GB)"]
        PersistLayer["Persistent State Files<br>• Kùzu Columnar Files<br>• Parquet & DuckDB WAL"]
    end

    GPU --> LLMRuntime
    CPU --> AsyncPool
    RAM --> StorageEngine
    NVMe --> PersistLayer
```

---

## 4. Operational Boundaries & Service Level Agreements (SLAs)

| Operational Domain | Target Metric / SLA | Hard Failure Boundary | Diagnostic / Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Time to First Token (TTFT)** | **< 800 ms** (Cached Context) | > 1,500 ms | Prefix cache invalidation trigger; verify 4k-token boundary stability. |
| **Inference Generation Rate** | **30–45 tokens/sec** | < 20 tokens/sec | Review speculative draft acceptance rate ($\gamma \ge 0.65$ target). |
| **VRAM Consumption** | **≤ 14.5 GB** | ≥ 15.6 GB (OOM Risk) | Truncate generation scratchpad headroom; enforce FP8 KV quantization. |
| **Vector Similarity Lookup** | **< 15 ms** (Top-50 USearch) | > 50 ms | Rebalance HNSW graph parameters ($M=32, ef=128$); check AVX-512 flags. |
| **Spreading Activation Traversal**| **< 35 ms** (2-Hop Walk) | > 80 ms | Cap max activated frontier nodes at $N=250$; apply decay pruning threshold. |
| **Background Turn Extraction** | **< 1,500 ms** / Turn | > 4,000 ms | Scale worker thread pool on Ryzen 9950X; delegate complex turns to MiniMax. |
| **System Memory Footprint** | **≤ 64 GB** (Resident) | > 96 GB | Flush KùzuDB memory-mapped buffer cache; compact HNSW vector segment. |

---

## 5. Architectural Constraints & Zero-Overhead Mandate

1. **Embedded In-Process Storage Only:**
   - **No Neo4j, Redis, Milvus, or JVM instances.** Network socket overhead, serialization tax, and JVM garbage collection pauses are strictly unacceptable.
   - **Graph Engine:** **KùzuDB** (C++ core, in-process, columnar graph database, Cypher dialect).
   - **Vector Engine:** **USearch** or **hnswlib** (lightweight C++ in-memory HNSW, direct Python/Rust bindings).
   - **Episodic Telemetry:** **DuckDB / SQLite** in WAL mode for immutable append-only logs.

2. **Prefix Cache Invariance:**
   - The first $K$ tokens (system prompt, protocol rules, global meta-indexes) must remain strictly byte-identical across requests to maintain GPU KV cache residency. Dynamic injections must always append after the immutable prefix boundary.

3. **Asynchronous Two-Phase Separation:**
   - **Phase 1 (Sync):** Read-only, low-latency path. Vector search + 2-hop graph walk -> context compilation -> LLM stream. Must execute within 50 ms before generation starts.
   - **Phase 2 (Async):** Mutating, compute-heavy path. Multi-threaded background tasks parse output, extract triples, execute KùzuDB write transactions, and update Hebbian weights on the Ryzen 9950X without stalling the user UX.

---

## 6. Governance & Agent Collaboration Framework

Synap Architect and MiniMax operate under a strictly typed master-worker contract:

- **Synap Architect (Antigravity):**
  - Manages the local runtime, state machine transitions, and CLI UX.
  - Enforces schema validity, architectural constraints, and repository cleanliness.
  - Issues explicit JSON-bounded work tasks to MiniMax.
  - Executes AST compilation and unit test audits prior to merging any generated artifact.

- **MiniMax (High-Throughput Generative Worker):**
  - Synthesizes complex multi-hop code migrations and technical documentation.
  - Executes high-volume relational extraction from historical dialog logs.
  - Complies strictly with requested schemas; outputs that violate schema or exceed hardware ceilings are rejected and rolled back automatically.
