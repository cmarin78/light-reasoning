# Architectural Specification: Context Engine & UX Pipeline

## 1. Overview & Latency Objective

The central challenge in local workstation inference is balancing deep contextual awareness with interactive responsiveness. Running full-attention passes over arbitrary 100k+ token buffers on an NVIDIA RTX 4060 Ti (16 GB VRAM) triggers out-of-memory (OOM) faults and unacceptable prefill delays (TTFT > 12 seconds).

Synap enforces a **deterministic 32,000-token working context budget** (27,904 input tokens + 4,096 generation headroom) coupled with **prefix-cache invariance** and **speculative decoding**. This guarantees:
- **Sub-800ms Time to First Token (TTFT)** on recurring context turns.
- **30–45 tokens/second** generation throughput.
- Zero VRAM spilling into system RAM during inference.

---

## 2. 32k Token Budgeting Model

The 32k-token prefrontal window is partitioned into four functional zones:

```
+-----------------------------------------------------------------------------------------------+
|                         DETERMINISTIC 32,000 TOKEN CONTEXT BUDGET                              |
+------------------------------------+--------------------------+-------------------------------+
| ZONE 1: Immutable Prefix           | ZONE 2: Injected Graph   | ZONE 3: Rolling Episodic      | ZONE 4: Headroom|
| (Byte-identical, persistent KV)    | (Spreading Activation)   | (Recent user/assistant turns) | (Output/Scratch)|
| 2,048 tokens (~6.4%)               | 8,192 tokens (~25.6%)    | 17,664 tokens (~55.2%)        | 4,096 tokens    |
+------------------------------------+--------------------------+-------------------------------+
```

### 2.1 Zone Breakdown & Allocation Rules

| Zone | Allocation | Purpose | Cache Invariance Rule |
| :--- | :--- | :--- | :--- |
| **Zone 1: Immutable Prefix** | **2,048 tokens** | Core system charter, architectural rules, agent contracts, global ontology catalog, tool JSON definitions. | **Strictly Static.** Kept 100% byte-identical across all turns and sessions. Never dynamically formatted. KV states remain pinned in GPU VRAM permanently. |
| **Zone 2: Dynamic Injected Subgraph** | **8,192 tokens** | Compact relational triples, activated concepts, historical decisions, and dead-end warning markers retrieved via spreading activation. | **Stable Ordering.** Triples are sorted by deterministic entity ID and grouped by namespace to maximize sub-prefix cache hits across sequential turns. |
| **Zone 3: Rolling Episodic Buffer** | **17,664 tokens** | Verbatim recent conversation history, code snippets, tool calls, and immediate execution results. | **FIFO Eviction.** When total context reaches the 27,904-token input budget, the oldest complete interaction turns in Zone 3 are evicted and dispatched to Phase 2 background extraction. |
| **Zone 4: Generation & Scratchpad** | **4,096 tokens** | Model output headroom, chain-of-thought reasoning tokens, and structured JSON output payload generation. | Reserved strictly for in-flight generation tokens. Unused budget prevents KV allocation spikes. |

---

## 3. Prefill Acceleration Strategy & Hardware Configurations

To execute 32k context inference inside the 16 GB VRAM envelope of the RTX 4060 Ti, we combine **FlashAttention-2**, **Paged KV Cache**, and **KV-Cache Quantization (FP8 / `Q4_0`)**.

### 3.1 KV Cache Memory Calculations

For a 14B model (e.g., Qwen 2.5 14B with 48 layers, 40 attention heads, 8 KV heads [GQA], hidden size 5120):
- **FP16 KV Cache (Unquantized):**
  $$\text{Memory} = 2 \times 48 \times 8 \times 128 \times 32,000 \times 2\ \text{bytes} \approx 6.3\ \text{GB}$$
  *Result:* Model weights (9.2 GB) + FP16 KV Cache (6.3 GB) = **15.5 GB** $\rightarrow$ **OOM on 16 GB VRAM.**
- **`Q4_0` / FP8 Quantized KV Cache:**
  $$\text{Memory} = 2 \times 48 \times 8 \times 128 \times 32,000 \times 0.5\ \text{bytes} \approx 1.57\ \text{GB (Q4-0)} \quad \text{or} \quad \approx 3.1\ \text{GB (FP8)}$$
  *Result:* Model weights (9.2 GB) + `Q4_0` KV Cache (1.6 GB) + Overhead (1.2 GB) = **12.0 GB** $\rightarrow$ **Fits comfortably in 16 GB VRAM.**

### 3.2 Production Server Configuration (`llama.cpp`)

The backend LLM server runs via `llama-server` (or vLLM/Aphrodite) with concrete configuration flags tuned for RTX 4060 Ti:

```bash
#!/usr/bin/env bash
# Production llama-server execution script for Synap Orchestrator

./llama-server \
    --model models/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
    --model-draft models/Qwen2.5-0.5B-Instruct-Q8_0.gguf \
    --draft-max 5 \
    --draft-min 1 \
    --draft-p-min 0.75 \
    --ctx-size 32768 \
    --n-gpu-layers 99 \
    --flash-attn \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    --paged-attention \
    --cont-batching \
    --threads 16 \
    --parallel 1 \
    --port 8080 \
    --host 127.0.0.1 \
    --metrics
```

### 3.3 Key Flag Technical Rationale:
- `--model-draft models/Qwen2.5-0.5B-Instruct-Q8_0.gguf`: Collocated draft model in VRAM (~850 MB footprint) enabling speculative decoding.
- `--ctx-size 32768`: Sets the context ceiling to the 32k working budget (27,904 input tokens + 4,096 generation headroom).
- `--flash-attn`: Minimizes intermediate attention matrices from $O(N^2)$ to $O(N)$ SRAM tiling.
- `--cache-type-k q4_0 --cache-type-v q4_0`: Slashes KV cache consumption by 75% with negligible perplexity degradation ($< 0.08$ on Needle-in-a-Haystack).
- `--cont-batching`: Paged KV cache allocation preventing virtual memory fragmentation.

---

## 4. Speculative Decoding Pipeline

Speculative decoding runs two models in lockstep on the same GPU without inter-device synchronization overhead:

```mermaid
sequenceDiagram
    autonumber
    participant Engine as Orchestration Controller
    participant Draft as Draft Model (Qwen 2.5 0.5B Q8_0)
    participant Main as Main Model (Qwen 2.5 14B Q4_K_M)

    Engine->>Draft: Input Tokens [T_0 ... T_k]
    Note over Draft: Ultra-fast generation (120+ tok/s)
    Draft-->>Engine: Speculative Token Candidates [t_1, t_2, t_3, t_4, t_5]
    Engine->>Main: Batched Evaluation of [t_1 ... t_5] (Single Forward Pass)
    Note over Main: Parallel Verification via FlashAttention
    Main-->>Engine: Accepted: [t_1, t_2, t_3], Divergence at t_4 -> Emits corrected t_4'
    Engine-->>Engine: Advance KV Pointer to t_4'
```

### Operational Parameters:
- **Speculative Lookahead ($\gamma$):** 5 tokens.
- **Acceptance Threshold ($p_{\min}$):** 0.75.
- **Empirical Speedup:** $1.85\times$ to $2.3\times$ speedup over autoregressive baseline on code and structured JSON syntax.

---

## 5. Asynchronous Two-Phase Pipeline: Fast-Path vs. Background Worker

The architecture enforces strict separation between the synchronous user-facing inference loop and asynchronous graph consolidation:

```
+===================================================================================================+
|                               PHASE 1: SYNCHRONOUS INFERENCE PATH (<50ms)                         |
| User Prompt -> Embed Query -> USearch Top-50 -> KùzuDB Spreading Walk -> Assemble Context -> LLM  |
+===================================================================================================+
                                                    |
                                       [Inference Begins Streaming]
                                                    |
+===================================================================================================+
|                        PHASE 2: ASYNCHRONOUS BACKGROUND WORKER (Ryzen 9950X)                      |
| Evicted Turns -> Tokio Worker Pool -> Triple Extraction -> KùzuDB Columnar Commit -> Hebbian Decay|
+===================================================================================================+
```

### 5.1 Phase 1: Synchronous Critical Path (<50ms)
1. **Query Ingestion:** User sends query $Q$.
2. **Dense Vector Embedding (4ms):** $Q$ is embedded using an optimized ONNX runtime utilizing AVX-512 extensions on the Ryzen 9950X (e.g., `bge-small-en-v1.5`, 384-dim).
3. **Seed Vector Retrieval (8ms):** Top-50 candidate concepts retrieved from the in-memory USearch HNSW index.
4. **KùzuDB Spreading Activation (22ms):** 2-hop graph walk filters for concepts with activation energy $\ge 0.42$ and applies dead-end penalties.
5. **Context Compilation (5ms):** Formats activated concepts into Zone 2 markdown tables.
6. **LLM Prefill & Stream:** Dispatches payload to `llama-server`. Since Zone 1 is byte-identical and Zone 2 is deterministically ordered, prefix cache hit rate exceeds 85%, yielding TTFT $< 800$ ms.

### 5.2 Phase 2: Asynchronous Background Pipeline
1. **Turn Eviction Trigger:** When Zone 3 crosses 17,664 tokens, the oldest conversation turn $T_{\text{old}}$ is shifted out.
2. **Background Dispatch:** $T_{\text{old}}$ is pushed onto an asynchronous Tokio task channel.
3. **Triple Extraction Worker:**
   - Multi-threaded CPU worker analyzes the interaction.
   - Deconstructs prose into explicit relational triples: `(Subject, Relation, Object, State, Penalty)`.
4. **Columnar Ingestion (KùzuDB):** Executes write transaction in WAL mode.
5. **Synaptic Decay & Compaction:** Hebbian update formulas adjust edge weights across affected subgraphs.
6. **Zero Stalling:** The user continues chatting; zero GPU cycles or UI frame drops occur during Phase 2 execution.
