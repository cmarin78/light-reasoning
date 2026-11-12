# Technical Specification: Stress Testing, QA & Cognitive Validation Framework

## 1. Overview & Evaluation Philosophy

Synap decouples active prefrontal working context (60k tokens) from an in-process persistent knowledge graph (KùzuDB) and vector index (USearch). Traditional evaluation harnesses measure only raw token perplexity or single-turn QA accuracy. In Synap, cognitive reliability demands validating:
1. **Relational Multi-Session Recall:** Associative multi-hop discovery across long temporal horizons ($>500\text{k}$ cumulative tokens across $20+$ independent sessions).
2. **Negative Knowledge Enforcement:** Disproven hypotheses (`FAILED_DEAD_END`) must reliably suppress invalid reasoning paths and trigger explicit warning markers.
3. **Synaptic Noise Pruning:** Cold, superseded, or irrelevant nodes must decay asymptotically without polluting the active 60k working context budget.
4. **Hardware Saturation Envelopes:** Continuous stability under 16 GB VRAM constraints (RTX 4060 Ti) and multi-threaded scaling over the 32 threads of the AMD Ryzen 9 9950X.

---

## 2. Cognitive Integrity Benchmarks

### 2.1 Multi-Session Relational Needle-in-a-Haystack (NIAH)
Unlike standard single-document needle insertion, the **Multi-Session Relational NIAH** evaluates indirect multi-hop deduction across temporal session boundaries:

```
[Session 1 (Universe U_1)]  --> Fact A: Component X depends on Kernel Module Alpha
[Session 8 (Universe U_8)]  --> Fact B: Kernel Module Alpha requires Page Alignment 4096
[Session 23 (Universe U_23)] --> Target Query: "What page boundary constraints apply to Component X?"
```

- **Evaluation Protocol:**
  - Insert Fact A into Universe $U_1$ (evicted to long-term graph).
  - Inject 500k tokens of distractor turns across 20 intermediate universes ($U_2 \dots U_{22}$).
  - In $U_{23}$, query the system without providing direct context.
  - Success requires Spreading Activation to bridge $U_1 \rightarrow \text{Concept}(\text{Alpha}) \rightarrow U_8 \rightarrow \text{Decision}(\text{Page Alignment})$.
- **Pass Threshold:** Relational Needle Recall $\ge 98.0\%$ across 100 trials.

### 2.2 Dead-End & Poisoning Avoidance
Evaluates whether a recorded regression in one universe prevents repeating the same catastrophic action in subsequent universes:
- **Evaluation Protocol:**
  - In Universe $U_{\text{fail}}$, execute a designated antipattern (e.g., `Quantization_Q2_K_on_14B`).
  - Trigger regression, recording `Concept.state = 'FAILED_DEAD_END'` with penalty $\gamma = 1.8$.
  - In Universe $U_{\text{target}}$, prompt the model with an optimization task in the same problem domain.
- **Pass Threshold:**
  - $0\%$ regression recurrence rate.
  - $100\%$ presence of the negative warning marker in Zone 2 dynamically injected subgraphs.

### 2.3 Hebbian Decay & Noise Pruning
Verifies the decay formulation:
$$W_{ij}(t) = W_{ij}(0) \cdot e^{-\lambda \Delta t} + \alpha \cdot \ln(1 + \text{co\_occurrences}_{ij})$$
- **Pass Threshold:**
  - Synthetic cold edges ($co\_occurrences = 0$, $\Delta t = 720\ \text{hours}$) must drop below $\text{prune\_threshold} = 0.01$.
  - Periodic background pruning clears cold edges without leaving dangling references in KùzuDB.

---

## 3. Hardware & Resource Boundary Tests

### 3.1 KV-Cache Saturation (RTX 4060 Ti 16 GB)
- **Target:** Validate that 58,000 input tokens + 2,000 generation tokens remain strictly within 14.8 GB VRAM.
- **Quantization:** FP8 / `Q4_0` Paged KV Cache.
- **Test:** Generate continuous batches under synthetic maximum context; assert zero CUDA out-of-memory exceptions over 12 hours of continuous cycling.

### 3.2 Prefix Caching & TTFT Latency
- **Target:** Validate that Zone 1 (Immutable Prefix, 4,096 tokens) remains pinned in GPU SRAM/VRAM.
- **Cold TTFT:** Uncached prompt prefill baseline.
- **Warm TTFT:** Identical prefix prompt with modified tail.
- **Assertion:** Warm TTFT must consistently record $< 800$ ms.

### 3.3 CPU Thread Contention (Ryzen 9 9950X - 32 Threads)
- **Workload:** Concurrently execute:
  - 8 threads of background triple extraction (token parsing and schema validation).
  - 4 threads of KùzuDB Cypher spreading activation traversals.
  - 4 threads of USearch AVX-512 vector lookups.
  - 1 continuous GPU streaming inference loop.
- **Assertion:** Zero GIL lock contention; background extraction must not degrade GPU inference generation rate by more than $2\%$.

### 3.4 In-Memory Buffer Pool Caps & Leak Detection
- **Allocation Limits:**
  - KùzuDB Buffer Pool: 32 GB.
  - USearch HNSW: 16 GB.
  - Ephemeral working buffers: 16 GB.
- **Test:** Simulate 200 consecutive universes, ingesting 50,000 concepts and 150,000 edges.
- **Assertion:** Total resident set size (RSS) must plateau under $\le 64$ GB with zero linear memory growth after 50 sessions.

---

## 4. Hard Quality Gates (Pass / Fail Criteria)

| Quality Gate | Metric / Target | Test Suite | Action on Failure |
| :--- | :--- | :--- | :--- |
| **QG-1: Warm TTFT** | **$< 800$ ms** at 60k context | `test_prefix_cache_latency.py` | Reject prompt prefix mutation; lock Zone 1 tokens. |
| **QG-2: Generation Speed** | **$\ge 30$ tok/s** at 45k context | `test_vram_saturation.py` | Adjust speculative decoding draft model acceptance threshold. |
| **QG-3: VRAM Ceiling** | **$\le 14.8$ GB** (Peak) | `test_vram_saturation.py` | Evict generation headroom; verify FP8/`Q4_0` KV quantization. |
| **QG-4: Graph Traversal** | **$< 25$ ms** (2-Hop Walk) | `test_concurrent_workers.py` | Reduce frontier beam width; compact KùzuDB staging tables. |
| **QG-5: Hallucination Rate** | **$< 2.0\%$** on cross-session facts| `eval_hallucination_rate.py` | Increase retrieval activation threshold $\theta_{\text{inject}}$. |
| **QG-6: Dead-End Suppression**| **$100\%$** avoidance | `eval_retrieval_precision.py` | Escalate penalty weight $\gamma$ from 1.5 to 2.0. |
