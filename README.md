<div align="center">
  <img src="assets/banner.jpg" alt="Synap: Universal Reasoning Graph & Infinite Context Orchestrator" width="100%" />

  # Synap: Universal Reasoning Graph & Infinite Context Orchestrator
  
  [![Architecture: Cognitive Memory](https://img.shields.io/badge/Architecture-Cognitive%20Graph-blue.svg)](docs/architecture/01_memory_and_graph_topology.md)
  [![Storage: Embedded KùzuDB](https://img.shields.io/badge/Storage-Embedded%20KùzuDB-green.svg)](docs/architecture/01_memory_and_graph_topology.md)
  [![Phase 1: Implemented](https://img.shields.io/badge/Phase%201-Storage%20Substrate%20Implemented-blue.svg)](docs/architecture/05_phase1_storage_implementation.md)
  [![Phase 2: Implemented](https://img.shields.io/badge/Phase%202-Async%20Extraction%20Pipeline%20Implemented-blue.svg)](docs/architecture/06_phase2_pipeline_implementation.md)
  [![Phase 3: Implemented](https://img.shields.io/badge/Phase%203-Context%20Engine%20%26%20Inference%20Implemented-blue.svg)](docs/architecture/07_phase3_context_engine_implementation.md)
  [![Phase 4: Implemented](https://img.shields.io/badge/Phase%204-Multiverse%20%26%20Cross-Session%20Transfer%20Implemented-blue.svg)](docs/architecture/08_phase4_multiverse_implementation.md)
  [![CLI: Implemented](https://img.shields.io/badge/CLI-Synap%20Interactive%20Console%20Implemented-green.svg)](docs/architecture/09_synap_cli_implementation.md)
  [![Gateway: Implemented](https://img.shields.io/badge/Gateway-Embedded%20Chat%20UI%20Implemented-green.svg)](docs/architecture/10_synap_gateway_ui_implementation.md)
  [![Reranker: Implemented](https://img.shields.io/badge/Reranker-CPU%20Cross-Encoder%20Implemented-green.svg)](docs/architecture/11_cpu_reranker_implementation.md)
  [![Dual-Memory: Procedural Heuristics](https://img.shields.io/badge/Dual--Memory-Declarative%20%2B%20Procedural-purple.svg)](docs/architecture/12_dual_memory_procedural_architecture.md)
  [![Hardware: Asymmetric Hybrid](https://img.shields.io/badge/Target-Ryzen%209950X%20%7C%20RTX%204060%20Ti-orange.svg)](PROJECT_CHARTER.md)
</div>

**Synap** is a locally hosted, high-throughput cognitive engine and infinite-context orchestrator. Rather than relying on brute-force context expansion (lossy, high-latency token stuffing), Synap implements a biological, dual-memory model: a high-speed prefrontal working buffer (60k tokens) decoupled from a persistent, structured, cross-universe knowledge graph executed entirely in embedded, in-process databases.

---

## Quick Start

```bash
python -m venv .venv
.venv/bin/pip install kuzu usearch duckdb numpy rich typer mypy
.venv/bin/pip install -e .

.venv/bin/synap chat --simulated     # interactive REPL on the offline RTX 4060 Ti simulator
.venv/bin/synap chat -m "hello"      # single-shot turn
.venv/bin/synap graph stats          # concepts, edges, universes, dead ends
.venv/bin/synap session list         # universes and lineage
.venv/bin/synap server start         # supervise llama-server

PYTHONPATH=src .venv/bin/python -m uvicorn gateway.server:create_app --factory --port 8000
                                  # embedded web UI on http://127.0.0.1:8000/

.venv/bin/python tests/benchmark_grounding_battery.py   # grounding / tool-calling precision report
.venv/bin/python -m pytest tests/benchmark_grounding_battery.py -v
```

The CLI falls back to the offline simulator automatically when no
`llama-server` answers on `http://127.0.0.1:8080`, so the whole stack is
usable without a GPU.

---

## High-Level Architecture

```mermaid
flowchart TD
    subgraph UI_UX ["UX & Streaming Layer"]
        UserQuery["User Query"]
        StreamResponse["Streaming Output (TTFT < 800ms)"]
    end

    subgraph FastPath ["Phase 1: Synchronous Critical Path (<50ms)"]
        QueryEmbedding["Query Embed (ONNX / AVX-512)"]
        HNSW["USearch / HNSW In-Memory Vector Index"]
        SpreadingAct["Spreading Activation (KùzuDB Subgraph)"]
        ContextAssembler["Dynamic Context Assembler (60k Budget)"]
    end

    subgraph InferenceGPU ["GPU Inference Engine (RTX 4060 Ti 16GB)"]
        PrefixCache["Immutable Prefix Cache (~4k tokens)"]
        KVCache["FP8 / Q4_0 Paged KV Cache"]
        MainModel["Qwen 2.5 14B Q4_K_M (FlashAttention-2)"]
        DraftModel["Speculative Draft (Qwen 0.5B / Llama 1B)"]
    end

    subgraph SlowPath ["Phase 2: Asynchronous Background Pipeline (Ryzen 9950X - 32T)"]
        TurnEviction["Working Buffer Turn Eviction"]
        TripleExtract["Relational & Causal Extraction Worker"]
        GraphIngest["KùzuDB Columnar Ingest (WAL mode)"]
        HebbianDecay["Hebbian Weight Decay & Reinforcement"]
        MultiverseSync["Cross-Universe Marker & Dead-End Propagation"]
    end

    subgraph Storage ["Embedded In-Process Storage (128GB DDR5 RAM)"]
        Kuzu["KùzuDB (In-Process Columnar Graph)"]
        Duck["DuckDB / SQLite WAL (Episodic Logs)"]
    end

    UserQuery --> QueryEmbedding
    QueryEmbedding --> HNSW
    HNSW --> SpreadingAct
    SpreadingAct --> ContextAssembler
    ContextAssembler --> PrefixCache
    PrefixCache --> MainModel
    DraftModel -.->|Speculative Steps| MainModel
    MainModel --> StreamResponse

    StreamResponse -.->|Complete Turn| TurnEviction
    TurnEviction --> TripleExtract
    TripleExtract --> GraphIngest
    GraphIngest --> HebbianDecay
    HebbianDecay --> MultiverseSync
    GraphIngest -.-> Kuzu
    TurnEviction -.-> Duck
    Kuzu -.-> SpreadingAct
```

---

## Core Philosophy: Cognitive Abstraction vs. Token Stuffing

Standard industry approaches attempt to expand LLM context windows to 1M+ tokens through sliding attention or massive linear projection. While mathematically sound, this incurs three critical failures on local hardware:
1. **Quadratic / High-Memory Prefill Overhead:** Time to First Token (TTFT) degrades to tens of seconds.
2. **Attention Dilution ("Needle in a Haystack" Degradation):** Dense context masks causal relationships, increases hallucination rates, and fails to penalize previously identified dead-ends.
3. **Lossy Text Summarization:** Periodic text compression strips precise state assertions, code diffs, and topological decisions.

**Synap replaces brute-force stuffing with structured cognitive dynamics:**
- **Prefrontal Working Memory:** Fixed 60k-token dynamic window kept strictly aligned with GPU prefix caches for near-instant prefill.
- **Relational Graph Consolidation:** Turns falling off the active buffer are converted by multi-threaded background workers into relational triples, state invariants, and causal links in an embedded graph database (**KùzuDB**).
- **Spreading Activation Retrieval:** Subgraphs are dynamically injected based on activation energy, temporal decay, and **penalty-weighted dead ends**, preventing repeated mistakes across sessions.
- **Multiverse Architecture:** Each session constitutes an isolated Universe branch, sharing a global cross-universe transfer layer for generalized heuristics and warning flags.

---

## Live Platform Deployment & Model Topology

Synap runs on an asymmetric multi-model topology saturating both GPU and CPU:

| Service / Node | Endpoint | Model / Engine | Hardware Execution | Role & Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **Master Reasoning Engine** | `http://127.0.0.1:8081` | `Qwen 2.5 14B Instruct (Q4_K_M)` | NVIDIA RTX 4060 Ti 16GB (FlashAttention-2, `Q8_0` KV cache, 32k context) | Deliberate reasoning, ReAct tool execution, code generation, and conversational synthesis |
| **Worker Extraction Engine** | `http://127.0.0.1:8082` | `Qwen 2.5 3B Instruct (Q8_0)` | AMD Ryzen 9 9950X (8 threads, AVX-512, 16k context, 0 MB VRAM) | Asynchronous triple extraction, background schema validation, and knowledge distillation |
| **Cognitive Gateway & UI** | `http://127.0.0.1:8000` | FastAPI + Embedded Tokyo Night SPA | In-process Python 3.12 / AsyncIO | 4-zone deterministic context assembler, session routing, tool stream interception |
| **Web Intelligence** | `http://127.0.0.1:8088` | SearXNG (Docker sandbox) | Local network container | Private, zero-latency real-time web search and source retrieval |
| **Dual-Memory Substrate** | Local NVMe (`./data/`) | KùzuDB (v0.8+) + DuckDB (v1.1+) | 128 GB DDR5 memory-mapped | Parallel Declarative (Concepts/WAL) and Procedural (TaskPatterns/Recipes) memory |

### Client Integrations
* **Embedded Web UI (`http://127.0.0.1:8000`):** Single-page chat interface featuring inline message editing, response retry/regeneration, one-click clipboard copy, and real-time cognitive telemetry pills.
* **Oh My Pi (`omp`):** CLI developer agent integrated via dedicated profile `~/.omp/profiles/synap/` with client auto-compaction disabled (`compaction.enabled = false`) and expanded 131k virtual window to let Synap govern prefix caching and infinite context retention.

---

## Target Hardware Topology Matrix

Synap is specifically engineered to saturate asymmetric workstation hardware:

| Component | Target Hardware | Allocation & Workload | Latency / Memory Boundaries |
| :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 4060 Ti (16 GB VRAM) | • Main LLM: Qwen 2.5 14B `Q4_K_M` (~9.2 GB)<br>• Speculative Draft: Qwen 2.5 0.5B `Q8_0` (~0.8 GB)<br>• Paged KV Cache: FP8/`Q4_0` (~4.5 GB for 60k ctx)<br>• FlashAttention-2 execution | • VRAM Ceiling: **≤ 14.8 GB**<br>• Target TTFT: **< 800 ms**<br>• Inference: **25–40 tok/s** (speculative) |
| **CPU** | AMD Ryzen 9 9950X (16C / 32T) | • 8x Background extraction workers (Ray/Tokio pool)<br>• 4x Spreading activation & graph traversal threads<br>• 4x Dense vector embedding workers (ONNX AVX-512)<br>• 2x Memory consolidation & decay workers | • CPU Utilization: Elastic (10% idle, 85% batch peak)<br>• Background Extraction: **< 1500 ms / turn** |
| **RAM** | 128 GB DDR5-5600 (System RAM) | • KùzuDB memory-mapped buffer pool (~32 GB)<br>• USearch / HNSW dense vector index resident (~16 GB)<br>• In-memory working cache & DuckDB ephemeral buffers (~16 GB)<br>• OS & background headroom (~64 GB) | • Subgraph retrieval: **< 35 ms**<br>• Total resident RAM: **~64 GB** |
| **Storage** | Embedded In-Process Storage | • KùzuDB: In-process Cypher graph engine (no JVM, no Neo4j)<br>• DuckDB / SQLite WAL: Raw episodic turn telemetry<br>• NVMe PCIe 4.0: Zero network socket latency | • Graph query: Direct C++ memory-mapped read<br>• Disk footprint: Columnar compressed |

---

## Collaborative Agent Model: Synap Architect (Antigravity) + MiniMax

Synap establishes a strict bifurcation between architectural orchestration and dense generative volume:

```
+-------------------------------------------------------+
|             SYNAP ARCHITECT (Antigravity)             |
|           Lead System Architect & Custodian           |
|  - CLI & State Machine Supervisor                     |
|  - Graph Schema & Contract Enforcement               |
|  - Codebase Auditor & AST Validation                  |
+--------------------------+----------------------------+
                           |
            Dispatches Task Specification & JSON Schema
                           v
+-------------------------------------------------------+
|                      MINIMAX                          |
|             Heavy Generative Worker Engine            |
|  - High-throughput Code Generation                    |
|  - Dense Relational Triple Extraction                 |
|  - Documentation & Synthesis Pipelines                |
+--------------------------+----------------------------+
                           |
             Returns Structured Output Payload
                           v
+-------------------------------------------------------+
|  AUDIT GATE: Schema Validation -> AST Check -> Git    |
+-------------------------------------------------------+
```

---

## Repository Documentation Index

Explore the complete foundational architecture and development guides:

- [Project Charter](PROJECT_CHARTER.md) - Vision, mathematical constraints, and non-negotiables.
- [01. Memory & Graph Topology](docs/architecture/01_memory_and_graph_topology.md) - KùzuDB Cypher schema, node lifecycles, and Hebbian spreading activation algorithms.
- [02. Context Engine & UX Pipeline](docs/architecture/02_context_engine_and_ux_pipeline.md) - 60k token window budgeting, prefix cache alignment, and speculative decoding.
- [03. Cross-Session Multiverse](docs/architecture/03_cross_session_multiverse.md) - Multi-universe branch isolation, canonical cross-linking, and dead-end propagation.
- [04. Agent Protocol: Synap + MiniMax](docs/architecture/04_agent_protocol_synap_minimax.md) - Formal JSON schemas, contract lifecycles, and validation rollbacks.
- [05. Phase 1 Storage Substrate](docs/architecture/05_phase1_storage_implementation.md) - KùzuDB embedded graph, USearch HNSW, DuckDB WAL implementation.
- [06. Phase 2 Async Pipeline](docs/architecture/06_phase2_pipeline_implementation.md) - Eviction monitor, triple extractor, Hebbian decay daemon.
- [07. Phase 3 Context Engine](docs/architecture/07_phase3_context_engine_implementation.md) - 4-zone prompt assembler, llama-server manager, streaming client.
- [08. Phase 4 Multiverse Engine](docs/architecture/08_phase4_multiverse_implementation.md) - Universe branching, canonical concept bridging, dead-end propagation.
- [09. Synap CLI & Runtime Orchestrator](docs/architecture/09_synap_cli_implementation.md) - Interactive REPL, session/graph/server commands, offline fallback.
- [10. Synap Cognitive Gateway UI](docs/architecture/10_synap_gateway_ui_implementation.md) - Embedded ChatGPT-style SPA, OpenAI streaming protocol, universe routing.
- [11. CPU Cross-Encoder Reranker](docs/architecture/11_cpu_reranker_implementation.md) - ONNX/lexical reranking of the web and associative retrieval channels.
- [12. Dual-Memory Cognitive Architecture](docs/architecture/12_dual_memory_procedural_architecture.md) - Parallel declarative and procedural memory, KùzuDB task patterns, and Hebbian recipe reinforcement.
- [13. Multimodal Sensory & Biometric Architecture](docs/architecture/13_multimodal_sensory_and_biometric_architecture.md) - Asymmetric CPU sensory peripherals for audition (STT/TTS), vision, and biometric identity grounding.
- [14. Universal Workspace Indexer & Multi-Format Explorer](docs/architecture/14_universal_workspace_indexer_architecture.md) - Tri-modal indexing (KùzuDB + DuckDB + USearch) and 3-tier progressive zoom for exploring massive codebases, CSV, JSON, and text datasets.
- [15. Repository Audit Tooling](docs/architecture/15_repository_audit_tooling.md) - GitHub ingestion tools (`git_clone`, `git_inspect`), a configurable ReAct iteration budget, and PDF documentation parsing.
- [16. Hybrid Goal Dispatch & Prefix Cache](docs/architecture/16_hybrid_goal_dispatch_and_prefix_cache.md) - Throughput-weighted dispatcher for the GPU master + CPU pool, shared prompt prefix for KV cache hits, and cluster efficiency telemetry.
- [17. Goal Planner Grounding & Domain Profiles](docs/architecture/17_goal_planner_grounding_and_domain_profiles.md) - Holistic semantic grounding of the objective, adaptive authoring directives per discipline, and the semantic sanity gate that stops blind generation.
- [18. Adversarial Critic](docs/architecture/18_adversarial_critic.md) - Devil's advocate review on the CPU pool before destructive actions: structured verdict, veto, rectification and fail-open degradation.
- [19. Branching Search Engine (MCTS)](docs/architecture/19_mcts_planner.md) - Forks the universe into parallel branches on the CPU pool, scores the leaves with an epistemic value function, consolidates the winner and prunes the dead branches.
- [20. Post-Mortem Consolidation](docs/architecture/20_post_mortem_consolidation.md) - Reads the finished trajectory, mines the rectified errors, the success patterns and the corrections of the user, and stores them as procedural heuristics that are injected back into the next turn.
- [Development Roadmap & Milestones](docs/development/roadmap_and_milestones.md) - Phased rollout and KPI metrics.
- [Staff Code Audit (2026-11-23)](docs/audit/01_staff_code_audit_2026-11-23.md) - Measured architecture, test-health, latency and risk review of the whole engine, with reproducible evidence scripts.
- [Cognitive Axes Benchmark](docs/benchmark/cognitive_axes_comparison.md) - Comparative 8-axis battery (tool-calling, logic, stability, Bayes, memory, debugging, anti-hallucination, semantics) between two local GGUF engines.
- [QA & Stress Testing Framework](docs/testing/01_stress_and_quality_framework.md) - Cognitive NIAH, VRAM saturation, latency benchmarks.
- [Grounding Battery](docs/testing/02_grounding_battery.md) - Tool-calling precision benchmark: theoretical prompts must not trigger a tool, live software prompts must be grounded.
