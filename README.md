<div align="center">
  <img src="assets/banner.jpg" alt="Synap: Universal Reasoning Graph & Infinite Context Orchestrator" width="100%" />

  # Synap: Universal Reasoning Graph & Infinite Context Orchestrator
  
  [![Architecture: Cognitive Memory](https://img.shields.io/badge/Architecture-Cognitive%20Graph-blue.svg)](docs/architecture/01_memory_and_graph_topology.md)
  [![Storage: Embedded KùzuDB](https://img.shields.io/badge/Storage-Embedded%20KùzuDB-green.svg)](docs/architecture/01_memory_and_graph_topology.md)
  [![Critic: Adversarial Gate](https://img.shields.io/badge/Critic-Adversarial%20Gate-red.svg)](docs/architecture/18_adversarial_critic.md)
  [![Branching: MCTS Search](https://img.shields.io/badge/Branching-MCTS%20Search-blue.svg)](docs/architecture/19_mcts_planner.md)
  [![Memory: Post-Mortem Consolidation](https://img.shields.io/badge/Memory-Post--Mortem%20Consolidation-purple.svg)](docs/architecture/20_post_mortem_consolidation.md)
  [![CLI: Slash Commands](https://img.shields.io/badge/CLI-Interactive%20Commands-green.svg)](docs/architecture/21_interactive_slash_commands_and_diagnostics.md)
  [![Hardware: Asymmetric Hybrid](https://img.shields.io/badge/Target-Ryzen%209950X%20%7C%20RTX%204060%20Ti-orange.svg)](PROJECT_CHARTER.md)
</div>

**Synap** is a locally hosted, high-throughput cognitive engine and infinite-context orchestrator. Rather than relying on brute-force context expansion (lossy, high-latency token stuffing), Synap implements a biological, dual-memory model: a high-speed prefrontal working buffer (32k tokens) decoupled from a persistent, structured, cross-universe knowledge graph executed entirely in embedded, in-process databases.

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
    subgraph UI_UX ["UX & Client Interfaces"]
        WebUI["Embedded Web UI (:8000 Tokyo Night SPA)"]
        CLIChat["Synap Chat REPL (Predictive Autocomplete & Syntax Highlighting)"]
        OMPClient["Oh My Pi / Hermes TUI Integration"]
    end

    subgraph SlashSuite ["Interactive Command & Control Suite"]
        CmdGoal["/goal (Autonomous Goal Execution & Disk Audit)"]
        CmdThink["/think & /think:deep (MCTS Parallel Reasoning)"]
        CmdDialectic["/dialectic (Inner Speech Dialectic Debate)"]
        CmdCuriosity["/curiosity (Epistemic Gap Harvest & Search)"]
        CmdDream["/dream (Autonomous Background Consolidation)"]
        CmdCmd["/command (Safe Host System Diagnostics)"]
        CmdReflect["/reflect (Post-Mortem Procedural Consolidation)"]
        CmdFork["/fork & /stats & /warnings"]
    end

    subgraph Gateway ["Synap Cognitive Gateway (:8000)"]
        Assembler["4-Zone Context Assembler (Z1 Manifest / Z2 Heuristics / Z3 Graph / Z4 Episodic)"]
        ReActLoop["Autonomous ReAct Loop & Anti-Stall Guard"]
        ToolRegistry["MCP & Cognitive Tool Registry"]
    end

    subgraph ResilienceEngines ["Cognitive Resilience & Reasoning Engines"]
        Critic["Adversarial Critic (Pre-Execution Devil's Advocate Veto)"]
        MCTS["MCTS Planner (Parallel KùzuDB Universe Branching)"]
        Dialectic["Inner Speech Dialectic (Proposer / Skeptic / Empiricist)"]
        Curiosity["Epistemic Curiosity Engine (Gap Harvesting & Research)"]
        DreamLoop["Autonomous Dream Loop (Idle Background Consolidation)"]
        PostMortem["Post-Mortem Consolidator (Error Mining & Heuristic Synthesis)"]
    end

    subgraph ToolsExecution ["Execution & Diagnostic Tools"]
        HostCLI["host_cli (Allowlisted Host System Diagnostics)"]
        WorkspaceTools["workspace_map / workspace_read / workspace_exec"]
        GitSearch["git_tool / web_search (SearXNG :8088) / docker_sandbox"]
        SubagentOCR["spawn_subagent / deep_reasoning / ocr"]
    end

    subgraph InferenceCluster ["Asymmetric Compute Cluster"]
        subgraph GPUMaster ["GPU Master (:8081 - RTX 4060 Ti 16GB)"]
            Qwen14B["Qwen 2.5 14B Instruct Q4_K_M\nFlashAttention-2 · Q8_0 KV Cache · 32k Context"]
        end
        subgraph CPUPool ["CPU Worker Pool (:8082 - Ryzen 9 9950X 16C/32T)"]
            Qwen3B["Qwen 2.5 3B Instruct Q8_0\n4 Concurrent Slots · AVX-512 · 0 MB VRAM\nMCTS Branches & Critic Reviews"]
        end
    end

    subgraph Storage ["Embedded In-Process Storage (128GB DDR5 RAM)"]
        Kuzu["KùzuDB Columnar Graph (Concepts, Relations, Universes, ProceduralHeuristics)"]
        Duck["DuckDB Episodic WAL (Full Turn Telemetry & Logs)"]
        USearch["USearch 384-dim HNSW Vector Index (Fast Similarity Recall)"]
    end

    UI_UX --> SlashSuite
    SlashSuite --> Gateway
    Gateway --> Assembler
    Assembler <--> Storage
    Gateway --> ReActLoop
    ReActLoop <--> GPUMaster
    ReActLoop --> Critic
    Critic <--> CPUPool
    Critic -->|APPROVE| ToolRegistry
    Critic -.->|CHALLENGE / VETO| ReActLoop
    ToolRegistry --> ToolsExecution
    ReActLoop -.->|Branch Trigger /think| MCTS
    MCTS <--> CPUPool
    MCTS <--> Kuzu
    ReActLoop --> PostMortem
    PostMortem --> Storage
```

---

## Cognitive Reasoning Cycle & Execution Workflow

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Client
    participant GW as Cognitive Gateway (:8000)
    participant CA as 4-Zone Context Assembler
    participant Storage as KùzuDB + USearch HNSW
    participant Master as GPU Master (:8081 Qwen 14B)
    participant Critic as Adversarial Critic (:8082 CPU)
    participant MCTS as MCTS Planner (:8082 CPU Pool)
    participant Tools as Tool Execution Engine
    participant PM as Post-Mortem Consolidator

    User->>GW: Query or Slash Command (/think, /goal, /command, chat)

    alt /command executed directly
        GW->>Tools: Run allowlisted host diagnostic (e.g. nvidia-smi, git)
        Tools-->>User: Formatted Rich stdout / error panel
    else /think (Deep Exploration Triggered)
        GW->>MCTS: Fork active universe into K=3 branches
        par Parallel MCTS Exploration (4 slots)
            MCTS->>Storage: Isolate branch universes in KùzuDB
            MCTS->>MCTS: Explore diverse strategies on CPU Pool (:8082)
        end
        MCTS->>MCTS: Epistemic scoring & prune losing branches
        MCTS-->>GW: Winning branch answer & state consolidation
        GW-->>User: Stream verified response
    else Standard ReAct Reasoning Turn
        GW->>CA: Assemble Turn Context
        CA->>Storage: Retrieve top heuristics (Zone 2) & subgraph (Zone 3)
        Storage-->>CA: Semantic injection & constraints
        CA-->>Master: 32k Prompt with prefix cache alignment
        Master->>GW: Proposed Action / Tool Call

        opt Destructive or Mutating Tool Proposed
            GW->>Critic: Review proposal (risk scoring & devil's advocate)
            Critic-->>GW: Verdict (APPROVE / CHALLENGE)
            alt Vetoed by Critic
                GW->>Master: Rectification feedback: tool rejected, explain risk
            end
        end

        opt Approved Tool Execution
            GW->>Tools: Execute tool (workspace, shell, git, web)
            Tools-->>GW: Tool observation
            GW->>Master: Feedback observation into ReAct loop
            Master-->>User: Final streamed answer
        end
    end

    User->>GW: Session end or /reflect command
    GW->>PM: Mine trajectory (rectified errors & success patterns)
    PM->>Storage: Store ProceduralHeuristics into KùzuDB + USearch HNSW
    Storage-->>GW: Heuristics available for next session
```

---

## Core Philosophy: Cognitive Abstraction vs. Token Stuffing

Standard industry approaches attempt to expand LLM context windows to 1M+ tokens through sliding attention or massive linear projection. While mathematically sound, this incurs three critical failures on local hardware:
1. **Quadratic / High-Memory Prefill Overhead:** Time to First Token (TTFT) degrades to tens of seconds.
2. **Attention Dilution ("Needle in a Haystack" Degradation):** Dense context masks causal relationships, increases hallucination rates, and fails to penalize previously identified dead-ends.
3. **Lossy Text Summarization:** Periodic text compression strips precise state assertions, code diffs, and topological decisions.

**Synap replaces brute-force stuffing with structured cognitive dynamics:**
- **Prefrontal Working Memory:** Fixed 32k-token dynamic window kept strictly aligned with GPU prefix caches for near-instant prefill.
- **Relational Graph Consolidation:** Turns falling off the active buffer are converted by multi-threaded background workers into relational triples, state invariants, and causal links in an embedded graph database (**KùzuDB**).
- **Spreading Activation Retrieval:** Subgraphs are dynamically injected based on activation energy, temporal decay, and **penalty-weighted dead ends**, preventing repeated mistakes across sessions.
- **Multiverse Architecture:** Each session constitutes an isolated Universe branch, sharing a global cross-universe transfer layer for generalized heuristics and warning flags.
- **Reflective Investigation & Epistemic Doubt:** Anti-knee-jerk guardrails that force the model to acknowledge uncertainty, evaluate multiple viable alternatives, and abductively verify hypotheses against external ground truth before asserting conclusions.
- **Epistemic Curiosity Engine:** Actively detects knowledge voids, ungrounded technical entities, or ambiguous claims across conversational turns, formulating research queries executed against local SearXNG (`:8088`) via CPU background workers without loading GPU VRAM.
- **Inner Speech Dialectic:** 4-agent internal dialectic (Thesis by Proposer, Antithesis by Skeptic, Empirical grounding by Empiricist, and Synthesis by Executive) that deliberates inside ephemeral scratchpad universes before output generation.
- **Autonomous Dream Loop:** Background consolidation worker running during idle periods (>15s) to organize KùzuDB memory, harvest ungrounded curiosity cues, and execute synthetic reflections.

---

## Live Platform Deployment & Model Topology

Synap runs on an asymmetric multi-model topology saturating both GPU and CPU:

| Service / Node | Endpoint | Model / Engine | Hardware Execution | Role & Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **Master Reasoning Engine** | `http://127.0.0.1:8081` | `Qwen 2.5 14B Instruct (Q4_K_M)` | NVIDIA RTX 4060 Ti 16GB (FlashAttention-2, `Q8_0` KV cache, 32k context) | Primary reasoning, ReAct tool execution, code generation, and conversational synthesis |
| **Worker Engine & Reasoning Pool** | `http://127.0.0.1:8082` | `Qwen 2.5 3B Instruct (Q8_0)` | AMD Ryzen 9 9950X (4 concurrent slots, AVX-512, 16k context, 0 MB VRAM) | Adversarial Critic reviews, parallel MCTS branching search, and asynchronous triple extraction |
| **Cognitive Gateway & UI** | `http://127.0.0.1:8000` | FastAPI + Embedded Tokyo Night SPA | In-process Python 3.12 / AsyncIO | 4-zone deterministic context assembler, session routing, ReAct loop, and live SSE streaming |
| **Web Intelligence** | `http://127.0.0.1:8088` | SearXNG (Docker sandbox) | Local network container | Private, zero-latency real-time web search and source retrieval |
| **Cognitive Storage Substrate** | Local NVMe (`./data/`) | KùzuDB (v0.8+) + DuckDB (v1.1+) + USearch | 128 GB DDR5 memory-mapped | Dual Declarative (Concepts/WAL) and Procedural (TaskPatterns/Heuristics) memory with 384-d HNSW index |

### Interactive Command & Control Suite (CLI & Web UI)

| Command | Purpose | Execution Target |
| :--- | :--- | :--- |
| `/goal <objective>` | Autonomous goal planning with deterministic disk evidence audit | GoalOrchestrator + Hybrid Dispatcher |
| `/think <query>` | Epistemic multi-hypothesis deep reasoning | MCTS parallel universe branching across 4 CPU pool slots |
| `/think:deep <query>` | Deep branching search (works from both CLI and Web UI) | MCTS parallel universe branching |
| `/curiosity [explore\|status]` | Epistemic gap harvest, queue status, or immediate search research | CuriosityEngine + SearXNG + CPU Pool |
| `/dialectic <thesis>` | Inner speech dialectic debate (Proposer, Skeptic, Empiricist, Executive) | InnerDialogueEngine in ephemeral scratchpad universes |
| `/dream [run\|status]` | Autonomous dream cycle & idle-time cognitive consolidation | AutonomousDreamLoop background worker |
| `/command <cmd>` | Safe host diagnostics (`nvidia-smi`, `git`, `df`, `free`, `uptime`, `pytest`, `synap`) | Direct allowlisted execution via `host_cli` |
| `/purge [id\|query]` | Roll back last exchange from active buffer or purge disproven heuristics from KùzuDB/HNSW | Active buffer rollback / `procedural.purge_heuristics` |
| `/abort` | Abort session immediately WITHOUT post-mortem consolidation (drop flawed trajectory) | Fast REPL exit bypassing `PostMortemConsolidator` |
| `/reject [reason]` | Reject last turn, record `FAILED_DEAD_END` penalty in KùzuDB, and roll back exchange | `session.record_dead_end` + `session.rollback_last_exchange` |
| `/reflect` | Distill session into procedural heuristics (`ProceduralHeuristic`) | PostMortemConsolidator -> KùzuDB + USearch HNSW |
| `/fork <id> [name]` | Fork reasoning universe into an isolated child branch | MultiverseEngine |
| `/stats` | Telemetry and active universe metrics | Gateway `/api/universes` |
| `/warnings` | Inspect safety boundary and semantic constraints | Last prepared turn warnings |
| `/help`, `/clear`, `/exit` | Interactive console helpers | Built-in REPL handlers |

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
- [02. Context Engine & UX Pipeline](docs/architecture/02_context_engine_and_ux_pipeline.md) - 32k token window budgeting, prefix cache alignment, and speculative decoding.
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
- [21. Interactive Slash Commands & System Diagnostics](docs/architecture/21_interactive_slash_commands_and_diagnostics.md) - Predictive command console, live syntax lexer, safe allowlisted host diagnostics, and deep reasoning branching dispatch.
- [Development Roadmap & Milestones](docs/development/roadmap_and_milestones.md) - Phased rollout and KPI metrics.
- [Staff Code Audit (2026-11-23)](docs/audit/01_staff_code_audit_2026-11-23.md) - Measured architecture, test-health, latency and risk review of the whole engine, with reproducible evidence scripts.
- [Cognitive Axes Benchmark](docs/benchmark/cognitive_axes_comparison.md) - Comparative 8-axis battery (tool-calling, logic, stability, Bayes, memory, debugging, anti-hallucination, semantics) between two local GGUF engines.
- [QA & Stress Testing Framework](docs/testing/01_stress_and_quality_framework.md) - Cognitive NIAH, VRAM saturation, latency benchmarks.
- [Grounding Battery](docs/testing/02_grounding_battery.md) - Tool-calling precision benchmark: theoretical prompts must not trigger a tool, live software prompts must be grounded.
