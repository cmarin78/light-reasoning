<div align="center">
  <img src="assets/synap-hero.png" alt="Synap: Universal Reasoning Graph & Infinite Context Orchestrator" width="100%" />

  <p>
    <a href="docs/architecture/01_memory_and_graph_topology.md"><img src="https://img.shields.io/badge/Architecture-Cognitive%20Graph-0284c7?style=flat-square" alt="Cognitive Graph" /></a>
    <a href="docs/architecture/01_memory_and_graph_topology.md"><img src="https://img.shields.io/badge/Storage-Embedded%20K%C3%B9zuDB%20%2B%20DuckDB-10b981?style=flat-square" alt="KuzuDB + DuckDB" /></a>
    <a href="docs/architecture/18_adversarial_critic.md"><img src="https://img.shields.io/badge/Critic-Adversarial%20Gate-ef4444?style=flat-square" alt="Adversarial Gate" /></a>
    <a href="docs/architecture/19_mcts_planner.md"><img src="https://img.shields.io/badge/Branching-MCTS%20Search-6366f1?style=flat-square" alt="MCTS Search" /></a>
    <a href="docs/architecture/20_post_mortem_consolidation.md"><img src="https://img.shields.io/badge/Memory-Post--Mortem%20Consolidation-8b5cf6?style=flat-square" alt="Post-Mortem Consolidation" /></a>
    <a href="PROJECT_CHARTER.md"><img src="https://img.shields.io/badge/Target-Ryzen%209950X%20%7C%20RTX%204060%20Ti-f59e0b?style=flat-square" alt="Hardware Target" /></a>
  </p>
</div>

**Synap** is a locally hosted, high-throughput cognitive engine and infinite-context orchestrator. Rather than relying on brute-force context expansion (lossy, high-latency token stuffing), Synap implements a biological, dual-memory model: a high-speed prefrontal working buffer (32k tokens) decoupled from a persistent, structured, cross-universe knowledge graph executed entirely in embedded, in-process databases.

---

## ✨ Key Features

<table>
<tr>
<td width="33%" valign="top">

**Dual-Memory Graph**
32k-token prefrontal working buffer decoupled from an embedded **KùzuDB** knowledge graph &amp; **DuckDB** episodic WAL.

</td>
<td width="33%" valign="top">

**MCTS &amp; Adversarial Critic**
Tree-search planning (`MCTS`) paired with an adversarial critic worker pool (`:8082`) to prune dead-end reasoning branches.

</td>
<td width="33%" valign="top">

**Local &amp; Offline-Capable**
Runs locally on GGUF models (`llama-server` on `:8081` / `:8082`) with an automatic offline simulator fallback (`--simulated`).

</td>
</tr>
</table>

---

## Launch &amp; Terminal Preview

<table>
<tr>
<td width="50%" valign="top">

```bash
# Install & launch local cognitive stack
python3 -m venv .venv && . .venv/bin/activate
pip install -e .

synap start all     # gateway :8000 + GPU :8081 + CPU :8082
synap status        # health of every component
synap chat          # interactive chat REPL
synap graph stats   # concepts, edges, universes
```

</td>
<td width="50%" valign="middle" align="center">
  <img src="assets/terminal-preview.svg" alt="Synap Terminal Preview" width="100%" />
</td>
</tr>
</table>

---

## 🧠 Architecture Flow

```mermaid
flowchart LR
    A["synap CLI / Web UI<br/>(:8000 Gateway)"] --> B["Prefrontal Buffer<br/>(32k Working Context)"]
    B --> C["GPU Master (:8081)<br/>+ MCTS Critic (:8082)"]
    C --> D["Embedded KùzuDB Graph<br/>+ DuckDB Episodic WAL"]
```

---

## Quick start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .                    # runtime dependencies from pyproject.toml
pip install pytest mypy pytest-cov   # quality gates
```

Model weights are not part of the repository: put the GGUF files under
`models/` (git-ignored) or point the environment at your own copies (see
[Configuration](#configuration)).

## Launch

```bash
synap start all     # gateway :8000 + GPU master :8081 + CPU worker :8082
synap status        # health of every component
synap chat          # interactive chat REPL
```

The embedded web UI is served at <http://127.0.0.1:8000/>. `synap start`
also accepts a single target (`gateway`, `server` or `worker`), and
`synap stop` / `synap restart` mirror the same shape.

When no `llama-server` answers on `http://127.0.0.1:8081`, the CLI falls
back to the offline simulator, so the stack stays usable without a GPU:

```bash
synap chat --simulated     # force the offline simulator
synap chat -m "hello"      # single-shot turn
synap graph stats          # concepts, edges, universes, dead ends
```

## Configuration

Every endpoint, model id and state location can be overridden from the
environment; `src/inference/config.py` is the source of truth.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SYNAP_GPU_MASTER_URL` | `http://127.0.0.1:8081` | Main reasoning server |
| `SYNAP_CPU_WORKER_URL` | `http://127.0.0.1:8082` | Critic / MCTS worker pool |
| `SYNAP_GATEWAY_URL` | `http://127.0.0.1:8000` | Gateway base URL used by CLI clients |
| `SYNAP_MAIN_MODEL` | `Qwen2.5-14B-Instruct-Q4_K_M` | Model id sent to the GPU master |
| `SYNAP_WORKER_MODEL` | `qwen2.5-3b-instruct-q8_0` | Model id sent to the CPU worker |
| `SYNAP_STATE_DIR` | `$XDG_STATE_HOME/synap` (`~/.local/state/synap`) | CLI history and process state |
| `SYNAP_TZ` | unset (system local time) | IANA timezone for temporal anchors |
| `SYNAP_DEFAULT_USER_NAME` | empty (anonymous) | Fallback identity for a request that names no user |
| `SYNAP_DB_PATH` | `./data/kuzu_reasoning_graph` | KùzuDB graph directory |
| `SYNAP_WAL_PATH` | `./data/episodic_wal.duckdb` | DuckDB episodic WAL |
| `SYNAP_SEARCH_PROVIDER` | `auto` | `auto`, `searxng`, `brave`, `tavily` or `langsearch` |
| `SYNAP_SEARXNG_URL` | `http://127.0.0.1:8088` | SearXNG endpoint |
| `SYNAP_BRAVE_SEARCH_API_KEY` | empty | Brave Search API key |
| `SYNAP_TAVILY_SEARCH_API_KEY` | empty | Tavily API key |
| `SYNAP_LANGSEARCH_API_KEY` | empty | LangSearch API key |

### Web search: why an empty search happens

`web_search` defaults to a local SearXNG instance. SearXNG aggregates
search engines by scraping them, so its engines get rate-limited, CAPTCHA'd
or denied (`Suspended: too many requests`, `access denied`, `CAPTCHA`) -
especially behind a datacenter IP or after heavy use. When that happens the
tool returns no results and reports `engines_unavailable`, so the model can
say the search failed instead of implying the answer does not exist.

For reliable results, configure an API-keyed provider instead (the key
stays in your environment, never in the repository):

- **LangSearch** - free plan with a daily allowance and no credit card:
  `SYNAP_LANGSEARCH_API_KEY`.
- **Brave Search** - free tier: `SYNAP_BRAVE_SEARCH_API_KEY`.
- **Tavily** - free credits: `SYNAP_TAVILY_SEARCH_API_KEY`.

With `SYNAP_SEARCH_PROVIDER=auto` (the default) the first key-backed
provider in the order Brave -> Tavily -> LangSearch is used, falling back
to SearXNG when no key is set. You can also force one with
`SYNAP_SEARCH_PROVIDER=<name>`.

## Testing

```bash
pytest tests --ignore=tests/stress   # unit + integration suite
mypy                                # strict type check
ael check --strict </dev/null        # AEL spec and binding check
pytest -m load_sensitive            # wall-clock latency budgets (deselected by default)
```

`tests/stress/` holds standalone benchmark scripts, not pytest tests:
`stress_512k_context.py`, `stress_1000_turns_coherence.py`,
`benchmark_2_5m_full_stack.py`, `test_concurrent_workers.py`,
`test_vram_saturation.py`, `test_prefix_cache_latency.py`, among others.
`scripts/probe_cognitive_integrity.py` drives the live gateway with an
adversarial multi-turn probe and exits non-zero when a probe fails.

## Demonstrations

Commands run in this checkout; output trimmed. The live cluster was already
running, so `synap start all` was not re-run and `synap status` is what is
shown; the interactive `synap chat` REPL was exercised through its offline
simulator (`chat --simulated -m`).

```console
$ PYTHONPATH=src python -m cli.main --help
Usage: python -m cli.main [OPTIONS] COMMAND [ARGS]...
Synap: Universal Reasoning Graph & Infinite Context Orchestrator
...
 chat      Start the interactive chat REPL inside a universe.
 start     Start Synap cognitive services (gateway, server, worker, or all).
 status    Report the comprehensive status of the Synap cognitive cluster.
 server    Supervise the local llama-server process.
```

```console
$ synap status
                         Synap Cognitive Cluster Status
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Component          ┃ Endpoint              ┃ Status ┃ Loaded Model / Details ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━┩
│ GPU Master Server  │ http://127.0.0.1:8081 │ ONLINE │ models/Qwen2.5-14B-In… │
│ CPU Worker Pool    │ http://127.0.0.1:8082 │ ONLINE │ models/qwen2.5-3b-ins… │
│ Synap API Gateway  │ http://127.0.0.1:8000 │ ONLINE │ Dual-Memory + ReAct    │
│ SearXNG Web Search │ http://127.0.0.1:8088 │ ONLINE │ SearXNG + Cognitive    │
│ Docker Sandbox     │ unix:///var/run/dock… │ ONLINE │ online (python,        │
│ Cognitive Storage  │ ./data/kuzu_reasonin… │ READY  │ KùzuDB: present |      │
└────────────────────┴───────────────────────┴────────┴────────────────────────┘
```

```console
$ synap graph stats
          Synap graph
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┓
┃ Metric            ┃   Value ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━┩
│ Concepts          │    1761 │
│ Correlation edges │      66 │
│ Active universes  │   14704 │
│ Episodic events   │     164 │
│ Decisions         │ 2039085 │
└───────────────────┴─────────┘
served by the running Synap gateway
```

```console
$ pytest tests --ignore=tests/stress -q
596 passed, 6 deselected in 118.10s (0:01:58)

$ mypy
Success: no issues found in 201 source files

$ ael check --strict </dev/null
ael check: 26 entities | 0 active changes | 0 errors, 0 warnings
coverage:  817/817 public source symbols covered by component ownership or explicit anchors
verified by: 4/4 anchors resolved (tests not executed)
```

`load_sensitive` tests assert wall-clock budgets, so a busy machine can fail
them; rerun on an idle host before treating a failure as a regression:

```console
$ pytest -m load_sensitive -q
1 failed, 4 passed, 1 skipped in 14.78s
FAILED tests/test_reranker.py::test_latency_budget
  AssertionError: reranking ten candidates took 42.56 ms (budget 30 ms)
$ pytest tests/test_reranker.py::test_latency_budget -q
1 passed in 0.14s
```

```console
$ PYTHONPATH=src python tests/stress/test_concurrent_workers.py --workers 4 --queries 8
Workers: 4 threads, Queries: 8
Throughput: 291.3 queries/sec
Average Latency: 11.54 ms
P95 Latency: 12.55 ms (Target Gate: < 25.0 ms) -> PASS
```

```console
$ PYTHONPATH=src python scripts/probe_cognitive_integrity.py --gateway-url http://127.0.0.1:8000 --out <path>
...
[PASS] long_conversation_fact: ...
[PASS] long_conversation_recent: ...
[FAIL] long_no_fabrication: La clave del módulo Cóndor no ha sido proporcionada en esta conversación. ...
12/13 probes passed - full transcript in <path>
```

The probe exits non-zero when any probe fails; the fabrication probe above is
an open quality finding, not a hidden success.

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
| **Worker Engine & Reasoning Pool** | `http://127.0.0.1:8082` | `Qwen 2.5 3B Instruct (Q8_0)` | AMD Ryzen 9 9950X (4 concurrent slots, AVX-512, 0 MB VRAM) | Adversarial Critic reviews, parallel MCTS branching search, and asynchronous triple extraction |
| **Cognitive Gateway & UI** | `http://127.0.0.1:8000` | FastAPI + Embedded Tokyo Night SPA | In-process Python 3.11+ / AsyncIO | 4-zone deterministic context assembler, session routing, ReAct loop, and live SSE streaming |
| **Web Intelligence** | `http://127.0.0.1:8088` | SearXNG (Docker sandbox) | Local network container | Private, zero-latency real-time web search and source retrieval |
| **Cognitive Storage Substrate** | Local NVMe (`./data/`) | KùzuDB (>=0.6) + DuckDB (>=1.0) + USearch (>=2.0) | 128 GB DDR5 memory-mapped | Dual Declarative (Concepts/WAL) and Procedural (TaskPatterns/Heuristics) memory with 384-d HNSW index |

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
| **GPU** | NVIDIA RTX 4060 Ti (16 GB VRAM) | • Main LLM: Qwen 2.5 14B `Q4_K_M` (~9.2 GB)<br>• Speculative Draft: Qwen 2.5 0.5B `Q8_0` (~0.8 GB)<br>• Paged KV Cache: FP8/`Q4_0` (~1.6–3.1 GB at 32k ctx)<br>• FlashAttention-2 execution | • VRAM Ceiling: **≤ 14.8 GB**<br>• Target TTFT: **< 800 ms**<br>• Inference: **30–45 tok/s** (target, speculative) |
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
- [Contributing](CONTRIBUTING.md) / [Security policy](SECURITY.md) - Setup, quality gates, and vulnerability reporting.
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

Development is documented in two channels: `odd/tasks/` holds the AI-readable
plan and slice-by-slice evidence, `docs/development/` the human-readable status
(see [Modularization status](docs/development/modularization_status.md)).
