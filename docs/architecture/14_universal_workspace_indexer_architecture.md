# Universal Workspace Indexer & Multi-Format Project Explorer Architecture

Status: **Implemented** (`src/workspace/indexer.py`, `src/mcp/tools/workspace.py`, `tests/test_workspace_indexer.py`) — tri-modal workspace ingestion and 3-tier progressive zoom across source code, `.txt`, `.json`, `.jsonl`, `.csv`, `.parquet`, `.md`, and logs without context saturation or VRAM exhaustion.

---

## 1. Executive Summary & Core Principle

A 32k-token context window holds roughly 2,500 lines of raw text. Attempting to inspect a project with hundreds or thousands of files by reading raw files into the prompt causes immediate **Context Asphyxiation** (token exhaustion, KV-cache eviction, and "lost-in-the-middle" attention collapse).

To explore arbitrarily large workspaces without choking, Synap enforces the **Zero-Raw-Dump Invariant**:

> **Never feed raw bulk files to the 14B reasoning model.** Instead, route every file format through a specialized CPU ingestion adapter into Synap's existing tri-modal embedded storage (**KùzuDB + DuckDB + USearch**), and expose a **3-Tier Progressive Zoom Protocol** (Atlas $\rightarrow$ Compass $\rightarrow$ Microscope) via MCP tools.

---

## 2. Multi-Format Ingestion & Storage Routing Architecture

Synap already embeds three world-class engines in-process. Each file modality is routed to the engine mathematically suited for its structure:

```mermaid
flowchart TD
    subgraph Workspace ["Heterogeneous Project Workspace (10 to 100,000+ Files)"]
        CODE["Source Code<br/>(.py, .ts, .go, .rs, .cpp)"]
        TABULAR["Structured & Tabular Data<br/>(.csv, .tsv, .json, .jsonl, .parquet)"]
        TEXT["Unstructured Docs & Logs<br/>(.txt, .md, .rst, .log)"]
    end

    subgraph Adapters ["CPU Ingestion Adapters (Ryzen 9950X - 0 MB VRAM)"]
        AST["AST & Symbol Skeletonizer<br/>(Signatures, Imports, Call Graph)"]
        OLAP["DuckDB Zero-Copy Profiler<br/>(Schema, Types, SUMMARIZE Stats)"]
        CHUNK["Hierarchical Semantic Chunker<br/>(Header/Paragraph Windows + Byte Offsets)"]
    end

    subgraph Substrate ["Embedded Tri-Modal Storage Substrate"]
        KUZU[("KùzuDB Property Graph<br/>(FileNode, SymbolNode, SchemaNode)")]
        DUCK[("DuckDB OLAP Engine<br/>(Virtual Views over CSV/JSON/Parquet)")]
        HNSW[("USearch HNSW Index<br/>(384-d Embeddings + Byte Pointers)")]
    end

    subgraph Explorer ["3-Tier Progressive Zoom MCP Tools"]
        T0["Tier 0: workspace_map<br/>(Topology, File Counts, Schemas)"]
        T1["Tier 1: workspace_query<br/>(SQL on Data | Cypher on Code | Hybrid Search)"]
        T2["Tier 2: workspace_inspect<br/>(Surgical Line/Byte Slice Reader)"]
    end

    CODE --> AST
    TABULAR --> OLAP
    TEXT --> CHUNK

    AST --> KUZU
    AST --> HNSW
    OLAP --> DUCK
    OLAP --> KUZU
    CHUNK --> HNSW
    CHUNK --> KUZU

    KUZU --> T0
    KUZU --> T1
    DUCK --> T1
    HNSW --> T1
    T1 --> T2
```

### 2.1 Modality Routing Matrix

The traversal skips build/packaging directories, transient audit clones (`data/audit_targets`,
`lazydocker_repo`), any nested git checkout and the runtime artifact subtrees
(`data/threads`, `data/uploads`, `data/benchmarks`, `data/audit`, `data/workspaces`),
so the indexed corpus never contains the workspace's own state.

| File Category | Extensions | Ingestion Strategy | Primary Engine | What Enters the Graph / Index |
| :--- | :--- | :--- | :--- | :--- |
| **Source Code** | `.py`, `.js`, `.ts`, `.go`, `.rs`, `.c`, `.java`, `.sh` | AST / Tree-sitter skeletonization | **KùzuDB** + **USearch** | File path, classes, function signatures, docstrings, `IMPORTS` and `CALLS` edges, byte offsets. |
| **Tabular & Structured** | `.csv`, `.tsv`, `.parquet`, `.json`, `.jsonl`, `.xml`, `.yaml` | Zero-copy schema & statistical profiling | **DuckDB** + **KùzuDB** | Column names, data types, row counts, null ratios, min/max/quantiles, and 3 sample rows. |
| **Documents & Text** | `.txt`, `.md`, `.rst`, `.adoc`, `.log`, `.cfg`, `.ini` | Heading-aware sliding window chunking (1,400 characters per chunk, 4-line overlap) | **USearch** + **KùzuDB** | Document outline, section headers, 384-d vector embeddings, and `(file_path, start_line, end_line)` pointers. |
| **PDF Documentation** | `.pdf` | `pypdf` page-text extraction, page-bounded semantic chunks | **USearch** + **KùzuDB** | Page-level chunks with `(file_path, page_number)` pointers; degrades to a clear `pdf_error` when `pypdf` is absent. |

---

## 3. Storage Schema Extensions

### 3.1 KùzuDB Workspace Topology DDL

```cypher
CREATE NODE TABLE WorkspaceFile (
    file_id STRING,
    rel_path STRING,
    modality STRING,        -- 'code' | 'tabular' | 'json' | 'text' | 'config'
    extension STRING,
    size_bytes INT64,
    content_hash STRING,    -- Blake2b-128 for incremental delta indexing
    summary STRING,
    last_indexed INT64,
    PRIMARY KEY (file_id)
);

CREATE NODE TABLE CodeSymbol (
    symbol_id STRING,
    name STRING,
    kind STRING,            -- 'class' | 'function' | 'method' | 'interface'
    signature STRING,
    start_line INT64,
    end_line INT64,
    PRIMARY KEY (symbol_id)
);

CREATE NODE TABLE DataSchema (
    schema_id STRING,
    row_count INT64,
    columns_json STRING,    -- JSON array of {name, type, null_pct, distinct_count, min, max}
    sample_json STRING,     -- 3 representative rows
    PRIMARY KEY (schema_id)
);

CREATE REL TABLE CONTAINS_SYMBOL (FROM WorkspaceFile TO CodeSymbol);
CREATE REL TABLE HAS_SCHEMA (FROM WorkspaceFile TO DataSchema);
CREATE REL TABLE DEPENDS_ON (FROM WorkspaceFile TO WorkspaceFile, import_name STRING);
CREATE REL TABLE INVOKES (FROM CodeSymbol TO CodeSymbol);
```

### 3.2 Incremental Content-Addressable Indexing

To avoid re-indexing thousands of unchanged files:
1. A fast directory walker (respecting `.gitignore` and skipping `.git`, `node_modules`, `.venv`, `__pycache__`) computes `(mtime, size_bytes)` and a streaming **Blake2b** hash.
2. Only files whose `content_hash` differs from the stored `WorkspaceFile.content_hash` in KùzuDB are re-parsed.
3. Cold indexing of 10,000 files runs across 16 worker threads on the Ryzen 9950X; warm delta checks finish in $< 50$ ms.

---

## 4. Handling `.csv`, `.json`, and `.txt` at Scale

### 4.1 Structured & Tabular Files (`.csv`, `.json`, `.jsonl`, `.parquet`)
Why LLMs choke on data files: A single 200 MB `.csv` or `.json` file contains ~50,000,000 tokens. Reading it with `cat` or `head` either overflows memory or misses the distribution of the dataset.

**Synap Solution — DuckDB Analytical Virtualization:**
1. **At Indexing Time:** Synap executes `DESCRIBE SELECT * FROM read_csv_auto('path')` and `SUMMARIZE SELECT * FROM read_csv_auto('path')` (or `read_json_auto`). This extracts the exact column types, min/max, mean, percentiles, and null percentages into a `DataSchema` node consuming $< 250$ tokens.
2. **At Query Time:** When the user asks *"Which customers in `sales_2026.csv` had failed transactions over $10k?"*, the model does **not** read the CSV. It invokes `workspace_query(mode="sql", query="SELECT customer_id, SUM(amount) FROM read_csv_auto('sales_2026.csv') WHERE status='FAILED' GROUP BY 1 HAVING SUM(amount) > 10000 LIMIT 20")` and receives a compact 20-row markdown table.

### 4.2 Unstructured Text & Logs (`.txt`, `.md`, `.log`)
Why LLMs choke on text folders: Hundreds of `.txt` notes or multi-megabyte `.log` files bury relevant paragraphs under megabytes of noise.

**Synap Solution — Offset-Indexed Semantic Windows:**
1. **At Indexing Time:** Files are segmented along structural boundaries (Markdown headings, blank lines, or timestamped log blocks) into chunks of at most **1,400 characters** with a **4-line overlap**. Each chunk carries `(file_id, start_line, end_line)` and is embedded on CPU into USearch HNSW.
2. **At Query Time (bounded, two-stage):** the CPU Cross-Encoder costs $\approx 11$ ms per candidate, so an unbounded pool froze the gateway for minutes. Synap therefore scores the whole pool with a cheap BM25-lite rare-term pre-filter, keeps at most **256** candidates, shortlists the best **64** with the hybrid lexical model, and reranks only those with the **CPU Cross-Encoder Reranker**. The response reports `candidates_scored`, `candidates_reranked` and `candidates_truncated` so the model knows the search was bounded.

---

## 5. The 3-Tier Progressive Zoom Protocol (MCP Toolset)

Instead of iterating `ls` and `cat` blindly, the ReAct loop is equipped with the four
specialized, token-bounded progressive-zoom tools below (15 MCP tools are
registered in total, including the repository-ingestion and utility tools):

| Tier | MCP Tool | Purpose | Max Output Budget |
| :--- | :--- | :--- | :--- |
| **Ingestion** | `workspace_index` | Index or incrementally refresh a directory path across all supported file formats. | $\le 300$ tokens (status & counts) |
| **Tier 0 (Map)** | `workspace_map` | Return the structural overview of the project: directory tree summary, file counts by extension, key entry points, and available data schemas. | $\le 800$ tokens |
| **Tier 1 (Compass)** | `workspace_query` | Unified multi-modal search:<br>• `mode="semantic"`: HNSW + Cross-Encoder search across code & `.txt`/`.md`.<br>• `mode="sql"`: Read-only DuckDB SQL query over `.csv`/`.json`/`.parquet`.<br>• `mode="graph"`: Symbol & dependency lookup in KùzuDB. | $\le 1,200$ tokens |
| **Tier 2 (Microscope)** | `workspace_inspect` | Read a surgical line slice (`start_line` to `end_line`, capped at 150 lines) of a specific file or symbol definition. | $\le 1,000$ tokens |

### Token Budget Guarantee

In a 10-iteration ReAct loop, even if the model invokes `workspace_map` $\rightarrow$ `workspace_query` $\rightarrow$ `workspace_inspect`, the total injected observation payload is strictly bounded:

$$T_{\text{total}} \le 800 + 1200 + 1000 = 3,000 \text{ tokens} \ll B_{\text{zone3}} \text{ (17,664 tokens)}$$

This guarantees **zero context saturation** whether the project contains 10 files or 50,000 files.

---

## 6. Hardware Budget & Verification Gates

| Metric | Target SLA | Execution Unit | Verification Method |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Overhead** | **0 MB** | CPU Only (Ryzen 9950X) | `nvidia-smi` delta during 10k-file indexing |
| **Cold Indexing Throughput** | **$\ge 500$ files / sec** | 16 CPU Threads | Benchmark over mixed `.py`/`.txt`/`.json`/`.csv` tree |
| **Warm Delta Sync (10k files)** | **$< 100$ ms** | Blake2b + `stat()` cache | Incremental re-index test with 1 modified file |
| **DuckDB Tabular Query (1M rows)** | **$< 80$ ms** | DuckDB vectorized engine | Analytical `GROUP BY` query over 1M-row CSV/JSON |
| **Hybrid Chunk Retrieval + Rerank** | **$< 1$ s per query** | BM25-lite pre-filter (≤256 candidates) + CPU Cross-Encoder (≤64 candidates) | Top-5 retrieval over a 2,237-chunk workspace; measured 776 ms end to end |
| **Max Observation Footprint** | **$\le 1,200$ tokens / call** | MCP Tool Formatter | Hard token ceiling enforcement per tool response |

---

## 7. Implementation Checklist

- [x] **Phase A — Multi-Format Ingestion Core (`src/workspace/indexer.py`):** Directory walker with `.gitignore` / ignored-directory pruning, Blake2b-128 delta hashing, and modality router.
- [x] **Phase B — Format Adapters (`src/workspace/indexer.py`):**
  - [x] Python `ast` + polyglot regex symbol/import/call extractor for source files.
  - [x] DuckDB zero-copy `DESCRIBE` / `SUMMARIZE` profiler and virtual SQL view engine for `.csv`, `.tsv`, `.json`, `.jsonl`, and `.parquet`.
  - [x] Section-aware sliding window chunker with line pointers for `.txt`, `.md`, `.rst`, `.log`, and configs.
  - [x] PDF page-text extractor (`pypdf`) producing page-referenced semantic chunks, with graceful degradation when the parser is not installed.
- [x] **Phase C — MCP Tool Registration (`src/mcp/tools/workspace.py`):** Expose `workspace_index`, `workspace_map`, `workspace_query`, and `workspace_inspect` in `MCPRegistry` and `DEFAULT_KNOWN_TOOLS`.
- [x] **Phase D — Verification Suite (`tests/test_workspace_indexer.py`):** Multi-format project test battery (117+ files across Python, TypeScript, CSV, JSON, JSONL, Markdown, TXT, and logs) verifying incremental delta caching, DuckDB SQL aggregations, symbol graph lookup, semantic chunk search, and surgical line caps.
