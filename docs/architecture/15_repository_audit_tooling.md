# Repository Audit Tooling Architecture

Status: **Implemented** (`src/mcp/tools/git_tool.py`, `src/gateway/react.py`, `src/gateway/server.py`, `src/workspace/indexer.py`).

Auditing a heavy repository requires three capabilities that the earlier toolset
lacked: a way to *ingest* an external repository, enough ReAct rounds to walk it,
and a way to read the PDF documentation that ships alongside the code.

---

## 1. Git & GitHub Ingestion (`src/mcp/tools/git_tool.py`)

Two MCP tools are registered in `MCPRegistry` and in `DEFAULT_KNOWN_TOOLS`:

| Tool | Purpose |
| :--- | :--- |
| `git_clone(repo_url, target_dir, depth=1, timeout=60)` | Shallow-clones a GitHub repository so the workspace indexer can ingest it. |
| `git_inspect(repo_path=".", max_commits=10, timeout=30)` | Summarizes the recent history of a local checkout: commit messages, contributors, and per-file insertion/deletion statistics. |

### 1.1 Safety model

* **URL allowlist.** Only `https://github.com/<owner>/<repo>[.git]`,
  `git@github.com:<owner>/<repo>[.git]`,
  `ssh://git@github.com/<owner>/<repo>[.git]` and
  `git://github.com/<owner>/<repo>[.git]` are accepted. Any URL containing
  shell metacharacters, whitespace, `..`, or a leading `-` is rejected.
* **No shell.** Every invocation uses an argument vector with `shell=False`.
  The clone command terminates option parsing with `--`, so a hostile URL can
  never be reinterpreted as a git flag.
* **Bounded execution.** Clone is capped at 60 s, inspection at 30 s, and both
  truncate stdout before returning it to the model.
* **Target hygiene.** The destination must be empty or non-existent; an
  existing file or a populated directory is refused.

### 1.2 Inspection output

`git_inspect` parses `git log --numstat` into structured records:

```json
{
  "status": "success",
  "branch": "main",
  "commits": [{"hash": "…", "author": "…", "email": "…", "date": "…",
               "subject": "…", "files": [{"file": "…", "insertions": 3, "deletions": 1}]}],
  "contributors": [{"author": "…", "email": "…", "commits": 4}],
  "file_change_stats": [{"file": "…", "insertions": 12, "deletions": 2, "commits": 2}],
  "totals": {"commits": 4, "files_touched": 6, "insertions": 40, "deletions": 9}
}
```

---

## 2. Dynamic ReAct Iteration Budget (`src/gateway/react.py`, `src/gateway/server.py`)

The ReAct loop previously hardcoded `MAX_TOOL_ITERATIONS = 5`, which is too
small for an audit that must clone, map, query, and inspect.

* `ChatCompletionRequest.max_tool_iterations: int | None` — `None` keeps the
  default of 5.
* `MAX_TOOL_ITERATIONS_CEILING = 20` — the hard safety ceiling enforced by the
  request schema (`ge=1`, `le=20`) and by `resolve_max_tool_iterations()`.
* `_react_stream(..., max_iterations=...)` receives the resolved budget in both
  the streaming and the non-streaming code paths; the static constant is no
  longer forced onto the request.

The safety valve is unchanged: on the final round the tools are withheld so the
model always synthesises an answer.

---

## 3. PDF Documentation Ingestion (`src/workspace/indexer.py`)

`.pdf` files are routed to a dedicated adapter:

* `_read_pdf_pages()` extracts the text of every page with `pypdf`. When the
  parser is not installed the document is still indexed, but it carries a
  `pdf_error` naming the missing dependency, and the error is surfaced in the
  `workspace_index` summary (`pdf_errors`).
* `_chunk_pdf_pages()` segments the pages into bounded semantic chunks that
  carry a page reference (`page`, `start_line`, `end_line`) and a
  `[file pN]` header, so they are retrievable by `workspace_query(mode="semantic")`.
* `workspace_inspect` interprets the line range of a PDF as a **page range** and
  returns the extracted text of those pages.
* `workspace_map` lists PDFs among the documentation files.

`pypdf` is declared as the optional extra `pdf` (`pip install synap[pdf]`).

---

## 4. Verification

| Suite | Coverage |
| :--- | :--- |
| `tests/test_mcp.py` | URL allowlist and injection rejection, shallow-clone argument vector, non-empty target refusal, real-repository history summary, registry exposure. |
| `tests/test_react_loop.py` | Custom iteration budget honoured, resolver clamping to the ceiling. |
| `tests/test_gateway.py` | `max_tool_iterations` accepted, defaulted, and rejected above the ceiling. |
| `tests/test_workspace_indexer.py` | PDF page chunking, semantic retrieval, page-range inspection, and graceful degradation without `pypdf`. |
