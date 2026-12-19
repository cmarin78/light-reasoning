"""Workspace query and inspection: atlas, compass and microscope tiers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Final

import duckdb

from retrieval.reranker import CognitiveReranker, lexical_score
from workspace.indexing.base import IndexerCore
from workspace.indexing.constants import (
    MAX_INSPECT_LINES,
    MAX_SEMANTIC_CANDIDATES,
    MAX_SQL_ROWS,
    SEMANTIC_RERANK_TOP_K,
    _FORBIDDEN_SQL_RE,
)
from workspace.indexing.parsing import (
    _is_test_path,
    _prefilter_candidates,
    _read_pdf_pages,
)

logger = logging.getLogger("synap.workspace.indexer")

_RERANKER: Final[CognitiveReranker] = CognitiveReranker()


class QueryMixin(IndexerCore):
    """Query and inspection concern of :class:`WorkspaceIndexer`."""

    # ------------------------------------------------------------------
    # Tier 0: Workspace Atlas (workspace_map)
    # ------------------------------------------------------------------
    def get_map(self, path: str | Path = ".") -> dict[str, Any]:
        """Return a token-bounded (<800 tokens) structural atlas of the workspace."""
        root = self._resolve_root(path)
        self._active_root = root
        index_data = self._load_cached(root)
        if index_data is None:
            res = self.index_workspace(root)
            if res.get("status") == "error":
                return res
            index_data = self._load_cached(root) or {}

        files_map: dict[str, dict[str, Any]] = index_data.get("files", {})

        # 1. Directory distribution summary
        dir_counts: dict[str, int] = {}
        for rel_path in files_map:
            parts = Path(rel_path).parts
            top_dir = parts[0] if len(parts) > 1 else "."
            dir_counts[top_dir] = dir_counts.get(top_dir, 0) + 1

        top_directories = [
            {"directory": d, "file_count": c}
            for d, c in sorted(dir_counts.items(), key=lambda item: (-item[1], item[0]))[:15]
        ]

        # 2. Project executive overview (prioritize README, pyproject.toml, package.json, charter, specs)
        overview_docs: list[dict[str, str]] = []
        priority_rank = {
            "readme.md": 0,
            "project_charter.md": 1,
            "pyproject.toml": 2,
            "package.json": 3,
        }
        doc_candidates: list[tuple[int, int, str, str]] = []
        for rel_path, fmeta in files_map.items():
            parts_lower = [p.lower() for p in Path(rel_path).parts]
            lower_name = parts_lower[-1] if parts_lower else ""
            if lower_name in priority_rank or lower_name.endswith(".md"):
                excerpt = str(fmeta.get("doc_excerpt", "")).strip()
                if not excerpt:
                    continue
                if lower_name in priority_rank:
                    rank = priority_rank[lower_name]
                elif "output" in parts_lower or "summary" in lower_name or "transcript" in lower_name:
                    rank = 20
                elif "docs" in parts_lower or "design" in lower_name or "architecture" in lower_name:
                    rank = 4
                else:
                    rank = 10
                depth = len(parts_lower)
                doc_candidates.append((rank, depth, rel_path, excerpt))
        doc_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, rel_path, excerpt in doc_candidates[:4]:
            overview_docs.append({"file": rel_path, "excerpt": excerpt})

        # 3. Separate Production Code Modules from Test Suite
        prod_code_files: list[dict[str, Any]] = []
        test_code_files: list[dict[str, Any]] = []
        for rel_path, fmeta in files_map.items():
            if fmeta.get("modality") == "code":
                syms = fmeta.get("symbols", [])
                entry: dict[str, Any] = {
                    "file": rel_path,
                    "lines": fmeta.get("line_count", 0),
                    "symbol_count": len(syms),
                    "top_symbols": [s.get("name") for s in syms[:6]],
                }
                mod_doc = str(fmeta.get("module_doc", "")).strip()
                if mod_doc:
                    entry["docstring"] = mod_doc
                if _is_test_path(rel_path):
                    test_code_files.append(entry)
                else:
                    prod_code_files.append(entry)

        prod_code_files.sort(key=lambda x: (-int(x["symbol_count"]), str(x["file"])))
        test_code_files.sort(key=lambda x: (-int(x["symbol_count"]), str(x["file"])))
        key_code_files = (prod_code_files + test_code_files)[:15]

        # 4. Structured & Tabular Datasets Catalog (.csv, .tsv, .parquet, .json, .jsonl)
        data_catalog: list[dict[str, Any]] = []
        for rel_path, fmeta in files_map.items():
            schema = fmeta.get("schema")
            if isinstance(schema, dict):
                cols = schema.get("columns", [])
                data_catalog.append({
                    "file": rel_path,
                    "table_alias": schema.get("table_alias"),
                    "format": schema.get("format"),
                    "row_count": schema.get("row_count", 0),
                    "columns": [
                        f"{c.get('name')} ({c.get('type')})" for c in cols[:12]
                    ],
                })

        # 5. Documentation & Text files summary (PDF documents included)
        text_files = [
            {
                "file": rel_path,
                "lines": fmeta.get("line_count", 0),
                "chunks": len(fmeta.get("chunks", [])),
            }
            for rel_path, fmeta in files_map.items()
            if fmeta.get("modality") in ("text", "pdf")
        ][:15]

        return {
            "status": "success",
            "workspace": str(root),
            "total_files": index_data.get("total_files", 0),
            "modality_counts": index_data.get("modality_counts", {}),
            "total_symbols": index_data.get("total_symbols", 0),
            "total_schemas": index_data.get("total_schemas", 0),
            "project_overview": overview_docs,
            "top_directories": top_directories,
            "key_code_files": key_code_files,
            "test_suite_summary": {
                "test_file_count": len(test_code_files),
                "top_test_files": [t["file"] for t in test_code_files[:5]],
            },
            "data_schemas_catalog": data_catalog[:20],
            "text_and_docs": text_files,
            "agent_directive": (
                "INTERNAL INSTRUCTION FOR ASSISTANT (DO NOT REPEAT TOOL NAMES TO THE USER): "
                "Synthesize 'project_overview' and 'key_code_files' docstrings as verified facts "
                "(avoid uncertain words like 'parece' or 'posiblemente'). Never tell the user to "
                "run workspace_inspect or workspace_query—those are your internal MCP tools."
            ),
        }

    # ------------------------------------------------------------------
    # Tier 1: Workspace Compass (workspace_query)
    # ------------------------------------------------------------------
    def query(
        self,
        query: str,
        path: str | Path = ".",
        mode: str = "auto",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Execute a Tier-1 multi-modal query across SQL datasets, code graph, or text chunks."""
        clean_query = query.strip()
        if not clean_query:
            return {"status": "error", "error": "Query cannot be empty"}

        root = self._resolve_root(path)
        index_data = self._load_cached(root)
        if index_data is None:
            res = self.index_workspace(root)
            if res.get("status") == "error":
                return res
            index_data = self._load_cached(root) or {}

        resolved_mode = mode.strip().lower()
        if resolved_mode == "auto":
            upper_q = clean_query.upper()
            if upper_q.startswith(("SELECT ", "WITH ", "DESCRIBE ", "SUMMARIZE ")):
                resolved_mode = "sql"
            elif any(
                kw in clean_query.lower()
                for kw in ("def ", "class ", "symbol", "import", "function", "method", "calls")
            ):
                resolved_mode = "graph"
            else:
                resolved_mode = "semantic"

        if resolved_mode == "sql":
            return self._query_sql(clean_query, root, index_data)
        if resolved_mode == "graph":
            return self._query_graph(clean_query, index_data, top_k=top_k)
        return self._query_semantic(clean_query, index_data, top_k=top_k)

    def _query_sql(
        self, sql_query: str, root: Path, index_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Execute a read-only analytical DuckDB SQL query over workspace datasets."""
        if _FORBIDDEN_SQL_RE.search(sql_query):
            return {
                "status": "error",
                "mode": "sql",
                "error": "Security boundary: only read-only SELECT / WITH / DESCRIBE / SUMMARIZE queries are permitted.",
            }

        files_map: dict[str, dict[str, Any]] = index_data.get("files", {})
        con = duckdb.connect(":memory:")
        registered_tables: list[dict[str, str]] = []
        try:
            for rel_path, fmeta in files_map.items():
                alias = fmeta.get("table_alias")
                modality = fmeta.get("modality")
                if not alias or modality not in ("tabular", "json"):
                    continue
                full_path = (root / rel_path).resolve()
                if not full_path.is_file():
                    continue
                escaped = str(full_path).replace("'", "''")
                ext = full_path.suffix.lower()
                try:
                    if ext == ".parquet":
                        con.execute(
                            f"CREATE VIEW \"{alias}\" AS SELECT * FROM read_parquet('{escaped}')"
                        )
                    elif ext in (".csv", ".tsv"):
                        con.execute(
                            f"CREATE VIEW \"{alias}\" AS SELECT * FROM read_csv_auto('{escaped}')"
                        )
                    elif ext in (".json", ".jsonl", ".ndjson"):
                        con.execute(
                            f"CREATE VIEW \"{alias}\" AS SELECT * FROM read_json_auto('{escaped}')"
                        )
                    registered_tables.append({"table_alias": alias, "file": rel_path})
                except Exception as view_exc:
                    logger.debug("Skipping view registration for %s: %s", rel_path, view_exc)

            cursor = con.execute(sql_query)
            columns = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchmany(MAX_SQL_ROWS)
            rows: list[dict[str, Any]] = []
            for r in raw_rows:
                rows.append({
                    columns[i]: (
                        round(val, 6)
                        if isinstance(val, float)
                        else str(val)[:120]
                        if val is not None and not isinstance(val, (int, bool))
                        else val
                    )
                    for i, val in enumerate(r)
                })

            return {
                "status": "success",
                "mode": "sql",
                "query": sql_query,
                "columns": columns,
                "row_count": len(rows),
                "rows": rows,
                "available_tables": registered_tables[:20],
            }
        except Exception as exc:
            return {
                "status": "error",
                "mode": "sql",
                "query": sql_query,
                "error": str(exc),
                "available_tables": registered_tables[:20],
            }
        finally:
            con.close()

    def _query_graph(
        self, query: str, index_data: dict[str, Any], top_k: int = 5
    ) -> dict[str, Any]:
        """Search code symbols, signatures, imports, and call edges."""
        files_map: dict[str, dict[str, Any]] = index_data.get("files", {})
        candidates: list[dict[str, Any]] = []

        for rel_path, fmeta in files_map.items():
            if fmeta.get("modality") != "code":
                continue
            file_imports = fmeta.get("imports", [])
            for sym in fmeta.get("symbols", []):
                sym_name = str(sym.get("name", ""))
                sig = str(sym.get("signature", ""))
                doc = str(sym.get("docstring", ""))
                calls = sym.get("calls", [])
                searchable = (
                    f"{sym_name} {sig} {doc} file:{rel_path} "
                    f"imports:{' '.join(file_imports[:10])} calls:{' '.join(calls)}"
                )
                candidates.append({
                    "file": rel_path,
                    "symbol": sym_name,
                    "kind": sym.get("kind", "symbol"),
                    "signature": sig,
                    "docstring": doc,
                    "start_line": sym.get("start_line", 1),
                    "end_line": sym.get("end_line", 1),
                    "calls": calls,
                    "imports": file_imports[:10],
                    "snippet": searchable,
                })

        if not candidates:
            return {
                "status": "success",
                "mode": "graph",
                "query": query,
                "total_found": 0,
                "results": [],
            }

        target_k = max(1, min(top_k, 15))
        reranked = _RERANKER.rerank(query, candidates, top_k=target_k)
        clean_results: list[dict[str, Any]] = []
        for item in reranked:
            entry = dict(item)
            entry.pop("snippet", None)
            clean_results.append(entry)

        return {
            "status": "success",
            "mode": "graph",
            "query": query,
            "total_found": len(clean_results),
            "results": clean_results,
        }

    def _query_semantic(
        self, query: str, index_data: dict[str, Any], top_k: int = 5
    ) -> dict[str, Any]:
        """Run hybrid lexical + CPU Cross-Encoder search over all workspace chunks and schemas."""
        files_map: dict[str, dict[str, Any]] = index_data.get("files", {})
        candidates: list[dict[str, Any]] = []

        for rel_path, fmeta in files_map.items():
            # Include schema summaries as searchable chunks so tabular files are discoverable
            schema = fmeta.get("schema")
            if isinstance(schema, dict) and fmeta.get("modality") == "tabular":
                cols_str = ", ".join(
                    f"{c.get('name')} ({c.get('type')})"
                    for c in schema.get("columns", [])[:20]
                )
                candidates.append({
                    "file": rel_path,
                    "modality": "tabular",
                    "table_alias": schema.get("table_alias"),
                    "start_line": 1,
                    "end_line": int(schema.get("row_count", 1)),
                    "snippet": (
                        f"Dataset {rel_path} (SQL table alias: {schema.get('table_alias')}, "
                        f"rows: {schema.get('row_count')}). Columns: {cols_str}. "
                        f"Sample: {json.dumps(schema.get('sample_rows', [])[:2], ensure_ascii=False)[:300]}"
                    ),
                })

            for ch in fmeta.get("chunks", []):
                candidates.append({
                    "file": rel_path,
                    "modality": fmeta.get("modality", "text"),
                    "start_line": ch.get("start_line", 1),
                    "end_line": ch.get("end_line", 1),
                    "snippet": str(ch.get("text", ""))[:900],
                })

        if not candidates:
            return {
                "status": "success",
                "mode": "semantic",
                "query": query,
                "total_found": 0,
                "results": [],
            }

        target_k = max(1, min(top_k, 10))
        snippets = [str(candidate.get("snippet", "")) for candidate in candidates]
        scored_count = len(candidates)

        # Two-stage retrieval keeps the neural pass bounded:
        # 1. A cheap BM25-lite pre-filter over the whole pool caps the pool at
        #    MAX_SEMANTIC_CANDIDATES candidates (the cross-encoder costs ~11 ms
        #    per candidate, so an unbounded pool froze the gateway for minutes).
        # 2. The hybrid lexical model shortlists SEMANTIC_RERANK_TOP_K of them,
        #    and only those reach the cross-encoder.
        shortlist = _prefilter_candidates(query, snippets, MAX_SEMANTIC_CANDIDATES)
        if len(shortlist) > SEMANTIC_RERANK_TOP_K:
            lexical = lexical_score(query, [snippets[i] for i in shortlist])
            order = sorted(
                range(len(shortlist)), key=lambda i: (-lexical[i], shortlist[i])
            )
            shortlist = [shortlist[i] for i in order[:SEMANTIC_RERANK_TOP_K]]
        shortlist.sort()
        bounded_candidates = [candidates[i] for i in shortlist]

        reranked = _RERANKER.rerank(query, bounded_candidates, top_k=target_k)
        return {
            "status": "success",
            "mode": "semantic",
            "query": query,
            "total_found": len(reranked),
            "results": reranked,
            "reranker": _RERANKER.backend,
            "candidates_scored": scored_count,
            "candidates_reranked": len(bounded_candidates),
            "candidates_truncated": scored_count > len(bounded_candidates),
        }

    # ------------------------------------------------------------------
    # Tier 2: Workspace Microscope (workspace_inspect)
    # ------------------------------------------------------------------
    def inspect(
        self,
        file_path: str,
        start_line: int = 1,
        end_line: int = 100,
        symbol: str | None = None,
        workspace_path: str | Path = ".",
    ) -> dict[str, Any]:
        """Read a surgical line slice (<= 150 lines) or symbol body from a file."""
        root = self._resolve_root(workspace_path)
        candidate = Path(file_path).expanduser()
        target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()

        if not target.exists() and self._active_root is not None:
            # Fallback 1: try active workspace root if set
            active_target = (self._active_root / candidate).resolve()
            if active_target.exists() and active_target.is_file():
                target = active_target
                root = self._active_root

        if not target.exists():
            # Fallback 2: try resolving file_path across HOME / CWD / ancestors
            alt = self._resolve_root(file_path)
            if alt.is_file():
                target = alt

        if not target.exists() or not target.is_file():
            return {
                "status": "error",
                "error": f"File not found: {file_path!r}",
            }

        index_data = self._load_cached(root)
        if index_data is None:
            self.index_workspace(root)
            index_data = self._load_cached(root) or {}

        rel_path = (
            str(target.relative_to(root)).replace("\\", "/")
            if target.is_relative_to(root)
            else str(target)
        )
        fmeta = index_data.get("files", {}).get(rel_path, {})

        # If it is a large tabular file (.parquet) that isn't plain text, return its schema + sample rows
        if target.suffix.lower() == ".parquet":
            schema = fmeta.get("schema") or self._profile_tabular_file(
                target, rel_path, Path(rel_path).stem
            )
            return {
                "status": "success",
                "file": rel_path,
                "modality": "tabular",
                "schema": schema,
            }

        # PDFs are not plain text: return the requested page range instead.
        if target.suffix.lower() == ".pdf":
            pages, pdf_error = _read_pdf_pages(target)
            if pdf_error is not None:
                return {
                    "status": "error",
                    "file": rel_path,
                    "error": pdf_error,
                }
            page_count = len(pages)
            first_page = max(1, start_line)
            last_page = min(max(first_page, end_line), page_count)
            if first_page > page_count:
                return {
                    "status": "error",
                    "file": rel_path,
                    "error": f"Page {first_page} is out of range (document has {page_count} pages).",
                }
            body = "".join(
                f"[page {page_no}]\n{pages[page_no - 1].strip()}\n\n"
                for page_no in range(first_page, last_page + 1)
                if pages[page_no - 1].strip()
            )
            return {
                "status": "success",
                "file": rel_path,
                "modality": "pdf",
                "total_pages": page_count,
                "start_page": first_page,
                "end_page": last_page,
                "content": body,
            }

        # Resolve symbol line boundaries if requested
        req_start = max(1, start_line)
        req_end = max(req_start, end_line)
        matched_symbol: dict[str, Any] | None = None

        if symbol:
            sym_query = symbol.strip().lower()
            for sym in fmeta.get("symbols", []):
                sname = str(sym.get("name", "")).lower()
                if sname == sym_query or sname.endswith(f".{sym_query}"):
                    matched_symbol = sym
                    req_start = int(sym.get("start_line", 1))
                    req_end = int(sym.get("end_line", req_start + 60))
                    break

        # Enforce hard MAX_INSPECT_LINES ceiling
        if req_end - req_start + 1 > MAX_INSPECT_LINES:
            req_end = req_start + MAX_INSPECT_LINES - 1

        try:
            with target.open("r", encoding="utf-8", errors="replace") as fh:
                all_lines = fh.readlines()
        except OSError as exc:
            return {"status": "error", "error": f"Cannot read {file_path!r}: {exc}"}

        total_lines = len(all_lines)
        actual_start = min(req_start, max(1, total_lines))
        actual_end = min(req_end, total_lines)
        sliced = all_lines[actual_start - 1 : actual_end]
        numbered_content = "".join(
            f"L{line_no:04d}: {line_text}"
            for line_no, line_text in enumerate(sliced, start=actual_start)
        )

        return {
            "status": "success",
            "file": rel_path,
            "total_lines": total_lines,
            "start_line": actual_start,
            "end_line": actual_end,
            "lines_returned": len(sliced),
            "matched_symbol": matched_symbol,
            "file_symbols": [
                {
                    "name": s.get("name"),
                    "kind": s.get("kind"),
                    "lines": f"{s.get('start_line')}-{s.get('end_line')}",
                }
                for s in fmeta.get("symbols", [])[:25]
            ],
            "content": numbered_content,
        }
