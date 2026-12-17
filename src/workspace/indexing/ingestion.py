"""Workspace ingestion: traversal, format adapters and chunking."""

from __future__ import annotations

import ast
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import duckdb

from workspace.indexing.base import IndexerCore
from workspace.indexing.constants import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_LINES,
    IGNORED_DIRS,
    RUNTIME_INDEX_PREFIXES,
    TRANSIENT_INDEX_DIRS,
    _POLYGLOT_CLASS_RE,
    _POLYGLOT_FUNC_RE,
    _POLYGLOT_IMPORT_RE,
)
from workspace.indexing.parsing import (
    _classify_modality,
    _compute_file_hash,
    _extract_doc_excerpt,
    _is_nested_clone,
    _make_table_alias,
    _read_pdf_pages,
)

logger = logging.getLogger("synap.workspace.indexer")


class IngestionMixin(IndexerCore):
    """Ingestion concern of :class:`WorkspaceIndexer`."""

    # ------------------------------------------------------------------
    # Ingestion & Incremental Indexing
    # ------------------------------------------------------------------
    def index_workspace(
        self,
        path: str | Path = ".",
        force: bool = False,
        max_files: int = 10_000,
    ) -> dict[str, Any]:
        """Index or incrementally update a workspace directory across all formats."""
        started = time.perf_counter()
        root = self._resolve_root(path)
        if not root.exists() or not root.is_dir():
            return {
                "status": "error",
                "error": f"Workspace directory does not exist: {path!r}",
            }
        self._active_root = root

        previous = None if force else self._load_cached(root)
        prev_files: dict[str, dict[str, Any]] = (
            previous.get("files", {}) if isinstance(previous, dict) else {}
        )

        new_files: dict[str, dict[str, Any]] = {}
        used_aliases: set[str] = set()
        reused_count = 0
        indexed_count = 0
        skipped_count = 0
        modality_counts: dict[str, int] = {
            "code": 0,
            "tabular": 0,
            "json": 0,
            "text": 0,
            "pdf": 0,
        }

        file_candidates: list[tuple[Path, str, str]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune ignored, build/packaging and transient clone directories
            # in-place. Nested clones (a directory carrying its own .git) are
            # throwaway audit targets, not part of the audited project.
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in IGNORED_DIRS
                and not d.startswith(".git")
                and not d.endswith(".egg-info")
                and d not in TRANSIENT_INDEX_DIRS
                and not _is_nested_clone(Path(dirpath) / d)
            )
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full_path = Path(dirpath) / fname
                rel_path = str(full_path.relative_to(root)).replace("\\", "/")
                # Never index the runtime artifact subtrees (index cache, chat
                # threads, uploads, benchmarks, audit evidence).
                if rel_path.startswith(RUNTIME_INDEX_PREFIXES):
                    continue
                modality = _classify_modality(full_path.suffix)
                if modality is None:
                    skipped_count += 1
                    continue
                file_candidates.append((full_path, rel_path, modality))
                if len(file_candidates) >= max_files:
                    break
            if len(file_candidates) >= max_files:
                break

        for full_path, rel_path, modality in file_candidates:
            content_hash = _compute_file_hash(full_path)
            if not content_hash:
                skipped_count += 1
                continue

            try:
                size_bytes = full_path.stat().st_size
            except OSError:
                skipped_count += 1
                continue

            cached_entry = prev_files.get(rel_path)
            if (
                not force
                and cached_entry is not None
                and cached_entry.get("content_hash") == content_hash
                and cached_entry.get("size_bytes") == size_bytes
            ):
                entry = dict(cached_entry)
                if entry.get("table_alias"):
                    used_aliases.add(str(entry["table_alias"]))
                new_files[rel_path] = entry
                reused_count += 1
                modality_counts[modality] = modality_counts.get(modality, 0) + 1
                continue

            entry = self._ingest_single_file(
                full_path, rel_path, modality, size_bytes, content_hash, used_aliases
            )
            new_files[rel_path] = entry
            indexed_count += 1
            modality_counts[modality] = modality_counts.get(modality, 0) + 1

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        total_symbols = sum(
            len(f.get("symbols", [])) for f in new_files.values()
        )
        total_schemas = sum(
            1 for f in new_files.values() if f.get("schema") is not None
        )
        total_chunks = sum(
            len(f.get("chunks", [])) for f in new_files.values()
        )
        pdf_errors = [
            {"file": rel_path, "error": str(fmeta.get("pdf_error"))}
            for rel_path, fmeta in new_files.items()
            if fmeta.get("pdf_error")
        ]

        index_payload: dict[str, Any] = {
            "root": str(root),
            "indexed_at": int(time.time()),
            "total_files": len(new_files),
            "modality_counts": modality_counts,
            "total_symbols": total_symbols,
            "total_schemas": total_schemas,
            "total_chunks": total_chunks,
            "files": new_files,
        }
        self._save_cached(root, index_payload)

        return {
            "status": "success",
            "workspace": str(root),
            "total_files": len(new_files),
            "newly_indexed": indexed_count,
            "reused_cached": reused_count,
            "skipped_unsupported": skipped_count,
            "modality_counts": modality_counts,
            "total_symbols": total_symbols,
            "total_schemas": total_schemas,
            "total_chunks": total_chunks,
            "pdf_errors": pdf_errors,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def _ingest_single_file(
        self,
        full_path: Path,
        rel_path: str,
        modality: str,
        size_bytes: int,
        content_hash: str,
        used_aliases: set[str],
    ) -> dict[str, Any]:
        """Route a single file to its specialized format adapter."""
        base: dict[str, Any] = {
            "rel_path": rel_path,
            "modality": modality,
            "extension": full_path.suffix.lower(),
            "size_bytes": size_bytes,
            "content_hash": content_hash,
            "line_count": 0,
            "symbols": [],
            "imports": [],
            "schema": None,
            "table_alias": None,
            "chunks": [],
        }

        if modality == "code":
            code_info = self._extract_code_file(full_path, rel_path)
            base.update(code_info)
        elif modality == "tabular":
            alias = _make_table_alias(rel_path, used_aliases)
            base["table_alias"] = alias
            base["schema"] = self._profile_tabular_file(full_path, rel_path, alias)
        elif modality == "json":
            alias = _make_table_alias(rel_path, used_aliases)
            json_info = self._profile_json_file(full_path, rel_path, alias)
            base.update(json_info)
        elif modality == "text":
            text_info = self._chunk_text_file(full_path, rel_path)
            base.update(text_info)
        elif modality == "pdf":
            pdf_info = self._extract_pdf_file(full_path, rel_path)
            base.update(pdf_info)

        return base

    # ------------------------------------------------------------------
    # Format Adapters
    # ------------------------------------------------------------------
    def _extract_code_file(self, full_path: Path, rel_path: str) -> dict[str, Any]:
        """Extract AST symbols, imports, call edges, and chunks from source code."""
        try:
            text = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {"line_count": 0, "symbols": [], "imports": [], "chunks": []}

        lines = text.splitlines()
        line_count = len(lines)
        symbols: list[dict[str, Any]] = []
        imports: list[str] = []

        if full_path.suffix.lower() == ".py":
            symbols, imports, module_doc = self._parse_python_ast(text, lines)
        else:
            symbols, imports = self._parse_polyglot_regex(lines)
            module_doc = ""

        chunks = self._build_relation_aware_chunks(lines, rel_path, symbols, module_doc)
        return {
            "line_count": line_count,
            "module_doc": module_doc,
            "symbols": symbols,
            "imports": imports,
            "chunks": chunks,
        }

    def _parse_python_ast(
        self, source: str, lines: list[str]
    ) -> tuple[list[dict[str, Any]], list[str], str]:
        """Extract classes, functions, methods, imports, and module docstring from Python AST."""
        symbols: list[dict[str, Any]] = []
        imports: list[str] = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            syms, imps = self._parse_polyglot_regex(lines)
            return syms, imps, ""

        raw_mod_doc = ast.get_docstring(tree) or ""
        module_doc = " ".join(raw_mod_doc.strip().splitlines()[:2])[:180] if raw_mod_doc else ""

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    imports.append(f"{mod}.{alias.name}" if mod else alias.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(self._format_py_func(node, parent_class=None))
            elif isinstance(node, ast.ClassDef):
                doc = ast.get_docstring(node) or ""
                bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
                sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
                symbols.append({
                    "name": node.name,
                    "kind": "class",
                    "signature": sig,
                    "docstring": doc.splitlines()[0][:140] if doc else "",
                    "start_line": int(getattr(node, "lineno", 1)),
                    "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    "calls": [],
                })
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(self._format_py_func(item, parent_class=node.name))

        return symbols, sorted(set(imports))[:40], module_doc

    def _format_py_func(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_class: str | None,
    ) -> dict[str, Any]:
        """Format a Python function or method AST node into a symbol record."""
        args_list = [a.arg for a in node.args.args]
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        qual_name = f"{parent_class}.{node.name}" if parent_class else node.name
        ret = ""
        if node.returns is not None and hasattr(ast, "unparse"):
            try:
                ret = f" -> {ast.unparse(node.returns)}"
            except Exception:
                ret = ""
        sig = f"{prefix} {qual_name}({', '.join(args_list)}){ret}"
        doc = ast.get_docstring(node) or ""

        calls: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    calls.append(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    calls.append(sub.func.attr)

        return {
            "name": qual_name,
            "kind": "method" if parent_class else "function",
            "signature": sig[:180],
            "docstring": doc.splitlines()[0][:140] if doc else "",
            "start_line": int(getattr(node, "lineno", 1)),
            "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
            "calls": sorted(set(calls))[:15],
        }

    def _parse_polyglot_regex(
        self, lines: list[str]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Extract symbols and imports from non-Python source files via regex."""
        symbols: list[dict[str, Any]] = []
        imports: list[str] = []
        total = len(lines)

        for idx, line in enumerate(lines, start=1):
            imp_match = _POLYGLOT_IMPORT_RE.match(line)
            if imp_match:
                target = next((g for g in imp_match.groups() if g), "")
                if target:
                    imports.append(target)
                continue

            cls_match = _POLYGLOT_CLASS_RE.match(line)
            if cls_match:
                name = cls_match.group(1)
                symbols.append({
                    "name": name,
                    "kind": "class",
                    "signature": line.strip()[:160],
                    "docstring": "",
                    "start_line": idx,
                    "end_line": min(total, idx + 45),
                    "calls": [],
                })
                continue

            fn_match = _POLYGLOT_FUNC_RE.match(line)
            if fn_match:
                name = fn_match.group(1)
                symbols.append({
                    "name": name,
                    "kind": "function",
                    "signature": line.strip()[:160],
                    "docstring": "",
                    "start_line": idx,
                    "end_line": min(total, idx + 35),
                    "calls": [],
                })

        return symbols[:100], sorted(set(imports))[:40]

    def _profile_tabular_file(
        self, full_path: Path, rel_path: str, alias: str
    ) -> dict[str, Any]:
        """Profile a .csv, .tsv, or .parquet file using DuckDB zero-copy stats."""
        con = duckdb.connect(":memory:")
        escaped_path = str(full_path).replace("'", "''")
        ext = full_path.suffix.lower()
        reader_expr = (
            f"read_parquet('{escaped_path}')"
            if ext == ".parquet"
            else f"read_csv_auto('{escaped_path}')"
        )
        try:
            count_row = con.execute(f"SELECT COUNT(*) FROM {reader_expr}").fetchone()
            row_count = int(count_row[0]) if count_row else 0

            summary_rows = con.execute(f"SUMMARIZE SELECT * FROM {reader_expr}").fetchall()
            columns: list[dict[str, Any]] = []
            for srow in summary_rows[:40]:
                # DuckDB SUMMARIZE columns: column_name, column_type, min, max, approx_unique, avg, std, q25, q50, q75, count, null_percentage
                columns.append({
                    "name": str(srow[0]),
                    "type": str(srow[1]),
                    "min": str(srow[2])[:40] if srow[2] is not None else None,
                    "max": str(srow[3])[:40] if srow[3] is not None else None,
                    "approx_unique": int(srow[4]) if srow[4] is not None else None,
                    "null_pct": float(srow[11]) if len(srow) > 11 and srow[11] is not None else 0.0,
                })

            sample_cursor = con.execute(f"SELECT * FROM {reader_expr} LIMIT 3")
            col_names = [desc[0] for desc in (sample_cursor.description or [])]
            sample_records: list[dict[str, Any]] = []
            for r in sample_cursor.fetchall():
                sample_records.append({
                    col_names[i]: (str(val)[:80] if val is not None else None)
                    for i, val in enumerate(r)
                })

            return {
                "table_alias": alias,
                "format": ext.lstrip("."),
                "row_count": row_count,
                "column_count": len(columns),
                "columns": columns,
                "sample_rows": sample_records,
            }
        except Exception as exc:
            logger.debug("DuckDB tabular profiling fallback for %s: %s", rel_path, exc)
            return {
                "table_alias": alias,
                "format": ext.lstrip("."),
                "row_count": 0,
                "column_count": 0,
                "columns": [],
                "sample_rows": [],
                "error": str(exc)[:120],
            }
        finally:
            con.close()

    def _profile_json_file(
        self, full_path: Path, rel_path: str, alias: str
    ) -> dict[str, Any]:
        """Profile a .json or .jsonl file via DuckDB and structural key extraction."""
        ext = full_path.suffix.lower()
        chunks: list[dict[str, Any]] = []

        # For .jsonl / .ndjson or tabular JSON arrays, try DuckDB first
        con = duckdb.connect(":memory:")
        escaped_path = str(full_path).replace("'", "''")
        try:
            if ext in (".jsonl", ".ndjson"):
                count_row = con.execute(
                    f"SELECT COUNT(*) FROM read_json_auto('{escaped_path}')"
                ).fetchone()
                row_count = int(count_row[0]) if count_row else 0
                desc_rows = con.execute(
                    f"DESCRIBE SELECT * FROM read_json_auto('{escaped_path}')"
                ).fetchall()
                columns = [{"name": str(r[0]), "type": str(r[1])} for r in desc_rows[:40]]
                sample_cursor = con.execute(
                    f"SELECT * FROM read_json_auto('{escaped_path}') LIMIT 3"
                )
                col_names = [d[0] for d in (sample_cursor.description or [])]
                samples = [
                    {
                        col_names[i]: (str(v)[:80] if v is not None else None)
                        for i, v in enumerate(row)
                    }
                    for row in sample_cursor.fetchall()
                ]
                schema = {
                    "table_alias": alias,
                    "format": "jsonl",
                    "row_count": row_count,
                    "column_count": len(columns),
                    "columns": columns,
                    "sample_rows": samples,
                }
                chunks.append({
                    "file": rel_path,
                    "start_line": 1,
                    "end_line": max(1, row_count),
                    "text": (
                        f"JSONL dataset {rel_path} (table alias: {alias}, {row_count} rows). "
                        f"Columns: {', '.join(c['name'] + ':' + c['type'] for c in columns)}"
                    ),
                })
                return {
                    "line_count": row_count,
                    "table_alias": alias,
                    "schema": schema,
                    "chunks": chunks,
                }
        except Exception:
            pass
        finally:
            con.close()

        # Standard .json file (either array of records or hierarchical config/document)
        try:
            raw_text = full_path.read_text(encoding="utf-8", errors="replace")
            lines = raw_text.splitlines()
            parsed = json.loads(raw_text)
        except Exception:
            return {"line_count": 0, "table_alias": None, "schema": None, "chunks": []}

        if isinstance(parsed, list):
            row_count = len(parsed)
            first_dict = next((item for item in parsed if isinstance(item, dict)), {})
            columns = [
                {"name": str(k), "type": type(v).__name__}
                for k, v in list(first_dict.items())[:40]
            ]
            samples = [
                {str(k): str(v)[:80] for k, v in list(item.items())[:15]}
                for item in parsed[:3]
                if isinstance(item, dict)
            ]
            schema = {
                "table_alias": alias,
                "format": "json_array",
                "row_count": row_count,
                "column_count": len(columns),
                "columns": columns,
                "sample_rows": samples,
            }
            chunks.append({
                "file": rel_path,
                "start_line": 1,
                "end_line": len(lines),
                "text": (
                    f"JSON array dataset {rel_path} (table alias: {alias}, {row_count} records). "
                    f"Fields: {', '.join(c['name'] for c in columns)}. "
                    f"Sample: {json.dumps(samples[:2], ensure_ascii=False)[:400]}"
                ),
            })
            return {
                "line_count": len(lines),
                "table_alias": alias,
                "schema": schema,
                "chunks": chunks,
            }

        if isinstance(parsed, dict):
            top_keys = list(parsed.keys())[:40]
            columns = [
                {"name": str(k), "type": type(parsed[k]).__name__}
                for k in top_keys
            ]
            preview = {
                str(k): (
                    f"list[{len(v)}]"
                    if isinstance(v, list)
                    else f"dict[{len(v)} keys]"
                    if isinstance(v, dict)
                    else str(v)[:80]
                )
                for k, v in list(parsed.items())[:15]
            }
            schema = {
                "table_alias": alias,
                "format": "json_object",
                "row_count": 1,
                "column_count": len(columns),
                "columns": columns,
                "sample_rows": [preview],
            }
            chunks = self._build_line_chunks(lines, rel_path, "json")
            return {
                "line_count": len(lines),
                "table_alias": alias,
                "schema": schema,
                "chunks": chunks,
            }

        return {"line_count": len(lines), "table_alias": None, "schema": None, "chunks": []}

    def _chunk_text_file(self, full_path: Path, rel_path: str) -> dict[str, Any]:
        """Segment .txt, .md, .rst, .log, and config files into line-indexed chunks."""
        try:
            text = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {"line_count": 0, "doc_excerpt": "", "chunks": []}

        lines = text.splitlines()
        chunks = self._build_line_chunks(lines, rel_path, "text")
        excerpt = _extract_doc_excerpt(lines)
        return {
            "line_count": len(lines),
            "doc_excerpt": excerpt,
            "chunks": chunks,
        }

    def _extract_pdf_file(self, full_path: Path, rel_path: str) -> dict[str, Any]:
        """Extract page-level text chunks from a PDF document.

        The document degrades gracefully: when the parser is unavailable the
        file is still indexed, but it carries a ``pdf_error`` explaining the
        cause and contributes no chunks.
        """
        pages, error = _read_pdf_pages(full_path)
        if error is not None:
            return {
                "line_count": 0,
                "page_count": 0,
                "doc_excerpt": "",
                "chunks": [],
                "pdf_error": error,
            }
        chunks = self._chunk_pdf_pages(pages, rel_path)
        excerpt = _extract_doc_excerpt("\n".join(pages[:3]).splitlines())
        return {
            "line_count": len(pages),
            "page_count": len(pages),
            "doc_excerpt": excerpt,
            "chunks": chunks,
            "pdf_error": None,
        }

    def _chunk_pdf_pages(self, pages: list[str], rel_path: str) -> list[dict[str, Any]]:
        """Segment PDF pages into bounded semantic chunks carrying page references."""
        chunks: list[dict[str, Any]] = []
        for page_no, page_text in enumerate(pages, start=1):
            window: list[str] = []
            chars = 0
            for line in page_text.splitlines():
                if window and chars + len(line) + 1 > CHUNK_MAX_CHARS:
                    chunks.append(self._pdf_chunk(rel_path, page_no, window))
                    window = []
                    chars = 0
                window.append(line)
                chars += len(line) + 1
            if window:
                chunks.append(self._pdf_chunk(rel_path, page_no, window))
            if len(chunks) >= 60:
                break
        return chunks

    @staticmethod
    def _pdf_chunk(rel_path: str, page_no: int, window: list[str]) -> dict[str, Any]:
        """Build a single page-bounded semantic chunk."""
        body = "\n".join(window).strip()
        return {
            "file": rel_path,
            "modality": "pdf",
            "start_line": page_no,
            "end_line": page_no,
            "page": page_no,
            "text": f"[{rel_path} p{page_no}]\n{body}",
        }

    def _build_relation_aware_chunks(
        self,
        lines: list[str],
        rel_path: str,
        symbols: list[dict[str, Any]],
        module_doc: str = "",
        max_chars: int = CHUNK_MAX_CHARS,
    ) -> list[dict[str, Any]]:
        """Segment code files preserving entity boundaries and relational triplet integrity.

        Inspired by Semantica's EntityAwareChunker and RelationAwareChunker:
        - Keeps functions and methods as indivisible units without blind slicing.
        - Preserves class-to-method relational hierarchy via breadcrumb context headers.
        - Captures module docstrings, constants, and imports in a dedicated preamble chunk.
        - Never slices through an entity boundary unless the entity itself exceeds max_chars,
          in which case it snaps to statement/blank-line boundaries while propagating the
          relational signature breadcrumb.
        - Falls back gracefully to blank-line snapped sliding windows if no symbols exist.
        """
        if not lines:
            return []

        if not symbols:
            return self._build_line_chunks(lines, rel_path, "code")

        chunks: list[dict[str, Any]] = []

        # Separate top-level symbols (functions and classes) from class-nested methods
        top_symbols = [
            s for s in symbols
            if ("." not in str(s.get("name", "")) or s.get("kind") == "class")
        ]
        top_symbols.sort(key=lambda s: int(s.get("start_line", 1)))

        # Group methods by parent class name
        methods_by_class: dict[str, list[dict[str, Any]]] = {}
        for s in symbols:
            name = str(s.get("name", ""))
            if s.get("kind") == "method" and "." in name:
                cls_name = name.split(".", 1)[0]
                methods_by_class.setdefault(cls_name, []).append(s)

        # 1. Module preamble: lines before first top-level symbol
        first_start = int(top_symbols[0]["start_line"]) if top_symbols else len(lines) + 1
        if first_start > 1:
            preamble_lines = lines[: first_start - 1]
            preamble_text = "\n".join(preamble_lines).strip()
            if preamble_text:
                header = f"[{rel_path} L1-L{first_start - 1} module preamble"
                if module_doc:
                    header += f": {module_doc[:80]}"
                header += "]"
                chunks.append({
                    "file": rel_path,
                    "modality": "code",
                    "start_line": 1,
                    "end_line": first_start - 1,
                    "symbol": "<preamble>",
                    "kind": "preamble",
                    "signature": f"module {rel_path} preamble",
                    "text": f"{header}\n{preamble_text}",
                })

        last_covered_line = max(0, first_start - 1)

        for s in top_symbols:
            if len(chunks) >= 100:
                break

            kind = str(s.get("kind", "symbol"))
            name = str(s.get("name", ""))
            start = max(1, int(s.get("start_line", 1)))
            end = min(len(lines), int(s.get("end_line", len(lines))))

            # Check if there was an uncovered gap between previous symbol and this one
            if start > last_covered_line + 1:
                gap_lines = lines[last_covered_line: start - 1]
                gap_text = "\n".join(gap_lines).strip()
                if gap_text:
                    chunks.append({
                        "file": rel_path,
                        "modality": "code",
                        "start_line": last_covered_line + 1,
                        "end_line": start - 1,
                        "symbol": "<block>",
                        "kind": "code_block",
                        "signature": f"code L{last_covered_line + 1}-L{start - 1}",
                        "text": f"[{rel_path} L{last_covered_line + 1}-L{start - 1} code block]\n{gap_text}",
                    })

            sym_lines = lines[start - 1: end]
            sym_text = "\n".join(sym_lines).strip()

            if kind == "class" and name in methods_by_class:
                class_methods = sorted(methods_by_class[name], key=lambda m: int(m.get("start_line", 1)))
                # Class header chunk: from class start up to first method
                first_m_start = int(class_methods[0].get("start_line", start))
                if first_m_start > start:
                    hdr_lines = lines[start - 1: first_m_start - 1]
                    hdr_text = "\n".join(hdr_lines).strip()
                    if hdr_text:
                        chunks.append({
                            "file": rel_path,
                            "modality": "code",
                            "start_line": start,
                            "end_line": first_m_start - 1,
                            "symbol": name,
                            "kind": "class_header",
                            "signature": s.get("signature", f"class {name}"),
                            "text": f"[{rel_path} L{start}-L{first_m_start - 1} class {name} header]\n{hdr_text}",
                        })

                # Each method as an indivisible relation-aware chunk linked to parent class
                for m in class_methods:
                    if len(chunks) >= 100:
                        break
                    m_start = max(1, int(m.get("start_line", 1)))
                    m_end = min(len(lines), int(m.get("end_line", len(lines))))
                    m_lines = lines[m_start - 1: m_end]
                    m_text = "\n".join(m_lines).strip()
                    m_sig = str(m.get("signature", m.get("name", "")))
                    header_tag = f"class {name} > {m_sig}"

                    if len(m_text) <= max_chars:
                        chunks.append({
                            "file": rel_path,
                            "modality": "code",
                            "start_line": m_start,
                            "end_line": m_end,
                            "symbol": m.get("name"),
                            "kind": "method",
                            "signature": m_sig,
                            "text": f"[{rel_path} L{m_start}-L{m_end} {header_tag}]\n{m_text}",
                        })
                    else:
                        self._split_oversized_symbol(
                            m_lines, m_start, m_end, rel_path, header_tag, m.get("name"), "method", m_sig, max_chars, chunks
                        )
            else:
                # Top-level function or standalone symbol
                sig = str(s.get("signature", f"{kind} {name}"))
                header_tag = f"{kind} {sig}"
                if len(sym_text) <= max_chars:
                    chunks.append({
                        "file": rel_path,
                        "modality": "code",
                        "start_line": start,
                        "end_line": end,
                        "symbol": name,
                        "kind": kind,
                        "signature": sig,
                        "text": f"[{rel_path} L{start}-L{end} {header_tag}]\n{sym_text}",
                    })
                else:
                    self._split_oversized_symbol(
                        sym_lines, start, end, rel_path, header_tag, name, kind, sig, max_chars, chunks
                    )

            last_covered_line = max(last_covered_line, end)

        # Trailing code after the last top-level symbol (e.g. entrypoints, globals)
        if last_covered_line < len(lines) and len(chunks) < 100:
            trailing_lines = lines[last_covered_line:]
            trailing_text = "\n".join(trailing_lines).strip()
            if trailing_text:
                chunks.append({
                    "file": rel_path,
                    "modality": "code",
                    "start_line": last_covered_line + 1,
                    "end_line": len(lines),
                    "symbol": "<epilogue>",
                    "kind": "epilogue",
                    "signature": f"code L{last_covered_line + 1}-L{len(lines)}",
                    "text": f"[{rel_path} L{last_covered_line + 1}-L{len(lines)} module epilogue]\n{trailing_text}",
                })

        return chunks

    def _split_oversized_symbol(
        self,
        sym_lines: list[str],
        start_line: int,
        end_line: int,
        rel_path: str,
        header_tag: str,
        symbol_name: str | None,
        kind: str,
        signature: str,
        max_chars: int,
        target_chunks: list[dict[str, Any]],
    ) -> None:
        """Split a single oversized symbol while propagating relation headers on each slice."""
        curr_part: list[str] = []
        curr_len = 0
        part_start = start_line
        part_num = 1

        for idx, line in enumerate(sym_lines, start=start_line):
            line_len = len(line) + 1
            if curr_part and (curr_len + line_len > max_chars):
                part_text = "\n".join(curr_part).strip()
                if part_text:
                    target_chunks.append({
                        "file": rel_path,
                        "modality": "code",
                        "start_line": part_start,
                        "end_line": idx - 1,
                        "symbol": symbol_name,
                        "kind": kind,
                        "signature": signature,
                        "text": f"[{rel_path} L{part_start}-L{idx - 1} {header_tag} (part {part_num})]\n{part_text}",
                    })
                    part_num += 1
                curr_part = []
                curr_len = 0
                part_start = idx

            curr_part.append(line)
            curr_len += line_len
            if len(target_chunks) >= 100:
                break

        if curr_part and len(target_chunks) < 100:
            part_text = "\n".join(curr_part).strip()
            if part_text:
                target_chunks.append({
                    "file": rel_path,
                    "modality": "code",
                    "start_line": part_start,
                    "end_line": end_line,
                    "symbol": symbol_name,
                    "kind": kind,
                    "signature": signature,
                    "text": f"[{rel_path} L{part_start}-L{end_line} {header_tag} (part {part_num})]\n{part_text}",
                })

    def _build_line_chunks(
        self, lines: list[str], rel_path: str, modality: str
    ) -> list[dict[str, Any]]:
        """Create bounded sliding-window chunks with exact line numbers."""
        if not lines:
            return []

        chunks: list[dict[str, Any]] = []
        current_lines: list[str] = []
        current_chars = 0
        start_line = 1

        for idx, line in enumerate(lines, start=1):
            is_heading = modality == "text" and line.lstrip().startswith(("# ", "## ", "### "))
            if (
                current_lines
                and (current_chars + len(line) > CHUNK_MAX_CHARS or (is_heading and current_chars > 300))
            ):
                chunk_text = "\n".join(current_lines).strip()
                if chunk_text:
                    chunks.append({
                        "file": rel_path,
                        "modality": modality,
                        "start_line": start_line,
                        "end_line": idx - 1,
                        "text": f"[{rel_path} L{start_line}-L{idx - 1}]\n{chunk_text}",
                    })
                overlap = current_lines[-CHUNK_OVERLAP_LINES:] if len(current_lines) > CHUNK_OVERLAP_LINES else []
                start_line = max(1, idx - len(overlap))
                current_lines = list(overlap)
                current_chars = sum(len(x) + 1 for x in current_lines)

            current_lines.append(line)
            current_chars += len(line) + 1
            if len(chunks) >= 60:
                break

        if current_lines and len(chunks) < 60:
            chunk_text = "\n".join(current_lines).strip()
            if chunk_text:
                chunks.append({
                    "file": rel_path,
                    "modality": modality,
                    "start_line": start_line,
                    "end_line": len(lines),
                    "text": f"[{rel_path} L{start_line}-L{len(lines)}]\n{chunk_text}",
                })

        return chunks
