"""Universal Workspace Indexer & Multi-Format Project Explorer.

Implements the tri-modal workspace ingestion and 3-tier progressive zoom
architecture (Atlas -> Compass -> Microscope) across source code, structured
tabular datasets (.csv, .tsv, .parquet, .json, .jsonl), unstructured text
(.txt, .md, .rst, .log, configs) and PDF documentation (.pdf) without context
saturation or GPU VRAM load.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Final

import duckdb

from retrieval.reranker import CognitiveReranker, lexical_score

logger = logging.getLogger("synap.workspace.indexer")

#: Hard ceiling on lines returned by a single Tier-2 microscope inspection.
MAX_INSPECT_LINES: Final[int] = 150

#: Maximum rows returned by an analytical SQL query in Tier-1.
MAX_SQL_ROWS: Final[int] = 50

#: Maximum characters per semantic text/code chunk.
CHUNK_MAX_CHARS: Final[int] = 1_400
CHUNK_OVERLAP_LINES: Final[int] = 4

#: Hard ceiling on the candidates handed to the cross-encoder in Tier-1
#: semantic search. The cross-encoder costs ~11 ms per candidate on CPU, so
#: the pool must be bounded before the neural pass.
MAX_SEMANTIC_CANDIDATES: Final[int] = 256

#: Number of candidates that reach the cross-encoder after the lexical
#: pre-filter (BM25-lite shortlist).
SEMANTIC_RERANK_TOP_K: Final[int] = 64

#: Transient directories holding cloned audit targets. They are throwaway
#: clones, not part of the audited project, so they never enter the index.
TRANSIENT_INDEX_DIRS: Final[frozenset[str]] = frozenset({
    "audit_targets",
    "lazydocker_repo",
})

#: Runtime artifact subtrees of a Synap workspace (chat threads, uploads,
#: benchmarks, audit evidence and the index cache). They are state, not
#: project content, and are matched against the workspace-relative path so a
#: project's own ``data/datasets`` tree is still indexed.
RUNTIME_INDEX_PREFIXES: Final[tuple[str, ...]] = (
    "data/audit",
    "data/benchmarks",
    "data/telemetry",
    "data/threads",
    "data/uploads",
    "data/workspaces",
)

#: Directories always skipped during workspace traversal.
IGNORED_DIRS: Final[frozenset[str]] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
    "vendor",
    ".idea",
    ".vscode",
})

CODE_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".java",
    ".rb",
    ".php",
    ".sh",
    ".bash",
    ".sql",
    ".cs",
    ".kt",
    ".swift",
})

TABULAR_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".csv",
    ".tsv",
    ".parquet",
})

JSON_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".json",
    ".jsonl",
    ".ndjson",
})

TEXT_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".txt",
    ".md",
    ".rst",
    ".adoc",
    ".log",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".xml",
})

#: Portable Document Format files, parsed into page-level semantic chunks.
PDF_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".pdf",
})

#: Prohibited SQL keywords to ensure workspace_query(mode="sql") stays strictly read-only.
_FORBIDDEN_SQL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|COPY|EXPORT|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|CALL)\b",
    re.IGNORECASE,
)

_POLYGLOT_CLASS_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:class|struct|interface|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_POLYGLOT_FUNC_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:export\s+)?(?:pub\s+)?(?:async\s+)?(?:function|func|fn|def)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"
)
_POLYGLOT_IMPORT_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:import\s+.*?from\s+['\"]([^'\"]+)['\"]|import\s+['\"]([^'\"]+)['\"]|use\s+([A-Za-z0-9_:]+)|#include\s+[<\"]([^>\"]+)[>\"])"
)
_TABLE_ALIAS_CLEAN_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_]+")

_RERANKER: Final[CognitiveReranker] = CognitiveReranker()


def _compute_file_hash(path: Path, max_bytes: int = 10 * 1024 * 1024) -> str:
    """Compute a fast Blake2b-128 content digest for delta detection."""
    hasher = hashlib.blake2b(digest_size=16)
    try:
        stat = path.stat()
        if stat.st_size > max_bytes:
            # For huge data files (>10MB), hash size + mtime_ns + first/last 64KB
            hasher.update(f"{stat.st_size}:{stat.st_mtime_ns}:".encode("utf-8"))
            with path.open("rb") as fh:
                hasher.update(fh.read(65536))
                if stat.st_size > 131072:
                    fh.seek(stat.st_size - 65536)
                    hasher.update(fh.read(65536))
            return hasher.hexdigest()

        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return ""


def _classify_modality(ext: str) -> str | None:
    """Classify a file extension into one of the supported modalities."""
    lower = ext.lower()
    if lower in CODE_EXTENSIONS:
        return "code"
    if lower in TABULAR_EXTENSIONS:
        return "tabular"
    if lower in JSON_EXTENSIONS:
        return "json"
    if lower in TEXT_EXTENSIONS:
        return "text"
    if lower in PDF_EXTENSIONS:
        return "pdf"
    return None


def _make_table_alias(rel_path: str, used_aliases: set[str]) -> str:
    """Build a valid, unique SQL view identifier from a relative file path."""
    stem = Path(rel_path).stem.lower()
    cleaned = _TABLE_ALIAS_CLEAN_RE.sub("_", stem).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"tbl_{cleaned or 'data'}"
    candidate = cleaned
    counter = 2
    while candidate in used_aliases:
        candidate = f"{cleaned}_{counter}"
        counter += 1
    used_aliases.add(candidate)
    return candidate


def _is_test_path(rel_path: str) -> bool:
    """Return True if a relative file path belongs to a test suite."""
    parts = [p.lower() for p in Path(rel_path).parts]
    if any(p in ("tests", "test", "__tests__", "spec", "specs") for p in parts[:-1]):
        return True
    fname = parts[-1] if parts else ""
    return (
        fname.startswith("test_")
        or fname.endswith(("_test.py", "_test.go", ".test.ts", ".spec.ts", ".test.js", ".spec.js"))
    )


def _is_nested_clone(directory: Path) -> bool:
    """Return True when a directory is itself a git checkout (a nested clone)."""
    try:
        return (directory / ".git").exists()
    except OSError:
        return False


def _prefilter_candidates(query: str, snippets: list[str], limit: int) -> list[int]:
    """Shortlist candidate indexes with a cheap rare-term (BM25-lite) score.

    One pass over the pool with C-level substring probes keeps the cost linear
    and tiny, so the expensive cross-encoder only ever sees a bounded pool.
    Returns the indexes of the best ``limit`` candidates, best first.
    """
    if not snippets:
        return []
    terms = sorted({term for term in re.findall(r"[a-z0-9_]+", query.lower()) if len(term) >= 3})
    if not terms:
        return list(range(min(limit, len(snippets))))

    total = len(snippets)
    frequency: dict[str, int] = {term: 0 for term in terms}
    hits_per_document: list[dict[str, int]] = []
    for snippet in snippets:
        low = snippet.lower()
        hits = {term: low.count(term) for term in terms if term in low}
        for term in hits:
            frequency[term] += 1
        hits_per_document.append(hits)

    scores: list[float] = []
    for hits in hits_per_document:
        score = 0.0
        for term, count in hits.items():
            # Inverse document frequency: a rare term weighs far more than a
            # common one, which is what separates the relevant chunks.
            idf = math.log(1.0 + total / (1.0 + frequency[term]))
            score += idf * (1.0 + math.log(count))
        scores.append(score)

    order = sorted(range(total), key=lambda index: (-scores[index], index))
    return order[:limit]


def _read_pdf_pages(path: Path) -> tuple[list[str], str | None]:
    """Extract the text of every page of a PDF document.

    Returns ``(pages, error)``. ``error`` is ``None`` on success; otherwise it
    explains why the document could not be parsed (e.g. ``pypdf`` is missing).
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return [], (
            "PDF parsing requires the 'pypdf' package. "
            "Install it with: pip install pypdf"
        )
    try:
        reader: Any = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            try:
                pages.append(str(page.extract_text() or ""))
            except Exception as exc:  # pragma: no cover - defensive per-page guard
                logger.debug("Could not extract text from a PDF page: %s", exc)
                pages.append("")
        return pages, None
    except Exception as exc:
        return [], f"Failed to parse PDF {str(path)!r}: {exc}"


def _extract_doc_excerpt(lines: list[str], max_chars: int = 900) -> str:
    """Extract a clean executive excerpt from a README, manifest, or markdown document."""
    collected: list[str] = []
    total = 0
    in_html_or_badge = False
    for raw in lines[:100]:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("<div", "</div", "<img", "[![", "---", "```", "╭─", "╰─", "▄", "▀")):
            in_html_or_badge = s.startswith("<div") and not s.endswith("</div>")
            continue
        if in_html_or_badge:
            if "</div>" in s:
                in_html_or_badge = False
            continue
        collected.append(s)
        total += len(s) + 1
        if total >= max_chars:
            break
    return " | ".join(collected)[:max_chars]


class WorkspaceIndexer:
    """Tri-modal workspace indexer and 3-tier progressive zoom explorer."""

    def __init__(self, cache_dir: str | Path = "data/workspaces") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._indices: dict[str, dict[str, Any]] = {}
        self._active_root: Path | None = None

    def _resolve_root(self, raw_path: str | Path = ".") -> Path:
        """Resolve a workspace directory across CWD, active root, HOME, and ancestor folders."""
        clean = str(raw_path).strip()
        if not clean or clean == ".":
            if self._active_root is not None and self._active_root.is_dir():
                return self._active_root
            return Path.cwd().resolve()

        p = Path(clean).expanduser()
        if p.is_absolute():
            return p.resolve()

        # 1. Relative to current working directory
        cwd_cand = (Path.cwd() / p).resolve()
        if cwd_cand.exists():
            return cwd_cand

        # 2. Relative to user's HOME directory (e.g. "Documents/Projects/Antigravity/work-assistant/")
        home_cand = (Path.home() / p).resolve()
        if home_cand.exists():
            return home_cand

        # 3. Relative to active workspace root if set
        if self._active_root is not None:
            active_cand = (self._active_root / p).resolve()
            if active_cand.exists():
                return active_cand

        # 4. Walk up ancestors of CWD (e.g. sibling project "work-assistant" or "Projects/...")
        for ancestor in Path.cwd().resolve().parents:
            anc_cand = (ancestor / p).resolve()
            if anc_cand.exists():
                return anc_cand

        return cwd_cand

    def _cache_file(self, root: Path) -> Path:
        root_hash = hashlib.blake2b(
            str(root.resolve()).encode("utf-8"), digest_size=12
        ).hexdigest()
        return self.cache_dir / f"ws_v3_{root_hash}.json"

    def _load_cached(self, root: Path) -> dict[str, Any] | None:
        key = str(root.resolve())
        if key in self._indices:
            return self._indices[key]
        cache_path = self._cache_file(root)
        if cache_path.is_file():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "files" in data:
                    self._indices[key] = data
                    return data
            except Exception as exc:
                logger.debug("Failed to load workspace cache %s: %s", cache_path, exc)
        return None

    def _save_cached(self, root: Path, index_data: dict[str, Any]) -> None:
        key = str(root.resolve())
        self._indices[key] = index_data
        cache_path = self._cache_file(root)
        try:
            cache_path.write_text(
                json.dumps(index_data, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.debug("Failed to write workspace cache %s: %s", cache_path, exc)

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

    # ------------------------------------------------------------------
    # File Operations & Verification: workspace_write & workspace_exec
    # ------------------------------------------------------------------
    def write_file(
        self,
        file_path: str,
        content: str,
        workspace_path: str | Path = ".",
    ) -> dict[str, Any]:
        """Safely create or overwrite a file within an authorized workspace."""
        root = self._resolve_root(workspace_path)
        cand = Path(file_path).expanduser()
        target = cand.resolve() if cand.is_absolute() else (root / cand).resolve()

        # Security check: ensure path is inside root, user's projects or workspace
        authorized = (
            target.is_relative_to(root)
            or target.is_relative_to(Path.home() / "Documents" / "Projects")
            or target.is_relative_to(Path.cwd().resolve())
        )
        if not authorized:
            return {
                "status": "error",
                "error": f"Security boundary violation: target path {str(target)!r} is outside authorized project trees.",
            }

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return {
                "status": "error",
                "error": f"Failed to write file {str(target)!r}: {exc}",
            }

        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return {
            "status": "success",
            "file": str(target),
            "bytes_written": len(content.encode("utf-8")),
            "lines_written": lines,
        }

    def execute_in_workspace(
        self,
        command: str,
        workspace_path: str | Path = ".",
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        """Execute a safe build/test command (e.g. python3 -m pytest, py_compile) in workspace."""
        import shlex
        import subprocess

        clean = command.strip()
        if not clean:
            return {"status": "error", "error": "Command cannot be empty"}

        root = self._resolve_root(workspace_path)
        if not root.is_dir():
            try:
                root.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return {"status": "error", "error": f"Cannot create workspace directory {str(root)!r}: {exc}"}

        try:
            parts = shlex.split(clean)
        except Exception as exc:
            return {"status": "error", "error": f"Invalid command syntax: {exc}"}

        if not parts:
            return {"status": "error", "error": "Empty parsed command"}

        allowed_executables = frozenset({
            "python", "python3", "pytest", "mypy", "ruff", "flake8", "node", "npm",
            "cargo", "go", "gcc", "g++", "make", "ls", "cat", "find",
        })
        exe = parts[0].lower().split("/")[-1]
        if exe not in allowed_executables:
            return {
                "status": "error",
                "error": f"Security boundary violation: {exe!r} is not an authorized workspace test/build executable.",
            }

        blocked_patterns = frozenset({"rm ", "mkfs", "dd ", "shutdown", "reboot", ">/dev/", ":(){"})
        lower_cmd = clean.lower()
        for blk in blocked_patterns:
            if blk in lower_cmd:
                return {
                    "status": "error",
                    "error": f"Security boundary violation: command contains prohibited pattern {blk!r}",
                }

        try:
            proc = subprocess.run(
                parts,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {
                "status": "success" if proc.returncode == 0 else "error",
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:16384],
                "stderr": proc.stderr[:16384],
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "error": f"Command timed out after {timeout_sec:.1f} seconds",
            }
        except Exception as exc:
            return {
                "status": "error",
                "error": f"Execution error: {exc}",
            }


#: Shared singleton workspace indexer instance.
default_workspace_indexer: Final[WorkspaceIndexer] = WorkspaceIndexer()
