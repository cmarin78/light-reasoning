"""Universal Workspace Indexer & Multi-Format Project Explorer.

Implements the tri-modal workspace ingestion and 3-tier progressive zoom
architecture (Atlas -> Compass -> Microscope) across source code, structured
tabular datasets (.csv, .tsv, .parquet, .json, .jsonl), unstructured text
(.txt, .md, .rst, .log, configs) and PDF documentation (.pdf) without context
saturation or GPU VRAM load.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Final

from workspace.indexing.constants import (
    CHUNK_MAX_CHARS as CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_LINES as CHUNK_OVERLAP_LINES,
    CODE_EXTENSIONS as CODE_EXTENSIONS,
    IGNORED_DIRS as IGNORED_DIRS,
    JSON_EXTENSIONS as JSON_EXTENSIONS,
    MAX_INSPECT_LINES as MAX_INSPECT_LINES,
    MAX_SEMANTIC_CANDIDATES as MAX_SEMANTIC_CANDIDATES,
    MAX_SQL_ROWS as MAX_SQL_ROWS,
    PDF_EXTENSIONS as PDF_EXTENSIONS,
    RUNTIME_INDEX_PREFIXES as RUNTIME_INDEX_PREFIXES,
    SEMANTIC_RERANK_TOP_K as SEMANTIC_RERANK_TOP_K,
    TABULAR_EXTENSIONS as TABULAR_EXTENSIONS,
    TEXT_EXTENSIONS as TEXT_EXTENSIONS,
    TRANSIENT_INDEX_DIRS as TRANSIENT_INDEX_DIRS,
    _FORBIDDEN_SQL_RE as _FORBIDDEN_SQL_RE,
    _POLYGLOT_CLASS_RE as _POLYGLOT_CLASS_RE,
    _POLYGLOT_FUNC_RE as _POLYGLOT_FUNC_RE,
    _POLYGLOT_IMPORT_RE as _POLYGLOT_IMPORT_RE,
    _TABLE_ALIAS_CLEAN_RE as _TABLE_ALIAS_CLEAN_RE,
)
from workspace.indexing.ingestion import IngestionMixin as IngestionMixin
from workspace.indexing.parsing import (
    _classify_modality,
    _compute_file_hash,
    _extract_doc_excerpt,
    _is_nested_clone,
    _is_test_path,
    _make_table_alias,
    _prefilter_candidates as _prefilter_candidates,
    _read_pdf_pages,
)
from workspace.indexing.query import (
    QueryMixin as QueryMixin,
    _RERANKER as _RERANKER,
)

logger = logging.getLogger("synap.workspace.indexer")


class WorkspaceIndexer(IngestionMixin, QueryMixin):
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
