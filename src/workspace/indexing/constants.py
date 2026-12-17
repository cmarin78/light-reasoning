"""File-modality extension sets shared by the workspace indexer."""

from __future__ import annotations

import re
from typing import Final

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

PDF_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".pdf",
})

_TABLE_ALIAS_CLEAN_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_]+")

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

#: Portable Document Format files, parsed into page-level semantic chunks.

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
