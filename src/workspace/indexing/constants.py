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
