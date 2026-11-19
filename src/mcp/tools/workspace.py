"""MCP tools for the Universal Workspace Indexer & Multi-Format Explorer.

Exposes the 3-tier progressive zoom protocol:
- ``workspace_index``: Index or incrementally refresh a project folder.
- ``workspace_map`` (Tier 0 - Atlas): High-level structural overview & data schemas.
- ``workspace_query`` (Tier 1 - Compass): Analytical SQL on CSV/JSON/Parquet,
  code symbol graph lookup, or semantic chunk search over TXT/MD/code.
- ``workspace_inspect`` (Tier 2 - Microscope): Surgical line/symbol slice reader.
"""

from __future__ import annotations

from typing import Any, Final

from workspace.indexer import MAX_INSPECT_LINES, default_workspace_indexer


def workspace_index(
    path: str = ".",
    force: bool = False,
    max_files: int = 10_000,
) -> dict[str, Any]:
    """Index or incrementally update a workspace directory across code, data, and text."""
    return default_workspace_indexer.index_workspace(
        path=path, force=force, max_files=max_files
    )


def workspace_map(path: str = ".") -> dict[str, Any]:
    """Return a Tier-0 structural atlas of a workspace (directories, code symbols, data schemas)."""
    return default_workspace_indexer.get_map(path=path)


def workspace_query(
    query: str,
    path: str = ".",
    mode: str = "auto",
    top_k: int = 5,
) -> dict[str, Any]:
    """Execute a Tier-1 query across SQL datasets (.csv/.json/.parquet), code symbols, or text chunks."""
    return default_workspace_indexer.query(
        query=query, path=path, mode=mode, top_k=top_k
    )


def workspace_inspect(
    file_path: str,
    start_line: int = 1,
    end_line: int = 100,
    symbol: str | None = None,
    workspace_path: str = ".",
) -> dict[str, Any]:
    """Read a Tier-2 surgical line range (<=150 lines) or symbol definition from a file."""
    return default_workspace_indexer.inspect(
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol=symbol,
        workspace_path=workspace_path,
    )


def workspace_write(
    file_path: str,
    content: str,
    workspace_path: str = ".",
) -> dict[str, Any]:
    """Create or overwrite a source file, test, script, or configuration within the workspace."""
    return default_workspace_indexer.write_file(
        file_path=file_path,
        content=content,
        workspace_path=workspace_path,
    )


def workspace_exec(
    command: str,
    workspace_path: str = ".",
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Execute a verification, build, or test command (e.g. pytest, python3 -m unittest) in the workspace."""
    return default_workspace_indexer.execute_in_workspace(
        command=command,
        workspace_path=workspace_path,
        timeout_sec=timeout_sec,
    )


WORKSPACE_INDEX_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_index",
        "description": (
            "Index or incrementally update a project directory containing source code, "
            "tabular datasets (.csv, .tsv, .parquet), structured JSON (.json, .jsonl), "
            "unstructured text (.txt, .md, .log, configs) and PDF documentation (.pdf) "
            "using fast Blake2b delta hashing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the workspace directory (default: '.').",
                    "default": ".",
                },
                "force": {
                    "type": "boolean",
                    "description": "Force full re-indexing instead of incremental delta check (default: false).",
                    "default": False,
                },
            },
            "required": [],
        },
    },
}

WORKSPACE_MAP_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_map",
        "description": (
            "Tier-0 Atlas: Return a compact structural map of a project workspace, "
            "including executive project_overview excerpts (README, pyproject.toml, design specs), "
            "file counts by modality, top directories, key production code files with docstrings and symbols, "
            "and the catalog of available CSV/JSON/Parquet data tables with their column schemas. "
            "Always call this first when exploring a project, present project_overview and docstrings as "
            "verified facts, and never tell the user to run workspace_inspect or workspace_query themselves."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the workspace directory (default: '.').",
                    "default": ".",
                },
            },
            "required": [],
        },
    },
}

WORKSPACE_QUERY_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_query",
        "description": (
            "Tier-1 Compass: Search across a project without loading bulk files into context. "
            "Supports three modes: "
            "'sql' (execute read-only DuckDB SQL queries like SELECT/GROUP BY/SUM over any .csv, .tsv, .json, .jsonl, or .parquet table alias listed in workspace_map), "
            "'graph' (search code classes, functions, signatures, imports, and call relationships), "
            "and 'semantic' (CPU Cross-Encoder reranked search across .txt, .md, .log, .json, .pdf pages, and code chunks)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query, symbol name, or read-only DuckDB SQL query.",
                },
                "path": {
                    "type": "string",
                    "description": "Workspace root directory path (default: '.').",
                    "default": ".",
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "sql", "graph", "semantic"],
                    "description": "Query execution mode: 'auto', 'sql', 'graph', or 'semantic' (default: 'auto').",
                    "default": "auto",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of ranked results for graph/semantic mode (default: 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

WORKSPACE_INSPECT_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_inspect",
        "description": (
            f"Tier-2 Microscope: Read a surgical line range (capped at {MAX_INSPECT_LINES} lines) "
            "or a specific class/function symbol definition from a file in the workspace. "
            "For PDF documents the line range is interpreted as a page range."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative or absolute path to the file to inspect.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Starting 1-based line number (default: 1).",
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "Ending 1-based line number (default: 100, max span: 150 lines).",
                    "default": 100,
                },
                "symbol": {
                    "type": "string",
                    "description": "Optional class, function, or method name to jump directly to its exact line range.",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Workspace root directory path (default: '.').",
                    "default": ".",
                },
            },
            "required": ["file_path"],
        },
    },
}

WORKSPACE_WRITE_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_write",
        "description": (
            "Create or overwrite a source file, test suite, script, or configuration file "
            "within an authorized workspace directory (e.g. ~/Documents/Projects/...)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative or absolute path of the file to create or overwrite.",
                },
                "content": {
                    "type": "string",
                    "description": "The exact full text content to write into the file.",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Target workspace root directory path (default: '.').",
                    "default": ".",
                },
            },
            "required": ["file_path", "content"],
        },
    },
}

WORKSPACE_EXEC_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "workspace_exec",
        "description": (
            "Execute a build, test, compilation, or verification command (e.g. 'python3 -m unittest', "
            "'pytest', 'python3 -m py_compile <file>') inside an authorized workspace."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command string to run (e.g. 'pytest', 'python3 test_tetris.py').",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Target workspace root directory path (default: '.').",
                    "default": ".",
                },
                "timeout_sec": {
                    "type": "number",
                    "description": "Timeout in seconds for execution (default: 30.0).",
                    "default": 30.0,
                },
            },
            "required": ["command"],
        },
    },
}
