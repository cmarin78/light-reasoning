#!/usr/bin/env python3
"""Procedural static audit of the Synap codebase.

Walks the repository with the AST (no chat guessing), computes structural
metrics, coupling, error-handling breadth, debt markers and documentation
coverage, then writes machine-readable evidence to disk.

Usage:
    python3 scripts/staff_audit_static.py [repo_root] [output_json]
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SRC_DIRS = ("src",)
TEST_DIRS = ("tests",)

DEBT_MARKERS = (
    "TODO",
    "FIXME",
    "HACK",
    "XXX",
    "DEPRECATED",
)

BARE_CATCHES = ("Exception", "BaseException")

TIMEOUT_RE = re.compile(r"timeout[_a-z]*\s*[:=]", re.IGNORECASE)
SLEEP_RE = re.compile(r"\bsleep\s*\(", re.IGNORECASE)
WHILE_TRUE_RE = re.compile(r"while\s+True", re.IGNORECASE)


def _module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[0] in ("src", "tests"):
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _docstring(node: ast.AST) -> str | None:
    return ast.get_docstring(node) if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else None


def analyze_file(path: Path, root: Path) -> dict[str, Any]:
    """Extract structural metrics from a single Python file."""
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"module": _module_name(path, root), "path": str(path), "parse_error": str(exc)}

    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    complexity_nodes: list[ast.AST] = []
    broad_catches = 0
    suppressed_exceptions = 0
    imports: list[str] = []
    typed_defs = 0
    untyped_defs = 0
    any_annotations = 0
    type_ignores = source.count("type: ignore")
    bare_broad_except = 0
    raw_prints = 0
    rich_prints = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            length = end - node.lineno + 1
            functions.append({
                "name": node.name,
                "lines": length,
                "start": node.lineno,
                "is_async": isinstance(node, ast.AsyncFunctionDef),
                "has_docstring": _docstring(node) is not None,
            })
            if node.returns is not None:
                typed_defs += 1
                ann = ast.unparse(node.returns)
                if ann.strip() in ("Any", "dict[str, Any]", "list[Any]"):
                    any_annotations += 1
            else:
                untyped_defs += 1
        elif isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno)
            classes.append({
                "name": node.name,
                "lines": end - node.lineno + 1,
                "methods": sum(
                    1 for sub in node.body if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                "has_docstring": _docstring(node) is not None,
            })
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                bare_broad_except += 1
            else:
                names = ast.unparse(node.type)
                if any(b in names for b in BARE_CATCHES):
                    broad_catches += 1
                if names in ("KeyboardInterrupt", "SystemExit", "GeneratorExit"):
                    suppressed_exceptions += 1
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert, ast.BoolOp, ast.IfExp)):
            complexity_nodes.append(node)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "print":
                raw_prints += 1
            elif isinstance(func, ast.Attribute) and func.attr == "print":
                rich_prints += 1

    debt = {marker: source.count(marker) for marker in DEBT_MARKERS if source.count(marker)}

    return {
        "module": _module_name(path, root),
        "path": str(path.relative_to(root)),
        "loc": len(lines),
        "functions": len(functions),
        "classes": len(classes),
        "max_function_lines": max((f["lines"] for f in functions), default=0),
        "mean_function_lines": round(
            sum(f["lines"] for f in functions) / len(functions), 1
        ) if functions else 0.0,
        "longest_functions": sorted(functions, key=lambda f: -f["lines"])[:5],
        "largest_classes": sorted(classes, key=lambda c: -c["lines"])[:5],
        "cyclomatic_proxy": len(complexity_nodes),
        "docstring_coverage": round(
            sum(1 for f in functions if f["has_docstring"]) / len(functions), 3
        ) if functions else 1.0,
        "class_docstring_coverage": round(
            sum(1 for c in classes if c["has_docstring"]) / len(classes), 3
        ) if classes else 1.0,
        "module_docstring": _docstring(tree) is not None,
        "broad_except_count": broad_catches,
        "bare_except_count": bare_broad_except,
        "suppressed_system_exception_count": suppressed_exceptions,
        "typed_defs": typed_defs,
        "untyped_defs": untyped_defs,
        "any_return_annotations": any_annotations,
        "type_ignore_count": type_ignores,
        "debug_prints": raw_prints,
        "console_prints": rich_prints,
        "debt_markers": debt,
        "imports": sorted(set(imports)),
        "timeout_refs": len(TIMEOUT_RE.findall(source)),
        "sleep_calls": len(SLEEP_RE.findall(source)),
        "while_true_loops": len(WHILE_TRUE_RE.findall(source)),
    }


def build_layer_map(files: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Map the internal package dependency edges (layering evidence)."""
    edges: dict[str, set[str]] = defaultdict(set)
    for meta in files:
        src_pkg = meta["module"].split(".")[0] if meta["module"] else ""
        if not src_pkg:
            continue
        for dep in meta.get("imports", []):
            dep_pkg = dep.split(".")[0]
            if dep_pkg in {
                "ast", "asyncio", "collections", "dataclasses", "datetime", "functools",
                "hashlib", "json", "logging", "os", "pathlib", "re", "shutil", "sqlite3",
                "subprocess", "sys", "tempfile", "threading", "time", "typing", "unicodedata",
                "uuid", "warnings", "textwrap", "traceback", "itertools", "math", "random",
                "zipfile", "io", "abc", "enum", "copy", "contextlib", "argparse", "csv",
                "duckdb", "kuzu", "usearch", "numpy", "fastapi", "pydantic", "starlette",
                "uvicorn", "typer", "rich", "requests", "httpx", "pypdf", "onnxruntime",
                "tokenizers", "huggingface_hub",
            }:
                continue
            if dep_pkg != src_pkg:
                edges[src_pkg].add(dep_pkg)
    return {k: sorted(v) for k, v in sorted(edges.items())}


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_static.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    src_files: list[dict[str, Any]] = []
    for src_dir in SRC_DIRS:
        for path in sorted((root / src_dir).rglob("*.py")):
            src_files.append(analyze_file(path, root))

    test_files: list[dict[str, Any]] = []
    for test_dir in TEST_DIRS:
        for path in sorted((root / test_dir).rglob("*.py")):
            test_files.append(analyze_file(path, root))

    parse_errors = [f for f in src_files if "parse_error" in f]
    src_files = [f for f in src_files if "parse_error" not in f]

    total_loc = sum(f["loc"] for f in src_files)
    test_loc = sum(f["loc"] for f in test_files)

    debt_total: Counter[str] = Counter()
    for meta in src_files + test_files:
        debt_total.update(meta.get("debt_markers", {}))

    report: dict[str, Any] = {
        "root": str(root),
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "parse_errors": parse_errors,
        "totals": {
            "source_files": len(src_files),
            "source_loc": total_loc,
            "test_files": len(test_files),
            "test_loc": test_loc,
            "test_to_source_ratio": round(test_loc / total_loc, 2) if total_loc else 0.0,
            "functions": sum(f["functions"] for f in src_files),
            "classes": sum(f["classes"] for f in src_files),
            "broad_except_count": sum(f["broad_except_count"] for f in src_files),
            "bare_except_count": sum(f["bare_except_count"] for f in src_files),
            "debug_prints_in_src": sum(f["debug_prints"] for f in src_files),
            "console_prints_in_src": sum(f["console_prints"] for f in src_files),
            "type_ignore_count": sum(f["type_ignore_count"] for f in src_files),
            "untyped_defs": sum(f["untyped_defs"] for f in src_files),
            "typed_defs": sum(f["typed_defs"] for f in src_files),
            "debt_markers": dict(debt_total),
        },
        "complexity_hotspots": sorted(
            src_files, key=lambda f: -f["cyclomatic_proxy"]
        )[:12],
        "size_hotspots": sorted(src_files, key=lambda f: -f["loc"])[:12],
        "maintenance_risk_files": sorted(
            src_files,
            key=lambda f: -(
                f["max_function_lines"]
                + f["broad_except_count"] * 20
                + sum(f["debt_markers"].values()) * 10
                + (100 if f["debug_prints"] else 0)
            ),
        )[:12],
        "layer_map": build_layer_map(src_files),
        "files": src_files,
        "test_files": test_files,
    }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report["totals"], indent=2))
    print("\nTop complexity hotspots:")
    for meta in report["complexity_hotspots"][:8]:
        print(f"  {meta['path']:<48} complexity={meta['cyclomatic_proxy']:<5} loc={meta['loc']:<6} max_fn={meta['max_function_lines']}")
    print("\nMaintenance risk:")
    for meta in report["maintenance_risk_files"][:8]:
        print(
            f"  {meta['path']:<48} max_fn={meta['max_function_lines']:<5} "
            f"broad_except={meta['broad_except_count']:<3} debt={sum(meta['debt_markers'].values()):<3} "
            f"prints={meta['debug_prints']}"
        )
    print("\nLayer map (internal imports):")
    for pkg, deps in report["layer_map"].items():
        print(f"  {pkg:<12} -> {', '.join(deps) if deps else '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
