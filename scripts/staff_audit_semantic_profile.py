#!/usr/bin/env python3
"""Profile the workspace semantic query hot path.

Splits the Tier-1 semantic query into candidate assembly and reranking, and
compares a repository root polluted with cloned audit targets against a clean
source tree. Writes the evidence to disk.

Usage:
    python3 scripts/staff_audit_semantic_profile.py [repo_root] [output_json]
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval.reranker import CognitiveReranker  # noqa: E402
from workspace.indexer import WorkspaceIndexer  # noqa: E402


def _count_index(index_data: dict[str, Any]) -> dict[str, Any]:
    files = index_data.get("files", {})
    chunks = sum(len(f.get("chunks", [])) for f in files.values())
    by_modality: dict[str, int] = {}
    for meta in files.values():
        modality = str(meta.get("modality", "?"))
        by_modality[modality] = by_modality.get(modality, 0) + 1
    return {"files": len(files), "chunks": chunks, "by_modality": by_modality}


def profile_tree(root: Path, label: str, cache_dir: Path) -> dict[str, Any]:
    """Index a tree and time the semantic query on it."""
    indexer = WorkspaceIndexer(cache_dir=cache_dir)
    started = time.perf_counter()
    index_result = indexer.index_workspace(root)
    index_ms = (time.perf_counter() - started) * 1000.0
    index_data = indexer._load_cached(root) or {}

    # Candidate assembly (mirrors WorkspaceIndexer._query_semantic).
    candidates: list[dict[str, Any]] = []
    assemble_started = time.perf_counter()
    for rel_path, fmeta in index_data.get("files", {}).items():
        for chunk in fmeta.get("chunks", []):
            candidates.append({
                "file": rel_path,
                "modality": fmeta.get("modality", "text"),
                "start_line": chunk.get("start_line", 1),
                "end_line": chunk.get("end_line", 1),
                "snippet": str(chunk.get("text", ""))[:900],
            })
    assemble_ms = (time.perf_counter() - assemble_started) * 1000.0

    reranker = CognitiveReranker()
    rerank_started = time.perf_counter()
    ranked = reranker.rerank("how are PDF documents chunked?", candidates, top_k=5)
    rerank_ms = (time.perf_counter() - rerank_started) * 1000.0

    # Full end-to-end call through the public API.
    api_started = time.perf_counter()
    api_result = indexer.query(
        "how are PDF documents chunked?", path=root, mode="semantic", top_k=5
    )
    api_ms = (time.perf_counter() - api_started) * 1000.0

    return {
        "label": label,
        "root": str(root),
        "index_ms": round(index_ms, 2),
        "indexed": _count_index(index_data),
        "index_result": {
            "total_files": index_result.get("total_files"),
            "total_chunks": index_result.get("total_chunks"),
            "modality_counts": index_result.get("modality_counts"),
        },
        "candidate_assembly_ms": round(assemble_ms, 2),
        "candidates": len(candidates),
        "reranker_backend": reranker.backend,
        "rerank_ms": round(rerank_ms, 2),
        "rerank_ms_per_candidate": round(rerank_ms / len(candidates), 3) if candidates else 0.0,
        "api_query_ms": round(api_ms, 2),
        "api_results": len(api_result.get("results", [])),
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_semantic_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="synap_audit_profile_")

    report: dict[str, Any] = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "reranker_backend": CognitiveReranker().backend,
    }

    # 1. The repository root as it stands (contains cloned audit targets).
    report["repo_root"] = profile_tree(root, "repo_root_as_is", Path(cache) / "root")

    # 2. The same repository without the cloned audit targets.
    clean = Path(tempfile.mkdtemp(prefix="synap_audit_clean_")) / "clean"
    shutil.copytree(
        root,
        clean,
        ignore=shutil.ignore_patterns(
            ".git", ".venv", "data", "lazydocker_repo", "models", "bin",
            ".mypy_cache", ".pytest_cache", "__pycache__", "*.egg-info",
        ),
    )
    report["repo_without_clones"] = profile_tree(
        clean, "repo_without_cloned_targets", Path(cache) / "clean"
    )

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
