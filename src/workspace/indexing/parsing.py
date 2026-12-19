"""File parsing and modality helpers used by the workspace indexer."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

from workspace.indexing.constants import (
    CODE_EXTENSIONS,
    JSON_EXTENSIONS,
    PDF_EXTENSIONS,
    TABULAR_EXTENSIONS,
    TEXT_EXTENSIONS,
    _TABLE_ALIAS_CLEAN_RE,
)

logger = logging.getLogger("synap.workspace.indexer")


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
