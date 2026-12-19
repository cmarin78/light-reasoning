"""Upload naming and classification helpers for the gateway.

The upload endpoint stores client-supplied files: the name must never escape
the uploads directory, and the extension decides how the content is treated.
Both rules are pure functions so they can be pinned and mutation-tested.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

#: Directory holding uploaded files and images.
DEFAULT_UPLOADS_DIR: Final[str] = "./data/uploads"

#: Safe filename pattern for uploads.
SAFE_FILENAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_.-]+")

#: Name used when the client sends nothing sanitizable.
FALLBACK_UPLOAD_NAME: Final[str] = "upload.bin"

#: Extensions recognized as images for OCR processing.
ALLOWED_IMAGE_EXTS: Final[frozenset[str]] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
})

#: Extensions recognized as readable text documents.
ALLOWED_TEXT_EXTS: Final[frozenset[str]] = frozenset({
    ".txt",
    ".md",
    ".py",
    ".json",
    ".csv",
    ".log",
    ".yaml",
    ".yml",
    ".toml",
    ".sh",
    ".html",
    ".js",
    ".css",
    ".sql",
    ".xml",
    ".ini",
    ".env",
})


def safe_upload_name(filename: str | None) -> str:
    """Return a path-traversal-free filename for a stored upload.

    Only the basename is kept, every character outside ``[A-Za-z0-9_.-]`` is
    replaced with ``_``, and an empty result falls back to ``upload.bin``.
    """
    clean_name = SAFE_FILENAME_PATTERN.sub("_", Path(filename or "").name)
    if not clean_name:
        return FALLBACK_UPLOAD_NAME
    return clean_name


def classify_upload(clean_name: str) -> str:
    """Classify an already-sanitized upload name as ``image``, ``text`` or ``unknown``."""
    ext = Path(clean_name).suffix.lower()
    if ext in ALLOWED_IMAGE_EXTS:
        return "image"
    if ext in ALLOWED_TEXT_EXTS:
        return "text"
    return "unknown"
