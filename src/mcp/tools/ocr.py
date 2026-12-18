"""Optical Character Recognition (OCR) tool for Synap via local accelerated Tesseract."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger("synap.mcp.ocr")

DEFAULT_TIMEOUT_SEC: Final[float] = 20.0
MAX_OUTPUT_CHARS: Final[int] = 65_536

#: Default Tesseract language packs: English plus Spanish.
DEFAULT_OCR_LANGUAGE: Final[str] = "eng+spa"

#: Environment override for the OCR binary. When unset the binary is whatever
#: ``PATH`` resolves, so a brew/local install works without a baked path.
TESSERACT_BIN_ENV: Final[str] = "TESSERACT_BIN"

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
})


def _find_tesseract() -> str | None:
    """Locate the tesseract executable: ``TESSERACT_BIN`` first, then ``PATH``."""
    configured = os.environ.get(TESSERACT_BIN_ENV, "").strip()
    if configured:
        return configured
    return shutil.which("tesseract")


def ocr(
    image_path: str,
    language: str = DEFAULT_OCR_LANGUAGE,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Extract text from an image using local Tesseract OCR engine."""
    clean_path = image_path.strip()
    if not clean_path:
        return {"error": "Image path cannot be empty", "status": "error"}

    path = Path(clean_path).expanduser().resolve()
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "image_path": clean_path,
            "error": f"Unsupported image extension {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            "status": "error",
        }

    if not path.is_file():
        return {
            "image_path": clean_path,
            "error": f"Image file not found: {clean_path}",
            "status": "error",
        }

    tesseract_bin = _find_tesseract()
    if not tesseract_bin:
        return {
            "image_path": clean_path,
            "error": "Tesseract OCR binary is not installed on the host system.",
            "status": "error",
        }

    cmd = [tesseract_bin, str(path), "stdout", "-l", language]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = proc.stderr.strip() or f"Tesseract exited with code {proc.returncode}"
            return {
                "image_path": str(path),
                "error": f"OCR extraction failed: {err}",
                "status": "error",
            }

        text = proc.stdout[:MAX_OUTPUT_CHARS].strip()
        words = text.split()
        return {
            "image_path": str(path),
            "text": text,
            "char_count": len(text),
            "word_count": len(words),
            "language": language,
            "status": "success",
        }
    except subprocess.TimeoutExpired:
        return {
            "image_path": str(path),
            "error": f"OCR processing timed out after {timeout} seconds",
            "status": "error",
        }
    except Exception as exc:
        logger.exception("Unexpected error during OCR on %s", path)
        return {
            "image_path": str(path),
            "error": f"OCR error: {exc}",
            "status": "error",
        }


OCR_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "ocr",
        "description": "Extract text from an image, screenshot, or document scan using local Tesseract OCR. Supports English and Spanish. When an image path is provided in the user prompt, call this tool once with the image_path to extract the text, then synthesize your final response from the observation. Do not call this tool repeatedly on the same image.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "The absolute or relative path to the image file (.png, .jpg, .webp, .tiff).",
                },
                "language": {
                    "type": "string",
                    "description": "Tesseract language code(s) joined with '+' (default: 'eng+spa').",
                    "default": DEFAULT_OCR_LANGUAGE,
                },
            },
            "required": ["image_path"],
        },
    },
}
