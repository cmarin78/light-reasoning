"""Focused regression tests for the pure upload helpers in ``gateway.uploads``."""

from __future__ import annotations

from gateway.uploads import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_TEXT_EXTS,
    FALLBACK_UPLOAD_NAME,
    classify_upload,
    safe_upload_name,
)


def test_safe_upload_name_keeps_a_plain_name() -> None:
    assert safe_upload_name("report.pdf") == "report.pdf"
    assert safe_upload_name("a-b_c.d") == "a-b_c.d"


def test_safe_upload_name_strips_directories() -> None:
    # Only the basename survives: no traversal out of the uploads directory.
    assert safe_upload_name("../../etc/passwd") == "passwd"
    assert safe_upload_name("dir/sub/x.py") == "x.py"
    assert safe_upload_name("/abs/path/photo.png") == "photo.png"


def test_safe_upload_name_replaces_unsafe_characters() -> None:
    assert safe_upload_name("my file (1).txt") == "my_file_1_.txt"
    assert safe_upload_name("a b:c?.md") == "a_b_c_.md"


def test_safe_upload_name_falls_back_when_empty() -> None:
    assert safe_upload_name("") == FALLBACK_UPLOAD_NAME
    assert safe_upload_name(None) == FALLBACK_UPLOAD_NAME
    # A name with no basename at all falls back too.
    assert safe_upload_name("/") == FALLBACK_UPLOAD_NAME


def test_classify_upload_by_extension() -> None:
    assert classify_upload("photo.PNG") == "image"
    assert classify_upload("notes.md") == "text"
    assert classify_upload("archive.zip") == "unknown"
    assert classify_upload("no-extension") == "unknown"


def test_extension_sets_are_disjoint() -> None:
    assert ALLOWED_IMAGE_EXTS.isdisjoint(ALLOWED_TEXT_EXTS)
