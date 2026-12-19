"""The temporal anchor must report only what the process can actually know."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import pytest

from core.session import SYSTEM_MANIFEST, build_temporal_anchor


def test_anchor_reports_the_instant_without_inventing_a_city() -> None:
    """A fixed instant renders its date, time and offset, never a location claim."""
    anchor = build_temporal_anchor(datetime(2026, 12, 18, 10, 30, tzinfo=timezone.utc))

    assert "2026-12-18" in anchor
    assert "10:30" in anchor
    assert "UTC" in anchor
    assert "Buenos Aires" not in anchor
    assert " ART " not in anchor


def test_anchor_honors_synap_tz(monkeypatch: pytest.MonkeyPatch) -> None:
    """SYNAP_TZ selects an explicit IANA timezone for the local clock."""
    monkeypatch.setenv("SYNAP_TZ", "UTC")

    anchor = build_temporal_anchor()

    assert "UTC" in anchor
    assert "Buenos Aires" not in anchor


def test_manifest_has_no_baked_year_or_hardware() -> None:
    """The immutable manifest carries no rotting year and no specific machine."""
    assert re.search(r"\b20\d{2}\b", SYSTEM_MANIFEST) is None
    assert "RTX 4060" not in SYSTEM_MANIFEST
    assert "Ryzen 9" not in SYSTEM_MANIFEST
