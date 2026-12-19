"""Permanent invariants of the prompt text and the source tree.

These tests guard the portability and honesty of the prompts over time: no
person, machine or rotting year may leak back into the immutable manifest or
the reusable prompt fragments, ``src/`` may not carry a user's absolute path,
and the temporal anchor must obey ``SYNAP_TZ``.
"""

from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def _prompt_fragments() -> dict[str, str]:
    """Return every reusable prompt fragment with a stable name.

    The immutable manifest is the Zone 1 prefix; the grounding and experience
    directives are injected into later zones. All of them are prompt text, so
    all of them share the same invariants.
    """
    from core.session import SYSTEM_MANIFEST
    from inference.context_assembler import render_experience_directive
    from mcp.grounding import GROUNDING_DIRECTIVE_TEMPLATE

    return {
        "SYSTEM_MANIFEST": SYSTEM_MANIFEST,
        "GROUNDING_DIRECTIVE_TEMPLATE": GROUNDING_DIRECTIVE_TEMPLATE,
        "experience_directive": render_experience_directive({}),
    }


#: An identity claim that names a mixed-case human name (``soy Ada``,
#: ``I am Alice``, ``my name is Bob``). All-caps product names such as
#: ``You are SYNAP`` do not match, and neither do lowercase phrases; the verbs
#: are enumerated in both cases because the case of the name is the signal.
_PERSON_NAME_CLAIM = re.compile(
    r"\b(?:soy|Soy|me llamo|Me llamo|i am|I am|my name is|My name is|you are|You are)"
    r"\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)"
)

#: Sample person names. A prompt must never claim any of them: the guard is
#: about the class (a user-asserted human name), not one specific person.
_SAMPLE_PERSON_NAMES = ("Ada", "Alice", "Bob")

#: A specific machine: a vendor/model designator or a memory capacity.
_HARDWARE = re.compile(
    r"\b(?:RTX|GTX|RX|Ryzen|Threadripper|EPYC|Xeon|Radeon|Snapdragon"
    r"|Core\s+i[3579]|Apple\s+M\d)\b"
    r"|\b\d+\s?GB\b",
    re.IGNORECASE,
)

#: A four digit year: prompt text must read the live clock, never a baked year.
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

#: A real user's home directory: ``/home/<name>``, ``/Users/<name>``,
#: ``/root`` or ``C:\\Users\\<name>``. The leading boundary keeps relative
#: fragments such as ``some/home/path`` from matching.
_ABSOLUTE_USER_PATH = re.compile(
    r"(?:^|[\s\"'`=(])/(?:home|Users|root)/[^/\s\"'`]+"
    r"|(?:^|[\s\"'`=(])[A-Za-z]:\\Users\\[^\\\s\"'`]+"
)


def _source_files() -> list[Path]:
    """Text-ish files under ``src/``: everything but caches and bytecode."""
    return [
        path
        for path in sorted(SRC.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    ]


def _assert_no_match(pattern: re.Pattern[str], text: str, message: str) -> None:
    """Fail with the offending match when ``pattern`` appears in ``text``."""
    match = pattern.search(text)
    if match is not None:
        pytest.fail(f"{message}: {match.group(0)!r}")


@pytest.mark.parametrize("fragment", sorted(_prompt_fragments()))
def test_prompt_fragment_has_no_person_name(fragment: str) -> None:
    """No prompt fragment may claim the identity of a person."""
    text = _prompt_fragments()[fragment]
    _assert_no_match(_PERSON_NAME_CLAIM, text, f"{fragment} names a person")
    for name in _SAMPLE_PERSON_NAMES:
        assert re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is None, (
            f"{fragment} mentions {name}"
        )


@pytest.mark.parametrize("fragment", sorted(_prompt_fragments()))
def test_prompt_fragment_has_no_specific_hardware(fragment: str) -> None:
    """No prompt fragment may describe one specific machine."""
    _assert_no_match(
        _HARDWARE, _prompt_fragments()[fragment], f"{fragment} names hardware"
    )


@pytest.mark.parametrize("fragment", sorted(_prompt_fragments()))
def test_prompt_fragment_has_no_baked_year(fragment: str) -> None:
    """No prompt fragment may bake in a year: the anchor carries the live one."""
    _assert_no_match(
        _YEAR, _prompt_fragments()[fragment], f"{fragment} bakes a year"
    )


def test_no_absolute_user_path_in_src() -> None:
    """No file under ``src/`` may hardcode a user's home directory."""
    offenders: list[str] = []
    for path in _source_files():
        content = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), 1):
            if _ABSOLUTE_USER_PATH.search(line):
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, "absolute user paths found in src/:\n" + "\n".join(offenders)


def test_temporal_anchor_honors_synap_tz(monkeypatch: pytest.MonkeyPatch) -> None:
    """``SYNAP_TZ`` selects the clock of the anchor instead of the host's."""
    from core.session import build_temporal_anchor

    monkeypatch.setenv("SYNAP_TZ", "Asia/Tokyo")
    anchor = build_temporal_anchor()

    expected = datetime.now(ZoneInfo("Asia/Tokyo"))
    assert "UTC+09:00" in anchor
    assert "JST" in anchor
    assert expected.strftime("%Y-%m-%d") in anchor


def test_temporal_anchor_utc_offset_tracks_the_selected_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two zones render two different offsets for the same instant."""
    from core.session import build_temporal_anchor

    monkeypatch.setenv("SYNAP_TZ", "UTC")
    assert "UTC+00:00" in build_temporal_anchor()

    monkeypatch.setenv("SYNAP_TZ", "America/Argentina/Buenos_Aires")
    assert "UTC-03:00" in build_temporal_anchor()


def test_temporal_anchor_survives_an_unknown_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid ``SYNAP_TZ`` falls back to the host clock instead of raising."""
    from core.session import build_temporal_anchor

    monkeypatch.setenv("SYNAP_TZ", "Not/AZone")
    anchor = build_temporal_anchor()
    assert "ANCLAJE TEMPORAL" in anchor
