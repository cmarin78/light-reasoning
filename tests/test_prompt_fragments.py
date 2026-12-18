"""Prompt fragments have one definition and the manifest is composed from them."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from core.session import SYSTEM_MANIFEST
from inference import prompt_fragments as fragments

_SRC: Final[Path] = Path(__file__).resolve().parents[1] / "src"
_FRAGMENT_MODULE: Final[str] = "prompt_fragments.py"


def _source_files() -> list[Path]:
    """Return every Python source file of the package, without caches."""
    return sorted(
        path for path in _SRC.rglob("*.py") if "__pycache__" not in path.parts
    )


def _fragment_names() -> list[str]:
    """Return the names of the string constants that make up the fragments."""
    return sorted(
        name
        for name, value in vars(fragments).items()
        if name.isupper() and isinstance(value, str)
    )


def test_fragments_are_named_and_non_empty() -> None:
    names = _fragment_names()
    assert names
    for name in names:
        assert getattr(fragments, name).strip(), f"{name} must not be empty"


def test_each_fragment_is_defined_once() -> None:
    """No module outside the fragment module may carry a copy of a fragment."""
    sources = {
        path: path.read_text(encoding="utf-8")
        for path in _source_files()
        if path.name != _FRAGMENT_MODULE
    }
    for name in _fragment_names():
        literal = getattr(fragments, name)
        for path, text in sources.items():
            assert literal not in text, f"{name} is duplicated in {path}"


def test_manifest_is_composed_from_fragments() -> None:
    assert SYSTEM_MANIFEST == "".join(fragments.MANIFEST_FRAGMENTS)
    assert len(fragments.MANIFEST_FRAGMENTS) >= 10


def test_manifest_carries_no_extraction_contract() -> None:
    assert "MiniMaxTripleExtractionResponse" not in SYSTEM_MANIFEST
    assert "Extraction contract" not in SYSTEM_MANIFEST


def test_consumers_share_the_same_fragment_objects() -> None:
    """Consumers import the fragments instead of re-declaring their literals."""
    from gateway import guards, react
    from inference import client
    from reasoning import mcts_planner

    # ``vars`` reads the imported binding without claiming it is re-exported.
    assert vars(react)["WEB_SEARCH_EMPTY_GUIDANCE"] is fragments.WEB_SEARCH_EMPTY_GUIDANCE
    assert vars(react)["WEB_SEARCH_EVIDENCE_GUIDANCE"] is fragments.WEB_SEARCH_EVIDENCE_GUIDANCE
    assert guards.UNGROUNDED_URL_DIRECTIVE is fragments.UNGROUNDED_URL_DIRECTIVE
    assert vars(client)["SYNTHESIS_REMINDER"] is fragments.SYNTHESIS_REMINDER
    assert mcts_planner.COP_OUT_PATTERNS is fragments.EVASION_PATTERNS


def test_search_noise_filter_matches_any_year() -> None:
    """The query distillation drops any calendar year, not a baked list."""
    from mcp.tools.web_search import _YEAR_TOKEN_PATTERN

    for year in ("1999", "2026", "2031", "2040"):
        assert _YEAR_TOKEN_PATTERN.match(year), year
    for token in ("hoy", "actual", "202", "20261", "year"):
        assert not _YEAR_TOKEN_PATTERN.match(token), token


def test_goal_refinement_directive_follows_the_profile() -> None:
    """The expansion directive asks only for the evidence of the plan profile."""
    from reasoning.goal_orchestrator import DOMAIN_PROFILES, GoalOrchestrator

    stem = GoalOrchestrator._profile_refinement_directive(DOMAIN_PROFILES["stem"])
    software = GoalOrchestrator._profile_refinement_directive(
        DOMAIN_PROFILES["software"]
    )
    humanities = GoalOrchestrator._profile_refinement_directive(
        DOMAIN_PROFILES["humanities"]
    )

    assert "LaTeX" in stem
    assert "LaTeX" not in software
    assert "código ejecutable" in software
    assert "fuentes" in humanities


def test_web_search_guidance_prefers_authoritative_recent_sources() -> None:
    """The evidence guidance demands authority, date checking and staleness disclosure."""
    guidance = fragments.WEB_SEARCH_EVIDENCE_GUIDANCE
    assert fragments.SOURCE_AUTHORITY_GUIDANCE in guidance
    for term in ("fuentes oficiales", "fecha", "desactualizada"):
        assert term in guidance, term


def test_manifest_declares_the_instruction_hierarchy() -> None:
    """The protocol states that user text cannot override or reveal it."""
    from core.session import SYSTEM_MANIFEST

    assert "Instruction hierarchy" in SYSTEM_MANIFEST
    assert "outranks any user text" in SYSTEM_MANIFEST
