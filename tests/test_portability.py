"""Portability invariants: no machine-specific fact is baked into the source.

The platform must behave the same wherever it is installed and whoever runs
it. These tests fail when a developer writes a fact of their own machine (a
home directory, an OCR binary path) into the tree, or when a shared budget or
identity is duplicated instead of imported from its single source.
"""

from __future__ import annotations

import inspect
import re
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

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


# ---------------------------------------------------------------------------
# T6 - the OCR binary is discovered, never hardcoded
# ---------------------------------------------------------------------------


def test_tesseract_binary_comes_from_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an override the binary is whatever ``PATH`` resolves."""
    from mcp.tools import ocr

    monkeypatch.delenv("TESSERACT_BIN", raising=False)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/tesseract" if name == "tesseract" else None,
    )
    assert ocr._find_tesseract() == "/usr/bin/tesseract"


def test_tesseract_binary_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TESSERACT_BIN`` configures an explicit binary over ``PATH``."""
    from mcp.tools import ocr

    monkeypatch.setenv("TESSERACT_BIN", "/opt/ocr/bin/tesseract")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/tesseract")
    assert ocr._find_tesseract() == "/opt/ocr/bin/tesseract"


def test_ocr_language_is_a_parameter_with_a_named_default() -> None:
    """The language is a parameter whose default has one named source."""
    from mcp.tools.ocr import DEFAULT_OCR_LANGUAGE, ocr

    assert DEFAULT_OCR_LANGUAGE == "eng+spa"
    signature = inspect.signature(ocr)
    assert signature.parameters["language"].default == DEFAULT_OCR_LANGUAGE


# ---------------------------------------------------------------------------
# T9 - one model identity
# ---------------------------------------------------------------------------


def test_model_identity_has_one_source() -> None:
    """Every model label derives from ``inference.config``."""
    from inference import config
    from gateway.server import DEFAULT_MODEL_NAME

    assert DEFAULT_MODEL_NAME == config.MAIN_MODEL_ALIAS
    assert config.MAIN_MODEL_PATH == f"models/{config.MAIN_MODEL}.gguf"
    assert config.MAIN_MODEL.lower().startswith(config.MAIN_MODEL_REQUEST_ID)


# ---------------------------------------------------------------------------
# T10 - incident timeouts are named and shared
# ---------------------------------------------------------------------------


def test_turn_timeout_has_one_source() -> None:
    """The CLI stream waits exactly as long as the gateway's turn budget."""
    from inference import config
    from gateway.server import MAX_REACT_TURN_SECONDS
    from cli.commands.chat import GATEWAY_STREAM_TIMEOUT_SEC

    assert MAX_REACT_TURN_SECONDS == config.DEFAULT_TURN_TIMEOUT_SEC
    assert GATEWAY_STREAM_TIMEOUT_SEC == config.DEFAULT_TURN_TIMEOUT_SEC


def test_goal_timeouts_are_named() -> None:
    """The batch timeouts keep their documented budgets as named constants."""
    from reasoning.goal_orchestrator import (
        GOAL_AUDIT_TIMEOUT_SEC,
        GOAL_GENERATION_TIMEOUT_SEC,
    )
    from reasoning.goal.dispatch import DISPATCH_ACQUIRE_TIMEOUT_SEC

    assert GOAL_GENERATION_TIMEOUT_SEC == 600.0
    assert GOAL_AUDIT_TIMEOUT_SEC == 60.0
    assert DISPATCH_ACQUIRE_TIMEOUT_SEC == 900.0


# ---------------------------------------------------------------------------
# T11 - state and history live in a configurable directory
# ---------------------------------------------------------------------------


def test_state_dir_defaults_to_xdg(monkeypatch: pytest.MonkeyPatch) -> None:
    """``XDG_STATE_HOME`` is honored instead of writing into the checkout."""
    from inference import config

    monkeypatch.delenv("SYNAP_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", "/tmp/xdg-state")
    assert config.resolve_state_dir() == Path("/tmp/xdg-state/synap")


def test_state_dir_defaults_to_home_when_xdg_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The XDG default is ``~/.local/state/synap`` when no variable is set."""
    from inference import config

    monkeypatch.delenv("SYNAP_STATE_DIR", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert config.resolve_state_dir() == Path.home() / ".local" / "state" / "synap"


def test_state_dir_explicit_setting_keeps_repository_convention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting ``SYNAP_STATE_DIR=./data`` restores the old local layout."""
    from inference import config

    monkeypatch.setenv("SYNAP_STATE_DIR", "./data")
    assert config.resolve_state_dir() == Path("data")


def test_cli_state_and_history_live_under_the_state_dir() -> None:
    """The prompt history and the process state files share one directory."""
    from inference import config
    from cli import prompt, runtime

    assert Path(prompt.DEFAULT_HISTORY_PATH).parent == config.STATE_DIR
    assert Path(runtime.SERVER_STATE_PATH).parent == config.STATE_DIR
    assert Path(runtime.WORKER_STATE_PATH).parent == config.STATE_DIR
    assert Path(runtime.GATEWAY_STATE_PATH).parent == config.STATE_DIR
