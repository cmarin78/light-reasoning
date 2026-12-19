"""Tests for the intent-based tool selection of the MCP registry.

Run with ``python -m pytest tests/test_tool_selection.py``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp.registry import (  # noqa: E402
    _CORE_TOOL_NAMES,
    _TOOL_CAPABILITIES,
    DEFAULT_TOOL_LIMIT,
    MCPRegistry,
    detect_capabilities,
)


def _names(registry: MCPRegistry, intent: str, **kwargs: int) -> set[str]:
    return {
        str(schema["function"]["name"])
        for schema in registry.select_tools(intent, **kwargs)
    }


def test_capability_detection_normalizes_accents_and_language() -> None:
    assert detect_capabilities("Buscá noticias del clima") == {"search"}
    assert detect_capabilities("run the tests and fix the bug") == {
        "execute",
        "code",
    }
    assert detect_capabilities("hola, cómo estás") == frozenset()


def test_every_builtin_tool_declares_capabilities() -> None:
    registry = MCPRegistry()
    missing = [name for name in registry.tool_names if name not in _TOOL_CAPABILITIES]
    assert missing == [], f"untagged tools: {missing}"


def test_search_intent_only_advertises_search_tools() -> None:
    registry = MCPRegistry()
    assert _names(registry, "buscá en internet el precio del dólar") == {
        "web_search",
        "verify_source",
    }


def test_code_intent_advertises_execution_and_write_tools() -> None:
    registry = MCPRegistry()
    selected = _names(registry, "implementa el fix y corre los tests")
    assert {"docker_sandbox", "workspace_exec", "workspace_write"} <= selected


def test_unknown_intent_returns_the_core_set() -> None:
    registry = MCPRegistry()
    assert _names(registry, "hola, cómo estás") == set(_CORE_TOOL_NAMES)


def test_selection_is_bounded_and_deterministic() -> None:
    registry = MCPRegistry()
    broad = "busca ejecuta tests escribe archivos git ocr razona delega memoria"
    bounded = registry.select_tools(broad, limit=3)
    assert len(bounded) == 3
    assert bounded == registry.select_tools(broad, limit=3)
    assert len(registry.select_tools(broad)) <= DEFAULT_TOOL_LIMIT
    assert registry.select_tools(broad, limit=0) == []


def test_selection_only_returns_registered_schemas() -> None:
    registry = MCPRegistry()
    for intent in ("busca", "corre tests", "hola"):
        for schema in registry.select_tools(intent):
            name = str(schema["function"]["name"])
            assert registry.get_tool(name) is not None
