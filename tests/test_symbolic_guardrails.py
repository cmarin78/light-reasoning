#!/usr/bin/env python3
"""Tests for the deterministic symbolic guardrails of Synap.

Covers:
1. Code pre-validator: valid Python reaches the sandbox untouched.
2. Code pre-validator: a SyntaxError is intercepted before the container is
   instantiated and returns a structured error observation in microseconds.
3. Shell command validation (unbalanced quotes) and transparent bypass for
   unsupported languages and unknown tools.
4. Output constraint validator: forbidden patterns, forbidden characters and
   schema enforcement (JSON/CSV), including the sanitising path.
5. Registry integration: the guardrail rejects the payload before the handler.
6. Gateway integration: the declared constraints reach the ReAct loop.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp.guardrails import (  # noqa: E402
    OutputConstraintValidator,
    OutputConstraints,
    validate_code_arguments,
    validate_python_code,
    validate_shell_command,
)
from mcp.registry import MCPRegistry  # noqa: E402

VALID_PYTHON: str = "print(sum(i * i for i in range(1, 11)))\n"
BROKEN_PYTHON: str = "def broken(:\n    return 1\n"
UNCLOSED_PYTHON: str = "value = (1 + 2\nprint(value)\n"


# --------------------------------------------------------------------------
# 1. Code pre-validator
# --------------------------------------------------------------------------
def test_valid_python_passes_through_transparently() -> None:
    """A syntactically valid program must reach the tool unchanged."""
    verdict = validate_code_arguments(
        "docker_sandbox", {"code": VALID_PYTHON, "language": "python"}
    )
    assert verdict.ok is True
    assert verdict.checked is True
    assert verdict.error_type == ""
    assert verdict.to_observation() == {}


def test_python_syntax_error_is_intercepted_before_execution() -> None:
    """A broken program is rejected on the CPU with a structured observation."""
    verdict = validate_code_arguments(
        "docker_sandbox", {"code": BROKEN_PYTHON, "language": "python"}
    )
    assert verdict.ok is False
    assert verdict.checked is True
    assert verdict.error_type == "SyntaxError"
    assert "linea" in verdict.details
    observation = verdict.to_observation()
    assert observation["status"] == "error"
    assert observation["error_type"] == "SyntaxError"
    assert "Corrige la sintaxis" in observation["suggestion"]
    assert observation["guardrail"] == "code_pre_validator"


def test_unclosed_parenthesis_is_detected() -> None:
    """An unclosed parenthesis must be reported with its position."""
    ok, error_type, details = validate_python_code(UNCLOSED_PYTHON)
    assert ok is False
    assert error_type == "SyntaxError"
    assert "linea 1" in details


def test_shell_command_with_unbalanced_quotes_is_rejected() -> None:
    """An unbalanced shell quote is caught by the tokenizer."""
    ok, error_type, details = validate_shell_command('echo "unterminated')
    assert ok is False
    assert error_type == "ShellSyntaxError"
    assert "mal formado" in details


def test_valid_shell_command_is_accepted() -> None:
    """A balanced shell command passes the tokenizer."""
    ok, _, _ = validate_shell_command('ls -la | grep "foo"')
    assert ok is True


def test_unsupported_language_bypasses_transparently() -> None:
    """A language the local parser does not know must not block the call."""
    verdict = validate_code_arguments(
        "docker_sandbox", {"code": "console.log(1)", "language": "javascript"}
    )
    assert verdict.ok is True
    assert verdict.checked is False
    assert verdict.to_observation() == {}


def test_unknown_tool_bypasses_transparently() -> None:
    """A tool without a known payload shape is never intercepted."""
    verdict = validate_code_arguments("web_search", {"query": "python ast"})
    assert verdict.ok is True
    assert verdict.checked is False


@pytest.mark.load_sensitive
def test_pre_validator_latency_budget() -> None:
    """The AST pre-validation must stay far below the 2 ms budget."""
    samples: list[float] = []
    for _ in range(50):
        started = time.perf_counter()
        validate_code_arguments(
            "docker_sandbox", {"code": VALID_PYTHON, "language": "python"}
        )
        samples.append((time.perf_counter() - started) * 1_000_000.0)
    worst_us = max(samples)
    mean_us = sum(samples) / len(samples)
    assert worst_us < 2_000.0, f"worst pre-validation took {worst_us:.1f} us (budget 2000 us)"
    assert mean_us < 500.0, f"mean pre-validation took {mean_us:.1f} us (budget 500 us)"


# --------------------------------------------------------------------------
# 2. Registry integration
# --------------------------------------------------------------------------
def test_registry_rejects_broken_payload_without_calling_the_handler() -> None:
    """The registry must not invoke the handler for an invalid payload."""
    registry = MCPRegistry()
    calls: list[dict[str, Any]] = []

    def fake_docker(code: str, language: str = "python", **kwargs: Any) -> dict[str, Any]:
        calls.append({"code": code})
        return {"status": "success", "output": "executed"}

    registry.register("docker_sandbox", fake_docker, {"type": "function"})

    result = registry.execute(
        "docker_sandbox", {"code": BROKEN_PYTHON, "language": "python"}
    )
    assert result["status"] == "error"
    assert result["error_type"] == "SyntaxError"
    assert result["guardrail"] == "code_pre_validator"
    assert result["tool"] == "docker_sandbox"
    assert calls == [], "the handler must not be invoked for a broken payload"
    assert "guardrail_us" in result


def test_registry_executes_valid_payload_normally() -> None:
    """A valid payload keeps the original behaviour of the tool."""
    registry = MCPRegistry()
    calls: list[dict[str, Any]] = []

    def fake_docker(code: str, language: str = "python", **kwargs: Any) -> dict[str, Any]:
        calls.append({"code": code})
        return {"status": "success", "output": "executed"}

    registry.register("docker_sandbox", fake_docker, {"type": "function"})
    result = registry.execute(
        "docker_sandbox", {"code": VALID_PYTHON, "language": "python"}
    )
    assert result["status"] == "success"
    assert result["output"] == "executed"
    assert len(calls) == 1


def test_registry_rejects_broken_shell_command() -> None:
    """A malformed shell command never reaches the shell."""
    registry = MCPRegistry()
    calls: list[str] = []

    def fake_host_cli(command: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(command)
        return {"status": "success", "stdout": ""}

    registry.register("host_cli", fake_host_cli, {"type": "function"})
    result = registry.execute("host_cli", {"command": 'echo "unterminated'})
    assert result["status"] == "error"
    assert result["error_type"] == "ShellSyntaxError"
    assert calls == []


# --------------------------------------------------------------------------
# 3. Output constraint validator
# --------------------------------------------------------------------------
def test_forbidden_character_is_detected_and_redacted() -> None:
    """A forbidden character is detected and removed from the redaction."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(forbidden_characters=("x",))
    verdict = validator.validate("un indice invertido", constraints)
    assert verdict.violated is False

    verdict = validator.validate("un indice indexado con x", constraints)
    assert verdict.violated is True
    assert any("caracter prohibido" in v for v in verdict.violations)
    assert "x" not in verdict.redacted
    assert "DIRECTIVA INTERNA" in verdict.directive


def test_forbidden_pattern_is_detected_and_redacted() -> None:
    """A forbidden regular expression is detected and masked."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(forbidden_patterns=(r"<think>.*?</think>",))
    verdict = validator.validate(
        "<think>razonamiento</think>la respuesta", constraints
    )
    assert verdict.violated is True
    assert "<think>" not in verdict.redacted
    assert "[<patron prohibido>]" in verdict.redacted


def test_json_schema_enforcement_sanitizes_a_wrapped_payload() -> None:
    """A JSON answer wrapped in prose is sanitised to the payload."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(schema_enforcement="json")
    verdict = validator.validate(
        'Aqui tienes el resultado: {"ok": true, "valor": 42} — espero que sirva.',
        constraints,
    )
    assert verdict.violated is True
    assert verdict.sanitized is not None
    assert json.loads(verdict.sanitized) == {"ok": True, "valor": 42}


def test_json_schema_enforcement_flags_a_non_json_answer() -> None:
    """A prose answer cannot be sanitised into JSON: it is a real violation."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(schema_enforcement="json")
    verdict = validator.validate("no puedo compliance con json", constraints)
    assert verdict.violated is True
    assert verdict.sanitized is None
    assert any("JSON" in v for v in verdict.violations)


def test_csv_schema_enforcement_sanitizes_prose() -> None:
    """A CSV answer preceded by prose is sanitised to the CSV block."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(schema_enforcement="csv")
    verdict = validator.validate(
        "Claro:\nregla,valor,ambito\nregla1,1,datos\nFin.",
        constraints,
    )
    assert verdict.violated is True
    assert verdict.sanitized is not None
    assert verdict.sanitized.startswith("regla,valor,ambito")
    assert "Claro" not in verdict.sanitized


def test_csv_with_unquoted_commas_is_repaired() -> None:
    """A CSV whose last field holds commas is repaired into valid CSV."""
    import csv

    validator = OutputConstraintValidator()
    constraints = OutputConstraints(schema_enforcement="csv")
    text = (
        "concepto,definicion,uso\n"
        "indice espacial,estructura para consultas,proximidad, intersecciones\n"
    )
    verdict = validator.validate(text, constraints)
    assert verdict.sanitized is not None
    rows = list(csv.reader(verdict.sanitized.splitlines()))
    assert [len(row) for row in rows] == [3, 3]
    assert rows[1][2] == "proximidad, intersecciones"


def test_clean_answer_passes_without_violation() -> None:
    """An answer that respects the rules is delivered untouched."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(
        forbidden_patterns=(r"<think>",),
        forbidden_characters=("x",),
        schema_enforcement="csv",
    )
    verdict = validator.validate("regla,valor\nregla1,1", constraints)
    assert verdict.violated is False
    assert verdict.sanitized is None
    assert verdict.violations == ()


def test_empty_constraints_are_a_transparent_bypass() -> None:
    """Without declared rules nothing is checked."""
    validator = OutputConstraintValidator()
    verdict = validator.validate("cualquier texto x", OutputConstraints())
    assert verdict.violated is False


def test_constraint_merging_unions_the_rules() -> None:
    """Request rules add to the session rules."""
    session_rules = OutputConstraints(forbidden_characters=("x",))
    request_rules = OutputConstraints(forbidden_patterns=(r"<think>",))
    merged = session_rules.merged(request_rules)
    assert merged.forbidden_characters == ("x",)
    assert merged.forbidden_patterns == (r"<think>",)
    assert not merged.is_empty()


@pytest.mark.load_sensitive
def test_output_validator_latency_budget() -> None:
    """The output validation must stay in the microsecond range."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(
        forbidden_patterns=(r"<think>", r"\bprohibido\b"),
        forbidden_characters=("x",),
        schema_enforcement="csv",
    )
    payload = "regla,valor\nregla1,1\n" * 50
    samples: list[float] = []
    for _ in range(50):
        started = time.perf_counter()
        validator.validate(payload, constraints)
        samples.append((time.perf_counter() - started) * 1_000_000.0)
    worst_us = max(samples)
    mean_us = sum(samples) / len(samples)
    assert worst_us < 2_000.0, f"worst validation took {worst_us:.1f} us (budget 2000 us)"
    assert mean_us < 500.0, f"mean validation took {mean_us:.1f} us (budget 500 us)"


# --------------------------------------------------------------------------
# 4. Gateway integration
# --------------------------------------------------------------------------
def test_gateway_accepts_and_merges_output_constraints() -> None:
    """The request schema carries the rules and the universe rules merge in."""
    from gateway.server import ChatCompletionRequest, ChatMessage, OutputConstraintsRequest

    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hola")],
        output_constraints=OutputConstraintsRequest(
            forbidden_characters=["x"],
            schema_enforcement="csv",
        ),
    )
    assert request.output_constraints is not None
    assert request.output_constraints.forbidden_characters == ["x"]
    rules = OutputConstraints.from_mapping(request.output_constraints.model_dump())
    assert rules.schema_enforcement == "csv"
    assert not rules.is_empty()


def test_gateway_exposes_the_universe_constraints_endpoint() -> None:
    """The universe level endpoint stores the rules for the whole session."""
    from gateway.session_manager import SessionManager
    from mcp.guardrails import OutputConstraints

    manager = SessionManager()
    manager.set_output_constraints(
        "univ-guardrails", OutputConstraints(forbidden_characters=("x",))
    )
    stored = manager.get_output_constraints("univ-guardrails")
    assert stored.forbidden_characters == ("x",)
    assert manager.get_output_constraints("univ-other").is_empty()

    manager.set_output_constraints("univ-guardrails", OutputConstraints())
    assert manager.get_output_constraints("univ-guardrails").is_empty()
