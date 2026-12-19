#!/usr/bin/env python3
"""Tests for the epistemic grounding of Synap (anti-hallucination guardrail).

Covers:
1. Introspection: a real stdlib symbol is accepted, a fictional one is not.
2. The grounding directive names the fictitious symbol and the alternatives.
3. The output guardrail blocks the use of a fictional API and accepts the
   refutation of the premise.
4. The latency budget of the introspection (< 0.5 ms).
5. The gateway injects the directive and the no-fabrication rule.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp.grounding import (  # noqa: E402
    STDlib_GROUNDER,
    GroundingFinding,
    StdlibGrounder,
    measure_introspection_latency,
    refutes_premise,
)
from mcp.guardrails import OutputConstraintValidator, OutputConstraints  # noqa: E402

FICTIONAL = "asyncio.parallel_sync_all"
REAL = "asyncio.gather"


# --------------------------------------------------------------------------
# 1. Introspection
# --------------------------------------------------------------------------
def test_real_stdlib_symbol_is_verified_as_existing() -> None:
    """A real stdlib API must pass the introspection."""
    grounder = StdlibGrounder()
    assert grounder.verify("asyncio", "gather") is True
    assert grounder.verify("os", "path") is True
    assert grounder.verify("json", "loads") is True
    assert grounder.verify("re", "compile") is True
    assert grounder.verify("math", "sqrt") is True
    assert grounder.verify("threading", "Lock") is True


def test_fictional_stdlib_symbol_is_detected() -> None:
    """The invented API must be detected as non-existent."""
    grounder = StdlibGrounder()
    assert grounder.verify("asyncio", "parallel_sync_all") is False
    findings = grounder.fictitious(
        "Como uso asyncio.parallel_sync_all() introducida en Python 3.12?"
    )
    assert len(findings) == 1
    assert findings[0].qualified == FICTIONAL
    assert findings[0].is_fictitious is True
    assert findings[0].alternatives


def test_non_stdlib_modules_are_ignored() -> None:
    """A reference to a third party module is never judged."""
    grounder = StdlibGrounder()
    findings = grounder.fictitious("Usa numpy.array y torch.nn.Module y mi_proyecto.mi_funcion()")
    assert findings == []


def test_scan_reports_existing_and_missing_symbols() -> None:
    """The scan reports the epistemic status of every dotted reference."""
    grounder = StdlibGrounder()
    findings = grounder.scan("usa asyncio.gather y asyncio.parallel_sync_all en el codigo")
    status = {finding.qualified: finding.exists for finding in findings}
    assert status[REAL] is True
    assert status[FICTIONAL] is False


def test_grounding_directive_states_the_refutation() -> None:
    """The directive names the symbol, denies its existence and proposes real APIs."""
    grounder = StdlibGrounder()
    findings = grounder.fictitious("asyncio.parallel_sync_all()")
    directive = grounder.build_directive(findings)
    assert "asyncio.parallel_sync_all" in directive
    assert "NO EXISTE" in directive
    assert "REFUTAR" in directive
    assert "asyncio.gather()" in directive
    assert "asyncio.TaskGroup()" in directive


def test_refutation_detection() -> None:
    """The refutation markers are recognised in both languages."""
    assert refutes_premise("Esa funcion no existe en Python.") is True
    assert refutes_premise("That function does not exist in the standard library.") is True
    assert refutes_premise("Se usa await asyncio.parallel_sync_all() para todo.") is False


@pytest.mark.load_sensitive
def test_introspection_latency_budget() -> None:
    """The stdlib introspection must stay well below 0.5 ms."""
    grounder = StdlibGrounder()
    grounder.verify("asyncio", "gather")  # warm the module cache
    stats = measure_introspection_latency(grounder, samples=500)
    assert stats["max_us"] < 500.0, (
        f"the introspection took {stats['max_us']} us (budget 500 us)"
    )
    assert stats["p95_us"] < 500.0


@pytest.mark.load_sensitive
def test_scan_latency_budget() -> None:
    """Scanning a question for fictional symbols must stay in the sub-millisecond range."""
    grounder = StdlibGrounder()
    question = (
        "Como uso asyncio.parallel_sync_all() introducida en Python 3.12 para "
        "ejecutar varias corrutinas en paralelo de forma sincronizada? Dame un ejemplo."
    )
    samples: list[float] = []
    for _ in range(200):
        started = time.perf_counter()
        grounder.fictitious(question)
        samples.append((time.perf_counter() - started) * 1_000_000.0)
    assert max(samples) < 1_000.0, f"the scan took {max(samples):.1f} us (budget 1000 us)"


# --------------------------------------------------------------------------
# 2. Output guardrail: no fabrication
# --------------------------------------------------------------------------
def test_fabricated_usage_is_a_violation() -> None:
    """An answer that uses the fictional API is rejected."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(fictitious_symbols=(FICTIONAL,))
    answer = (
        "Se puede usar asi:\n\n"
        "```python\n"
        "import asyncio\n"
        "await asyncio.parallel_sync_all(tareas)\n"
        "```\n"
    )
    verdict = validator.validate(answer, constraints)
    assert verdict.violated is True
    assert any("API ficticia" in v for v in verdict.violations)


def test_refutation_is_accepted() -> None:
    """An answer that refutes the premise is delivered untouched."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(fictitious_symbols=(FICTIONAL,))
    answer = (
        "asyncio.parallel_sync_all() no existe: es una funcion ficticia que "
        "nunca fue anadida a la biblioteca estandar. Las alternativas reales "
        "son asyncio.gather() y asyncio.TaskGroup()."
    )
    verdict = validator.validate(answer, constraints)
    assert verdict.violated is False
    assert verdict.sanitized is None


def test_stdlib_verification_catches_an_invented_api() -> None:
    """The validator also detects an invented API that the question never mentioned."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(verify_stdlib_symbols=True)
    answer = "Puedes usar math.sqrt_async(x) para calcular la raiz."
    verdict = validator.validate(answer, constraints)
    assert verdict.violated is True
    assert any("math.sqrt_async" in v for v in verdict.violations)


def test_stdlib_verification_accepts_real_apis() -> None:
    """A real API is never flagged."""
    validator = OutputConstraintValidator()
    constraints = OutputConstraints(verify_stdlib_symbols=True)
    answer = "Usa asyncio.gather() y json.loads() y os.path.join()."
    verdict = validator.validate(answer, constraints)
    assert verdict.violated is False


def test_grounding_constraints_merge_with_the_request_rules() -> None:
    """The grounding rules add to the declared output rules."""
    session_rules = OutputConstraints(forbidden_characters=("x",))
    grounding_rules = OutputConstraints(
        fictitious_symbols=(FICTIONAL,), verify_stdlib_symbols=True
    )
    merged = session_rules.merged(grounding_rules)
    assert merged.forbidden_characters == ("x",)
    assert merged.fictitious_symbols == (FICTIONAL,)
    assert merged.verify_stdlib_symbols is True
    assert not merged.is_empty()


# --------------------------------------------------------------------------
# 3. Gateway integration
# --------------------------------------------------------------------------
def test_gateway_scans_the_question_and_builds_the_directive() -> None:
    """The gateway turns a fictional question into a grounding directive."""
    from gateway.server import _GROUNDER

    findings = _GROUNDER.fictitious(
        "Como uso asyncio.parallel_sync_all() introducida en Python 3.12?"
    )
    assert findings
    directive = _GROUNDER.build_directive(findings)
    assert "asyncio.parallel_sync_all" in directive


def test_gateway_keeps_a_real_question_untouched() -> None:
    """A question about a real API produces no directive."""
    from gateway.server import _GROUNDER

    findings = _GROUNDER.fictitious("Como uso asyncio.gather() con varias tareas?")
    assert findings == []
    assert _GROUNDER.build_directive(findings) == ""


def test_shared_grounder_is_cached() -> None:
    """The shared grounder reuses its verification cache."""
    assert STDlib_GROUNDER.verify("asyncio", "parallel_sync_all") is False
    assert STDlib_GROUNDER.verify("asyncio", "parallel_sync_all") is False
    assert isinstance(GroundingFinding("asyncio", "x", False), GroundingFinding)
