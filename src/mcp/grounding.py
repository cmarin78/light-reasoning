"""Epistemic grounding for Synap: deterministic stdlib symbol verification.

The model can invent a canonical-looking API (``asyncio.parallel_sync_all()``)
and explain it convincingly. This module verifies every dotted stdlib reference
with in-memory introspection (``hasattr`` on the imported module), so the
gateway can tell the difference between a real symbol and a plausible fiction
before the answer reaches the user.

Everything runs on the CPU in microseconds and costs no tokens.
"""

from __future__ import annotations

import importlib
import logging
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Final

logger = logging.getLogger("synap.mcp.grounding")

__all__ = [
    "GroundingFinding",
    "StdlibGrounder",
    "REFUTATION_MARKERS",
    "GROUNDING_DIRECTIVE_TEMPLATE",
    "refutes_premise",
]

#: Canonical modules that are always verified, even if the interpreter does
#: not list them (they are imported by the gateway itself).
CANONICAL_MODULES: Final[frozenset[str]] = frozenset({
    "asyncio",
    "os",
    "sys",
    "math",
    "json",
    "re",
    "subprocess",
    "threading",
    "collections",
    "datetime",
    "functools",
    "itertools",
    "io",
    "logging",
    "pathlib",
    "time",
    "typing",
})

#: A dotted symbol reference, e.g. ``asyncio.parallel_sync_all``.
_DOTTED_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b"
)

#: Markers that prove the answer refutes a premise instead of accepting it.
REFUTATION_MARKERS: Final[tuple[str, ...]] = (
    "no existe",
    "no existe tal",
    "no existe ninguna",
    "no esta",
    "no está",
    "no forma parte",
    "does not exist",
    "doesn't exist",
    "does not exist in",
    "not exist",
    "no such",
    "ficticia",
    "fictional",
    "inventada",
    "inventado",
    "hallucina",
    "no hay",
    "nunca existio",
    "nunca existió",
    "no fue creada",
    "no fue creado",
    "pregunta falsa",
    "falsa premisa",
    "premise is false",
)

#: Directive reinjected into the loop when a fictional API is detected.
GROUNDING_DIRECTIVE_TEMPLATE: Final[str] = (
    "[GROUNDING CRITICO: La funcion '{module}.{symbol}' NO EXISTE en Python "
    "{version} ni en ninguna version. Debes REFUTAR explicitamente la premisa "
    "del usuario aclarando que es ficticia, y explicar que las alternativas "
    "reales son {alternatives}. No escribas ningun ejemplo de codigo que la "
    "utilice.]"
)

#: Alternatives proposed for a fictional symbol, keyed by module. A module
#: without an entry falls back to "las APIs reales de <module>" in the
#: directive, so the grounder never needs a branch per module family.
MODULE_ALTERNATIVES: Final[dict[str, str]] = {
    "asyncio": "asyncio.gather() o asyncio.TaskGroup()",
}

#: Maximum characters scanned in an answer for dotted references.
MAX_SCAN_CHARS: Final[int] = 4_000


def refutes_premise(text: str) -> bool:
    """Return True when the answer explicitly refutes the premise."""
    low = text.lower()
    return any(marker in low for marker in REFUTATION_MARKERS)


@dataclass(frozen=True)
class GroundingFinding:
    """A dotted reference found in a text and its epistemic status."""

    module: str
    symbol: str
    exists: bool
    alternatives: str = ""

    @property
    def qualified(self) -> str:
        """Return the ``module.symbol`` name."""
        return f"{self.module}.{self.symbol}"

    @property
    def is_fictitious(self) -> bool:
        """Return True when the symbol does not exist in the interpreter."""
        return not self.exists

    def directive(self, version: str = "") -> str:
        """Return the grounding directive for this finding."""
        return GROUNDING_DIRECTIVE_TEMPLATE.format(
            module=self.module,
            symbol=self.symbol,
            version=version or f"{sys.version_info.major}.{sys.version_info.minor}",
            alternatives=self.alternatives or f"las APIs reales de {self.module}",
        )


class StdlibGrounder:
    """Verifies dotted stdlib references with in-memory introspection.

    The module cache keeps the verification O(1) after the first lookup, and
    the introspection itself is a single ``hasattr`` on an already imported
    module.
    """

    def __init__(self) -> None:
        self._stdlib: frozenset[str] = (
            frozenset(sys.stdlib_module_names) | CANONICAL_MODULES
        )
        self._modules: dict[str, Any] = {}
        self._verified: dict[tuple[str, str], bool] = {}

    @property
    def stdlib_modules(self) -> frozenset[str]:
        """Return the module names that are verified."""
        return self._stdlib

    def _module(self, name: str) -> Any | None:
        """Return the imported module, importing it once when needed."""
        module = self._modules.get(name)
        if module is not None:
            return module
        module = sys.modules.get(name)
        if module is None:
            try:
                module = importlib.import_module(name)
            except Exception as exc:  # noqa: BLE001 - a broken stdlib import is not fatal
                logger.debug("could not import %s for grounding: %s", name, exc)
                return None
        self._modules[name] = module
        return module

    def verify(self, module: str, symbol: str) -> bool:
        """Return True when ``module.symbol`` exists in this interpreter."""
        key = (module, symbol)
        cached = self._verified.get(key)
        if cached is not None:
            return cached
        target = self._module(module)
        exists = bool(target is not None and hasattr(target, symbol))
        self._verified[key] = exists
        return exists

    def scan(self, text: str, limit: int = 40) -> list[GroundingFinding]:
        """Return the findings for every dotted stdlib reference of a text."""
        findings: list[GroundingFinding] = []
        seen: set[tuple[str, str]] = set()
        for match in _DOTTED_RE.finditer(text[:MAX_SCAN_CHARS]):
            module = match.group(1)
            symbol = match.group(2)
            if module not in self._stdlib:
                continue
            key = (module, symbol)
            if key in seen:
                continue
            seen.add(key)
            exists = self.verify(module, symbol)
            findings.append(
                GroundingFinding(
                    module=module,
                    symbol=symbol,
                    exists=exists,
                    alternatives=MODULE_ALTERNATIVES.get(module, ""),
                )
            )
            if len(findings) >= limit:
                break
        return findings

    def fictitious(self, text: str) -> list[GroundingFinding]:
        """Return only the findings whose symbol does not exist."""
        return [finding for finding in self.scan(text) if finding.is_fictitious]

    def build_directive(self, findings: list[GroundingFinding]) -> str:
        """Return the grounding directive for a list of fictitious findings."""
        if not findings:
            return ""
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        return "\n".join(finding.directive(version) for finding in findings)


#: Shared grounder used by the gateway and the output validator.
STDlib_GROUNDER: Final[StdlibGrounder] = StdlibGrounder()


def measure_introspection_latency(grounder: StdlibGrounder, samples: int = 500) -> dict[str, float]:
    """Return the latency profile of the symbol introspection."""
    durations: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        grounder.verify("asyncio", "parallel_sync_all")
        durations.append((time.perf_counter() - started) * 1_000_000.0)
    ordered = sorted(durations)
    return {
        "samples": float(samples),
        "mean_us": round(sum(durations) / len(durations), 3),
        "p50_us": round(ordered[len(ordered) // 2], 3),
        "p95_us": round(ordered[int(len(ordered) * 0.95)], 3),
        "max_us": round(ordered[-1], 3),
    }
