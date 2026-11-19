"""Rule and Fact Definitions for Synap's Deterministic Symbolic Engine.

Implements structured relational facts, typed forward-chaining rules,
pattern unification with variable bindings, and inference results with
audit-ready explainability traces.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Mapping, Sequence

__all__ = [
    "RuleType",
    "Fact",
    "Rule",
    "InferenceResult",
    "parse_fact_string",
    "unify_pattern",
]


class RuleType(str, Enum):
    """Categorization of symbolic rules."""

    IMPLICATION = "IMPLICATION"       # If conditions hold -> assert new ground fact
    INVARIANT = "INVARIANT"           # Integrity constraint violation -> trigger action
    PROPAGATION = "PROPAGATION"       # Diffusion along graph edges -> propagate attributes
    RETRACTION = "RETRACTION"         # Invalidation -> retract or mutate prior state


@dataclass(frozen=True, slots=True)
class Fact:
    """A ground relational fact in working memory.

    Example:
        Fact("Concept", ("sqlite_wal", "FAILED_DEAD_END"), penalty=1.8)
        Fact("Activates", ("dec_101", "sqlite_wal"))
    """

    predicate: str
    args: tuple[Any, ...] = ()
    kwargs: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def create(cls, predicate: str, *args: Any, **kwargs: Any) -> Fact:
        """Construct a Fact with normalized, immutable attributes."""
        norm_kwargs = tuple(sorted((k, v) for k, v in kwargs.items()))
        return cls(predicate=predicate.strip(), args=tuple(args), kwargs=norm_kwargs)

    def get_kwarg(self, key: str, default: Any = None) -> Any:
        """Lookup keyword attribute by name."""
        for k, v in self.kwargs:
            if k == key:
                return v
        return default

    def to_dict(self) -> dict[str, Any]:
        """Serialize fact to a standard dictionary."""
        return {
            "predicate": self.predicate,
            "args": list(self.args),
            "kwargs": dict(self.kwargs),
        }

    def __str__(self) -> str:
        parts = [repr(a) for a in self.args]
        parts.extend(f"{k}={repr(v)}" for k, v in self.kwargs)
        return f"{self.predicate}({', '.join(parts)})"


@dataclass(slots=True)
class Rule:
    """A forward-chaining rule over relational facts."""

    rule_id: str
    name: str
    conditions: list[str]
    conclusions: list[str]
    rule_type: RuleType = RuleType.IMPLICATION
    confidence: float = 1.0
    priority: int = 10
    description: str = ""

    def __repr__(self) -> str:
        return f"Rule({self.rule_id!r}, name={self.name!r}, priority={self.priority})"


@dataclass(slots=True)
class InferenceResult:
    """Audit record for a derived fact or rule-triggered action."""

    rule_id: str
    rule_name: str
    derived_fact: Fact
    triggering_facts: list[Fact]
    bindings: dict[str, Any]
    confidence: float
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))

    def format_explanation(self) -> str:
        """Render a human-readable and LLM-verifiable reasoning trace."""
        lines = [
            f"Rule [{self.rule_name}] ({self.rule_id}) fired with confidence {self.confidence:.2f}:",
            "  Triggering Facts:",
        ]
        for f in self.triggering_facts:
            lines.append(f"    * {f}")
        lines.append(f"  Derived Conclusion:\n    -> {self.derived_fact}")
        if self.bindings:
            bound_str = ", ".join(f"{k}={v}" for k, v in sorted(self.bindings.items()))
            lines.append(f"  Variable Bindings: {{{bound_str}}}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# String Pattern Parsing & Unification
# ----------------------------------------------------------------------
_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$"
)


def parse_fact_string(expr: str) -> Fact:
    """Parse a string like 'Concept(\"sqlite_wal\", state=\"FAILED_DEAD_END\")' into a Fact."""
    clean = expr.strip()
    match = _CALL_RE.match(clean)
    if not match:
        return Fact.create(clean)

    pred, raw_args = match.group(1), match.group(2).strip()
    if not raw_args:
        return Fact.create(pred)

    args, kwargs = _parse_args_string(raw_args)
    return Fact.create(pred, *args, **kwargs)


def _parse_args_string(raw_args: str) -> tuple[list[Any], dict[str, Any]]:
    """Parse comma-separated positional and keyword arguments."""
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}

    tokens = _split_args(raw_args)
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if "=" in token and not (token.startswith(("\"", "'"))):
            k, v = token.split("=", 1)
            kw_args[k.strip()] = _cast_literal(v.strip())
        else:
            pos_args.append(_cast_literal(token))

    return pos_args, kw_args


def _split_args(s: str) -> list[str]:
    """Split string by commas respecting quotes."""
    parts: list[str] = []
    curr: list[str] = []
    in_quote: str | None = None
    for char in s:
        if in_quote:
            curr.append(char)
            if char == in_quote:
                in_quote = None
        elif char in ("\"", "'"):
            in_quote = char
            curr.append(char)
        elif char == ",":
            parts.append("".join(curr))
            curr = []
        else:
            curr.append(char)
    if curr:
        parts.append("".join(curr))
    return parts


def _cast_literal(val: str) -> Any:
    """Cast a string token to a Python literal or keep as variable / identifier."""
    if (val.startswith("\"") and val.endswith("\"")) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def unify_pattern(
    pattern_str: str,
    fact: Fact,
    current_bindings: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Attempt to unify a pattern string against a ground fact under current variable bindings.

    Returns:
        Updated bindings dictionary if unification succeeds, or None if it fails.
    """
    clean_pat = pattern_str.strip()
    match = _CALL_RE.match(clean_pat)
    if not match:
        return dict(current_bindings) if clean_pat == fact.predicate else None

    pred, raw_args = match.group(1), match.group(2).strip()
    if pred != fact.predicate:
        return None

    pat_args, pat_kwargs = _parse_args_string(raw_args)
    new_bindings = dict(current_bindings)

    # Match positional arguments
    if len(pat_args) > len(fact.args):
        return None

    for p_arg, f_arg in zip(pat_args, fact.args):
        if isinstance(p_arg, str) and p_arg.startswith("?"):
            var_name = p_arg[1:]
            if var_name in new_bindings:
                if new_bindings[var_name] != f_arg:
                    return None
            else:
                new_bindings[var_name] = f_arg
        else:
            if p_arg != f_arg:
                return None

    # Match keyword arguments / constraints
    fact_kw_dict = dict(fact.kwargs)
    for p_k, p_v in pat_kwargs.items():
        if p_k not in fact_kw_dict:
            return None
        f_v = fact_kw_dict[p_k]
        if isinstance(p_v, str) and p_v.startswith("?"):
            var_name = p_v[1:]
            if var_name in new_bindings:
                if new_bindings[var_name] != f_v:
                    return None
            else:
                new_bindings[var_name] = f_v
        else:
            # Direct value match or numeric tolerance
            if p_v != f_v:
                return None

    return new_bindings
