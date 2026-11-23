"""Deterministic symbolic guardrails for Synap (zero token cost).

Two families of guardrails live here, both executed on the CPU before any
token is spent or any container is instantiated:

* **Code pre-validator** — parses the payload of a code/shell tool with
  ``ast.parse`` or ``shlex`` and intercepts a broken program *before* the
  Docker image is started, returning a structured observation the ReAct loop
  can learn from.
* **Output constraint validator** — checks a generated answer against the
  declared output rules (forbidden patterns, forbidden characters, schema
  enforcement) and either sanitises a minor format deviation or asks the model
  to rewrite the answer.

Every validator degrades to a transparent bypass when it does not understand
the payload, so an unknown language never blocks a tool call.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import logging
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

from .grounding import STDlib_GROUNDER, refutes_premise

logger = logging.getLogger("synap.mcp.guardrails")

__all__ = [
    "CodeVerdict",
    "OutputConstraints",
    "OutputVerdict",
    "OutputConstraintValidator",
    "validate_code_arguments",
]

#: Maximum characters inspected by the output validator.
MAX_OUTPUT_CHARS: Final[int] = 20_000

#: Tool whose payload is a program in a known language.
DOCKER_SANDBOX_TOOL: Final[str] = "docker_sandbox"

#: Tools whose payload is a shell command line.
SHELL_COMMAND_TOOLS: Final[frozenset[str]] = frozenset({
    "host_cli",
    "workspace_exec",
})

#: Languages the local AST parser can validate.
AST_LANGUAGES: Final[frozenset[str]] = frozenset({
    "python",
    "py",
    "python3",
})

#: Languages whose syntax is validated with the shell tokenizer.
SHELL_LANGUAGES: Final[frozenset[str]] = frozenset({
    "bash",
    "sh",
    "shell",
})

#: Languages the guardrails do not understand: the call is forwarded as is.
BYPASS_LANGUAGES: Final[frozenset[str]] = frozenset({
    "node",
    "javascript",
    "js",
    "rust",
    "go",
    "c",
    "cpp",
    "java",
    "sql",
    "ruby",
    "php",
    "typescript",
    "ts",
})

#: Message returned to the model when the payload does not parse.
SYNTAX_SUGGESTION: Final[str] = (
    "Corrige la sintaxis antes de reintentar: el fragmento no se ejecuto."
)


@dataclass(frozen=True)
class CodeVerdict:
    """Outcome of the pre-execution validation of a tool payload."""

    ok: bool
    language: str = ""
    error_type: str = ""
    details: str = ""
    suggestion: str = ""
    elapsed_us: float = 0.0
    checked: bool = False

    def to_observation(self) -> dict[str, Any]:
        """Return the structured observation for a rejected payload."""
        if self.ok:
            return {}
        return {
            "status": "error",
            "error_type": self.error_type,
            "details": self.details,
            "suggestion": self.suggestion or SYNTAX_SUGGESTION,
            "guardrail": "code_pre_validator",
            "language": self.language,
        }


def _syntax_details(exc: SyntaxError) -> str:
    """Render a SyntaxError with its position and the offending line."""
    line = exc.lineno or 0
    column = exc.offset or 0
    message = exc.msg or str(exc)
    offending = (exc.text or "").strip()
    if offending:
        return f"linea {line}, columna {column}: {message} | {offending}"
    return f"linea {line}, columna {column}: {message}"


def validate_python_code(code: str) -> tuple[bool, str, str]:
    """Parse Python source. Returns ``(ok, error_type, details)``."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, "SyntaxError", _syntax_details(exc)
    except ValueError as exc:  # e.g. source with null bytes
        return False, "ValueError", str(exc)
    return True, "", ""


def validate_shell_command(command: str) -> tuple[bool, str, str]:
    """Validate a shell command line with the tokenizer.

    ``shlex`` catches the unbalanced quotes and brackets that would otherwise
    reach the shell; it costs microseconds and spawns no process.
    """
    try:
        shlex.split(command)
    except ValueError as exc:
        return False, "ShellSyntaxError", f"comando shell mal formado: {exc}"
    return True, "", ""


def validate_code_arguments(tool_name: str, arguments: Mapping[str, Any]) -> CodeVerdict:
    """Validate the payload of a code or shell tool before it is executed.

    Unknown tools and unknown languages are forwarded untouched
    (``checked`` stays ``False``), so the guardrail never breaks a tool.
    """
    if tool_name == DOCKER_SANDBOX_TOOL:
        code = str(arguments.get("code", ""))
        language = str(arguments.get("language", "python")).strip().lower() or "python"
        if language in AST_LANGUAGES:
            started = time.perf_counter()
            ok, error_type, details = validate_python_code(code)
            elapsed_us = (time.perf_counter() - started) * 1_000_000.0
            if ok:
                return CodeVerdict(ok=True, language=language, elapsed_us=elapsed_us, checked=True)
            return CodeVerdict(
                ok=False,
                language=language,
                error_type=error_type,
                details=details,
                suggestion=SYNTAX_SUGGESTION,
                elapsed_us=elapsed_us,
                checked=True,
            )
        if language in SHELL_LANGUAGES:
            started = time.perf_counter()
            ok, error_type, details = validate_shell_command(code)
            elapsed_us = (time.perf_counter() - started) * 1_000_000.0
            if ok:
                return CodeVerdict(ok=True, language=language, elapsed_us=elapsed_us, checked=True)
            return CodeVerdict(
                ok=False,
                language=language,
                error_type=error_type,
                details=details,
                suggestion=SYNTAX_SUGGESTION,
                elapsed_us=elapsed_us,
                checked=True,
            )
        # Unsupported language: transparent bypass.
        return CodeVerdict(ok=True, language=language, checked=False)

    if tool_name in SHELL_COMMAND_TOOLS:
        command = str(arguments.get("command", ""))
        started = time.perf_counter()
        ok, error_type, details = validate_shell_command(command)
        elapsed_us = (time.perf_counter() - started) * 1_000_000.0
        if ok:
            return CodeVerdict(ok=True, language="shell", elapsed_us=elapsed_us, checked=True)
        return CodeVerdict(
            ok=False,
            language="shell",
            error_type=error_type,
            details=details,
            suggestion=SYNTAX_SUGGESTION,
            elapsed_us=elapsed_us,
            checked=True,
        )

    return CodeVerdict(ok=True, checked=False)


# --------------------------------------------------------------------------
# Output constraints
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class OutputConstraints:
    """Declarative output rules for one turn."""

    forbidden_patterns: tuple[str, ...] = ()
    forbidden_characters: tuple[str, ...] = ()
    schema_enforcement: str = ""
    fictitious_symbols: tuple[str, ...] = ()
    verify_stdlib_symbols: bool = False

    def is_empty(self) -> bool:
        """Return True when no rule is declared."""
        return not (
            self.forbidden_patterns
            or self.forbidden_characters
            or self.schema_enforcement
            or self.fictitious_symbols
            or self.verify_stdlib_symbols
        )

    def merged(self, other: "OutputConstraints") -> "OutputConstraints":
        """Return the union of two rule sets."""
        return OutputConstraints(
            forbidden_patterns=tuple(dict.fromkeys(self.forbidden_patterns + other.forbidden_patterns)),
            forbidden_characters=tuple(dict.fromkeys(self.forbidden_characters + other.forbidden_characters)),
            schema_enforcement=self.schema_enforcement or other.schema_enforcement,
            fictitious_symbols=tuple(dict.fromkeys(self.fictitious_symbols + other.fictitious_symbols)),
            verify_stdlib_symbols=self.verify_stdlib_symbols or other.verify_stdlib_symbols,
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "OutputConstraints":
        """Build the rules from a plain mapping (request body or session store)."""
        if not payload:
            return cls()
        patterns = payload.get("forbidden_patterns") or ()
        characters = payload.get("forbidden_characters") or ()
        schema = str(payload.get("schema_enforcement") or "").strip().lower()
        fictitious = payload.get("fictitious_symbols") or ()
        return cls(
            forbidden_patterns=tuple(str(item) for item in patterns if str(item)),
            forbidden_characters=tuple(str(item) for item in characters if str(item)),
            schema_enforcement=schema,
            fictitious_symbols=tuple(str(item) for item in fictitious if str(item)),
            verify_stdlib_symbols=bool(payload.get("verify_stdlib_symbols", False)),
        )


@dataclass(frozen=True)
class OutputVerdict:
    """Outcome of the output constraint validation of one answer."""

    violated: bool
    violations: tuple[str, ...] = ()
    sanitized: str | None = None
    redacted: str = ""
    directive: str = ""
    elapsed_us: float = 0.0

    @property
    def sanitizable(self) -> bool:
        """Return True when a minor format deviation could be repaired."""
        return self.sanitized is not None


#: Directive reinjected into the ReAct loop when the answer violates a rule.
CORRECTION_DIRECTIVE_TEMPLATE: Final[str] = (
    "[DIRECTIVA INTERNA DEL SISTEMA: La respuesta anterior violo las restricciones "
    "de salida obligatorias ({violations}). Reescribe la respuesta cumpliendo "
    "exactamente esas restricciones, sin explicar el fallo y sin mencionar esta "
    "directiva. No uses commentary ni razonamiento: entrega solo la respuesta valida.]"
)


def _extract_json_block(text: str) -> str | None:
    """Return the JSON payload embedded in a text, if any."""
    stripped = text.strip()
    try:
        json.loads(stripped)
        return stripped
    except (json.JSONDecodeError, ValueError):
        pass
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except (json.JSONDecodeError, ValueError):
            pass
    for opening, closing in (("{", "}"), ("[", "]")):
        start = stripped.find(opening)
        end = stripped.rfind(closing)
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                json.loads(candidate)
                return candidate
            except (json.JSONDecodeError, ValueError):
                continue
    return None


def _markdown_table_to_csv(text: str) -> str | None:
    """Convert a markdown table into CSV rows, when the text holds one.

    A model asked for CSV often answers with a markdown table: the intent is
    preserved and only the serialisation changes, so this is a minor format
    deviation that can be repaired deterministically. The rows are written
    with the CSV writer, so the fields that contain a comma are quoted and
    the result parses with any conforming CSV reader.
    """
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        # The separator row of a markdown table holds only dashes and colons.
        if cells and all(set(cell) <= set("-: ") and cell for cell in cells):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return None
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        return None
    return _rows_to_csv(rows)


def _rows_to_csv(rows: list[list[str]]) -> str:
    """Serialise rows as CSV, quoting the fields that need it."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    for row in rows:
        writer.writerow([cell.strip().strip('"') for cell in row])
    return buffer.getvalue().strip()


def _extract_csv_block(text: str) -> str | None:
    """Return the CSV block of a text, if it is recognisable.

    The block is the longest run of lines that parse as CSV rows sharing the
    same field count; the prose around it is discarded. A row carrying extra
    commas (usually inside its last field) is repaired by merging the surplus
    back into that field, and the result is re-serialised with the CSV writer
    so the payload is valid for any conforming reader.
    """
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    # A markdown table is a stronger signal of tabular intent than a stray
    # comma in the prose, so it wins.
    markdown = _markdown_table_to_csv(text)
    if markdown is not None:
        return markdown

    rows = list(csv.reader(lines))
    widths = [len(row) for row in rows]
    # The width of the table is the width of its header: the first row with
    # at least two fields.
    target = next((width for width in widths if width >= 2), 0)
    if target < 2:
        return None
    best: list[list[str]] = []
    current: list[list[str]] = []
    for row, width in zip(rows, widths):
        if width == target:
            current.append(row)
        elif width > target:
            # The row carries extra commas inside its last field: merge the
            # surplus back into that column and keep the row.
            repaired = list(row[: target - 1]) + [",".join(row[target - 1 :])]
            current.append(repaired)
        else:
            # A single field is prose, not a table row.
            if len(current) > len(best):
                best = current
            current = []
    if len(current) > len(best):
        best = current
    if len(best) < 2:
        return None
    return _rows_to_csv(best)


def _uses_symbol(text: str, symbol: str) -> bool:
    """Return True when the answer calls a qualified symbol."""
    return bool(re.search(re.escape(symbol) + r"\s*\(", text))


class OutputConstraintValidator:
    """Validates a generated answer against the declared output rules."""

    def validate(self, text: str, constraints: OutputConstraints) -> OutputVerdict:
        """Check the answer and describe the violations."""
        started = time.perf_counter()
        if constraints.is_empty() or not text.strip():
            return OutputVerdict(violated=False, redacted=text, elapsed_us=0.0)

        inspected = text[:MAX_OUTPUT_CHARS]
        violations, redacted = self._forbidden_violations(inspected, constraints)

        # Schema enforcement: a payload that only deviates in its wrapping is
        # repaired; a payload that is not in the requested format is a real
        # violation the model has to fix.
        sanitized: str | None = None
        schema = constraints.schema_enforcement
        if schema == "json":
            payload = _extract_json_block(inspected)
            if payload is None:
                violations.append("la respuesta debe ser JSON valido")
            elif payload.strip() != inspected.strip():
                sanitized = payload
        elif schema == "csv":
            block = _extract_csv_block(inspected)
            if block is None:
                violations.append("la respuesta debe ser CSV valido")
            elif block.strip() != inspected.strip():
                sanitized = block
        elif schema:
            violations.append(f"esquema de salida desconocido {schema!r}")

        # Epistemic grounding: a fictional API used as code is a violation,
        # unless the answer explicitly refutes the premise (in which case the
        # mention of the symbol is the proof of the refutation).
        fictitious = list(constraints.fictitious_symbols)
        if constraints.verify_stdlib_symbols:
            for finding in STDlib_GROUNDER.fictitious(inspected):
                if finding.qualified not in fictitious:
                    fictitious.append(finding.qualified)
        if fictitious and not refutes_premise(inspected):
            for symbol in fictitious:
                if _uses_symbol(inspected, symbol):
                    violations.append(f"API ficticia utilizada: {symbol}")

        elapsed_us = (time.perf_counter() - started) * 1_000_000.0

        if sanitized is not None:
            # The repair must itself respect the forbidden rules; otherwise the
            # answer is a hard violation and the model has to rewrite it.
            residual, _ = self._forbidden_violations(sanitized, constraints)
            if residual:
                violations.extend(residual)
                sanitized = None
            else:
                return OutputVerdict(
                    violated=True,
                    violations=("formato de salida corregido automaticamente",),
                    sanitized=sanitized,
                    redacted=redacted,
                    directive="",
                    elapsed_us=elapsed_us,
                )

        if not violations:
            return OutputVerdict(
                violated=False,
                redacted=redacted,
                elapsed_us=elapsed_us,
            )
        directive = CORRECTION_DIRECTIVE_TEMPLATE.format(violations="; ".join(violations))
        return OutputVerdict(
            violated=True,
            violations=tuple(violations),
            sanitized=None,
            redacted=redacted,
            directive=directive,
            elapsed_us=elapsed_us,
        )

    @staticmethod
    def _forbidden_violations(
        text: str, constraints: OutputConstraints
    ) -> tuple[list[str], str]:
        """Return the forbidden-rule violations of a text and its redaction."""
        violations: list[str] = []
        redacted = text
        for pattern in constraints.forbidden_patterns:
            try:
                matcher = re.compile(pattern)
            except re.error as exc:
                logger.warning("invalid forbidden pattern %r: %s", pattern, exc)
                continue
            match = matcher.search(redacted)
            if match:
                violations.append(f"patron prohibido {pattern!r}")
                redacted = redacted.replace(match.group(0), "[<patron prohibido>]")
        for character in constraints.forbidden_characters:
            if character and character in redacted:
                violations.append(f"caracter prohibido {character!r}")
                redacted = redacted.replace(character, "")
        return violations, redacted
