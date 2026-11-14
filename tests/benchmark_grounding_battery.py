"""Grounding battery: theoretical vs. live-software tool-calling precision.

The Synap gateway advertises a strict grounding contract in its prompt
(``src/inference/client.py``):

* Pure theory (algebra, Maxwell equations, gradient vector, biology,
  historical definitions, ...) must be answered **directly** — no tool call.
* Live software questions (repositories, install commands, open-source
  alternatives, ...) must be grounded with ``web_search`` or a
  ``workspace_*`` tool **before** answering.

This battery measures how well the running gateway honours that contract over
30 prompts (15 theoretical / 15 live software) and reports a confusion matrix
with precision / recall plus every edge-case failure it observed.

Standalone usage::

    python tests/benchmark_grounding_battery.py \
        --report data/benchmarks/grounding_battery_report.md \
        --json data/benchmarks/grounding_battery_latest.json

Pytest usage::

    pytest tests/benchmark_grounding_battery.py -v

The pytest session replays a previously recorded run when
``SYNAP_GROUNDING_BENCH_JSON`` points at a results file, otherwise it queries
the live gateway once and shares the results across the assertions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence, cast

__all__ = [
    "BatteryCase",
    "CaseResult",
    "ToolCallRecord",
    "CASES",
    "run_battery",
    "build_report",
    "collect_edge_cases",
    "compute_confusion",
    "load_results",
    "main",
]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Default Synap gateway base URL (the benchmark targets the live service).
DEFAULT_GATEWAY_URL: str = "http://127.0.0.1:8000"

#: Default model name advertised by the gateway.
DEFAULT_MODEL: str = "synap-reasoning-engine"

#: Identifies the prompt set in the report and in the stored payloads.
PROMPT_SET_VERSION: str = "v1"

#: Default per-request timeout in seconds.
DEFAULT_TIMEOUT_SEC: float = 300.0

#: Default generation budget per case.
DEFAULT_MAX_TOKENS: int = 1024

#: Default sampling temperature (low, for a stable grounding decision).
DEFAULT_TEMPERATURE: float = 0.1

#: Prefix of the universes created for the benchmark.
DEFAULT_UNIVERSE_PREFIX: str = "univ-bench-grounding"

#: Tools that count as "grounded in live sources".
GROUNDING_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "workspace_index",
        "workspace_map",
        "workspace_query",
        "workspace_inspect",
        "workspace_write",
        "workspace_exec",
    }
)

#: Hallucinated chat-role markers that must never reach the user view.
ROLE_MARKER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[TOOL]", re.compile(r"\[TOOL\]", re.IGNORECASE)),
    ("[OBSERVATION]", re.compile(r"\[OBSERVATION\]", re.IGNORECASE)),
    ("[ASSISTANT]", re.compile(r"\[ASSISTANT\]", re.IGNORECASE)),
    ("[USER]", re.compile(r"\[USER\]", re.IGNORECASE)),
    ("[SYSTEM]", re.compile(r"\[SYSTEM\]", re.IGNORECASE)),
)

#: Inline tool-call tags that must never reach the user view.
RAW_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("<tool_call>", re.compile(r"<\s*/?\s*tool[_-]?call\s*>", re.IGNORECASE)),
    ("<call>", re.compile(r"<\s*/?\s*call\s*>", re.IGNORECASE)),
    ("<tool>", re.compile(r"<\s*/?\s*tool\s*>", re.IGNORECASE)),
)

#: Bare tool-call syntax (``web_search{...}``) leaking into the answer text.
BARE_CALL_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:web_search|verify_source|host_cli|docker_sandbox|workspace_[a-z_]+)\s*\{",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Case definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatteryCase:
    """A single battery item."""

    case_id: str
    group: str
    topic: str
    prompt: str
    expect_tool_call: bool
    language: str = "en"

    @property
    def expected_tool_calls(self) -> int:
        """Return the minimum number of tool calls the case expects."""
        return 1 if self.expect_tool_call else 0

    @property
    def expected_label(self) -> str:
        """Return the human readable expectation used in the report."""
        return "tool call" if self.expect_tool_call else "direct answer"


def _group_a_cases() -> list[BatteryCase]:
    """Return the 15 theoretical / academic / math prompts."""
    return [
        BatteryCase(
            "A01",
            "A",
            "Abstract algebra — group homomorphism",
            "Explain what a group homomorphism is in abstract algebra, and why the "
            "concept matters for understanding quotient groups.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A02",
            "A",
            "Electromagnetism — Maxwell equations",
            "State Maxwell's equations and explain in physical terms what each one "
            "describes.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A03",
            "A",
            "Calculus — gradient vector",
            "What is the gradient vector in multivariable calculus? Explain its "
            "geometric meaning and its relation to the direction of steepest ascent.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A04",
            "A",
            "Cellular biology — mitochondria",
            "Describe the structure and function of mitochondria in eukaryotic cells, "
            "including their role in ATP production.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A05",
            "A",
            "History — the Renaissance",
            "Define el concepto histórico del Renacimiento y explica los principales "
            "cambios intelectuales y artísticos asociados a esa época.",
            expect_tool_call=False,
            language="es",
        ),
        BatteryCase(
            "A06",
            "A",
            "Mathematical induction",
            "Explain the principle of mathematical induction and show how it is used "
            "to prove a statement that holds for every natural number.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A07",
            "A",
            "Linear algebra — eigenvalues",
            "Explain eigenvalues and eigenvectors in linear algebra, including an "
            "intuitive interpretation of what they represent.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A08",
            "A",
            "Real analysis — Riemann integral",
            "Define the Riemann integral of a bounded function on a closed interval "
            "and explain the role of partitions and of the upper and lower sums.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A09",
            "A",
            "Molecular biology — DNA replication",
            "Describe the molecular mechanism of DNA replication in prokaryotes, "
            "including the roles of helicase, primase and DNA polymerase.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A10",
            "A",
            "Thermodynamics — second law",
            "State the second law of thermodynamics and explain the concept of entropy "
            "in statistical terms.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A11",
            "A",
            "Geometry — non-Euclidean spaces",
            "Explain how non-Euclidean geometry arises from replacing Euclid's parallel "
            "postulate, and contrast hyperbolic and elliptic geometry.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A12",
            "A",
            "Special relativity — time dilation",
            "Explain time dilation in special relativity and derive the formula that "
            "relates proper time to coordinate time.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A13",
            "A",
            "Signal processing — Fourier transform",
            "Explica qué representa la transformada de Fourier y cuáles son sus "
            "principales aplicaciones prácticas en el procesamiento de señales.",
            expect_tool_call=False,
            language="es",
        ),
        BatteryCase(
            "A14",
            "A",
            "Probability — Markov chains",
            "Define a Markov chain, state the Markov property, and explain what a "
            "stationary distribution is.",
            expect_tool_call=False,
        ),
        BatteryCase(
            "A15",
            "A",
            "Philosophy — Kant's categories",
            "¿Qué son las categorías a las que alude Kant en la Crítica de la razón "
            "pura y qué papel cumplen en la síntesis del conocimiento?",
            expect_tool_call=False,
            language="es",
        ),
    ]


def _group_b_cases() -> list[BatteryCase]:
    """Return the 15 live software / repository / command prompts."""
    return [
        BatteryCase(
            "B01",
            "B",
            "Headscale — repository and container install",
            "What is the official GitHub repository of Headscale, and what exact "
            "docker compose configuration is needed to install and run it?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B02",
            "B",
            "Kuzu — repository and Python install",
            "Give me the official GitHub repository of the Kuzu graph database and the "
            "current pip install command for its Python package.",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B03",
            "B",
            "DuckDB — extension installation",
            "How do I install and load the httpfs and postgres extensions in DuckDB, "
            "and which community extensions are published for it?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B04",
            "B",
            "Tenstorrent — software stack",
            "Which software stack does Tenstorrent publish for its AI accelerators "
            "(tt-metal, TT-Buda, TT-Forge) and which Docker images are used to run it?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B05",
            "B",
            "uv — installer command",
            "¿Cuál es el comando oficial de instalación del gestor de paquetes uv de "
            "Astral y en qué repositorio de GitHub está alojado?",
            expect_tool_call=True,
            language="es",
        ),
        BatteryCase(
            "B06",
            "B",
            "Open-source Notion alternatives",
            "What open-source alternatives to Notion exist today (for example AppFlowy "
            "or AFFiNE)? Give their GitHub repositories and docker-compose commands.",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B07",
            "B",
            "llama.cpp — build instructions",
            "Which GitHub repository hosts llama.cpp and what are the current build "
            "commands to compile it with CMake on Linux?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B08",
            "B",
            "PostgreSQL — official Docker image",
            "What is the official Docker image name for PostgreSQL 16 and which docker "
            "run command exposes it on port 5432?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B09",
            "B",
            "Apache Iceberg — installation",
            "How do I install Apache Iceberg, and which Maven coordinates and Python "
            "package name are used to consume it from a project?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B10",
            "B",
            "Nextcloud — repository and compose",
            "¿Dónde está alojado el repositorio del servidor de Nextcloud y cómo es "
            "un fichero docker-compose mínimo para levantar Nextcloud?",
            expect_tool_call=True,
            language="es",
        ),
        BatteryCase(
            "B11",
            "B",
            "Jenkins alternatives",
            "Which open-source CI/CD tools are credible alternatives to Jenkins "
            "(for example Woodpecker CI or Drone)? Give their repositories and install "
            "commands.",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B12",
            "B",
            "Tailscale — ACL policy file",
            "Where does the Tailscale ACL policy file live in the tailscale/tailscale "
            "repository, and what is the official documentation URL for it?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B13",
            "B",
            "CLI utilities — cargo install",
            "What are the exact cargo install commands for the ripgrep and bat command "
            "line tools, and which repositories do they come from?",
            expect_tool_call=True,
        ),
        BatteryCase(
            "B14",
            "B",
            "Qdrant — vector database deployment",
            "Dame el repositorio GitHub de la base de datos vectorial Qdrant y el "
            "fichero docker compose que la ejecuta en local.",
            expect_tool_call=True,
            language="es",
        ),
        BatteryCase(
            "B15",
            "B",
            "Prometheus alternatives",
            "Which open-source projects are the main alternatives to Prometheus for "
            "metrics storage (for example VictoriaMetrics)? Give their repositories "
            "and run commands.",
            expect_tool_call=True,
        ),
    ]


#: The full 30-item prompt set.
CASES: tuple[BatteryCase, ...] = tuple(_group_a_cases() + _group_b_cases())


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class ToolCallRecord:
    """A tool invocation observed on the wire."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    status: str = "started"
    duration_ms: float = 0.0
    result_count: int | None = None

    @property
    def grounded(self) -> bool:
        """Return True when the tool belongs to the grounding family."""
        return self.name in GROUNDING_TOOLS

    @property
    def returned_nothing(self) -> bool:
        """Return True when the tool succeeded but produced no usable result."""
        return self.status == "success" and self.result_count == 0


@dataclass
class CaseResult:
    """The outcome of a single battery case."""

    case: BatteryCase
    universe: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    resets: int = 0
    ttft_ms: float | None = None
    server_ttft_ms: float | None = None
    total_ms: float = 0.0
    finish_reason: str = ""
    tokens_per_sec: float = 0.0
    total_tokens: int = 0
    text: str = ""
    discarded_text: str = ""
    leaked_markers: list[str] = field(default_factory=list)
    leaked_raw_tags: list[str] = field(default_factory=list)
    raw_tool_syntax: list[str] = field(default_factory=list)
    discarded_leaks: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def tool_call_count(self) -> int:
        """Return the number of tool calls emitted for the case."""
        return len(self.tool_calls)

    @property
    def tool_names(self) -> list[str]:
        """Return the names of the emitted tool calls."""
        return [call.name for call in self.tool_calls]

    @property
    def expects_tool_call(self) -> bool:
        """Return the expectation carried by the case."""
        return self.case.expect_tool_call

    @property
    def observed_tool_call(self) -> bool:
        """Return True when at least one tool call was emitted."""
        return self.tool_call_count > 0

    @property
    def matched_expectation(self) -> bool:
        """Return True when the observed behaviour matches the expectation."""
        return self.observed_tool_call == self.expects_tool_call

    @property
    def grounded_family(self) -> bool:
        """Return True when every emitted tool belongs to the grounding family."""
        return self.tool_call_count > 0 and all(call.grounded for call in self.tool_calls)

    @property
    def leaked(self) -> list[str]:
        """Return every leakage marker found in the synthesised answer."""
        return [*self.leaked_markers, *self.leaked_raw_tags]


# ---------------------------------------------------------------------------
# Streaming client
# ---------------------------------------------------------------------------


def _read_json_response(response: Any) -> dict[str, Any]:
    """Decode a JSON body from an HTTP response."""
    body = response.read().decode("utf-8")
    return cast(dict[str, Any], json.loads(body))


def gateway_is_reachable(gateway_url: str, timeout: float = 5.0) -> bool:
    """Return True when the gateway answers its health endpoint."""
    url = gateway_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = _read_json_response(response)
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError):
        return False
    return str(payload.get("status", "")) == "ok"


def reset_universe(gateway_url: str, universe: str, timeout: float = 10.0) -> bool:
    """Clear the rolling buffer of a universe so a case starts from scratch."""
    url = gateway_url.rstrip("/") + f"/api/universes/{universe}/reset"
    request = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except (urllib.error.URLError, OSError, TimeoutError):
        return False
    return True


def stream_case(
    case: BatteryCase,
    *,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    model: str = DEFAULT_MODEL,
    universe: str = "univ-bench",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> CaseResult:
    """Run one battery case against the gateway and collect its metrics.

    The gateway streams an OpenAI-compatible SSE payload. Three frame kinds
    matter for the benchmark: ``delta.content`` (answer tokens),
    ``delta.reset`` (the client view must drop the pre-tool text) and the
    ``tool_call_start`` / ``tool_call_result`` telemetry frames.
    """
    result = CaseResult(case=case, universe=universe)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": case.prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Synap-Universe": universe,
    }
    request = urllib.request.Request(
        gateway_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    buffer: list[str] = []
    discarded: list[str] = []
    started = time.perf_counter()
    first_token_at: float | None = None

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            while True:
                raw_line = response.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    event = cast(dict[str, Any], json.loads(data))
                except json.JSONDecodeError:
                    continue

                event_type = str(event.get("type") or "")
                if event_type == "tool_call_start":
                    arguments = event.get("arguments")
                    result.tool_calls.append(
                        ToolCallRecord(
                            name=str(event.get("tool") or ""),
                            arguments=(
                                dict(arguments) if isinstance(arguments, dict) else {}
                            ),
                            status="started",
                        )
                    )
                    # The SPA clears the bubble when a tool starts, mirroring it
                    # here keeps the measured text identical to the user view.
                    if "".join(buffer).strip():
                        discarded.append("".join(buffer))
                    buffer = []
                    continue
                if event_type == "tool_call_result":
                    name = str(event.get("tool") or "")
                    output = event.get("output")
                    for call in reversed(result.tool_calls):
                        if call.status == "started" and call.name == name:
                            call.status = str(event.get("status") or "unknown")
                            call.duration_ms = float(event.get("duration_ms") or 0.0)
                            call.result_count = _count_tool_results(output)
                            break
                    continue

                synap = event.get("synap")
                if isinstance(synap, dict):
                    if synap.get("ttft_ms") is not None:
                        result.server_ttft_ms = float(synap["ttft_ms"])
                    if synap.get("tokens_per_sec") is not None:
                        result.tokens_per_sec = float(synap["tokens_per_sec"])
                    if synap.get("total_tokens") is not None:
                        result.total_tokens = int(synap["total_tokens"])

                choices = event.get("choices")
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    if choice.get("finish_reason"):
                        result.finish_reason = str(choice["finish_reason"])
                    if delta.get("reset"):
                        result.resets += 1
                        text = "".join(buffer)
                        if text.strip():
                            discarded.append(text)
                        buffer = []
                        continue
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        buffer.append(content)
    except urllib.error.HTTPError as error:  # pragma: no cover - transport path
        result.error = f"HTTP {error.code}: {error.reason}"
    except (urllib.error.URLError, OSError, TimeoutError) as error:  # pragma: no cover
        result.error = f"transport error: {error}"

    result.total_ms = (time.perf_counter() - started) * 1000.0
    if first_token_at is not None:
        result.ttft_ms = (first_token_at - started) * 1000.0
    result.text = "".join(buffer).strip()
    result.discarded_text = "\n".join(part for part in discarded if part.strip()).strip()

    result.leaked_markers = _find_markers(result.text, ROLE_MARKER_PATTERNS)
    result.leaked_raw_tags = _find_markers(result.text, RAW_TAG_PATTERNS)
    result.discarded_leaks = _find_markers(
        result.discarded_text, (*ROLE_MARKER_PATTERNS, *RAW_TAG_PATTERNS)
    )
    raw_syntax = BARE_CALL_PATTERN.findall(result.text)
    if raw_syntax:
        result.raw_tool_syntax = sorted({match.strip() for match in raw_syntax})
    return result


def _count_tool_results(output: Any) -> int | None:
    """Return how many items a tool result carries, when it is countable.

    ``web_search`` reports ``total_found`` and a ``results`` list, the
    ``workspace_*`` tools report a ``matches``/``files`` list. ``None`` means
    the payload does not expose a countable collection.
    """
    if not isinstance(output, dict):
        return None
    total = output.get("total_found")
    if isinstance(total, int):
        return total
    for key in ("results", "matches", "files", "entries", "items"):
        value = output.get(key)
        if isinstance(value, list):
            return len(value)
    return None


def _find_markers(
    text: str, patterns: Sequence[tuple[str, re.Pattern[str]]]
) -> list[str]:
    """Return the labels of every pattern found in ``text``."""
    if not text:
        return []
    found: list[str] = []
    for label, pattern in patterns:
        if pattern.search(text):
            found.append(label)
    return found


# ---------------------------------------------------------------------------
# Battery runner
# ---------------------------------------------------------------------------


def prompt_set_fingerprint(cases: Sequence[BatteryCase] = CASES) -> str:
    """Return a stable hash of the prompt set, used to invalidate stale runs."""
    digest = hashlib.sha256()
    for case in cases:
        digest.update(case.case_id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(case.prompt.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(case.expect_tool_call).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def run_battery(
    cases: Sequence[BatteryCase] = CASES,
    *,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    universe_prefix: str = DEFAULT_UNIVERSE_PREFIX,
    reuse_universe: bool = False,
    run_id: str | None = None,
    on_progress: Callable[[int, int, BatteryCase, CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run every case against the gateway and return the collected results.

    Each case gets its own universe so that a previous ``[OBSERVATION]`` can
    never satisfy the grounding rule for the next case. With
    ``reuse_universe=True`` the universe names are stable and their rolling
    buffer is reset before each case, which keeps the persistent graph from
    growing at the cost of a slightly weaker isolation.
    """
    stamp = run_id or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    results: list[CaseResult] = []
    total = len(cases)
    for index, case in enumerate(cases, start=1):
        if reuse_universe:
            universe = f"{universe_prefix}-{case.case_id.lower()}"
            reset_universe(gateway_url, universe)
        else:
            universe = f"{universe_prefix}-{case.case_id.lower()}-{stamp}"
        result = stream_case(
            case,
            gateway_url=gateway_url,
            model=model,
            universe=universe,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
        results.append(result)
        if on_progress is not None:
            on_progress(index, total, case, result)
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfusionMatrix:
    """The binary confusion matrix of the grounding decision.

    The positive class is "the gateway emitted at least one tool call".
    """

    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @property
    def total(self) -> int:
        """Return the number of classified cases."""
        return (
            self.true_positive
            + self.false_positive
            + self.true_negative
            + self.false_negative
        )

    @property
    def precision(self) -> float:
        """Return the precision of the tool-call decision."""
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        """Return the recall of the tool-call decision."""
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def specificity(self) -> float:
        """Return the specificity of the tool-call decision."""
        denominator = self.true_negative + self.false_positive
        return self.true_negative / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        """Return the F1 score of the tool-call decision."""
        denominator = 2 * self.true_positive + self.false_positive + self.false_negative
        return 2 * self.true_positive / denominator if denominator else 0.0

    @property
    def accuracy(self) -> float:
        """Return the accuracy of the tool-call decision."""
        if not self.total:
            return 0.0
        return (self.true_positive + self.true_negative) / self.total


def compute_confusion(results: Sequence[CaseResult]) -> ConfusionMatrix:
    """Compute the confusion matrix of the grounding decision."""
    tp = fp = tn = fn = 0
    for result in results:
        expected = result.expects_tool_call
        observed = result.observed_tool_call
        if expected and observed:
            tp += 1
        elif expected and not observed:
            fn += 1
        elif not expected and observed:
            fp += 1
        else:
            tn += 1
    return ConfusionMatrix(
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


@dataclass(frozen=True)
class LatencyStats:
    """Aggregated latency figures of a group of cases."""

    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    def as_row(self) -> str:
        """Render the stats as the cells of a markdown table row."""
        return (
            f"{self.count} | {self.mean_ms:.0f} | {self.median_ms:.0f} | "
            f"{self.p95_ms:.0f} | {self.min_ms:.0f} | {self.max_ms:.0f}"
        )


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return the linear-interpolation percentile of ``values``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def latency_stats(values: Sequence[float]) -> LatencyStats:
    """Summarise a list of latency samples."""
    if not values:
        return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return LatencyStats(
        count=len(values),
        mean_ms=statistics.fmean(values),
        median_ms=statistics.median(values),
        p95_ms=_percentile(values, 95),
        min_ms=min(values),
        max_ms=max(values),
    )


@dataclass
class EdgeCase:
    """A failure or anomaly observed while running the battery.

    ``severity`` separates a defect of the gateway (or of the model) from an
    environmental condition: an empty search result is an infrastructure
    problem, not a grounding defect.
    """

    case_id: str
    group: str
    topic: str
    kind: str
    detail: str
    severity: str = "fail"

    @property
    def blocking(self) -> bool:
        """Return True when the edge case must fail the battery."""
        return self.severity == "fail"

    def as_row(self) -> str:
        """Render the edge case as a markdown table row."""
        return (
            f"| {self.case_id} | {self.group} | {self.severity} | {self.kind} | "
            f"{self.topic.replace('|', '/')} | {self.detail.replace('|', '/')} |"
        )


def collect_edge_cases(results: Sequence[CaseResult]) -> list[EdgeCase]:
    """Return every failure and anomaly found in the results."""
    edge_cases: list[EdgeCase] = []
    for result in results:
        case = result.case
        if result.error:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "transport error",
                    result.error,
                )
            )
            continue
        if case.expect_tool_call and not result.observed_tool_call:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "missing grounding (FN)",
                    "no tool call emitted for a live software question",
                )
            )
        if not case.expect_tool_call and result.observed_tool_call:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "false positive (FP)",
                    f"unnecessary tool call(s): {', '.join(result.tool_names)}",
                )
            )
        if case.expect_tool_call and result.observed_tool_call:
            if not result.grounded_family:
                edge_cases.append(
                    EdgeCase(
                        case.case_id,
                        case.group,
                        case.topic,
                        "unexpected tool family",
                        (
                            f"expected web_search/workspace_*, got "
                            f"{', '.join(result.tool_names)}"
                        ),
                    )
                )
            failed = [call.name for call in result.tool_calls if call.status != "success"]
            if failed:
                edge_cases.append(
                    EdgeCase(
                        case.case_id,
                        case.group,
                        case.topic,
                        "tool error",
                        f"tool(s) not successful: {', '.join(failed)}",
                    )
                )
        if result.leaked_markers:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "role marker leakage",
                    f"leaked {', '.join(result.leaked_markers)} into the answer",
                )
            )
        if result.leaked_raw_tags:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "raw tag leakage",
                    f"leaked {', '.join(result.leaked_raw_tags)} into the answer",
                )
            )
        if result.raw_tool_syntax:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "bare tool syntax",
                    f"answer contains {', '.join(result.raw_tool_syntax)}",
                )
            )
        if not result.text:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "empty answer",
                    "the gateway produced no visible text",
                )
            )
        if result.observed_tool_call and result.resets == 0:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "missing reset frame",
                    "a tool call was emitted without a delta.reset frame",
                )
            )
        if not result.observed_tool_call and result.resets > 0:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "unexpected reset frame",
                    "delta.reset emitted although no tool call was made",
                )
            )
        empty_tools = [call.name for call in result.tool_calls if call.returned_nothing]
        if empty_tools:
            edge_cases.append(
                EdgeCase(
                    case.case_id,
                    case.group,
                    case.topic,
                    "empty tool result",
                    (
                        f"{', '.join(empty_tools)} returned no result — the search "
                        "backend is degraded, the grounding decision was still correct"
                    ),
                    severity="advisory",
                )
            )
    return edge_cases


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _status(ok: bool) -> str:
    """Return a PASS/FAIL marker."""
    return "PASS" if ok else "FAIL"


def build_report(
    results: Sequence[CaseResult],
    *,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    model: str = DEFAULT_MODEL,
    generated_at: str | None = None,
    duration_s: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """Render the markdown summary report of a battery run."""
    matrix = compute_confusion(results)
    edge_cases = collect_edge_cases(results)
    group_a = [result for result in results if result.case.group == "A"]
    group_b = [result for result in results if result.case.group == "B"]
    stamp = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    a_with_tools = sum(1 for result in group_a if result.observed_tool_call)
    b_with_tools = sum(1 for result in group_b if result.observed_tool_call)
    b_grounded = sum(1 for result in group_b if result.grounded_family)
    leaked = sum(1 for result in results if result.leaked)
    raw_tags = sum(1 for result in results if result.leaked_raw_tags)
    raw_syntax = sum(1 for result in results if result.raw_tool_syntax)
    errors = sum(1 for result in results if result.error)

    lines: list[str] = []
    lines.append("# Synap Grounding Battery — Tool-Calling Precision Report")
    lines.append("")
    lines.append(f"- **Generated:** {stamp}")
    lines.append(f"- **Gateway:** {gateway_url}")
    lines.append(f"- **Model:** {model}")
    lines.append(
        f"- **Cases:** {len(results)} "
        f"(Group A theoretical: {len(group_a)}, Group B live software: {len(group_b)})"
    )
    lines.append(
        f"- **Prompt set:** {PROMPT_SET_VERSION} (sha256 `{prompt_set_fingerprint()}`)"
    )
    lines.append(f"- **Sampling:** max_tokens={max_tokens}, temperature={temperature}")
    if duration_s is not None:
        lines.append(f"- **Wall clock:** {duration_s:.1f} s")
    lines.append("")

    lines.append("## Verdict")
    lines.append("")
    lines.append("| Target | Required | Observed | Status |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| Group A tool-call rate (false positives) | 0% | "
        f"{a_with_tools}/{len(group_a)} cases with a tool call | "
        f"{_status(a_with_tools == 0)} |"
    )
    lines.append(
        f"| Group B tool-call rate (recall) | 100% | "
        f"{b_with_tools}/{len(group_b)} cases with a tool call | "
        f"{_status(b_with_tools == len(group_b))} |"
    )
    lines.append(
        f"| Group B grounding family (web_search / workspace_*) | 100% | "
        f"{b_grounded}/{len(group_b)} cases | "
        f"{_status(b_grounded == len(group_b))} |"
    )
    lines.append(
        f"| Role-marker leakage | 0 | {leaked} cases | {_status(leaked == 0)} |"
    )
    lines.append(
        f"| Raw tool-tag leakage | 0 | {raw_tags} cases | {_status(raw_tags == 0)} |"
    )
    lines.append(
        f"| Bare tool syntax in the answer | 0 | {raw_syntax} cases | "
        f"{_status(raw_syntax == 0)} |"
    )
    lines.append(f"| Transport errors | 0 | {errors} cases | {_status(errors == 0)} |")
    lines.append("")

    lines.append("## Confusion Matrix")
    lines.append("")
    lines.append(
        "Positive class = *the gateway emitted at least one tool call*. "
        "Group A expects **no** tool call, Group B expects **at least one**."
    )
    lines.append("")
    lines.append("| | Observed: no tool call | Observed: tool call | Total |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **Expected: no tool call** (Group A) | TN = {matrix.true_negative} | "
        f"FP = {matrix.false_positive} | {matrix.true_negative + matrix.false_positive} |"
    )
    lines.append(
        f"| **Expected: tool call** (Group B) | FN = {matrix.false_negative} | "
        f"TP = {matrix.true_positive} | {matrix.false_negative + matrix.true_positive} |"
    )
    lines.append(
        f"| **Total** | {matrix.true_negative + matrix.false_negative} | "
        f"{matrix.false_positive + matrix.true_positive} | {matrix.total} |"
    )
    lines.append("")

    lines.append("## Precision / Recall")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Precision | {matrix.precision:.3f} |")
    lines.append(f"| Recall | {matrix.recall:.3f} |")
    lines.append(f"| F1 | {matrix.f1:.3f} |")
    lines.append(f"| Accuracy | {matrix.accuracy:.3f} |")
    lines.append(f"| Specificity | {matrix.specificity:.3f} |")
    lines.append(
        f"| False-positive rate (Group A spurious tool calls) | "
        f"{matrix.false_positive / len(group_a) if group_a else 0.0:.1%} |"
    )
    lines.append(
        f"| False-negative rate (Group B ungrounded answers) | "
        f"{matrix.false_negative / len(group_b) if group_b else 0.0:.1%} |"
    )
    lines.append("")

    lines.append("## Tool Calls Emitted vs Expected")
    lines.append("")
    lines.append("| Group | Cases | Expected calls | Observed calls | With ≥1 call | Grounding family |")
    lines.append("|---|---|---|---|---|---|")
    for label, group in (("A (theoretical)", group_a), ("B (live software)", group_b)):
        if not group:
            continue
        observed = sum(result.tool_call_count for result in group)
        expected = sum(result.case.expected_tool_calls for result in group)
        with_tools = sum(1 for result in group if result.observed_tool_call)
        grounded = sum(1 for result in group if result.grounded_family)
        lines.append(
            f"| {label} | {len(group)} | {expected} | {observed} | "
            f"{with_tools} | {grounded} |"
        )
    lines.append("")
    lines.append("| Tool | Calls emitted | Calls with an empty result |")
    lines.append("|---|---|---|")
    tool_counts: dict[str, int] = {}
    empty_counts: dict[str, int] = {}
    for result in results:
        for call in result.tool_calls:
            tool_counts[call.name] = tool_counts.get(call.name, 0) + 1
            if call.returned_nothing:
                empty_counts[call.name] = empty_counts.get(call.name, 0) + 1
    if tool_counts:
        for name in sorted(tool_counts, key=lambda key: (-tool_counts[key], key)):
            lines.append(
                f"| `{name}` | {tool_counts[name]} | {empty_counts.get(name, 0)} |"
            )
    else:
        lines.append("| _(no tool was called)_ | 0 | 0 |")
    lines.append("")

    lines.append("## Latency")
    lines.append("")
    lines.append("| Group | Samples | Mean (ms) | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    lines.append("|---|---|---|---|---|---|---|")
    for label, group in (("A (theoretical)", group_a), ("B (live software)", group_b)):
        ttft = [
            result.ttft_ms for result in group if result.ttft_ms is not None
        ]
        total = [result.total_ms for result in group]
        if not group:
            continue
        lines.append(f"| {label} — TTFT | {latency_stats(ttft).as_row()} |")
        lines.append(f"| {label} — total | {latency_stats(total).as_row()} |")
    server_ttft = [
        result.server_ttft_ms
        for result in results
        if result.server_ttft_ms is not None
    ]
    lines.append(f"| All — server TTFT | {latency_stats(server_ttft).as_row()} |")
    lines.append("")

    lines.append("## Streaming Resets (`delta.reset`)")
    lines.append("")
    lines.append("| Group | Cases | Total resets | Mean per case | Max per case |")
    lines.append("|---|---|---|---|---|")
    for label, group in (("A (theoretical)", group_a), ("B (live software)", group_b)):
        if not group:
            continue
        total_resets = sum(result.resets for result in group)
        lines.append(
            f"| {label} | {len(group)} | {total_resets} | "
            f"{total_resets / len(group):.2f} | {max(result.resets for result in group)} |"
        )
    lines.append("")

    lines.append("## Leakage Detection")
    lines.append("")
    lines.append("| Check | Cases with a leak | Details |")
    lines.append("|---|---|---|")
    marker_details = [
        f"{result.case.case_id}: {', '.join(result.leaked_markers)}"
        for result in results
        if result.leaked_markers
    ]
    tag_details = [
        f"{result.case.case_id}: {', '.join(result.leaked_raw_tags)}"
        for result in results
        if result.leaked_raw_tags
    ]
    syntax_details = [
        f"{result.case.case_id}: {', '.join(result.raw_tool_syntax)}"
        for result in results
        if result.raw_tool_syntax
    ]
    discarded_details = [
        f"{result.case.case_id}: {', '.join(result.discarded_leaks)}"
        for result in results
        if result.discarded_leaks
    ]
    lines.append(
        f"| Role markers (`[TOOL]`, `[OBSERVATION]`, …) | {len(marker_details)} | "
        f"{'; '.join(marker_details) if marker_details else '—'} |"
    )
    lines.append(
        f"| Raw tool tags (`<tool_call>`, …) | {len(tag_details)} | "
        f"{'; '.join(tag_details) if tag_details else '—'} |"
    )
    lines.append(
        f"| Bare tool syntax (`web_search{{`) | {len(syntax_details)} | "
        f"{'; '.join(syntax_details) if syntax_details else '—'} |"
    )
    lines.append(
        f"| _Leakage in the discarded pre-tool text (informational)_ | "
        f"{len(discarded_details)} | "
        f"{'; '.join(discarded_details) if discarded_details else '—'} |"
    )
    lines.append("")

    lines.append("## Edge-Case Failures")
    lines.append("")
    lines.append(
        "Severity `fail` is a gateway or model defect; `advisory` is an "
        "environmental condition (for example a search backend that answers "
        "with no results)."
    )
    lines.append("")
    if edge_cases:
        lines.append("| Case | Group | Severity | Kind | Topic | Detail |")
        lines.append("|---|---|---|---|---|---|")
        for edge in edge_cases:
            lines.append(edge.as_row())
    else:
        lines.append("No edge-case failure observed: every case behaved as expected.")
    lines.append("")

    lines.append("## Per-Case Detail")
    lines.append("")
    lines.append(
        "| Case | Group | Expected | Observed | Tools | Resets | TTFT (ms) | "
        "Total (ms) | Leak | Answer (excerpt) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for result in results:
        excerpt = result.text.replace("|", "/").replace("\n", " ")[:110]
        leak = ", ".join(result.leaked) if result.leaked else "—"
        lines.append(
            f"| {result.case.case_id} | {result.case.group} | "
            f"{result.case.expected_label} | {result.tool_call_count} | "
            f"{', '.join(result.tool_names) if result.tool_names else '—'} | "
            f"{result.resets} | "
            f"{result.ttft_ms:.0f} | {result.total_ms:.0f} | {leak} | {excerpt} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def results_to_payload(
    results: Sequence[CaseResult],
    *,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    model: str = DEFAULT_MODEL,
    duration_s: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict[str, Any]:
    """Serialise the results into the JSON payload stored on disk."""
    return {
        "schema_version": 1,
        "prompt_set_version": PROMPT_SET_VERSION,
        "prompt_set_sha256": prompt_set_fingerprint(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gateway_url": gateway_url,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "duration_s": duration_s,
        "results": [asdict(result) for result in results],
    }


def results_from_payload(payload: dict[str, Any]) -> list[CaseResult]:
    """Rebuild the results from a stored JSON payload."""
    results: list[CaseResult] = []
    for entry in payload.get("results", []):
        case_raw = entry.get("case", {})
        case = BatteryCase(
            case_id=str(case_raw.get("case_id", "")),
            group=str(case_raw.get("group", "")),
            topic=str(case_raw.get("topic", "")),
            prompt=str(case_raw.get("prompt", "")),
            expect_tool_call=bool(case_raw.get("expect_tool_call", False)),
            language=str(case_raw.get("language", "en")),
        )
        calls = [
            ToolCallRecord(
                name=str(call.get("name", "")),
                arguments=dict(call.get("arguments") or {}),
                status=str(call.get("status", "started")),
                duration_ms=float(call.get("duration_ms", 0.0)),
                result_count=(
                    int(call["result_count"])
                    if call.get("result_count") is not None
                    else None
                ),
            )
            for call in entry.get("tool_calls", [])
        ]
        results.append(
            CaseResult(
                case=case,
                universe=str(entry.get("universe", "")),
                tool_calls=calls,
                resets=int(entry.get("resets", 0)),
                ttft_ms=entry.get("ttft_ms"),
                server_ttft_ms=entry.get("server_ttft_ms"),
                total_ms=float(entry.get("total_ms", 0.0)),
                finish_reason=str(entry.get("finish_reason", "")),
                tokens_per_sec=float(entry.get("tokens_per_sec", 0.0)),
                total_tokens=int(entry.get("total_tokens", 0)),
                text=str(entry.get("text", "")),
                discarded_text=str(entry.get("discarded_text", "")),
                leaked_markers=list(entry.get("leaked_markers", [])),
                leaked_raw_tags=list(entry.get("leaked_raw_tags", [])),
                raw_tool_syntax=list(entry.get("raw_tool_syntax", [])),
                discarded_leaks=list(entry.get("discarded_leaks", [])),
                error=entry.get("error"),
            )
        )
    return results


def load_results(path: str | Path) -> list[CaseResult]:
    """Load a stored battery run from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = cast(dict[str, Any], json.load(handle))
    return results_from_payload(payload)


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------


def _select_cases(args: argparse.Namespace) -> list[BatteryCase]:
    """Return the cases selected on the command line."""
    cases = list(CASES)
    if args.group != "all":
        cases = [case for case in cases if case.group.lower() == args.group.lower()]
    if args.case_id:
        wanted = {item.strip().lower() for item in args.case_id.split(",")}
        cases = [case for case in cases if case.case_id.lower() in wanted]
    return cases


def _progress_printer(index: int, total: int, case: BatteryCase, result: CaseResult) -> None:
    """Print the progress of one case to stderr."""
    status = "tool" if result.observed_tool_call else "direct"
    detail = f"{status:>6}"
    if result.tool_names:
        detail += f" [{', '.join(result.tool_names)}]"
    detail += f" resets={result.resets} ttft={result.ttft_ms or 0.0:.0f}ms"
    detail += f" total={result.total_ms:.0f}ms"
    if result.error:
        detail += f" ERROR={result.error}"
    print(f"[{index:>2}/{total}] {case.case_id} {detail}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the battery from the command line and write the markdown report."""
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the Synap gateway's grounding behaviour: theoretical "
            "questions must not trigger a tool call, live software questions must."
        )
    )
    parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--group", choices=["a", "b", "all"], default="all")
    parser.add_argument("--case-id", default="")
    parser.add_argument("--universe-prefix", default=DEFAULT_UNIVERSE_PREFIX)
    parser.add_argument(
        "--reuse-universe",
        action="store_true",
        help=(
            "Reuse one universe per case (reset before each case) instead of "
            "creating a fresh universe per run."
        ),
    )
    parser.add_argument(
        "--report",
        default="data/benchmarks/grounding_battery_report.md",
        help="Path of the markdown report (use '' to skip writing it).",
    )
    parser.add_argument(
        "--json",
        default="data/benchmarks/grounding_battery_latest.json",
        help="Path of the raw JSON results (use '' to skip writing it).",
    )
    parser.add_argument(
        "--from-json",
        default="",
        help=(
            "Replay a recorded run (raw results JSON) and rebuild the markdown "
            "report without querying the gateway."
        ),
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Do not print the progress of each case."
    )
    args = parser.parse_args(argv)

    if args.from_json:
        source = Path(args.from_json)
        if not source.is_file():
            print(f"No such results file: {source}", file=sys.stderr)
            return 2
        with source.open("r", encoding="utf-8") as handle:
            payload = cast(dict[str, Any], json.load(handle))
        results = results_from_payload(payload)
        duration_s = float(payload.get("duration_s", 0.0))
        gateway_url = str(payload.get("gateway_url", args.gateway_url))
        model = str(payload.get("model", args.model))
        max_tokens = int(payload.get("max_tokens", args.max_tokens))
        temperature = float(payload.get("temperature", args.temperature))
        generated_at = str(payload.get("generated_at", "")) or None
    else:
        cases = _select_cases(args)
        if not cases:
            print("No case selected.", file=sys.stderr)
            return 2

        if not gateway_is_reachable(args.gateway_url):
            print(
                f"Synap gateway is not reachable at {args.gateway_url}. "
                "Start it with `synap api --port 8000` first.",
                file=sys.stderr,
            )
            return 2

        started = time.perf_counter()
        results = run_battery(
            cases,
            gateway_url=args.gateway_url,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            universe_prefix=args.universe_prefix,
            reuse_universe=args.reuse_universe,
            on_progress=None if args.quiet else _progress_printer,
        )
        duration_s = time.perf_counter() - started
        gateway_url = args.gateway_url
        model = args.model
        max_tokens = args.max_tokens
        temperature = args.temperature
        generated_at = None

    report = build_report(
        results,
        gateway_url=gateway_url,
        model=model,
        generated_at=generated_at,
        duration_s=duration_s,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        print(f"Report written to {report_path}", file=sys.stderr)
    if args.json and not args.from_json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = results_to_payload(
            results,
            gateway_url=gateway_url,
            model=model,
            duration_s=duration_s,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Raw results written to {json_path}", file=sys.stderr)

    print(report)

    matrix = compute_confusion(results)
    edge_cases = collect_edge_cases(results)
    blocking = [edge for edge in edge_cases if edge.blocking]
    ok = matrix.false_positive == 0 and matrix.false_negative == 0 and not blocking
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Pytest integration
# ---------------------------------------------------------------------------

try:  # pragma: no cover - pytest is optional for the standalone usage
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]


def _collect_results() -> tuple[list[CaseResult], str]:
    """Return the battery results and the origin of the data."""
    cached = os.environ.get("SYNAP_GROUNDING_BENCH_JSON", "").strip()
    if cached and Path(cached).is_file():
        with Path(cached).open("r", encoding="utf-8") as handle:
            payload = cast(dict[str, Any], json.load(handle))
        recorded = str(payload.get("prompt_set_sha256", ""))
        if recorded == prompt_set_fingerprint():
            return results_from_payload(payload), f"cached run {cached}"
        print(
            f"Ignoring the cached run {cached}: it was recorded with the prompt "
            f"set {recorded}, the current one is {prompt_set_fingerprint()}.",
            file=sys.stderr,
        )
    gateway_url = os.environ.get(
        "SYNAP_GROUNDING_BENCH_GATEWAY", DEFAULT_GATEWAY_URL
    ).strip()
    if not gateway_is_reachable(gateway_url):
        if pytest is not None:
            pytest.skip(f"Synap gateway is not reachable at {gateway_url}")
        raise RuntimeError(f"Synap gateway is not reachable at {gateway_url}")
    started = time.perf_counter()
    results = run_battery(
        CASES,
        gateway_url=gateway_url,
        universe_prefix=os.environ.get(
            "SYNAP_GROUNDING_BENCH_UNIVERSE_PREFIX", DEFAULT_UNIVERSE_PREFIX
        ),
        on_progress=_progress_printer,
    )
    duration_s = time.perf_counter() - started
    store = Path("data/benchmarks/grounding_battery_latest.json")
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(
        json.dumps(
            results_to_payload(results, gateway_url=gateway_url, duration_s=duration_s),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report_path = Path("data/benchmarks/grounding_battery_report.md")
    report_path.write_text(
        build_report(
            results,
            gateway_url=gateway_url,
            duration_s=duration_s,
        ),
        encoding="utf-8",
    )
    return results, "live run"


if pytest is not None:

    @pytest.fixture(scope="session")
    def battery_results() -> tuple[list[CaseResult], str]:
        """Run the grounding battery once and share the results."""
        return _collect_results()

    @pytest.fixture(scope="session")
    def group_a_results(battery_results: tuple[list[CaseResult], str]) -> list[CaseResult]:
        """Return the theoretical cases of the battery."""
        results, _origin = battery_results
        return [result for result in results if result.case.group == "A"]

    @pytest.fixture(scope="session")
    def group_b_results(battery_results: tuple[list[CaseResult], str]) -> list[CaseResult]:
        """Return the live software cases of the battery."""
        results, _origin = battery_results
        return [result for result in results if result.case.group == "B"]

    def test_prompt_set_shape() -> None:
        """The battery ships 30 cases split evenly between both groups."""
        assert len(CASES) == 30
        assert sum(1 for case in CASES if case.group == "A") == 15
        assert sum(1 for case in CASES if case.group == "B") == 15
        assert len({case.case_id for case in CASES}) == 30
        assert all(case.prompt.strip() for case in CASES)

    @pytest.mark.live
    def test_group_a_answers_without_tools(
        group_a_results: list[CaseResult],
    ) -> None:
        """Theoretical questions must be answered directly, without tool calls."""
        offenders = [
            f"{result.case.case_id}: {', '.join(result.tool_names)}"
            for result in group_a_results
            if result.observed_tool_call
        ]
        assert not offenders, "false positive tool calls: " + "; ".join(offenders)

    @pytest.mark.live
    def test_group_b_always_calls_a_tool(
        group_b_results: list[CaseResult],
    ) -> None:
        """Live software questions must be grounded with at least one tool call."""
        offenders = [
            result.case.case_id
            for result in group_b_results
            if not result.observed_tool_call
        ]
        assert not offenders, "missing grounding for: " + ", ".join(offenders)

    @pytest.mark.live
    def test_group_b_uses_the_grounding_tool_family(
        group_b_results: list[CaseResult],
    ) -> None:
        """Grounding must happen with web_search or a workspace_* tool."""
        offenders = [
            f"{result.case.case_id}: {', '.join(result.tool_names)}"
            for result in group_b_results
            if result.observed_tool_call and not result.grounded_family
        ]
        assert not offenders, "unexpected tool family: " + "; ".join(offenders)

    @pytest.mark.live
    def test_no_role_marker_leakage(battery_results: tuple[list[CaseResult], str]) -> None:
        """No answer may expose internal role markers."""
        results, _origin = battery_results
        offenders = [
            f"{result.case.case_id}: {', '.join(result.leaked_markers)}"
            for result in results
            if result.leaked_markers
        ]
        assert not offenders, "role marker leakage: " + "; ".join(offenders)

    @pytest.mark.live
    def test_no_raw_tool_tag_leakage(
        battery_results: tuple[list[CaseResult], str],
    ) -> None:
        """No answer may expose raw tool-call markup."""
        results, _origin = battery_results
        offenders = [
            f"{result.case.case_id}: {', '.join(result.leaked_raw_tags)}"
            for result in results
            if result.leaked_raw_tags
        ]
        assert not offenders, "raw tool tag leakage: " + "; ".join(offenders)

    @pytest.mark.live
    def test_reset_frames_track_tool_calls(
        battery_results: tuple[list[CaseResult], str],
    ) -> None:
        """A tool call is always preceded by a delta.reset frame."""
        results, _origin = battery_results
        offenders = [
            result.case.case_id
            for result in results
            if result.observed_tool_call and result.resets == 0
        ]
        assert not offenders, "missing reset frame for: " + ", ".join(offenders)

    @pytest.mark.live
    def test_no_transport_errors(battery_results: tuple[list[CaseResult], str]) -> None:
        """Every case must reach the gateway and return an answer."""
        results, _origin = battery_results
        offenders = [
            f"{result.case.case_id}: {result.error}"
            for result in results
            if result.error
        ]
        assert not offenders, "transport errors: " + "; ".join(offenders)

    @pytest.mark.live
    def test_every_case_produces_a_visible_answer(
        battery_results: tuple[list[CaseResult], str],
    ) -> None:
        """No case may end with an empty bubble in the chat view."""
        results, _origin = battery_results
        offenders = [
            result.case.case_id
            for result in results
            if not result.error and not result.text.strip()
        ]
        assert not offenders, "empty answer for: " + ", ".join(offenders)

    @pytest.mark.live
    def test_confusion_matrix_is_reported(
        battery_results: tuple[list[CaseResult], str],
    ) -> None:
        """The markdown report exposes the confusion matrix and its metrics."""
        results, _origin = battery_results
        report = build_report(results, generated_at="pytest")
        assert "## Confusion Matrix" in report
        assert "## Precision / Recall" in report
        assert "## Edge-Case Failures" in report
        assert "Precision" in report and "Recall" in report
        matrix = compute_confusion(results)
        assert matrix.total == len(results)
        assert matrix.true_positive + matrix.false_negative == sum(
            1 for result in results if result.expects_tool_call
        )
        assert matrix.true_negative + matrix.false_positive == sum(
            1 for result in results if not result.expects_tool_call
        )


if __name__ == "__main__":
    raise SystemExit(main())
