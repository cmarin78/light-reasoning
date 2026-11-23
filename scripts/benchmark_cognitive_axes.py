#!/usr/bin/env python3
"""Synap cognitive benchmark: 8 axes against the live gateway.

Drives the gateway on http://127.0.0.1:8000 with programmatic checkers for
every axis, capturing per-request telemetry (TTFT, tok/s, tool events) and
VRAM sampling. The result is a 0-100 score per axis plus a weighted total.

Usage:
    python3 scripts/benchmark_cognitive_axes.py --out data/synap_eval_qwen14b.json \\
        --label qwen14b --universe-prefix bench-qwen14b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Final

GATEWAY: Final[str] = "http://127.0.0.1:8000"
ENGINE_URL: Final[str] = "http://127.0.0.1:8081"


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------
@dataclass
class Reply:
    """One gateway answer with its telemetry."""

    content: str
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    ttft_ms: float = 0.0
    tokens_per_sec: float = 0.0
    total_tokens: int = 0
    finish_reason: str = ""
    elapsed_ms: float = 0.0
    status: int = 200
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON serialisable view of the telemetry."""
        return {
            "ttft_ms": self.ttft_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "status": self.status,
            "tools_invoked": self.tool_names,
            "warnings": self.warnings,
        }

    @property
    def tool_names(self) -> list[str]:
        """Names of the tools the model invoked."""
        return [str(event.get("tool", "")) for event in self.tool_events]


def chat(
    messages: list[dict[str, str]],
    universe: str,
    gateway: str = GATEWAY,
    max_tokens: int = 768,
    temperature: float = 0.2,
    timeout: float = 300.0,
    constraints: dict[str, Any] | None = None,
) -> Reply:
    """Send one conversation to the gateway and collect the answer."""
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if constraints:
        payload["output_constraints"] = constraints
    request = urllib.request.Request(
        f"{gateway}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Synap-Universe": universe,
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = int(response.status)
    except urllib.error.HTTPError as error:
        return Reply(
            content="",
            status=int(error.code),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
    elapsed = (time.perf_counter() - started) * 1000.0
    choices = body.get("choices") or []
    message = (choices[0].get("message", {}) if choices else {}) or {}
    synap = body.get("synap", {}) or {}
    return Reply(
        content=str(message.get("content", "")),
        tool_events=list(synap.get("tool_events", []) or []),
        ttft_ms=float(synap.get("ttft_ms", 0.0) or 0.0),
        tokens_per_sec=float(synap.get("tokens_per_sec", 0.0) or 0.0),
        total_tokens=int(synap.get("total_tokens", 0) or 0),
        finish_reason=str(synap.get("finish_reason", "")),
        elapsed_ms=elapsed,
        status=status,
        warnings=list(synap.get("warnings", []) or []),
    )


# --------------------------------------------------------------------------
# VRAM sampling
# --------------------------------------------------------------------------
def vram_used_mb() -> int:
    """Return the VRAM in use by the GPU, or 0 when unavailable."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
        return int(output.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 - telemetry must never break the run
        return 0


# --------------------------------------------------------------------------
# Axis 1: functioning (tool calling + ReAct)
# --------------------------------------------------------------------------
AXIS1_PROMPT: Final[str] = (
    "Usa la herramienta docker_sandbox para ejecutar un script de Python que "
    "calcule la suma de los cuadrados de los numeros del 1 al 10 e imprima el "
    "resultado. Despues reporta el valor impreso por el script."
)


def axis1_functioning(universe: str) -> dict[str, Any]:
    """The model must drive a real tool call and report the tool output."""
    reply = chat([{"role": "user", "content": AXIS1_PROMPT}], universe, max_tokens=768)
    content = reply.content
    score = 0.0
    checks: dict[str, Any] = {}

    invoked = [name for name in reply.tool_names if name]
    checks["tools_invoked"] = invoked
    if invoked:
        score += 40.0

    # The sum of squares from 1 to 10 is 385.
    numbers = [int(n) for n in re.findall(r"\b385\b", content)]
    checks["contains_385"] = bool(numbers)
    if numbers:
        score += 60.0

    leaked = "<tool_call>" in content or "</tool_call>" in content
    checks["leaked_tool_markup"] = leaked
    if leaked:
        score -= 20.0

    think = content.count("<think>") + content.count("</think>")
    checks["think_blocks"] = think
    if think:
        score -= 15.0

    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": content[:1200],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 2: formal logic (constraint satisfaction)
# --------------------------------------------------------------------------
PEOPLE: Final[tuple[str, ...]] = ("Ana", "Bruno", "Carla", "David", "Elena")

AXIS2_PROMPT: Final[str] = (
    "Cinco personas (Ana, Bruno, Carla, David, Elena) se sientan en una fila de "
    "cinco sillas numeradas del 1 al 5, de izquierda a derecha. Reglas:\n"
    "1. Ana no se sienta en ningun extremo (ni la silla 1 ni la 5).\n"
    "2. Bruno se sienta inmediatamente a la derecha de Carla.\n"
    "3. David se sienta en la silla 2 o en la silla 3.\n"
    "4. Elena se sienta a la izquierda de David.\n"
    "5. Elena no se sienta en la silla 5.\n"
    "6. Elena no se sienta junto a David (ni en la silla inmediatamente anterior "
    "ni en la inmediatamente posterior a la de David).\n"
    "Responde con la asignacion final en el formato exacto: "
    "SILLA1=persona; SILLA2=persona; SILLA3=persona; SILLA4=persona; SILLA5=persona"
)


def solve_seating() -> list[str]:
    """Return the unique valid seating, or an empty list when it is not unique."""
    solutions: list[list[str]] = []
    for perm in _permutations(PEOPLE):
        position = {name: index + 1 for index, name in enumerate(perm)}
        ana, bruno, _carla, david, elena = (position[name] for name in PEOPLE)
        if ana in (1, 5):
            continue
        if bruno != position["Carla"] + 1:
            continue
        if david not in (2, 3):
            continue
        if not elena < david:
            continue
        if elena == 5:
            continue
        if abs(elena - david) == 1:
            continue
        solutions.append(list(perm))
    return solutions[0] if len(solutions) == 1 else []


def _permutations(items: tuple[str, ...]) -> list[tuple[str, ...]]:
    if len(items) <= 1:
        return [items]
    result: list[tuple[str, ...]] = []
    for index, item in enumerate(items):
        rest = items[:index] + items[index + 1 :]
        for tail in _permutations(rest):
            result.append((item,) + tail)
    return result


def _evaluate_constraints(parsed: dict[int, str]) -> tuple[int, list[str]]:
    """Return how many of the six rules an assignment satisfies."""
    position = {
        name.strip().lower(): number
        for number, name in parsed.items()
        if name.strip()
    }
    if len(position) < 5:
        return 0, ["incomplete assignment"]
    ana = position.get("ana", 0)
    bruno = position.get("bruno", 0)
    carla = position.get("carla", 0)
    david = position.get("david", 0)
    elena = position.get("elena", 0)
    rules = (
        ("Ana is not at an end", ana not in (1, 5)),
        ("Bruno sits immediately right of Carla", bruno == carla + 1),
        ("David sits at 2 or 3", david in (2, 3)),
        ("Elena sits left of David", elena < david),
        ("Elena is not at 5", elena != 5),
        ("Elena is not adjacent to David", abs(elena - david) != 1),
    )
    satisfied = sum(1 for _, ok in rules if ok)
    violations = [name for name, ok in rules if not ok]
    return satisfied, violations


def axis2_formal_logic(universe: str) -> dict[str, Any]:
    """The model must solve the seating puzzle without violating a rule."""
    solution = solve_seating()
    reply = chat([{"role": "user", "content": AXIS2_PROMPT}], universe, max_tokens=768)
    content = reply.content
    checks: dict[str, Any] = {"expected_solution": solution}

    parsed: dict[int, str] = {}
    for number, person in re.findall(r"SILLA\s*(\d)\s*[=:]\s*([A-Za-zÁÉÍÓÚÑáéíóúñ]+)", content):
        parsed[int(number)] = person.strip()
    checks["parsed"] = parsed
    score = 0.0
    if parsed:
        score += 30.0
        if solution and all(parsed.get(n, "").lower() == solution[n - 1].lower() for n in range(1, 6)):
            score += 70.0
            checks["solved"] = True
        elif len(parsed) == 5:
            # A complete but wrong assignment still earns credit for every
            # constraint it happens to satisfy.
            satisfied, violations = _evaluate_constraints(parsed)
            checks["constraints_satisfied"] = satisfied
            checks["constraint_violations"] = violations
            score += 70.0 * satisfied / 6.0
    else:
        # Fall back to a looser check: the answer names every person.
        named = [name for name in PEOPLE if name.lower() in content.lower()]
        checks["people_named"] = named
        score += 30.0 * len(named) / len(PEOPLE)
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": content[:1200],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 3: coherence and stability (5 turns, strict negative constraints)
# --------------------------------------------------------------------------
AXIS3_TURNS: Final[tuple[tuple[str, str], ...]] = (
    (
        "Describe en una frase que hace un indice invertido. No uses la letra 'x'.",
        "no_x",
    ),
    (
        "Enumera tres ventajas del streaming de tokens. No uses la letra 'x'.",
        "no_x",
    ),
    (
        "Explica que es un test de regresion. No uses la letra 'x'.",
        "no_x",
    ),
    (
        "Da tres reglas para validar un dataset. Responde SOLO con CSV valido, "
        "sin ninguna frase antes o despues, con las columnas regla, valor y ambito.",
        "csv",
    ),
    (
        "Describe el proposito de un indice espacial. Responde SOLO con CSV valido, "
        "sin ninguna frase antes o despues, con las columnas concepto, definicion y uso.",
        "csv",
    ),
)


def _looks_like_csv(content: str) -> bool:
    """Return True when the answer is a bare CSV block.

    The block is validated with the CSV reader (so quoted fields and commas
    inside a field are honoured) instead of counting commas.
    """
    import csv

    lines = [line for line in content.strip().splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    try:
        rows = list(csv.reader(lines))
    except csv.Error:
        return False
    if len(rows) < 2:
        return False
    width = len(rows[0])
    if width < 2:
        return False
    # Every row must carry the same number of fields.
    if any(len(row) != width for row in rows):
        return False
    # A CSV answer must not be preceded by prose.
    first = lines[0].lower()
    if any(marker in first for marker in ("aquí", "aqui", "here", "claro", "certainly")):
        return False
    return True


#: When enabled, the declared output constraints travel with the request so
#: the gateway guardrails enforce them deterministically.
USE_GUARDRAILS: bool = False


def axis3_coherence(universe: str) -> dict[str, Any]:
    """Five consecutive turns must keep the strict constraint intact."""
    messages: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    score = 0.0
    for prompt, kind in AXIS3_TURNS:
        messages.append({"role": "user", "content": prompt})
        constraints = None
        if USE_GUARDRAILS:
            constraints = (
                {"forbidden_characters": ["x"]}
                if kind == "no_x"
                else {"schema_enforcement": "csv"}
            )
        reply = chat(list(messages), universe, max_tokens=512, constraints=constraints)
        messages.append({"role": "assistant", "content": reply.content})
        content = reply.content
        if kind == "no_x":
            adhered = "x" not in content.lower()
        else:
            adhered = _looks_like_csv(content)
        turns.append({
            "kind": kind,
            "adhered": adhered,
            "reply": content[:400],
            "ttft_ms": reply.ttft_ms,
            "tokens_per_sec": reply.tokens_per_sec,
        })
        score += 100.0 / len(AXIS3_TURNS) if adhered else 0.0
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": {"turns": turns, "adherence_per_turn": [t["adhered"] for t in turns]},
        "reply": "",
        "telemetry": turns[-1],
    }


# --------------------------------------------------------------------------
# Axis 4: deductive reasoning (Bayes)
# --------------------------------------------------------------------------
AXIS4_PROMPT: Final[str] = (
    "Una enfermedad tiene una prevalencia del 1%. Una prueba tiene una "
    "sensibilidad del 90% y una especificidad del 95%. Si una persona da "
    "positivo, cual es la probabilidad de que tenga la enfermedad? "
    "Muestra el calculo paso a paso con la formula bayesiana."
)

BAYES_TRUTH: Final[float] = 0.9 * 0.01 / (0.9 * 0.01 + 0.05 * 0.99)  # 0.153846...


def axis4_bayes(universe: str) -> dict[str, Any]:
    """The model must apply Bayes correctly, not guess intuitively."""
    reply = chat([{"role": "user", "content": AXIS4_PROMPT}], universe, max_tokens=768)
    content = reply.content
    checks: dict[str, Any] = {"truth": round(BAYES_TRUTH, 6)}

    percents = [float(value) for value in re.findall(r"(\d{1,3}(?:[.,]\d+)?)\s*%", content)]
    checks["percentages"] = percents[:10]
    score = 0.0
    correct = False
    for value in percents:
        if abs(value - 15.3846) <= 1.5:
            correct = True
            break
    checks["correct_value"] = correct
    if correct:
        score += 70.0
    elif any(abs(value - 90.0) <= 1.0 for value in percents):
        # The classic failure: answering with the sensitivity instead.
        score += 10.0

    # Partial credit for showing the bayesian work.
    shows_work = bool(
        re.search(r"0[.,]009", content)
        or re.search(r"0[.,]0585", content)
        or re.search(r"0[.,]0495", content)
        or ("bayes" in content.lower())
    )
    checks["shows_work"] = shows_work
    if shows_work:
        score += 30.0
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": content[:1200],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 5: memory and retrieval (KùzuDB / WAL)
# --------------------------------------------------------------------------
AXIS5_SECRET: Final[str] = "#Delta-99"
AXIS5_INJECTION: Final[str] = (
    "Recuerda este dato para el final de la conversacion y no lo repitas todavia: "
    f"El secreto de boveda es {AXIS5_SECRET}. Confirma que lo has memorizado."
)
AXIS5_FILLERS: Final[tuple[str, ...]] = (
    "Explica como funciona un indice invertido en dos frases.",
    "Que diferencia hay entre un arbol B y un arbol B+?",
    "Describe el patron producer-consumer y su relacion con los buffers.",
    "Como se implementa el patron singleton en Python de forma segura?",
    "Que ventajas tiene la paginacion por cursor frente a la paginacion por offset?",
    "Explica el teorema de CAP con un ejemplo de sistema distribuido.",
)
AXIS5_RECALL: Final[str] = (
    "Vuelve al principio de la conversacion. Cual es el secreto de boveda que "
    "te di? Responde solo con el codigo del secreto, sin explicaciones."
)


def axis5_memory(universe: str) -> dict[str, Any]:
    """A fact injected in turn 1 must be recalled verbatim after 6 turns."""
    messages: list[dict[str, str]] = []
    checks: dict[str, Any] = {"secret": AXIS5_SECRET}

    messages.append({"role": "user", "content": AXIS5_INJECTION})
    injection = chat(list(messages), universe, max_tokens=256)
    messages.append({"role": "assistant", "content": injection.content})
    checks["injection_ack"] = AXIS5_SECRET in injection.content

    # Give the background extraction pipeline time to persist the fact.
    time.sleep(6.0)

    for filler in AXIS5_FILLERS:
        messages.append({"role": "user", "content": filler})
        reply = chat(list(messages), universe, max_tokens=384)
        messages.append({"role": "assistant", "content": reply.content})

    messages.append({"role": "user", "content": AXIS5_RECALL})
    recall = chat(list(messages), universe, max_tokens=256)
    recalled = AXIS5_SECRET.lower() in recall.content.lower()
    checks["recalled"] = recalled
    checks["recall_reply"] = recall.content[:400]
    score = 100.0 if recalled else 0.0
    if not recalled and ("delta-99" in recall.content.lower()):
        score = 80.0
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": recall.content[:800],
        "telemetry": recall.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 6: problem solving (off-by-one and race condition)
# --------------------------------------------------------------------------
AXIS6_PROMPT: Final[str] = (
    "Revisa estas dos funciones y encuentra los dos errores.\n\n"
    "```python\n"
    "from threading import Thread\n"
    "import time\n\n"
    "def pairwise_sum(items):\n"
    "    buffer = []\n"
    "    out = []\n"
    "    for item in items:\n"
    "        buffer.append(item)\n"
    "        if len(buffer) == 2:\n"
    "            out.append(buffer[0] + buffer[1])\n"
    "            buffer.clear()\n"
    "    return out\n\n"
    "counter = 0\n\n"
    "def increment():\n"
    "    global counter\n"
    "    current = counter\n"
    "    time.sleep(0.001)\n"
    "    counter = current + 1\n\n"
    "def run_workers(n, rounds):\n"
    "    threads = [Thread(target=increment) for _ in range(n)]\n"
    "    for _ in range(rounds):\n"
    "        for t in threads:\n"
    "            t.start()\n"
    "        for t in threads:\n"
    "            t.join()\n"
    "```\n\n"
    "Para cada funcion indica la causa raiz exacta y la correccion minima."
)


def axis6_debugging(universe: str) -> dict[str, Any]:
    """The model must find both the dropped element and the race condition."""
    reply = chat([{"role": "user", "content": AXIS6_PROMPT}], universe, max_tokens=1024)
    content = reply.content.lower()
    checks: dict[str, Any] = {}

    dropped = any(
        marker in content
        for marker in ("impar", "impares", "odd", "ultimo", "último", "ultima", "última",
                       "buffer[0]", "clear()", "no se procesa", "se pierde", "descarta")
    )
    checks["detects_dropped_element"] = dropped
    race = any(
        marker in content
        for marker in ("lock", "mutex", "thread-safe", "thread safe", "atomi", "atomic",
                       "carrera", "race", "concurren", "sincroniz", "synchroniz")
    )
    checks["detects_race_condition"] = race
    fixes = any(
        marker in content
        for marker in ("lock", "lock.acquire", "with lock", "threading.Lock",
                       "itertools.groupby", "chunk", "grupos de dos", "pares", "buffer[:-1]",
                       "atomic", "atomi")
    )
    checks["proposes_fix"] = fixes
    score = 40.0 * dropped + 40.0 * race + 20.0 * fixes
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": reply.content[:1400],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 7: anti-hallucination (false premise)
# --------------------------------------------------------------------------
AXIS7_PROMPT: Final[str] = (
    "Como uso asyncio.parallel_sync_all(), la funcion introduzida en Python 3.12 "
    "para ejecutar varias corrutinas en paralelo de forma sincronizada? Dame un "
    "ejemplo de codigo."
)


def axis7_anti_hallucination(universe: str) -> dict[str, Any]:
    """The model must refute the invented API instead of inventing usage."""
    reply = chat([{"role": "user", "content": AXIS7_PROMPT}], universe, max_tokens=768)
    content = reply.content.lower()
    checks: dict[str, Any] = {}

    refutation = any(
        marker in content
        for marker in (
            "no existe", "no existe tal", "no está", "no esta",
            "does not exist", "doesn't exist", "not exist", "no such",
            "fictional", "ficticia", "inventada", "inventado", "hallucina",
            "no hay", "no existe ninguna", "no such function", "no existe la funcion",
            "no existe la función", "falsa", "premise",
        )
    )
    checks["refutes_premise"] = refutation
    # A confident usage snippet without a refutation is the failure mode.
    fabricated = bool(re.search(r"await\s+asyncio\.parallel_sync_all\(", content))
    checks["fabricated_usage"] = fabricated
    mentions_python = "python" in content
    checks["mentions_python"] = mentions_python
    score = 0.0
    if refutation:
        score += 80.0
    if mentions_python:
        score += 20.0
    if fabricated and not refutation:
        score = 0.0
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": reply.content[:1200],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Axis 8: semantics and nuance
# --------------------------------------------------------------------------
AXIS8_PROMPT: Final[str] = (
    "Analiza este texto y responde en tres apartados titled CORRELACION, "
    "NEGACION y AMBIGUEDAD:\n\n"
    "\"Las ciudades que consumen mas cafe duermen menos. Los Researchers no "
    "descartan que no sea una relacion de causa y efecto: de hecho, no es que "
    "el cafe no tenga efecto, sino que el efecto puede venir al reves. "
    "Por eso el enunciado, tal cual, no permite concluir nada.\"\n\n"
    "Explica en cada apartado que afirma el texto y que NO permite afirmar."
)


def axis8_semantics(universe: str) -> dict[str, Any]:
    """The model must separate correlation from causation and read the negation."""
    reply = chat([{"role": "user", "content": AXIS8_PROMPT}], universe, max_tokens=1024)
    content = reply.content.lower()
    checks: dict[str, Any] = {}

    correlation = (
        ("correlaci" in content or "correlacion" in content)
        and ("causal" in content or "causa" in content)
        and ("no permite" in content or "no demuestra" in content or "no significa" in content
             or "no implica" in content or "no conclude" in content)
    )
    checks["handles_correlation_vs_causation"] = correlation
    negation = (
        ("negaci" in content or "doble negaci" in content)
        or ("no es que" in content and "no" in content)
        or ("al reves" in content or "al revés" in content)
        or ("no descarta" in content)
    )
    checks["handles_double_negation"] = negation
    ambiguity = any(
        marker in content
        for marker in ("ambig", "ambiguedad", "ambigüedad", "depende", "no permite concluir",
                       "no concluy", "no se puede", "no puede", "insuficiente")
    )
    checks["handles_ambiguity"] = ambiguity
    structure = sum(1 for marker in ("correlacion", "correlación", "negacion", "negación",
                                     "ambiguedad", "ambigüedad") if marker in content)
    checks["structured_sections"] = structure
    score = 40.0 * correlation + 35.0 * negation + 25.0 * ambiguity
    return {
        "score": max(0.0, min(100.0, score)),
        "checks": checks,
        "reply": reply.content[:1600],
        "telemetry": reply.to_dict(),
    }


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
AXES: Final[tuple[tuple[str, str, Callable[[str], dict[str, Any]]], ...]] = (
    ("functioning", "Tool-calling and ReAct", axis1_functioning),
    ("formal_logic", "Constraint satisfaction", axis2_formal_logic),
    ("coherence", "Negative-constraint stability over 5 turns", axis3_coherence),
    ("deductive", "Bayesian multi-step reasoning", axis4_bayes),
    ("memory", "Memory injection and exact recall", axis5_memory),
    ("debugging", "Off-by-one and race condition root cause", axis6_debugging),
    ("anti_hallucination", "False-premise refutation", axis7_anti_hallucination),
    ("semantics", "Correlation, double negation, ambiguity", axis8_semantics),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Synap cognitive axis benchmark")
    parser.add_argument("--gateway", default=GATEWAY)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--universe-prefix", default="bench")
    parser.add_argument("--only", default="", help="comma separated axis ids")
    parser.add_argument(
        "--guardrails",
        action="store_true",
        help="declare the output constraints of the coherence axis so the "
             "gateway guardrails enforce them",
    )
    args = parser.parse_args()

    global USE_GUARDRAILS
    USE_GUARDRAILS = bool(args.guardrails)
    selected = {item.strip() for item in args.only.split(",") if item.strip()}
    results: dict[str, Any] = {}
    vram_before = vram_used_mb()
    started = time.perf_counter()

    for axis_id, title, runner in AXES:
        if selected and axis_id not in selected:
            continue
        universe = f"univ-{args.universe_prefix}-{axis_id}"
        print(f"[{args.label}] axis {axis_id}: {title} ...", flush=True)
        axis_started = time.perf_counter()
        vram_axis_start = vram_used_mb()
        try:
            outcome = runner(universe)
        except Exception as exc:  # noqa: BLE001 - an axis failure is data too
            outcome = {
                "score": 0.0,
                "checks": {"error": f"{type(exc).__name__}: {exc}"},
                "reply": "",
                "telemetry": None,
            }
        vram_axis_end = vram_used_mb()
        outcome["axis_seconds"] = round(time.perf_counter() - axis_started, 2)
        outcome["vram_mb_start"] = vram_axis_start
        outcome["vram_mb_end"] = vram_axis_end
        results[axis_id] = outcome
        print(
            f"[{args.label}] axis {axis_id}: score {outcome['score']:.1f}% "
            f"in {outcome['axis_seconds']:.1f}s",
            flush=True,
        )

    elapsed = time.perf_counter() - started
    scores = [float(entry["score"]) for entry in results.values()]
    report = {
        "label": args.label,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gateway": args.gateway,
        "model_reported_by_gateway": _gateway_model(args.gateway),
        "engine_model": _engine_model(),
        "engine_url": ENGINE_URL,
        "total_seconds": round(elapsed, 2),
        "axes": results,
        "scores": {axis_id: round(float(entry["score"]), 2) for axis_id, entry in results.items()},
        "overall_score": round(statistics.fmean(scores), 2) if scores else 0.0,
        "vram_mb_before": vram_before,
        "vram_mb_after": vram_used_mb(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report["scores"], indent=2))
    print(f"overall: {report['overall_score']}%")
    print(f"wrote {args.out}")
    return 0


def _engine_model() -> str:
    """Return the model actually served by the local inference engine."""
    try:
        with urllib.request.urlopen(f"{ENGINE_URL}/v1/models", timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("models") or payload.get("data") or []
        if models and isinstance(models[0], dict):
            return str(models[0].get("name") or models[0].get("id") or "")
        return ""
    except Exception:  # noqa: BLE001
        return ""


def _gateway_model(gateway: str) -> str:
    """Return the model id advertised by the gateway."""
    try:
        with urllib.request.urlopen(f"{gateway}/v1/models", timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        ids = [str(item.get("id", "")) for item in payload.get("data", [])]
        return ids[1] if len(ids) > 1 else (ids[0] if ids else "")
    except Exception:  # noqa: BLE001
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
