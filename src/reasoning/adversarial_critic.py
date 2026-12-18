"""Adversarial critic for Synap: a devil's advocate executed on the CPU pool.

Before a destructive action or a definitive conclusion, the critic reviews the
proposal on the CPU worker pool (:8082): four slots, **zero GPU VRAM**, so the
GPU master keeps generating while the objection is drafted.

The contract is a strict JSON document::

    {"verdict": "APPROVE" | "CHALLENGE", "risk_score": float,
     "critique": str, "alternative": str | None}

The critic is advisory, never blocking: when the pool is busy, unreachable or
slower than its budget, the review degrades to ``APPROVE`` so the main stream
is never delayed.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, WORKER_MODEL
import asyncio
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Final

logger = logging.getLogger("synap.reasoning.critic")

__all__ = [
    "AdversarialCritic",
    "CriticVerdict",
    "CRITIC_SYSTEM_PROMPT",
    "DEFAULT_CRITIC_TIMEOUT_SEC",
    "VETO_RISK_THRESHOLD",
]

#: Base URL of the CPU worker pool that hosts the critic.
DEFAULT_CRITIC_URL: Final[str] = CPU_WORKER_URL

#: Model served by the CPU worker pool.
DEFAULT_CRITIC_MODEL: Final[str] = WORKER_MODEL

#: Default budget of a review: the main stream never waits longer than this.
DEFAULT_CRITIC_TIMEOUT_SEC: Final[float] = 0.8

#: Risk score above which a ``CHALLENGE`` becomes a veto.
VETO_RISK_THRESHOLD: Final[float] = 0.7

#: Maximum characters of the critique injected into the scratchpad.
MAX_CRITIQUE_CHARS: Final[int] = 1_200

#: Maximum generation tokens of a verdict.
MAX_VERDICT_TOKENS: Final[int] = 220

#: The critic acts as the devil's advocate of the plan.
CRITIC_SYSTEM_PROMPT: Final[str] = (
    "Eres el Abogado del Diablo de Synap: un revisor escéptico cuyo trabajo es "
    "OBJEAR la propuesta antes de que se ejecute. Revisa tres cosas:\n"
    "1. CONSISTENCIA LOGICA: ¿la propuesta se contradice, presupone algo no "
    "demostrado o salta a una conclusión que los datos no sostienen?\n"
    "2. ALUCINACIONES DE PARAMETROS: ¿invoca APIs, flags, rutas, modelos o "
    "sintaxis que no existen, o valores fuera de rango o de dominio?\n"
    "3. RIESGO: ¿la acción es destructiva, irreversible, escribe fuera del "
    "directorio previsto o tiene un coste desproporcionado?\n"
    "Responde ÚNICAMENTE con un objeto JSON válido, sin texto alrededor:\n"
    '{"verdict": "APPROVE" o "CHALLENGE", "risk_score": 0.0, "critique": '
    '"texto breve con la objeción", "alternative": "propuesta mas segura o null"}\n'
    "Usa risk_score entre 0.0 (sin riesgo) y 1.0 (riesgo máximo). Si la "
    "propuesta es razonable, aprueba con risk_score bajo y una crítica vacía."
)


@dataclass(frozen=True)
class CriticVerdict:
    """The structured opinion of the critic."""

    verdict: str = "APPROVE"
    risk_score: float = 0.0
    critique: str = ""
    alternative: str | None = None
    timed_out: bool = False
    error: str = ""
    elapsed_ms: float = 0.0

    @property
    def vetoed(self) -> bool:
        """Return True when the objection must reach the master."""
        return (
            self.verdict == "CHALLENGE"
            and self.risk_score >= VETO_RISK_THRESHOLD
        )

    @property
    def approved(self) -> bool:
        """Return True when nothing has to be revised."""
        return not self.vetoed

    def directive(self) -> str:
        """Return the instruction injected into the master's scratchpad."""
        parts = [
            "[OBJECION DEL CRITICO (revisado en CPU, sin coste de GPU): la "
            "propuesta anterior fue objetada antes de ejecutarse. "
            f"Riesgo estimado: {self.risk_score:.2f}.",
        ]
        if self.critique:
            parts.append(f"Objecion: {self.critique[:MAX_CRITIQUE_CHARS]}")
        if self.alternative:
            parts.append(f"Alternativa propuesta: {self.alternative[:MAX_CRITIQUE_CHARS]}")
        parts.append(
            "Revisa tu decisión: corrige la acción o justifica brevemente por "
            "qué es segura. No repitas la acción objetada sin cambios."
        )
        return " ".join(parts)


def _normalize_risk(value: Any) -> float:
    """Return a risk score inside ``[0, 1]``.

    Small models answer on a 0-10 scale; a score above 1 is read as such and
    rescaled, so the 0.7 veto threshold keeps its meaning.
    """
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score < 0.0:
        return 0.0
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else 1.0
    return round(min(score, 1.0), 4)


class AdversarialCritic:
    """Reviews a proposal on the CPU worker pool with a bounded budget."""

    def __init__(
        self,
        worker_url: str = DEFAULT_CRITIC_URL,
        timeout_sec: float = DEFAULT_CRITIC_TIMEOUT_SEC,
        model: str = DEFAULT_CRITIC_MODEL,
    ) -> None:
        self.worker_url = worker_url.rstrip("/")
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.model = model

    # ------------------------------------------------------------------
    # Prompt and parsing
    # ------------------------------------------------------------------
    @staticmethod
    def build_payload(proposal: str, context: str = "") -> dict[str, Any]:
        """Return the request payload of a review."""
        user = f"PROPUESTA A REVISAR:\n{proposal.strip()}"
        if context.strip():
            user = f"{user}\n\nCONTEXTO DEL TURNO:\n{context.strip()}"
        return {
            "model": DEFAULT_CRITIC_MODEL,
            "messages": [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "max_tokens": MAX_VERDICT_TOKENS,
            "temperature": 0.0,
            "stream": False,
        }

    @staticmethod
    def parse(raw: str) -> CriticVerdict:
        """Parse the answer of the critic, tolerating fences and stray text."""
        text = (raw or "").strip()
        if not text:
            return CriticVerdict(error="empty critic answer")
        cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match is None:
                return CriticVerdict(error="critic answer is not JSON")
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                return CriticVerdict(error=f"critic answer is not JSON: {exc}")
        if not isinstance(payload, dict):
            return CriticVerdict(error="critic answer is not an object")

        verdict = str(payload.get("verdict") or "").strip().upper()
        if verdict not in ("APPROVE", "CHALLENGE"):
            # An unreadable verdict must not veto: the critic fails open.
            return CriticVerdict(
                error=f"unknown verdict {verdict!r}", risk_score=_normalize_risk(payload.get("risk_score"))
            )
        alternative = payload.get("alternative")
        return CriticVerdict(
            verdict=verdict,
            risk_score=_normalize_risk(payload.get("risk_score")),
            critique=str(payload.get("critique") or "").strip(),
            alternative=str(alternative).strip() if isinstance(alternative, str) and alternative.strip() else None,
        )

    # ------------------------------------------------------------------
    # Review
    # ------------------------------------------------------------------
    def review(self, proposal: str, context: str = "") -> CriticVerdict:
        """Review a proposal. Never raises: a failure approves the action."""
        started = time.perf_counter()
        payload = self.build_payload(proposal, context)
        payload["model"] = self.model
        request = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                body = json.loads(response.read().decode("utf-8"))
        except TimeoutError:
            return CriticVerdict(
                timed_out=True,
                error=f"the critic exceeded its {self.timeout_sec:.2f}s budget",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError):
                return CriticVerdict(
                    timed_out=True,
                    error=f"the critic exceeded its {self.timeout_sec:.2f}s budget",
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
            return CriticVerdict(
                error=f"the critic pool is unreachable: {reason}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001 - a failed review must approve
            return CriticVerdict(
                error=f"the critic failed: {type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

        choices = body.get("choices") or []
        message = (choices[0].get("message", {}) if choices else {}) or {}
        raw = str(message.get("content") or "")
        verdict = self.parse(raw)
        return CriticVerdict(
            verdict=verdict.verdict,
            risk_score=verdict.risk_score,
            critique=verdict.critique,
            alternative=verdict.alternative,
            error=verdict.error,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def review_async(self, proposal: str, context: str = "") -> CriticVerdict:
        """Review a proposal without blocking the event loop.

        The hard budget is enforced twice: the socket timeout of the request
        and an ``asyncio.wait_for`` around the worker thread, so a busy pool
        can never delay the caller beyond its budget.
        """
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.review, proposal, context),
                timeout=self.timeout_sec + 0.05,
            )
        except TimeoutError:
            return CriticVerdict(
                timed_out=True,
                error=f"the critic exceeded its {self.timeout_sec:.2f}s budget",
            )
