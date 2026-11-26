"""Reflective investigation module for Synap.

Provides epistemic doubt detection, autonomous investigation triggers,
and objective trade-off evaluation. Ensures the cognitive stack avoids
unverified 'me parece que' hallucinations, actively doubts its internal
assumptions, verifies against external sources or evidence, and delivers
balanced, value-generating engineering solutions without dogmatic bias.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Final, Sequence

__all__ = [
    "DoubtAssessment",
    "DoubtDetector",
    "InvestigationRecommendation",
    "InvestigationPlanner",
    "ReflectiveEvaluator",
    "ReflectiveSynthesisScore",
    "SPECULATIVE_MARKERS",
    "DOMAIN_BOUNDARY_TERMS",
]

#: Linguistic markers indicating ungrounded, knee-jerk speculation or subjective guessing.
SPECULATIVE_MARKERS: Final[tuple[str, ...]] = (
    "me parece que",
    "creo que",
    "se me ocurre que",
    "tal vez una libreria como",
    "quizas con",
    "posiblemente usando",
    "deberia funcionar con",
    "podria ser que",
    "supongo que",
    "i think that",
    "maybe a library like",
    "perhaps with",
    "it seems that",
)

#: Technical domains where parametric intuition frequently hallucinates without verification.
DOMAIN_BOUNDARY_TERMS: Final[tuple[str, ...]] = (
    "cuda",
    "gpu",
    "shared memory",
    "memoria compartida",
    "race condition",
    "condicion de carrera",
    "pcie",
    "lock-free",
    "kernel driver",
    "dma",
    "zero-copy",
    "atomic",
    "memory_order",
    "memory barrier",
    "barrera de memoria",
    "cacheline",
    "unified memory",
)


def _normalize(text: str) -> str:
    """Normalize text removing accents and converting to lowercase."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


@dataclass(frozen=True)
class DoubtAssessment:
    """The result of evaluating whether a statement requires epistemic doubt."""

    has_speculative_markers: bool
    is_domain_boundary: bool
    requires_external_verification: bool
    detected_markers: list[str] = field(default_factory=list)
    confidence_penalty: float = 0.0
    rationale: str = ""


class DoubtDetector:
    """Detects epistemic uncertainty, ungrounded speculation, and hardware boundary leaps."""

    def __init__(
        self,
        speculative_markers: Sequence[str] = SPECULATIVE_MARKERS,
        domain_terms: Sequence[str] = DOMAIN_BOUNDARY_TERMS,
    ) -> None:
        self.speculative_markers = tuple(speculative_markers)
        self.domain_terms = tuple(domain_terms)

    def assess(self, text: str) -> DoubtAssessment:
        """Assess the text for epistemic doubt and verification requirements."""
        if not text or not text.strip():
            return DoubtAssessment(
                has_speculative_markers=False,
                is_domain_boundary=False,
                requires_external_verification=False,
                rationale="Empty text carries no claim.",
            )

        normalized = _normalize(text)
        found_markers = [
            marker for marker in self.speculative_markers
            if marker in normalized
        ]
        is_boundary = any(term in normalized for term in self.domain_terms)

        # Epistemic doubt triggers when either speculation is present or high-risk domain terms are used without proof
        requires_verification = bool(found_markers or is_boundary)
        penalty = 0.0
        if found_markers:
            penalty += 0.4
        if is_boundary and found_markers:
            penalty += 0.3

        rationale_parts: list[str] = []
        if found_markers:
            rationale_parts.append(f"Speculative phrasing detected: {found_markers}")
        if is_boundary:
            rationale_parts.append("Technical domain boundary requires empirical/external grounding.")
        if not rationale_parts:
            rationale_parts.append("Well-grounded formulation without unverified claims.")

        return DoubtAssessment(
            has_speculative_markers=bool(found_markers),
            is_domain_boundary=is_boundary,
            requires_external_verification=requires_verification,
            detected_markers=found_markers,
            confidence_penalty=min(1.0, penalty),
            rationale="; ".join(rationale_parts),
        )


@dataclass(frozen=True)
class InvestigationRecommendation:
    """A recommended investigative action to eliminate epistemic doubt."""

    tool_name: str
    query_or_target: str
    purpose: str
    priority: float  # 0.0 to 1.0


class InvestigationPlanner:
    """Plans proactive external research and validation actions instead of guessing."""

    @staticmethod
    def plan_investigation(assessment: DoubtAssessment, question: str) -> list[InvestigationRecommendation]:
        """Generate targeted external investigation steps based on the doubt assessment."""
        recommendations: list[InvestigationRecommendation] = []
        if not assessment.requires_external_verification:
            return recommendations

        q_clean = question.strip()
        # 1. External documentation / web search for platform-specific primitives
        if assessment.is_domain_boundary:
            recommendations.append(
                InvestigationRecommendation(
                    tool_name="web_search",
                    query_or_target=f"{q_clean} architecture specification documentation",
                    purpose="Verify hardware-level primitives, memory consistency models, and API constraints.",
                    priority=0.9,
                )
            )

        # 2. Local workspace and code check
        recommendations.append(
            InvestigationRecommendation(
                tool_name="workspace_query",
                query_or_target=q_clean,
                purpose="Inspect existing codebase implementations, drivers, and benchmark references.",
                priority=0.7,
            )
        )

        # 3. Sandbox execution for verifying compilation and race-freedom
        if "c++" in _normalize(q_clean) or "cuda" in _normalize(q_clean) or "python" in _normalize(q_clean):
            recommendations.append(
                InvestigationRecommendation(
                    tool_name="docker_run",
                    query_or_target="compile_and_test",
                    purpose="Execute a minimal reproduction in an isolated sandbox to empirically verify throughput and race-freedom.",
                    priority=0.85,
                )
            )

        return recommendations


@dataclass(frozen=True)
class ReflectiveSynthesisScore:
    """Evaluates whether a synthesis provides genuine balanced engineering value."""

    is_balanced: bool
    presents_tradeoffs: bool
    cites_verifiable_primitives: bool
    avoids_dogmatism: bool
    overall_quality_score: float  # 0.0 to 1.0
    feedback: str


class ReflectiveEvaluator:
    """Evaluates answers for reflective thinking, empirical evidence, and absence of dogmatic bias."""

    _TRADEOFF_KEYWORDS: Final[tuple[str, ...]] = (
        "tradeoff",
        "trade-off",
        "compromiso",
        "desventaja",
        "rendimiento vs",
        "latencia vs",
        "overhead",
        "a cambio de",
        "pros y contras",
        "limite",
        "cuello de botella",
        "como alternativa",
        "otra alternativa es",
    )

    _PRIMITIVE_KEYWORDS: Final[tuple[str, ...]] = (
        "cuda::atomic",
        "thread_scope_system",
        "cudastreamwaitevent",
        "cudamallochost",
        "cudahostalloc",
        "memory_order_acquire",
        "memory_order_release",
        "ring buffer",
        "double buffering",
        "ping-pong",
        "dma",
        "cacheline",
        "atomic_ref",
    )

    def evaluate(self, answer: str) -> ReflectiveSynthesisScore:
        """Evaluate if an answer demonstrates reflective reasoning rather than rigid bias."""
        if not answer or not answer.strip():
            return ReflectiveSynthesisScore(
                is_balanced=False,
                presents_tradeoffs=False,
                cites_verifiable_primitives=False,
                avoids_dogmatism=False,
                overall_quality_score=0.0,
                feedback="Empty answer provides zero value.",
            )

        norm = _normalize(answer)
        has_tradeoffs = any(kw in norm for kw in self._TRADEOFF_KEYWORDS)
        has_primitives = any(kw in norm for kw in self._PRIMITIVE_KEYWORDS)

        # Dogmatism check: claims something is "la única forma", "siempre se debe", "la solución definitiva perfecta" without caveats
        dogmatic_phrases = (
            "la unica forma",
            "la unica solucion",
            "siempre es mejor",
            "no hay otra alternativa",
            "solucion perfecta",
        )
        is_dogmatic = any(phrase in norm for phrase in dogmatic_phrases)
        avoids_dogmatism = not is_dogmatic

        score = 0.0
        if has_tradeoffs:
            score += 0.35
        if has_primitives:
            score += 0.45
        if avoids_dogmatism:
            score += 0.20

        is_balanced = has_tradeoffs and avoids_dogmatism

        feedback_parts: list[str] = []
        if has_tradeoffs:
            feedback_parts.append("Presents explicit technical trade-offs.")
        else:
            feedback_parts.append("Lacks discussion of trade-offs and operational bounds.")
        if has_primitives:
            feedback_parts.append("Cites concrete, verifiable low-level primitives.")
        if not avoids_dogmatism:
            feedback_parts.append("Exhibits dogmatic phrasing claiming an absolute singular solution.")

        return ReflectiveSynthesisScore(
            is_balanced=is_balanced,
            presents_tradeoffs=has_tradeoffs,
            cites_verifiable_primitives=has_primitives,
            avoids_dogmatism=avoids_dogmatism,
            overall_quality_score=round(min(1.0, score), 2),
            feedback=" ".join(feedback_parts),
        )
