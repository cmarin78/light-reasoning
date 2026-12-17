"""Shared goal models: domain profile, plan, progress, verification and result."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Final

from reasoning.goal.dispatch import GoalTask, WorkerSlotState

WORDS_PER_PAGE: Final[int] = 250


@dataclass(frozen=True)
class DomainProfile:
    """The authoring profile deduced for a plan.

    A profile carries the directives the workers must follow. They are
    domain-specific on purpose: a treatise on astrophysics is not a software
    manual and neither is a critical essay, so the directives never impose a
    formalism that does not belong to the subject.
    """

    key: str
    label: str
    directives: str
    requires_math: bool = False
    requires_code: bool = False
    requires_citations: bool = False


#: Authoring profiles, keyed by the identifier the planner returns.
DOMAIN_PROFILES: Final[dict[str, DomainProfile]] = {
    "stem": DomainProfile(
        key="stem",
        label="Rigor científico-matemático",
        directives=(
            "Eres un profesor universitario y autor académico senior en una disciplina "
            "científico-matemática. Redacta material exhaustivo y riguroso con notación "
            "formal en LaTeX ($...$ en línea y $$...$$ en bloque).\n"
            "Incluye: definiciones formales, propiedades, teoremas y demostraciones paso a "
            "paso; interpretación conceptual de los resultados; al menos cinco ejercicios "
            "teóricos y prácticos resueltos de forma exhaustiva; y aplicaciones "
            "computacionales o de laboratorio.\n"
        ),
        requires_math=True,
    ),
    "software": DomainProfile(
        key="software",
        label="Ingeniería de software",
        directives=(
            "Eres un ingeniero de software senior y autor técnico. Redacta material "
            "técnico exhaustivo y verificable.\n"
            "Incluye: arquitectura y componentes; código ejecutable en Python con tipos "
            "explícitos; contratos de API y manejo de errores; casos de uso reales; "
            "pruebas automatizadas con su salida esperada; y operación de dependencias, "
            "rendimiento y despliegue.\n"
        ),
        requires_code=True,
    ),
    "humanities": DomainProfile(
        key="humanities",
        label="Análisis crítico y fuentes",
        directives=(
            "Eres un investigador y escritor académico en humanidades. Redacta un "
            "análisis crítico y documentado.\n"
            "Incluye: contexto histórico e intelectual; tesis y posiciones en "
            "contraste; análisis de fuentes primarias y secundarias citadas de forma "
            "explícita; casos de estudio; y una bibliografía con referencias "
            "verificables.\n"
        ),
        requires_citations=True,
    ),
    "general": DomainProfile(
        key="general",
        label="Exposición rigurosa transversal",
        directives=(
            "Eres un autor académico senior. Redacta material educativo y técnico "
            "exhaustivo, con rigor y ejemplos.\n"
            "Incluye: conceptos y definiciones precisas; explicaciones conceptuales "
            "profundas; al menos cinco ejemplos y ejercicios resueltos de forma "
            "exhaustiva; y aplicaciones prácticas.\n"
        ),
    ),
}

#: Profile used when nothing can be deduced: it never imposes a formalism.
DEFAULT_DOMAIN_PROFILE_KEY: Final[str] = "general"


def profile_for(key: str | None) -> DomainProfile:
    """Return the authoring profile identified by ``key``."""
    normalized = (key or "").strip().lower()
    return DOMAIN_PROFILES.get(normalized, DOMAIN_PROFILES[DEFAULT_DOMAIN_PROFILE_KEY])


@dataclass
class GoalPlan:
    """The structured execution plan for an objective."""

    objective: str
    topic: str
    target_dir: str
    tasks: list[GoalTask]
    min_total_files: int
    min_total_words: int
    estimated_pages: int
    created_at: float = field(default_factory=time.time)
    #: Authoring profile deduced for the plan (see :data:`DOMAIN_PROFILES`).
    domain_profile: str = DEFAULT_DOMAIN_PROFILE_KEY
    #: Human label of the profile, shown in the live monitor.
    domain_label: str = ""

    def profile(self) -> DomainProfile:
        """Return the authoring profile of the plan."""
        return profile_for(self.domain_profile)


@dataclass
class GoalProgressSnapshot:
    """Snapshot of overall goal execution and pool telemetry for live UI monitoring."""

    plan: GoalPlan
    completed_tasks: int
    total_tasks: int
    total_words_written: int
    total_tokens_consumed: int
    current_speed_tok_s: float
    worker_slots: list[WorkerSlotState]
    latest_event: str
    #: Tasks absorbed by the GPU master and by the CPU pool.
    gpu_tasks_absorbed: int = 0
    cpu_tasks_absorbed: int = 0
    #: Cluster throughput ratio against the fastest single worker.
    effective_speedup_ratio: float = 1.0
    #: Prefix-cache hit rate of the inference endpoints (0.0-1.0).
    prefix_cache_hit_rate: float = 0.0


@dataclass
class GoalVerificationReport:
    """Deterministic evidence audit of the goal execution on disk."""

    passed: bool
    files_checked: int
    files_present: int
    empty_files: list[str]
    under_length_files: list[str]
    total_words: int
    total_bytes: int
    estimated_pages: float
    details: list[dict[str, Any]]


@dataclass
class GoalExecutionResult:
    """Final outcome of an autonomous goal execution."""

    plan: GoalPlan
    success: bool
    verification: GoalVerificationReport
    elapsed_sec: float
    tasks_completed: int
    tasks_failed: int
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    avg_speed_tok_s: float = 0.0
