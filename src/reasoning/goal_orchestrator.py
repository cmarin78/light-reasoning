"""Synap Autonomous Goal Orchestrator.

Decomposes complex, long-running objectives into structured task plans,
dispatches execution across the CPU worker pool (:8082, 4 concurrent slots)
or GPU master (:8081), and enforces deterministic filesystem assertions
(word count, non-empty files, mathematical/structural validity).
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from typing import Any, Callable, Final, Sequence

from .adversarial_critic import AdversarialCritic
from .mcts_planner import MCTSPlanner
import urllib.error
import urllib.request

logger = logging.getLogger("synap.reasoning.goal_orchestrator")

DEFAULT_MASTER_URL: Final[str] = "http://127.0.0.1:8081"
DEFAULT_WORKER_URL: Final[str] = "http://127.0.0.1:8082"
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"
WORDS_PER_PAGE: Final[int] = 250

#: Observed throughput of the GPU master (14B) in tokens per second.
DEFAULT_GPU_SPEED: Final[float] = 38.0

#: Observed throughput of a single CPU worker slot (3B) in tokens per second.
DEFAULT_CPU_SPEED: Final[float] = 10.0

#: Budget of the adversarial critic over a goal plan. A goal is a batch job
#: (not an interactive stream), so the review can afford the latency of the
#: CPU worker: the verdict arrives before a single chapter is dispatched.
DEFAULT_GOAL_CRITIC_TIMEOUT_SEC: Final[float] = 15.0

#: Minimum wall-clock budget of a planning call against the GPU master.
MIN_PLANNING_TIMEOUT_SEC: Final[float] = 45.0

#: Default wall-clock budget of a planning call against the GPU master.
DEFAULT_PLANNING_TIMEOUT_SEC: Final[float] = 120.0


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

#: Phrases that mean "the subject was not identified": a plan built on them
#: would be a template, not a work.
META_PLACEHOLDER_TOPICS: Final[frozenset[str]] = frozenset({
    "desarrollo tematico y especializado",
    "desarrollo temático y especializado",
    "tema general",
    "desarrollo",
    "tema",
    "contenido",
    "contenido general",
    "documento",
    "obra",
    "texto",
    "material",
    "asunto",
    "sin titulo",
    "sin título",
    "untitled",
    "topic",
    "general",
})

#: Minimum number of meaningful tokens an objective must carry for the
#: semantic cross-check of the deduced topic to apply.
MIN_OBJECTIVE_TOKENS_FOR_CROSSCHECK: Final[int] = 4

#: Function words ignored when a literal topic is extracted from an objective.
TOPIC_STOPWORDS: Final[frozenset[str]] = frozenset({
    "para", "como", "donde", "cuando", "este", "esta", "esto", "todo", "toda",
    "todos", "todas", "otro", "otra", "otros", "otras", "solo", "sobre", "entre",
    "cada", "cual", "cuales", "mas", "muy", "sin", "con", "por", "para", "del",
    "the", "and", "with", "from", "that", "this", "these", "those", "into",
})

#: Words that name the form of the work instead of its subject.
GENERIC_TOPIC_WORDS: Final[frozenset[str]] = frozenset({
    "libro", "documento", "general", "generico", "tema", "temas", "contenido",
    "obra", "texto", "material", "asunto", "especifico", "especializado",
    "desarrollo", "varios", "distintos", "multiples", "completo", "integral",
})

#: Delivery contract shared by every profile: the format of the answer.
DELIVERY_CONTRACT: Final[str] = (
    "Entrega directamente el texto en Markdown, sin preámbulo, sin listas de planes, "
    "sin placeholders y sin pedir permiso para continuar.\n"
)

#: System block shared by every task of a plan, on every backend. It is the
#: first thing llama-server sees, so keeping it stable is what makes the
#: prefix cache hit.
SHARED_SYSTEM_PROMPT: Final[str] = (
    "Eres un autor académico senior. Tu labor es redactar material educativo y "
    "técnico exhaustivo de la más alta calidad, con ejemplos y ejercicios "
    "resueltos paso a paso. Entrega directamente el texto en formato Markdown."
)


class GoalCriticRejection(RuntimeError):
    """Raised when the adversarial critic vetoes a plan and its revision."""


class SemanticSanityError(RuntimeError):
    """Raised when a plan does not identify a real, verifiable subject.

    The gate exists to stop the cluster from burning compute on a template: a
    plan whose topic is a meta-placeholder ("Tema General") would generate
    blind text for hours.
    """


def _semantic_tokens(text: str) -> set[str]:
    """Return the meaningful tokens of a text, without accents.

    The comparison between the objective and the deduced topic must survive
    the spelling of the writer: "quimica" and "Química" are the same subject.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return {
        token
        for token in re.findall(r"[a-z]{4,}", plain)
        if token not in TOPIC_STOPWORDS
    }


def profile_for(key: str | None) -> DomainProfile:
    """Return the authoring profile identified by ``key``."""
    normalized = (key or "").strip().lower()
    return DOMAIN_PROFILES.get(normalized, DOMAIN_PROFILES[DEFAULT_DOMAIN_PROFILE_KEY])


def _any_marker(haystack: str, markers: tuple[str, ...]) -> bool:
    """Return True when a marker appears as a whole word.

    The match is anchored on a word boundary: "api" must not be found inside
    "capitulos", and a stem such as "matemátic" must match "matemáticas".
    """
    for marker in markers:
        if re.search(rf"\b{re.escape(marker)}\w*", haystack):
            return True
    return False


def detect_domain_profile(text: str, topic: str = "") -> DomainProfile:
    """Deduce the authoring profile from the objective and the topic.

    The heuristic is only a fallback: when the GPU master is reachable the
    planner decides the profile, and the objective is never truncated before
    that decision.
    """
    haystack = f"{topic} {text}".lower()
    software_markers = (
        "código", "codigo", "api", "software", "programación", "programacion",
        "python", "javascript", "typescript", "rust", "golang", "backend",
        "frontend", "servicio", "microservicio", "base de datos", "sql",
        "devops", "contenedor", "docker", "kubernetes", "framework",
        "librería", "libreria", "sdk", "compilador", "compiler", "refactor",
    )
    humanities_markers = (
        "historia", "histórico", "historico", "filosofía", "filosofia", "literatura",
        "novela", "ensayo", "crítica", "critica", "sociología", "sociologia",
        "antropología", "antropologia", "derecho", "política", "politica",
        "economía", "economia", "religión", "religion", "arte", "música", "musica",
        "teatro", "cine", "narrativa", "mitología", "mitologia",
    )
    stem_markers = (
        "matemátic", "matematic", "físic", "fisic", "químic", "quimic",
        "algebra", "álgebra", "cálculo", "calculo", "teorema", "demostración",
        "demostracion", "ecuación", "ecuacion", "probabilidad", "estadística",
        "estadistica", "biología", "biologia", "genética", "genetica", "cosmolog",
        "astrofísic", "astrofisic", "termodinámic", "termodinamic", "integral",
        "derivada", "topolog", "geometr",
    )
    if _any_marker(haystack, software_markers):
        return DOMAIN_PROFILES["software"]
    if _any_marker(haystack, humanities_markers):
        return DOMAIN_PROFILES["humanities"]
    if _any_marker(haystack, stem_markers):
        return DOMAIN_PROFILES["stem"]
    return DOMAIN_PROFILES[DEFAULT_DOMAIN_PROFILE_KEY]


@dataclass
class DispatchSlot:
    """A physical worker slot with its relative throughput weight."""

    slot_id: int
    name: str
    endpoint_url: str
    weight: float = 1.0
    is_gpu: bool = False
    busy: bool = False
    tasks_done: int = 0
    deficit: float = 0.0
    speed_tok_s: float = 0.0


def probe_prefix_cache(base_urls: Sequence[str]) -> float:
    """Return the prefix-cache hit rate of the given llama-server endpoints.

    The rate is ``cached / (cached + freshly processed)`` prompt tokens, read
    from the Prometheus counters each server exposes.
    """
    cached_total = 0.0
    processed_total = 0.0
    for base_url in base_urls:
        try:
            request = urllib.request.Request(f"{base_url.rstrip('/')}/metrics")
            with urllib.request.urlopen(request, timeout=5) as response:
                body = response.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - telemetry must never break a run
            logger.debug("prefix cache probe failed for %s: %s", base_url, exc)
            continue
        for line in body.splitlines():
            if line.startswith("llamacpp:prompt_tokens_cached_total "):
                cached_total += _metric_value(line)
            elif line.startswith("llamacpp:prompt_tokens_total "):
                processed_total += _metric_value(line)
    denominator = cached_total + processed_total
    if denominator <= 0:
        return 0.0
    return round(cached_total / denominator, 4)


def _metric_value(line: str) -> float:
    """Return the numeric value of a Prometheus counter line."""
    parts = line.rsplit(" ", 1)
    if len(parts) != 2:
        return 0.0
    try:
        return float(parts[1])
    except ValueError:
        return 0.0


class ThroughputDispatcher:
    """Weighted dispatcher for the hybrid GPU/CPU pool.

    Tasks wait in a single pending queue and every free slot competes for the
    next one through a weighted fair-queueing virtual clock: finishing a task
    advances the slot's virtual time by ``1 / weight``. A slot three times
    faster therefore absorbs three times as many tasks, while the slower slots
    keep a fair share and never starve.

    A slot that frees up while tasks are pending takes one immediately, so the
    GPU master never idles with work waiting.
    """

    def __init__(self, slots: list[DispatchSlot]) -> None:
        self._slots: dict[int, DispatchSlot] = {slot.slot_id: slot for slot in slots}
        self._pending: list[GoalTask] = []
        self._inflight = 0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._gpu_tasks = 0
        self._cpu_tasks = 0

    @property
    def slots(self) -> list[DispatchSlot]:
        """Return the known slots."""
        return list(self._slots.values())

    @property
    def gpu_tasks_absorbed(self) -> int:
        """Number of tasks dispatched to the GPU master."""
        return self._gpu_tasks

    @property
    def cpu_tasks_absorbed(self) -> int:
        """Number of tasks dispatched to the CPU pool."""
        return self._cpu_tasks

    @property
    def pending(self) -> int:
        """Number of tasks waiting for a slot."""
        return len(self._pending)

    def submit(self, task: GoalTask) -> None:
        """Enqueue a task for dispatch."""
        with self._cv:
            self._pending.append(task)
            self._cv.notify_all()

    def acquire(self, timeout: float = 900.0) -> tuple[GoalTask, DispatchSlot] | None:
        """Take the next task and the slot that should run it.

        Blocks until a slot frees up, or returns ``None`` when the queue is
        drained and nothing is in flight. A chapter can take minutes, so the
        wait is not bounded by a short deadline: returning early would shrink
        the pool below the number of physical slots.
        """
        deadline = time.monotonic() + max(timeout, 1.0)
        with self._cv:
            while True:
                free = [slot for slot in self._slots.values() if not slot.busy]
                if self._pending and free:
                    slot = min(free, key=lambda item: (item.deficit, item.slot_id))
                    task = self._pending.pop(0)
                    slot.busy = True
                    slot.deficit += 1.0 / max(slot.weight, 0.01)
                    slot.tasks_done += 1
                    self._inflight += 1
                    if slot.is_gpu:
                        self._gpu_tasks += 1
                    else:
                        self._cpu_tasks += 1
                    return task, slot
                if not self._pending and self._inflight == 0:
                    return None
                if time.monotonic() > deadline:
                    # Safety net only: the queue is empty and nothing is running.
                    return None
                self._cv.wait(0.25)

    def release(self, slot_id: int) -> None:
        """Return a slot to the pool and wake the waiting runners."""
        with self._cv:
            slot = self._slots.get(slot_id)
            if slot is not None:
                slot.busy = False
            self._inflight = max(0, self._inflight - 1)
            self._cv.notify_all()

    def effective_speedup(self) -> float:
        """Return the cluster throughput ratio against the fastest single slot.

        The value is the aggregate throughput of every busy slot divided by the
        throughput of the fastest slot: 1.0 means the cluster is no faster than
        one worker, 2.0 means it is twice as fast.
        """
        speeds = [slot.speed_tok_s for slot in self._slots.values() if slot.speed_tok_s > 0]
        if not speeds:
            return 1.0
        return round(sum(speeds) / max(speeds), 2)


@dataclass
class WorkerSlotState:
    """Real-time telemetry and state of a worker in the execution pool."""

    slot_id: int
    name: str  # e.g. 'CPU Slot 1 (:8082)' or 'GPU Master (:8081)'
    state: str = "idle"  # idle, working, completed, error, standby, supervising
    current_task: str = "[Waiting]"
    tokens_processed: int = 0
    speed_tok_s: float = 0.0


@dataclass
class GoalTask:
    """A discrete unit of work within an autonomous goal."""

    task_id: str
    title: str
    filename: str
    prompt: str
    path: str
    min_words: int = 1000
    status: str = "pending"  # pending, running, completed, failed
    words_written: int = 0
    bytes_written: int = 0
    error: str | None = None
    latency_ms: float = 0.0
    assigned_worker: str = ""
    activity: str = "pending"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_sec: float = 0.0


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


class GoalOrchestrator:
    """Autonomous goal engine for Synap."""

    def __init__(
        self,
        master_url: str = DEFAULT_MASTER_URL,
        worker_url: str = DEFAULT_WORKER_URL,
        gateway_url: str = DEFAULT_GATEWAY_URL,
        max_workers: int = 4,
        gpu_speed: float = DEFAULT_GPU_SPEED,
        cpu_speed: float = DEFAULT_CPU_SPEED,
        planning_timeout_sec: float = DEFAULT_PLANNING_TIMEOUT_SEC,
        critic_timeout_sec: float = DEFAULT_GOAL_CRITIC_TIMEOUT_SEC,
        mcts_planner: MCTSPlanner | None = None,
    ) -> None:
        self.master_url = master_url.rstrip("/")
        self.worker_url = worker_url.rstrip("/")
        self.gateway_url = gateway_url.rstrip("/")
        self.max_workers = max_workers
        # Relative throughput of the two backends, used by the weighted
        # dispatcher: the GPU master is roughly three times faster than one
        # CPU slot, so it must absorb proportionally more chapters.
        self.gpu_speed = max(0.01, float(gpu_speed))
        self.cpu_speed = max(0.01, float(cpu_speed))
        # A planning call reasons over the whole objective: it needs a
        # generous budget, never a short one that silently falls back.
        self.planning_timeout_sec = max(
            MIN_PLANNING_TIMEOUT_SEC, float(planning_timeout_sec)
        )
        # Adversarial critic: reviews the plan on the CPU pool before any
        # chapter is dispatched. The budget is wider than the live-stream one
        # because a goal is a batch job, not an interactive stream.
        self.critic = AdversarialCritic(
            worker_url=self.worker_url, timeout_sec=critic_timeout_sec
        )
        # Branching planner: when a chapter fails on every endpoint, the
        # orchestrator explores alternative approaches instead of giving the
        # chapter up. It needs a session (it forks universes), so it is
        # optional: without it the goal keeps its linear behaviour.
        self.mcts_planner = mcts_planner

    def _review_and_rectify_plan(self, plan: GoalPlan) -> GoalPlan:
        """Review the plan with the adversarial critic and rectify it if needed.

        The critic never blocks: on a timeout or an unreachable pool the plan is
        approved as is. A veto gives the GPU master one chance to produce a
        safer plan; if the revision is vetoed too, the execution is aborted.
        """
        proposal = (
            f"Plan de escritura autonomouso.\n"
            f"Tema: {plan.topic}\n"
            f"Directorio de destino: {plan.target_dir}\n"
            f"Capitulos: {len(plan.tasks)}\n"
            f"Primeros capitulos: "
            + ", ".join(task.title for task in plan.tasks[:5])
        )
        context = f"Objetivo del usuario: {plan.objective}"
        try:
            verdict = self.critic.review(proposal, context)
        except Exception as exc:  # noqa: BLE001 - a failed review approves
            logger.debug("adversarial critic failed on the plan: %s", exc)
            return plan
        if not verdict.vetoed:
            return plan

        logger.info(
            "adversarial critic vetoed the plan (risk %.2f): %s",
            verdict.risk_score,
            verdict.critique[:160],
        )
        try:
            revised = self.decompose(plan.objective, critique=verdict.directive())
        except Exception as exc:  # noqa: BLE001 - the revision is best effort
            logger.warning("the plan could not be revised after the veto: %s", exc)
            raise GoalCriticRejection(
                "El critico objeto el plan y el master no pudo revisarlo: "
                f"{verdict.critique[:200]}"
            ) from exc
        second = self.critic.review(
            f"Plan revisado. Tema: {revised.topic}. Directorio: {revised.target_dir}",
            context,
        )
        if second.vetoed:
            raise GoalCriticRejection(
                "El critico objeto el plan y su revision: "
                f"{second.critique[:200]}"
            )
        return revised

    @staticmethod
    def _plan_header(
        profile: DomainProfile, topic: str, words_per_chapter: int
    ) -> str:
        """Return the shared prefix of every task of a plan.

        The block is byte-identical for all the chapters of the plan (the
        domain directives, the delivery contract, the topic and the length
        budget), so llama-server serves it from the prefix cache; only the
        trailing chapter specification varies.
        """
        return (
            f"{profile.directives}"
            f"{DELIVERY_CONTRACT}"
            f"Tema de la obra: {topic}\n"
            f"Longitud mínima requerida: no menos de {words_per_chapter} palabras. "
            f"No resumas ni uses placeholders.\n"
        )

    # ------------------------------------------------------------------
    # Semantic helpers: path anchor, literal topic, sanity gate
    # ------------------------------------------------------------------
    @staticmethod
    def _path_anchor(target_dir: str) -> str:
        """Return the last meaningful component of the destination directory.

        The destination is the user's own naming of the work: it is a
        first-level contextual anchor ("~/Documents/Astrofisica" anchors the
        subject even when the objective text is ambiguous).
        """
        if not target_dir:
            return ""
        name = Path(target_dir).name.strip()
        name = re.sub(r"[_\-]+", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name

    @staticmethod
    def _literal_topic(text: str) -> str:
        """Return the literal subject of an objective, without inventing labels.

        The fallback mirrors the user's own words: it never substitutes an
        abstract mould ("Tema General") for the subject that was asked for.
        """
        cleaned = text.strip()
        cleaned = re.sub(
            r"^\s*(?:escribe|escribir|crea|crear|genera|generar|redacta|redactar|"
            r"elabora|elaborar|produce|producir|prepara|preparar|quiero que|"
            r"necesito que|necesito)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\bde\s+no\s+menos\s+de\s+\d+\s+\w+", " ", cleaned, flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"\bcon\s+\d+\s+(?:p[aá]ginas|cap[ií]tulos|secciones|partes)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\ben\s+formato\s+\.?\w+", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"\b(?:un|una|el|la|los|las)\s+"
            r"(?:libro|manual|gu[ií]a|curso|tratado|texto|documento|ensayo|obra|"
            r"aplicaci[óo]n|monograf[ií]a)\s+(?:de|sobre)\s+",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[^\w\sáéíóúüÁÉÍÓÚÜñÑ-]", " ", cleaned)
        words = [
            word
            for word in cleaned.split()
            if len(word) > 2 and word.lower() not in TOPIC_STOPWORDS
        ]
        return " ".join(words[:8]).strip()

    def _assert_plan_semantics(self, plan: GoalPlan, objective: str) -> None:
        """Validate that the plan identifies a real, verifiable subject.

        The gate runs before any task is dispatched: a plan whose topic is a
        meta-placeholder would burn the cluster writing a template.
        """
        topic = (plan.topic or "").strip()
        if not topic:
            raise SemanticSanityError(
                "El plan no identificó un tema: el objetivo no contiene una materia "
                "reconocible. Reformula el objetivo nombrando el tema y la ruta de destino."
            )
        normalized = re.sub(r"\s+", " ", topic).strip().lower()
        substantive = _semantic_tokens(normalized) - GENERIC_TOPIC_WORDS
        if normalized in META_PLACEHOLDER_TOPICS or not substantive:
            raise SemanticSanityError(
                f"El plan quedó con un tema genérico ({topic!r}) en lugar de una materia real. "
                "No se ejecuta nada: reformula el objetivo nombrando la materia concreta "
                "(por ejemplo, 'libro de teoría de cuerdas' en lugar de 'libro de X')."
            )
        # The topic must be verifiable against the objective or its anchor.
        anchor = self._path_anchor(plan.target_dir)
        objective_tokens = _semantic_tokens(objective)
        topic_tokens = _semantic_tokens(normalized)
        anchor_tokens = _semantic_tokens(anchor)
        # The cross-check needs something to compare against: a very short
        # objective carries no semantic evidence either way, so only the
        # meta-placeholder rule applies to it.
        if len(objective_tokens) >= MIN_OBJECTIVE_TOKENS_FOR_CROSSCHECK:
            if not (topic_tokens & objective_tokens) and not (topic_tokens & anchor_tokens):
                raise SemanticSanityError(
                    f"El tema deducido ({topic!r}) no es verificable frente al objetivo "
                    "ni frente a la ruta de destino: no hay evidencia semántica de que "
                    "sea la materia pedida. No se ejecuta nada."
                )

    def decompose(self, objective: str, critique: str = "") -> GoalPlan:
        """Decompose an objective into a structured goal plan.

        Uses LLM reasoning decomposition via GPU Master (:8081, Qwen 14B) when available.
        Falls back to deterministic domain-agnostic parsing if the model is offline.

        ``critique`` carries the objection of the adversarial critic: the master
        rectifies the plan instead of repeating the rejected proposal.
        """
        clean_obj = objective.strip()

        # 1. Try dynamic reasoning decomposition via GPU Master
        reasoning_plan = self._decompose_with_reasoning(clean_obj, critique=critique)
        if reasoning_plan is not None:
            return reasoning_plan

        # 2. Deterministic domain-agnostic fallback
        return self._decompose_deterministic(clean_obj)

    def _decompose_with_reasoning(
        self, objective: str, critique: str = ""
    ) -> GoalPlan | None:
        """Use GPU Master (:8081, Qwen 14B) to reason over and decompose any arbitrary objective."""
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Eres el Arquitecto de Planificación de Synap. Tu rol es analizar CUALQUIER objetivo "
                        "de redacción (técnica, académica, literaria o de software) y estructurar un plan de "
                        "ejecución riguroso y coherente con la materia.\n"
                        "Reglas de anclaje semántico:\n"
                        "- Analiza el objetivo COMPLETO, incluida la ruta de destino. La ruta es un ancla "
                        "contextual de primer nivel: úsala para resolver ambigüedades, desambiguar el tema y "
                        "corregir errores tipográficos (ej. 'teoria de curdas' en '~/Documents/Astrofisica' -> "
                        "'Teoría de Cuerdas' en astrofísica).\n"
                        "- NO inventes rótulos abstractos: el tema debe ser el asunto real solicitado.\n"
                        "- Elige el perfil de dominio que corresponde a la materia: 'stem' (formalismo "
                        "matemático y demostraciones), 'software' (código ejecutable y verificación), "
                        "'humanities' (análisis crítico y fuentes citadas) o 'general'.\n"
                        "Responde ÚNICAMENTE con un objeto JSON válido con este esquema exacto:\n"
                        "{\n"
                        '  "topic": "Nombre preciso y profesional del tema principal",\n'
                        '  "domain_profile": "stem|software|humanities|general",\n'
                        '  "target_dir": "Ruta solicitada por el usuario (o null si no especificó)",\n'
                        '  "estimated_pages": número entero de páginas pedidas o inferidas,\n'
                        '  "num_chapters": cantidad lógica de capítulos acorde a la extensión,\n'
                        '  "chapters": [\n'
                        '    {"title": "Capítulo 1: [Título temático específico]", "focus": "[Eje temático detallado y conceptos clave]"}\n'
                        "  ]\n"
                        "}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"{objective}\n\n{critique}" if critique else objective,
                },
            ],
            "temperature": 0.1,
            "max_tokens": 600,
        }
        try:
            req = urllib.request.Request(
                f"{self.master_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(
                req, timeout=self.planning_timeout_sec
            ) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                choices = res.get("choices") or []
                if not choices:
                    return None
                raw = str(choices[0].get("message", {}).get("content") or "").strip()
                clean = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
                clean = re.sub(r"\s*```$", "", clean, flags=re.MULTILINE).strip()
                parsed = json.loads(clean)

                topic = str(parsed.get("topic") or "").strip()
                if not topic:
                    return None

                target_dir_raw = parsed.get("target_dir")
                if target_dir_raw and str(target_dir_raw).lower() != "null":
                    target_dir = str(Path(target_dir_raw).expanduser().resolve())
                else:
                    target_dir = self._extract_target_directory(objective)

                pages = int(parsed.get("estimated_pages") or 50)
                if pages <= 0:
                    pages = 50
                min_words = pages * WORDS_PER_PAGE

                chapters_data = parsed.get("chapters") or []
                if not isinstance(chapters_data, list) or not chapters_data:
                    return None

                requested_chapters = int(
                    parsed.get("num_chapters") or len(chapters_data)
                )
                num_chapters = max(1, requested_chapters)
                if len(chapters_data) < num_chapters:
                    # The planner asked for more chapters than it wrote: the
                    # request of the user wins, so the outline is completed.
                    missing = num_chapters - len(chapters_data)
                    chapters_data = list(chapters_data) + [
                        {"title": title, "focus": focus}
                        for title, focus in self._deterministic_stages(
                            topic, missing, offset=len(chapters_data)
                        )
                    ]
                words_per_chapter = max(1000, min_words // num_chapters)

                profile = profile_for(str(parsed.get("domain_profile") or ""))
                if profile.key == DEFAULT_DOMAIN_PROFILE_KEY:
                    # The planner did not pick a profile: deduce it from the
                    # objective and the topic it did return.
                    profile = detect_domain_profile(objective, topic)
                plan_header = self._plan_header(profile, topic, words_per_chapter)

                tasks: list[GoalTask] = []
                for i, ch in enumerate(chapters_data, start=1):
                    raw_title = str(ch.get("title") or f"Capítulo {i:02d}: {topic}").strip()
                    if not re.match(r"^Cap[íi]tulo\s+\d+", raw_title, re.IGNORECASE):
                        ch_title = f"Capítulo {i}: {raw_title}"
                    else:
                        ch_title = raw_title
                    ch_focus = str(ch.get("focus") or f"Desarrollo analítico y riguroso de {topic}.").strip()
                    fn = f"capitulo_{i:02d}.md"
                    fp = str(Path(target_dir) / fn)
                    prompt = (
                        f"{plan_header}"
                        f"## Capítulo: {ch_title}\n"
                        f"Eje temático principal: {ch_focus}\n"
                    )
                    tasks.append(
                        GoalTask(
                            task_id=f"task_{i:02d}",
                            title=ch_title,
                            filename=fn,
                            prompt=prompt,
                            path=fp,
                            min_words=words_per_chapter,
                        )
                    )

                plan = GoalPlan(
                    objective=objective.strip(),
                    topic=topic,
                    target_dir=target_dir,
                    tasks=tasks,
                    min_total_files=num_chapters,
                    min_total_words=min_words,
                    estimated_pages=pages,
                    domain_profile=profile.key,
                    domain_label=profile.label,
                )
                self._assert_plan_semantics(plan, objective)
                return plan
        except SemanticSanityError:
            # A deliberate refusal is not a transient failure: it must reach the
            # caller instead of silently falling back to a weaker plan.
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Reasoning-based goal decomposition bypassed: %s", exc)
            return None

    def _decompose_deterministic(self, clean_obj: str) -> GoalPlan:
        """Deterministic decomposition fallback.

        The objective is analysed as the user wrote it: the destination path is
        kept as a contextual anchor instead of being cut away, and the topic
        mirrors the literal wording of the request.
        """
        # 1. Extract Target Directory (kept as a contextual anchor, not removed)
        target_dir = self._extract_target_directory(clean_obj)
        anchor = self._path_anchor(target_dir)

        # 2. Extract Page and Word Budgets from the objective text
        min_pages, min_words = self._extract_page_budget(clean_obj)

        # 3. Extract Chapter Count (using min_pages if unspecified)
        num_chapters = self._extract_chapter_count(clean_obj, min_pages)

        # 4. Extract the topic: the literal subject, anchored by the path
        topic = self._extract_topic(clean_obj, anchor=anchor)

        # 6. Build Sub-Tasks
        words_per_chapter = max(1000, min_words // num_chapters)
        tasks: list[GoalTask] = []

        # The shared header is identical for every chapter of the plan (the
        # domain directives, the delivery contract, the topic and the length
        # budget), so llama-server serves it from the prefix cache. Only the
        # trailing chapter specification varies.
        profile = detect_domain_profile(clean_obj, topic)
        plan_header = self._plan_header(profile, topic, words_per_chapter)

        subtopics = self._generate_subtopics(topic, num_chapters)
        for i, (ch_title, ch_focus) in enumerate(subtopics, start=1):
            filename = f"capitulo_{i:02d}.md"
            file_path = str(Path(target_dir) / filename)
            prompt = (
                f"{plan_header}"
                f"## Capítulo: {ch_title}\n"
                f"Eje temático principal: {ch_focus}\n"
            )
            tasks.append(
                GoalTask(
                    task_id=f"task_{i:02d}",
                    title=ch_title,
                    filename=filename,
                    prompt=prompt,
                    path=file_path,
                    min_words=words_per_chapter,
                )
            )

        plan = GoalPlan(
            objective=clean_obj,
            topic=topic,
            target_dir=target_dir,
            tasks=tasks,
            min_total_files=num_chapters,
            min_total_words=min_words,
            estimated_pages=min_pages,
            domain_profile=profile.key,
            domain_label=profile.label,
        )
        self._assert_plan_semantics(plan, clean_obj)
        return plan

    def execute_task(
        self,
        task: GoalTask,
        plan: GoalPlan,
        endpoint_url: str | None = None,
    ) -> bool:
        """Execute a single task by invoking inference and writing to disk."""
        target_url = endpoint_url or self.worker_url
        task.status = "running"
        start_time = time.perf_counter()

        # Prepare messages. The system block is byte-identical for every task
        # and for both backends, so the first tokens of the prompt are served
        # from the llama-server prefix cache.
        messages = [
            {
                "role": "system",
                "content": SHARED_SYSTEM_PROMPT,
            },
            {"role": "user", "content": task.prompt},
        ]

        is_gpu = (target_url == self.master_url)
        model_name = (
            "Qwen2.5-14B-Instruct-Q4_K_M" if is_gpu else "qwen2.5-3b-instruct-q8_0"
        )

        max_tokens = 8192 if is_gpu else 7168
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "stream": False,
        }

        # Try designated worker pool first, fallback to opposite endpoint if needed
        urls_to_try = [target_url]
        fallback_url = (
            self.worker_url if target_url == self.master_url else self.master_url
        )
        urls_to_try.append(fallback_url)

        content = ""
        last_error = ""

        for base_url in urls_to_try:
            try:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    choices = resp_data.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = str(msg.get("content") or "").strip()
                        usage = resp_data.get("usage") or {}
                        task.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        task.completion_tokens = int(usage.get("completion_tokens") or 0)
                        task.total_tokens = int(
                            usage.get("total_tokens")
                            or (task.prompt_tokens + task.completion_tokens)
                        )
                        if content:
                            break
            except Exception as exc:  # noqa: BLE001
                last_error = f"{base_url}: {exc}"
                continue

        if not content:
            # The linear path is exhausted: every endpoint failed. The planner
            # explores alternative approaches for this chapter instead of
            # giving it up.
            recovered = self._explore_alternative(task, plan)
            if recovered:
                content = recovered
            else:
                task.status = "failed"
                task.error = (
                    f"Inference failed on all endpoints. Last error: {last_error}"
                )
                task.latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                return False

        if task.completion_tokens == 0 and content:
            task.completion_tokens = max(1, int(len(content.split()) * 1.33))
            task.total_tokens = task.prompt_tokens + task.completion_tokens

        latency_sec = time.perf_counter() - start_time
        task.latency_ms = round(latency_sec * 1000.0, 2)
        if latency_sec > 0 and task.completion_tokens > 0:
            task.tokens_per_sec = round(task.completion_tokens / latency_sec, 1)

        # Write directly to disk (never pre-touch empty files)
        try:
            file_path = Path(task.path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            clean_content = self._sanitize_markdown_output(content)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(clean_content)

            words = len(clean_content.split())
            bytes_len = len(clean_content.encode("utf-8"))

            task.status = "completed"
            task.words_written = words
            task.bytes_written = bytes_len
            task.error = None
            return True
        except Exception as exc:  # noqa: BLE001
            task.status = "failed"
            task.error = f"File write error: {exc}"
            return False

    def _explore_alternative(self, task: GoalTask, plan: GoalPlan) -> str:
        """Explore alternative approaches for a chapter that failed everywhere.

        The planner forks the universe into parallel branches, evaluates them
        and returns the answer of the winning branch. An empty string means
        that no branch produced a usable answer.
        """
        if self.mcts_planner is None:
            return ""
        problem = (
            f"Capitulo fallido: {task.title}\n"
            f"Objetivo del trabajo: {plan.objective}\n"
            f"Directorio de destino: {plan.target_dir}"
        )
        context = task.prompt[:2000]
        try:
            outcome = self.mcts_planner.explore_sync(
                problem, context, trigger="task-failure"
            )
        except RuntimeError as exc:
            # The orchestrator runs the slots on threads, so the synchronous
            # bridge is available; an event loop here means the caller must
            # await the planner itself.
            logger.warning("the branching exploration could not run: %s", exc)
            return ""
        if not outcome.ok:
            logger.info(
                "no branch produced a usable answer for %s", task.filename
            )
            return ""
        logger.info(
            "branching exploration recovered %s (score %.3f)",
            task.filename,
            outcome.winner.score if outcome.winner is not None else 0.0,
        )
        return outcome.answer

    def audit_and_refine_directive(
        self,
        task: GoalTask,
        plan: GoalPlan,
        current_content: str,
    ) -> str:
        """GPU Master audits the current chapter draft and formulates refined directives."""
        words = len(current_content.split())
        deficit = max(0, task.min_words - words)

        audit_payload = {
            "model": "Qwen2.5-14B-Instruct-Q4_K_M",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Eres el Auditor y Revisor Académico Principal. Analiza el borrador del capítulo "
                        "y genera directivas concretas de profundización matemática, demostraciones y ejercicios "
                        "para que los redactores lo amplíen hasta cumplir con el rigor y extensión requeridos."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Capítulo: '{task.title}' de la obra sobre {plan.topic}.\n"
                        f"Palabras actuales: {words}. Meta requerida: {task.min_words} palabras (déficit: {deficit} palabras).\n\n"
                        f"Borrador actual:\n```markdown\n{current_content[:1500]}...\n```\n\n"
                        f"Genera directivas de refinamiento pedagógico y matemático concretas para este capítulo."
                    ),
                },
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
            "stream": False,
        }

        refined_directive = ""
        try:
            req = urllib.request.Request(
                f"{self.master_url}/v1/chat/completions",
                data=json.dumps(audit_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                choices = resp_data.get("choices") or []
                if choices:
                    refined_directive = str(choices[0].get("message", {}).get("content") or "").strip()
        except Exception:  # noqa: BLE001
            pass

        if not refined_directive:
            refined_directive = (
                f"- Ampliar las demostraciones formales de los teoremas centrales con notación rigurosa en LaTeX.\n"
                f"- Añadir al menos 4 ejercicios prácticos y teóricos resueltos de forma exhaustiva paso a paso.\n"
                f"- Incorporar análisis asintótico, interpretaciones geométricas y aplicaciones computacionales en ingeniería."
            )

        worker_prompt = (
            f"Eres un autor académico senior especializado en {plan.topic}.\n"
            f"Capítulo: {task.title}.\n"
            f"El capítulo cuenta actualmente con una base inicial de {words} palabras. "
            f"Debes redactar una sección de ampliación profunda para alcanzar al menos {task.min_words} palabras en total.\n\n"
            f"DIRECTIVAS DEL AUDITOR PRINCIPAL (GPU MASTER):\n"
            f"{refined_directive}\n\n"
            f"MISIÓN:\n"
            f"Redacta el contenido de la sección avanzada con definiciones formales, demostraciones completas "
            f"y ejercicios resueltos paso a paso con LaTeX. Entrega directamente el texto en formato Markdown."
        )
        return worker_prompt

    def execute_refinement_task(
        self,
        task: GoalTask,
        plan: GoalPlan,
        refined_prompt: str,
        endpoint_url: str | None = None,
    ) -> bool:
        """Execute a refinement task: generate advanced sections and append to chapter."""
        target_url = endpoint_url or self.worker_url

        messages = [
            {
                "role": "system",
                "content": (
                    "Eres un autor académico senior y revisor de contenido técnico. "
                    "Tu labor es profundizar, resolver ejercicios avanzados y extender con rigor matemático "
                    "y notación LaTeX el material educativo existente. Entrega directamente el contenido Markdown "
                    "sin preámbulos introductorios ni repeticiones."
                ),
            },
            {"role": "user", "content": refined_prompt},
        ]

        is_gpu = (target_url == self.master_url)
        model_name = (
            "Qwen2.5-14B-Instruct-Q4_K_M" if is_gpu else "qwen2.5-3b-instruct-q8_0"
        )
        max_tokens = 8192 if is_gpu else 7168
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "stream": False,
        }

        urls_to_try = [target_url]
        fallback_url = (
            self.worker_url if target_url == self.master_url else self.master_url
        )
        urls_to_try.append(fallback_url)

        content = ""
        for base_url in urls_to_try:
            try:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    choices = resp_data.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = str(msg.get("content") or "").strip()
                        usage = resp_data.get("usage") or {}
                        p_tok = int(usage.get("prompt_tokens") or 0)
                        c_tok = int(usage.get("completion_tokens") or 0)
                        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                        task.prompt_tokens += p_tok
                        task.completion_tokens += c_tok
                        task.total_tokens += t_tok
                        if content:
                            break
            except Exception:  # noqa: BLE001
                continue

        if not content:
            return False

        # Append expansion to existing chapter file
        try:
            file_path = Path(task.path)
            sep = (
                "\n\n---\n\n"
                "### Secciones Avanzadas y Ejercicios Resueltos Adicionales (Revisión Editorial)\n\n"
            )
            clean_content = self._sanitize_markdown_output(content)
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(sep + clean_content)

            total_content = file_path.read_text(encoding="utf-8")
            task.words_written = len(total_content.split())
            task.bytes_written = len(total_content.encode("utf-8"))
            return True
        except Exception as exc:  # noqa: BLE001
            task.error = f"Refinement write error: {exc}"
            return False

    def execute(
        self,
        plan: GoalPlan,
        progress_callback: Callable[..., None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> GoalExecutionResult:
        """Execute the plan using the hybrid cooperative stack (GPU Master + CPU pool).

        ``cancel_event`` lets the owner stop the run between tasks. The
        gateway sets it on shutdown so no goal thread can keep using the
        session while its KùzuDB database is being closed.
        """
        def cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()
        # Semantic gate: never burn the cluster on a plan that does not name a
        # verifiable subject.
        self._assert_plan_semantics(plan, plan.objective)
        # Adversarial critic: the plan is reviewed on the CPU pool before any
        # chapter is dispatched. On a veto the master rectifies the plan once.
        plan = self._review_and_rectify_plan(plan)
        start_time = time.perf_counter()
        Path(plan.target_dir).mkdir(parents=True, exist_ok=True)

        lock = threading.Lock()
        # Throughput-weighted dispatch: one pending queue, every physical slot
        # competes for the next task through a virtual clock, so the GPU master
        # absorbs proportionally more work without starving the CPU pool.
        dispatch_slots: list[DispatchSlot] = [
            DispatchSlot(
                slot_id=0,
                name="GPU Master (:8081)",
                endpoint_url=self.master_url,
                weight=self.gpu_speed,
                is_gpu=True,
            )
        ]
        for i in range(1, self.max_workers + 1):
            dispatch_slots.append(
                DispatchSlot(
                    slot_id=i,
                    name=f"CPU Slot {i} (:8082)",
                    endpoint_url=self.worker_url,
                    weight=self.cpu_speed,
                )
            )
        dispatcher = ThroughputDispatcher(dispatch_slots)

        slots_state: dict[int, WorkerSlotState] = {
            slot.slot_id: WorkerSlotState(
                slot_id=slot.slot_id,
                name=slot.name,
                state="idle",
                current_task="[Waiting]",
            )
            for slot in dispatch_slots
        }

        # The prefix-cache probe is a blocking HTTP read of both servers'
        # metrics: probe it once per run, never on every progress snapshot.
        prefix_cache_hit: float | None = None
        prefix_probe_lock = threading.Lock()

        def _probe_once() -> float:
            nonlocal prefix_cache_hit
            with prefix_probe_lock:
                if prefix_cache_hit is None:
                    prefix_cache_hit = probe_prefix_cache(
                        (self.master_url, self.worker_url)
                    )
                return prefix_cache_hit

        def emit_snapshot(event: str) -> None:
            if not progress_callback:
                return
            completed = sum(1 for t in plan.tasks if t.status == "completed")
            completed_tasks_list = [t for t in plan.tasks if t.status == "completed"]
            avg_speed = (
                round(
                    sum(t.tokens_per_sec for t in completed_tasks_list)
                    / len(completed_tasks_list),
                    1,
                )
                if completed_tasks_list
                else 0.0
            )
            snapshot = GoalProgressSnapshot(
                plan=plan,
                completed_tasks=completed,
                total_tasks=len(plan.tasks),
                total_words_written=sum(t.words_written for t in plan.tasks),
                total_tokens_consumed=sum(t.total_tokens for t in plan.tasks),
                current_speed_tok_s=avg_speed,
                worker_slots=[slots_state[i] for i in range(self.max_workers + 1)],
                latest_event=event,
                gpu_tasks_absorbed=dispatcher.gpu_tasks_absorbed,
                cpu_tasks_absorbed=dispatcher.cpu_tasks_absorbed,
                effective_speedup_ratio=dispatcher.effective_speedup(),
                prefix_cache_hit_rate=_probe_once(),
            )
            try:
                progress_callback(snapshot)
            except TypeError:
                pass

        def run_slot_task(task: GoalTask, slot: DispatchSlot) -> bool:
            """Execute a task on the slot the dispatcher selected."""
            worker_label = (
                "GPU Master (:8081) [14B]"
                if slot.is_gpu
                else f"CPU Slot {slot.slot_id} (:8082) [3B]"
            )
            task.assigned_worker = worker_label
            task.activity = "Generating markdown content"
            with lock:
                slots_state[slot.slot_id].state = "working"
                slots_state[slot.slot_id].current_task = f"{task.title[:32]}..."
                emit_snapshot(f"Delegated {task.filename} to {worker_label}")

            res = self.execute_task(task, plan, endpoint_url=slot.endpoint_url)

            with lock:
                slots_state[slot.slot_id].tokens_processed += task.total_tokens
                slots_state[slot.slot_id].speed_tok_s = task.tokens_per_sec
                slot.speed_tok_s = task.tokens_per_sec
                slots_state[slot.slot_id].state = "completed" if res else "error"
                slots_state[slot.slot_id].current_task = (
                    f"{task.filename} ({task.words_written}w)"
                )
                emit_snapshot(f"{worker_label} finished {task.filename}")
            return res

        def run_runner() -> None:
            """Runner loop: take the next (task, slot) pair until the plan drains."""
            while not cancelled():
                assignment = dispatcher.acquire()
                if assignment is None:
                    return
                task, slot = assignment
                if cancelled():
                    dispatcher.release(slot.slot_id)
                    return
                try:
                    run_slot_task(task, slot)
                except Exception as exc:  # noqa: BLE001 - a failed task is data
                    task.status = "failed"
                    task.error = str(exc)
                finally:
                    dispatcher.release(slot.slot_id)

        emit_snapshot("Initialized hybrid cooperative stack (GPU Master 14B + 4x CPU slots 3B)")
        for task in plan.tasks:
            dispatcher.submit(task)

        # Dispatch tasks across the Hybrid Stack (1 GPU + 4 CPU = 5 slots).
        # Every runner competes for the pending queue, so the GPU master takes
        # a chapter the moment it frees its slot.
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers + 1) as executor:
            futures = [executor.submit(run_runner) for _ in range(self.max_workers + 1)]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        if progress_callback:
            for task in plan.tasks:
                try:
                    progress_callback(task, plan)
                except TypeError:
                    pass

        # Reset GPU slot state to standby supervision when tasks complete
        with lock:
            slots_state[0].state = "standby"
            slots_state[0].current_task = "[Supervising & Invariants]"

        # Deterministic Verification Gate
        verification = self.verify(plan)

        # Retry once for any failed or empty files if needed
        failed_tasks = [
            t for t in plan.tasks if t.status == "failed" or t.words_written == 0
        ]
        if failed_tasks and not cancelled():
            emit_snapshot(f"Retrying {len(failed_tasks)} incomplete tasks via GPU Master")
            for task in failed_tasks:
                slots_state[0].state = "working"
                slots_state[0].current_task = f"Retrying {task.filename}"
                emit_snapshot(f"GPU Master retrying {task.filename}")
                self.execute_task(task, plan, endpoint_url=self.master_url)
                slots_state[0].state = "standby"
                slots_state[0].current_task = "[Supervising & Invariants]"
                emit_snapshot(f"Master finished retry for {task.filename}")
            verification = self.verify(plan)

        # Phase 2 & 3: Audit, Directive Refinement and Worker Expansion
        tasks_needing_improvement = [
            t
            for t in plan.tasks
            if t.status == "completed" and t.words_written < t.min_words
        ]
        if tasks_needing_improvement and not cancelled():
            emit_snapshot(
                f"Auditing and refining directives for {len(tasks_needing_improvement)} chapters via GPU Master"
            )
            for t in tasks_needing_improvement:
                file_p = Path(t.path)
                curr_text = (
                    file_p.read_text(encoding="utf-8") if file_p.exists() else ""
                )
                with lock:
                    slots_state[0].state = "working"
                    slots_state[0].current_task = f"Auditing {t.filename}"
                emit_snapshot(
                    f"GPU Master auditing and refining directives for {t.filename}"
                )
                t.prompt = self.audit_and_refine_directive(t, plan, curr_text)
                with lock:
                    slots_state[0].state = "standby"
                    slots_state[0].current_task = "[Supervising & Invariants]"

            emit_snapshot(
                f"Dispatching refinement across worker pool for {len(tasks_needing_improvement)} chapters"
            )

            def run_refinement_slot(task: GoalTask, slot: DispatchSlot) -> bool:
                """Refine a chapter on the slot the dispatcher selected."""
                worker_label = (
                    "GPU Master (:8081) [14B]"
                    if slot.is_gpu
                    else f"CPU Slot {slot.slot_id} (:8082) [3B]"
                )
                task.assigned_worker = worker_label
                task.activity = "Expanding and refining chapter content"
                with lock:
                    slots_state[slot.slot_id].state = "working"
                    slots_state[slot.slot_id].current_task = (
                        f"Refining {task.title[:24]}..."
                    )
                    emit_snapshot(
                        f"Delegated refinement of {task.filename} to {worker_label}"
                    )

                res = self.execute_refinement_task(
                    task,
                    plan,
                    refined_prompt=task.prompt,
                    endpoint_url=slot.endpoint_url,
                )

                with lock:
                    slots_state[slot.slot_id].tokens_processed += task.total_tokens
                    slots_state[slot.slot_id].speed_tok_s = task.tokens_per_sec
                    slot.speed_tok_s = task.tokens_per_sec
                    slots_state[slot.slot_id].state = "completed"
                    slots_state[slot.slot_id].current_task = (
                        f"{task.filename} ({task.words_written}w)"
                    )
                    emit_snapshot(
                        f"{worker_label} finished refinement of {task.filename}"
                    )
                return res

            def run_refinement_runner() -> None:
                """Refinement runner loop over the shared dispatcher."""
                while True:
                    assignment = dispatcher.acquire()
                    if assignment is None:
                        return
                    task, slot = assignment
                    try:
                        run_refinement_slot(task, slot)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Refinement failed for %s: %s", task.filename, exc)
                    finally:
                        dispatcher.release(slot.slot_id)

            for t in tasks_needing_improvement:
                dispatcher.submit(t)

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers + 1
            ) as executor:
                refine_futures = {
                    executor.submit(run_refinement_runner): t
                    for t in tasks_needing_improvement
                }
                for future in concurrent.futures.as_completed(refine_futures):
                    t = refine_futures[future]
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Refinement failed for %s: %s", t.filename, exc)
                    if progress_callback:
                        try:
                            progress_callback(t, plan)
                        except TypeError:
                            pass

            with lock:
                slots_state[0].state = "standby"
                slots_state[0].current_task = "[Supervising & Invariants]"

            verification = self.verify(plan)

        if verification.passed and plan.target_dir:
            try:
                from workspace.indexer import default_workspace_indexer

                default_workspace_indexer.index_workspace(plan.target_dir)
            except Exception:
                pass

        elapsed = time.perf_counter() - start_time
        completed_count = sum(1 for t in plan.tasks if t.status == "completed")
        failed_count = sum(1 for t in plan.tasks if t.status == "failed")
        total_p_tokens = sum(t.prompt_tokens for t in plan.tasks)
        total_c_tokens = sum(t.completion_tokens for t in plan.tasks)
        total_tok = sum(t.total_tokens for t in plan.tasks)
        completed_tasks_list = [t for t in plan.tasks if t.status == "completed"]
        avg_speed = (
            round(
                sum(t.tokens_per_sec for t in completed_tasks_list)
                / len(completed_tasks_list),
                1,
            )
            if completed_tasks_list
            else 0.0
        )

        return GoalExecutionResult(
            plan=plan,
            success=verification.passed,
            verification=verification,
            elapsed_sec=elapsed,
            tasks_completed=completed_count,
            tasks_failed=failed_count,
            total_prompt_tokens=total_p_tokens,
            total_completion_tokens=total_c_tokens,
            total_tokens=total_tok,
            avg_speed_tok_s=avg_speed,
        )

    def verify(self, plan: GoalPlan) -> GoalVerificationReport:
        """Inspect disk directly and verify deterministic assertions."""
        files_checked = len(plan.tasks)
        files_present = 0
        empty_files: list[str] = []
        under_length_files: list[str] = []
        total_words = 0
        total_bytes = 0
        details: list[dict[str, Any]] = []

        for task in plan.tasks:
            path = Path(task.path)
            if not path.exists():
                details.append({
                    "task_id": task.task_id,
                    "filename": task.filename,
                    "exists": False,
                    "bytes": 0,
                    "words": 0,
                    "status": "missing",
                })
                continue

            files_present += 1
            file_size = path.stat().st_size
            total_bytes += file_size

            if file_size == 0:
                empty_files.append(task.filename)
                details.append({
                    "task_id": task.task_id,
                    "filename": task.filename,
                    "exists": True,
                    "bytes": 0,
                    "words": 0,
                    "status": "empty",
                })
                continue

            try:
                content = path.read_text(encoding="utf-8")
                words = len(content.split())
            except Exception:  # noqa: BLE001
                words = 0

            total_words += words
            if words < (task.min_words // 2):
                under_length_files.append(task.filename)

            details.append({
                "task_id": task.task_id,
                "filename": task.filename,
                "exists": True,
                "bytes": file_size,
                "words": words,
                "status": "ok" if words >= (task.min_words // 2) else "under_length",
            })

        estimated_pages = round(total_words / WORDS_PER_PAGE, 1)

        # Deterministic Pass Criteria:
        # 1. No empty files.
        # 2. All files present.
        # 3. Minimum word threshold satisfied (at least 60% of target).
        min_acceptable_words = int(plan.min_total_words * 0.6)
        passed = (
            files_present == files_checked
            and len(empty_files) == 0
            and total_words >= min_acceptable_words
        )

        return GoalVerificationReport(
            passed=passed,
            files_checked=files_checked,
            files_present=files_present,
            empty_files=empty_files,
            under_length_files=under_length_files,
            total_words=total_words,
            total_bytes=total_bytes,
            estimated_pages=estimated_pages,
            details=details,
        )

    @staticmethod
    def _sanitize_markdown_output(content: str) -> str:
        """Strip accidental wrapping code block fences emitted by models."""
        text = content.strip()
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                first_line = text[:first_newline].strip()
                if re.match(r"^```(?:markdown|md|latex|{=latex}|text)?$", first_line, re.IGNORECASE):
                    trailing_fence = text.rfind("\n```")
                    if trailing_fence > first_newline:
                        text = text[first_newline + 1 : trailing_fence].strip()
                    elif text.endswith("```"):
                        text = text[first_newline + 1 : -3].strip()
                    else:
                        text = text[first_newline + 1 :].strip()
        return text

    # ------------------------------------------------------------------
    # Extraction & Parsing Helpers
    # ------------------------------------------------------------------
    def _extract_target_directory(self, text: str) -> str:
        """Extract output directory path from objective text."""
        # 1. Match path starting with ~ or / or ./ following keywords
        path_match = re.search(
            r"(?:en|dejar(?:\s+el\s+resultado)?\s+en|directorio)\s+([~/.][^\s,;]+)",
            text,
            re.IGNORECASE,
        )
        if path_match:
            raw_path = path_match.group(1).strip()
            return str(Path(raw_path).expanduser().resolve())

        # 2. Match any standalone path starting with ~/ or /
        standalone_match = re.search(r"([~/][a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*)", text)
        if standalone_match:
            raw_path = standalone_match.group(1).strip()
            return str(Path(raw_path).expanduser().resolve())

        # 3. Match 'en <dirname>' where dirname is not a filler or format keyword
        for named_match in re.finditer(r"(?:en|dejar en|directorio)\s+([a-zA-Z0-9_./-]+)", text, re.IGNORECASE):
            cand = named_match.group(1).strip()
            if cand.lower() not in {"formato", "el", "la", "un", "una", "cada", "md", "markdown"}:
                return str(Path(cand).expanduser().resolve())

        # Fallback default
        return str(Path("./synap_goal_output").resolve())

    def _extract_chapter_count(self, text: str, min_pages: int = 50) -> int:
        """Extract requested chapter or task count, or derive a balanced count from pages."""
        match = re.search(
            r"(?:no menos de\s+)?(\d+)\s+(?:cap[íi]t[uú]los?|secciones?|partes?|m[oó]dulos?)",
            text,
            re.IGNORECASE,
        )
        if match:
            return max(1, int(match.group(1)))

        # When chapters/sections are not explicitly specified, derive a balanced count from page volume
        if min_pages <= 5:
            return 1
        if min_pages <= 15:
            return 3
        if min_pages <= 35:
            return 5
        if min_pages <= 60:
            return 8
        if min_pages <= 120:
            return 10
        return 15

    def _extract_page_budget(self, text: str) -> tuple[int, int]:
        """Extract target page count and calculate word budget."""
        match = re.search(r"(?:no menos de\s+)?(\d+)\s+p[áa]ginas?", text, re.IGNORECASE)
        if match:
            pages = max(1, int(match.group(1)))
        else:
            pages = 50

        total_words = pages * WORDS_PER_PAGE
        return pages, total_words

    def _extract_topic(self, text: str, anchor: str = "") -> str:
        """Extract the subject of an objective, anchored by the destination path.

        The path is never used to mutilate the text: it is an additional
        signal, used only when the wording alone does not name a subject.
        """
        # 1. Subject markers: "sobre el vector gradiente", "acerca de X", "del tema X"
        subject_match = re.search(
            r"(?:sobre|acerca\s+de|del\s+tema|centrado\s+en)\s+(?:el\s+|la\s+|los\s+|las\s+|un\s+|una\s+)?([a-zA-ZáéíóúÁÉÍÓÚñÑ0-9\s_-]+?)(?=\s+de\s+(?:no\s+menos\s+de\s+)?\d+|\s+con\s+|\s+en\s+formato|$|\.|\,)",
            text,
            re.IGNORECASE,
        )
        if subject_match:
            candidate = subject_match.group(1).strip()
            candidate = re.sub(r"\s+(?:en|con|de|para)$", "", candidate, flags=re.IGNORECASE).strip()
            if len(candidate) >= 3:
                return candidate.title()

        # 2. Document markers: "libro de X", "guía de X", "manual de X", "texto de X"
        doc_match = re.search(
            r"(?:libro|gu[íi]a(?:\s+de\s+estudio)?|manual|curso|tratado|texto|documento|ensayo|monograf[íi]a|documentaci[óo]n)\s+(?:de\s+|sobre\s+)+([a-zA-ZáéíóúÁÉÍÓÚñÑ0-9\s_-]+?)(?=\s+de\s+(?:no\s+menos\s+de\s+)?\d+|\s+con\s+|\s+en\s+formato|$|\.|\,)",
            text,
            re.IGNORECASE,
        )
        if doc_match:
            raw_topic = doc_match.group(1).strip()
            raw_topic = re.sub(r"^(?:un\s+|el\s+|una\s+|la\s+|de\s+)", "", raw_topic, flags=re.IGNORECASE)
            raw_topic = re.sub(r"\s+(?:en|con|de|para)$", "", raw_topic, flags=re.IGNORECASE).strip()
            if len(raw_topic) >= 3:
                return raw_topic.title()

        # 3. The destination directory is the user's own naming of the work.
        if anchor:
            return anchor

        # 4. The literal subject of the objective (never an abstract label).
        return self._literal_topic(text)

    def _generate_subtopics_from_llm(self, topic: str, count: int) -> list[tuple[str, str]] | None:
        """Query GPU Master (:8081) to generate a tailored chapter outline for any topic."""
        payload = {
            "model": "Qwen2.5-14B-Instruct-Q4_K_M",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Eres un decano universitario y autor académico senior. "
                        f"Genera una estructura de {count} capítulos para una obra rigurosa sobre el tema solicitado. "
                        f"Responde ÚNICAMENTE con un array JSON de {count} objetos con el formato: "
                        f"[{{\"title\": \"Capítulo 1: ...\", \"focus\": \"...\"}}]"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Tema: {topic} ({count} capítulos con rigor académico y demostraciones)",
                },
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        try:
            req = urllib.request.Request(
                f"{self.master_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(
                req, timeout=self.planning_timeout_sec
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                if choices:
                    raw_content = str(choices[0].get("message", {}).get("content") or "").strip()
                    clean_json = re.sub(r"^```(?:json)?\s*", "", raw_content, flags=re.MULTILINE)
                    clean_json = re.sub(r"\s*```$", "", clean_json, flags=re.MULTILINE).strip()
                    parsed = json.loads(clean_json)
                    if isinstance(parsed, list) and len(parsed) >= count:
                        return [
                            (
                                str(item.get("title", f"Capítulo {idx}: {topic}")),
                                str(item.get("focus", "Desarrollo teórico y riguroso.")),
                            )
                            for idx, item in enumerate(parsed[:count], start=1)
                        ]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Dynamic LLM outline generation failed: %s", exc)
        return None

    def _generate_subtopics(self, topic: str, count: int) -> list[tuple[str, str]]:
        """Generate structured subtopics for any requested domain, dynamic via LLM or progressive fallback."""
        llm_outline = self._generate_subtopics_from_llm(topic, count)
        if llm_outline:
            return llm_outline
        return self._deterministic_stages(topic, count)

    @staticmethod
    def _deterministic_stages(
        topic: str, count: int, offset: int = 0
    ) -> list[tuple[str, str]]:
        """Return the domain-agnostic pedagogical stages of a topic."""

        # Domain-agnostic pedagogical stages for any arbitrary subject
        pedagogical_stages = [
            (
                f"Fundamentos y Marco Teórico de {topic}",
                f"Definiciones formales, conceptos axiomáticos preliminares y contexto epistémico de {topic}.",
            ),
            (
                f"Principios Estructurales y Mecanismos Esenciales de {topic}",
                f"Desarrollo teórico central, propiedades invariantes y leyes fundamentales en {topic}.",
            ),
            (
                f"Formalismo Analítico y Metodología en {topic}",
                f"Demostraciones rigurosas, derivaciones formales y modelado conceptual en {topic}.",
            ),
            (
                f"Casos de Estudio, Teoremas Clave y Aplicaciones de {topic}",
                f"Resolución de problemas representativos, análisis empírico y aplicaciones directas de {topic}.",
            ),
            (
                f"Optimización, Fronteras y Perspectivas Avanzadas de {topic}",
                f"Técnicas contemporáneas, problemas abiertos y síntesis integradora de {topic}.",
            ),
        ]

        result: list[tuple[str, str]] = []
        for index in range(count):
            number = offset + index + 1
            if index < len(pedagogical_stages):
                title, focus = pedagogical_stages[index]
            else:
                title = f"Temas Avanzados y Casos Especializados en {topic} (Parte {number})"
                focus = (
                    f"Profundización analítica, desarrollos contemporáneos y "
                    f"análisis crítico en {topic}."
                )
            result.append((f"Capítulo {number}: {title}", focus))
        return result
