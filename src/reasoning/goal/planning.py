"""Planning concern: decomposition, semantic gate and topic extraction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import unicodedata
from typing import Final
import urllib.request

from reasoning.adversarial_critic import AdversarialCritic
from inference.config import MAIN_MODEL
from reasoning.goal.dispatch import GoalTask
from reasoning.goal.models import (
    DEFAULT_DOMAIN_PROFILE_KEY,
    DOMAIN_PROFILES,
    WORDS_PER_PAGE,
    DomainProfile,
    GoalPlan,
    profile_for,
)

logger = logging.getLogger("synap.reasoning.goal_orchestrator")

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


class PlanningMixin:
    """Planning concern of :class:`GoalOrchestrator`."""

    master_url: str
    planning_timeout_sec: float
    critic: AdversarialCritic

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
            "model": MAIN_MODEL,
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
                    "content": f"Tema: {topic} ({count} capítulos con rigor académico y evidencia verificable)",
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
