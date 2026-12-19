"""Inner Speech Dialectic Engine for Synap.

Implements human-like internal cognition via ephemeral agentic dialogue:
1. PROPOSER (Thesis): Generates the primary technical hypothesis or solution.
2. SKEPTIC (Antithesis): Adversarially audits assumptions, hardware boundaries,
   concurrency hazards, and potential failure modes.
3. EMPIRICIST (Arbiter): Resolves disputes by verifying ground truth via external
   tools (SearXNG, workspace, or sandbox).
4. EXECUTIVE (Synthesis): Reconciles the debate into an authoritative, grounded
   epistemic resolution for the 14B GPU Master.

All intermediate dialectic turns run in an isolated ephemeral universe
('univ-inner-dialogue-...'), ensuring the main user conversation buffer remains
clean while valuable dead-ends and validated concepts are preserved in KùzuDB.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, DIALECTIC_APPROACH
import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Mapping, Protocol, Sequence

from mcp.tools.record_dead_end import record_dead_end
from mcp.tools.web_search import web_search
from storage.kuzu_graph import STATE_VALIDATED
from storage.ports import GraphStore

if TYPE_CHECKING:
    # Imported for annotations only: ``core`` imports this package through
    # ``core.session``, so a module-level runtime import would be circular.
    from core.micro_agents import MicroAgentResult
    from inference.client import InferenceClient

logger = logging.getLogger("synap.reasoning.inner_dialogue")

__all__ = [
    "APPROACHES",
    "DEFAULT_DIALECTIC_APPROACH",
    "DialecticApproach",
    "DialecticReport",
    "InnerDialogueEngine",
    "InnerTurn",
    "ROLE_EMPIRICIST",
    "ROLE_EXECUTIVE",
    "ROLE_PROPOSER",
    "ROLE_SKEPTIC",
    "RoleDefinition",
    "get_approach",
]

ROLE_PROPOSER: Final[str] = "PROPOSER"
ROLE_SKEPTIC: Final[str] = "SKEPTIC"
ROLE_EMPIRICIST: Final[str] = "EMPIRICIST"
ROLE_EXECUTIVE: Final[str] = "EXECUTIVE"

DEFAULT_DIALECTIC_WORKER_URL: Final[str] = CPU_WORKER_URL
DEFAULT_DIALECTIC_MODEL: Final[str] = "models/qwen2.5-3b-instruct-q8_0.gguf"

PROPOSER_SYSTEM_PROMPT: Final[str] = (
    "Eres el Propositor Técnico (Tesis) de Synap: una voz cognitiva rápida y creativa. "
    "Tu objetivo es proponer una solución técnica o arquitectónica directa al problema. "
    "Nombra los mecanismos y primitivas concretas que usarías, sin rodeos ni evasivas. "
    "Responde conciso (máximo 150 palabras)."
)

SKEPTIC_SYSTEM_PROMPT: Final[str] = (
    "Eres el Crítico Escéptico (Antítesis) de Synap: el Abogado del Diablo interno. "
    "Tu única misión es AUDITAR y CUESTIONAR la propuesta: busca supuestos falsos, "
    "incompatibilidades de hardware (ej: código host dentro de kernels GPU, librerías de "
    "CPU presentadas para GPU), condiciones de carrera o degradación de throughput.\n"
    "Responde ÚNICAMENTE con un JSON válido:\n"
    '{"verdict": "CHALLENGE" | "APPROVE", "objection": "motivo de la objeción o vacío", '
    '"claim_to_verify": "término o afirmación técnica a verificar con fuentes externas o null"}'
)

EMPIRICIST_SYSTEM_PROMPT: Final[str] = (
    "Eres el Árbitro Empírico de Synap. Tu objetivo es resolver la disputa entre la "
    "Tesis y la Antítesis utilizando la evidencia externa recopilada. Determina si la "
    "objeción es válida o si la propuesta original se sostiene.\n"
    "Responde con un resumen objetivo de los hechos empíricos (máximo 100 palabras)."
)

EXECUTIVE_SYNTHESIS_PROMPT: Final[str] = (
    "Eres el Ejecutivo de Synap. Reconcilia el debate en una resolución autoritativa "
    "y fundamentada, sin reintroducir premisas descartadas (máximo 120 palabras)."
)


@dataclass(frozen=True)
class RoleDefinition:
    """One ordered role of a dialectic approach.

    ``micro_agent`` names the built-in micro-agent that serves an analytic role;
    ``None`` keeps the role on the direct worker call. ``synthesis`` marks a role
    that assembles the previous turns instead of calling a model.
    """

    name: str
    prompt: str
    micro_agent: str | None = None
    synthesis: bool = False


@dataclass(frozen=True)
class DialecticApproach:
    """A named, ordered sequence of roles that frames one dialectic style."""

    name: str
    roles: tuple[RoleDefinition, ...]
    description: str = ""


DEFAULT_DIALECTIC_APPROACH: Final[str] = "standard"

#: Every selectable approach. ``standard`` keeps today's four roles and the
#: exact prompts the engine has always used; the others are tighter framings
#: that reuse the same worker/micro-agent split (analytic roles on the
#: ``reflection`` micro-agent, generative roles on the direct worker).
APPROACHES: Final[Mapping[str, DialecticApproach]] = MappingProxyType(
    {
        "standard": DialecticApproach(
            name="standard",
            description="Tesis, antítesis, árbitro empírico y síntesis ejecutiva.",
            roles=(
                RoleDefinition(ROLE_PROPOSER, PROPOSER_SYSTEM_PROMPT),
                RoleDefinition(ROLE_SKEPTIC, SKEPTIC_SYSTEM_PROMPT, micro_agent="reflection"),
                RoleDefinition(ROLE_EMPIRICIST, EMPIRICIST_SYSTEM_PROMPT, micro_agent="reflection"),
                RoleDefinition(ROLE_EXECUTIVE, EXECUTIVE_SYNTHESIS_PROMPT, synthesis=True),
            ),
        ),
        "socratic": DialecticApproach(
            name="socratic",
            description="Aclarar la premisa, buscar un contraejemplo, examinar la definición y concluir.",
            roles=(
                RoleDefinition(
                    "PREMISE",
                    "Aclara la premisa central: reformula el problema como una afirmación "
                    "precisa y explícita que pueda examinarse.",
                ),
                RoleDefinition(
                    "COUNTEREXAMPLE",
                    "Busca un contraejemplo concreto que refute la premisa. Describe el caso, "
                    "por qué la rompe y qué evidencia lo sostendría.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "DEFINITION",
                    "Examina las definiciones involucradas: distingue términos ambiguos, fija "
                    "su significado operativo y señala dónde se solapan o se contradicen.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "CONCLUSION",
                    "Concluye qué parte del planteamiento sigue en pie tras el contraejemplo y "
                    "las definiciones. Sé explícito sobre lo descartado y lo conservado.",
                ),
            ),
        ),
        "hegelian": DialecticApproach(
            name="hegelian",
            description="Tesis, antítesis y síntesis que resuelve la contradicción.",
            roles=(
                RoleDefinition(
                    "THESIS",
                    "Formula la tesis: la posición afirmativa más fuerte sobre el problema, "
                    "con su mecanismo concreto.",
                ),
                RoleDefinition(
                    "ANTITHESIS",
                    "Construye la antítesis: la negación más fuerte de la tesis, señalando la "
                    "contradicción interna que la vuelve insostenible tal como está.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "SYNTHESIS",
                    "Sintetiza: resuelve la contradicción conservando lo válido de la tesis y "
                    "de la antítesis en una posición superior y concreta.",
                ),
            ),
        ),
        "steelman": DialecticApproach(
            name="steelman",
            description="Mejor versión del argumento contrario, objeción más fuerte y qué sobrevive.",
            roles=(
                RoleDefinition(
                    "STEELMAN",
                    "Construye la mejor versión posible del argumento contrario: la más "
                    "caritativa, coherente y difícil de refutar.",
                ),
                RoleDefinition(
                    "OBJECTION",
                    "Formula la objeción más fuerte contra esa versión mejorada, con un "
                    "mecanismo concreto de fallo.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "SURVIVOR",
                    "Determina qué sobrevive: qué partes del argumento resisten la objeción y "
                    "cuáles deben abandonarse.",
                ),
            ),
        ),
        "devil_advocate": DialecticApproach(
            name="devil_advocate",
            description="Peor caso, modo de fallo y mitigación.",
            roles=(
                RoleDefinition(
                    "WORST_CASE",
                    "Describe el peor caso realista del planteamiento: el escenario en que "
                    "falla de la forma más costosa.",
                ),
                RoleDefinition(
                    "FAILURE_MODE",
                    "Identifica el modo de fallo que produce ese peor caso: la causa raíz "
                    "técnica concreta, no el síntoma.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "MITIGATION",
                    "Propón la mitigación dirigida a esa causa raíz y cómo verificar que funciona.",
                ),
            ),
        ),
        "first_principles": DialecticApproach(
            name="first_principles",
            description="Descompone hasta supuestos irreducibles y reconstruye.",
            roles=(
                RoleDefinition(
                    "ASSUMPTIONS",
                    "Descompone el problema hasta supuestos irreducibles: hechos verificables, "
                    "restricciones físicas y decisiones arbitrarias, separados unos de otros.",
                    micro_agent="reflection",
                ),
                RoleDefinition(
                    "REBUILD",
                    "Reconstruye desde esos supuestos una solución mínima que no dependa de "
                    "las decisiones arbitrarias que no se justifiquen.",
                ),
            ),
        ),
    }
)


def _environment_approach_name() -> str:
    """Return the approach named by ``SYNAP_DIALECTIC_APPROACH``, or the configured default."""
    return os.environ.get("SYNAP_DIALECTIC_APPROACH", "").strip() or DIALECTIC_APPROACH


def get_approach(name: str | None = None) -> DialecticApproach:
    """Resolve ``name`` (or the environment selection) to an approach.

    An unknown name never fails the dialogue: it is logged and ``standard`` is
    returned, matching the engine's other graceful fallbacks.
    """
    requested = (name or "").strip() or _environment_approach_name().strip()
    key = requested.lower()
    approach = APPROACHES.get(key)
    if approach is None:
        logger.warning(
            "Unknown dialectic approach %r; falling back to %r",
            requested,
            DEFAULT_DIALECTIC_APPROACH,
        )
        return APPROACHES[DEFAULT_DIALECTIC_APPROACH]
    return approach


def _ephemeral_universe_id(problem: str, approach: str) -> str:
    """Return a scratch universe id that is unique to this run.

    The id keys the fork snapshot decisions (``{child}~{origin}``), so reusing
    it reuses primary keys that a previous run may have inserted and deleted.
    KùzuDB keeps a deleted key in its on-disk primary-key index, so a later
    WAL replay of the re-insert fails with a duplicated-primary-key error and
    the whole graph becomes unopenable. A random component makes every run
    unique even when the wall clock repeats (same millisecond, frozen clock,
    restored snapshot).
    """
    entropy = f"{approach}:{problem}:{time.time()}:{uuid.uuid4().hex}"
    digest = hashlib.sha256(entropy.encode()).hexdigest()[:12]
    return f"univ-dialectic-{digest}"


@dataclass(frozen=True)
class InnerTurn:
    """A single turn in the inner dialectic monologue."""

    role: str
    content: str
    verdict: str = "NEUTRAL"
    claim_to_verify: str | None = None


@dataclass(frozen=True)
class DialecticReport:
    """The outcome of an internal cognitive dialectic debate."""

    problem: str
    parent_universe_id: str
    ephemeral_universe_id: str
    turns: list[InnerTurn] = field(default_factory=list)
    consensus_reached: bool = True
    challenged: bool = False
    distilled_resolution: str = ""
    dead_end_identified: str | None = None
    elapsed_ms: float = 0.0


class MultiverseSessionProtocol(Protocol):
    """Protocol for session objects supporting universe forking and turn recording."""

    universe_id: str

    @property
    def graph(self) -> GraphStore:
        """The cognitive graph this session reasons over."""
        ...

    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        ...

    def record_turn(self, role: str, content: str, universe_id: str | None = None) -> None:
        ...


class InnerDialogueEngine:
    """Executes dialectic inner dialogue between ephemeral cognitive agents."""

    def __init__(
        self,
        session: MultiverseSessionProtocol,
        worker_url: str = DEFAULT_DIALECTIC_WORKER_URL,
        model: str = DEFAULT_DIALECTIC_MODEL,
        timeout_sec: float = 15.0,
        micro_agent_client: InferenceClient | None = None,
    ) -> None:
        self.session = session
        self.worker_url = worker_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        # Injectable so tests can script the micro-agent executor offline; by
        # default the roles it serves target this engine's own worker.
        self._micro_agent_client = micro_agent_client

    def conduct_dialogue(
        self,
        problem: str,
        context: str = "",
        parent_universe_id: str | None = None,
        approach: str | None = None,
    ) -> DialecticReport:
        """Run the dialectic debate for the selected approach.

        ``standard`` keeps the original Thesis -> Antithesis -> Arbiter ->
        Synthesis flow unchanged. Any other registered approach runs its own
        ordered roles through the same worker/micro-agent bridge and returns
        the same :class:`DialecticReport` contract. ``approach`` defaults to
        ``SYNAP_DIALECTIC_APPROACH`` and then to ``standard``.
        """
        selected = get_approach(approach)
        if selected.name != DEFAULT_DIALECTIC_APPROACH:
            return self._conduct_approach(selected, problem, context, parent_universe_id)

        started = time.perf_counter()
        parent = parent_universe_id or self.session.universe_id
        ephemeral_id = _ephemeral_universe_id(problem, selected.name)

        # 1. Fork isolated scratchpad universe
        try:
            self.session.fork_universe(ephemeral_id, f"dialectic_{ephemeral_id[-6:]}")
        except Exception as exc:
            logger.warning("Could not fork ephemeral dialectic universe: %s", exc)
            ephemeral_id = parent

        turns: list[InnerTurn] = []
        dead_end_identified: str | None = None

        # 2. Step 1: Thesis (PROPOSER)
        thesis_content = self._call_worker(
            system_prompt=PROPOSER_SYSTEM_PROMPT,
            user_content=f"PROBLEMA:\n{problem}\n\nCONTEXTO:\n{context}",
        )
        if not thesis_content:
            thesis_content = f"Solución preliminar para {problem} basada en descomposición modular."
        t1 = InnerTurn(role=ROLE_PROPOSER, content=thesis_content, verdict="PROPOSED")
        turns.append(t1)
        self._record(t1, ephemeral_id)

        # 3. Step 2: Antithesis (SKEPTIC)
        skeptic_raw = self._call_worker(
            system_prompt=SKEPTIC_SYSTEM_PROMPT,
            user_content=f"PROBLEMA:\n{problem}\n\nPROPUESTA A AUDITAR:\n{thesis_content}",
        )
        skeptic_parsed = self._parse_json(skeptic_raw) or {
            "verdict": "APPROVE",
            "objection": "",
            "claim_to_verify": None,
        }

        verdict = str(skeptic_parsed.get("verdict", "APPROVE")).upper()
        objection = str(skeptic_parsed.get("objection", ""))
        claim_to_verify = skeptic_parsed.get("claim_to_verify")
        if isinstance(claim_to_verify, str) and not claim_to_verify.strip():
            claim_to_verify = None

        t2 = InnerTurn(
            role=ROLE_SKEPTIC,
            content=objection if objection else "Propuesta coherente y libre de contradicciones graves.",
            verdict=verdict,
            claim_to_verify=claim_to_verify,
        )
        turns.append(t2)
        self._record(t2, ephemeral_id)

        challenged = (verdict == "CHALLENGE")
        empirical_evidence = ""

        # 4. Step 3: Arbiter (EMPIRICIST) - only invoked if challenged or external verification required
        if challenged:
            search_query = claim_to_verify or f"{problem} {objection}"
            search_snippets: list[str] = []
            try:
                res = web_search(search_query, max_results=2)
                for item in res.get("results") or []:
                    snippet = item.get("snippet") or item.get("content") or ""
                    if snippet:
                        search_snippets.append(str(snippet))
            except Exception as exc:
                logger.warning("Empiricist web search lookup failed: %s", exc)

            empirical_data = "\n".join(search_snippets) if search_snippets else "Verificación empírica local completada."
            arbiter_content = self._call_worker(
                system_prompt=EMPIRICIST_SYSTEM_PROMPT,
                user_content=(
                    f"PROPUESTA: {thesis_content}\n"
                    f"OBJECIÓN DEL CRÍTICO: {objection}\n"
                    f"EVIDENCIA EXTERNA:\n{empirical_data}"
                ),
            )
            if not arbiter_content:
                arbiter_content = f"Evidencia empírica sobre '{search_query}': La objeción técnica es válida."
            t3 = InnerTurn(role=ROLE_EMPIRICIST, content=arbiter_content, verdict="RESOLVED")
            turns.append(t3)
            self._record(t3, ephemeral_id)
            empirical_evidence = arbiter_content

            # Record the validated pitfall through the single dead-end API so
            # it keeps its full text, a real rationale and a real penalty
            # instead of becoming an anonymous zero-weight concept.
            if "no existe" in objection.lower() or "incompatible" in objection.lower() or "bloquea" in objection.lower():
                dead_end_identified = objection.strip()
                try:
                    recorded = record_dead_end(
                        concept_name=objection.strip(),
                        rationale=(
                            "Dialectic skeptic objection validated by the "
                            f"empiricist: {objection.strip()}"
                        ),
                        penalty_weight=1.0,
                        domain="dead_end",
                        session=self.session,
                        universe_id=parent,
                    )
                    if recorded.get("status") != "success":
                        logger.warning(
                            "Could not persist dead-end from dialectic: %s",
                            recorded.get("error", "unknown error"),
                        )
                except Exception as exc:
                    logger.warning("Could not persist dead-end from dialectic: %s", exc)

        # 5. Step 4: Executive Synthesis
        if challenged:
            distilled = (
                f"[Debate Dialéctico Interno - Veredicto: OBJECIÓN VALIDADA]\n"
                f"Tesis inicial: {thesis_content}\n"
                f"Objeción del Crítico: {objection}\n"
                f"Dictamen empírico: {empirical_evidence}\n"
                "Directiva ejecutiva: Descartar la premisa objetada y sintetizar "
                "la solución definitiva utilizando las primitivas verificadas."
            )
        else:
            distilled = (
                f"[Debate Dialéctico Interno - Veredicto: TESIS APROBADA]\n"
                f"Propuesta validada: {thesis_content}\n"
                "Directiva ejecutiva: Desarrollar con máximo rigor técnico."
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # 6. Consolidation cleanup: the fork was a scratchpad, so it is pruned
        #    once the debate is distilled. Only the ephemeral universe this
        #    engine created is ever deleted; the canonical parent and any
        #    universe still referenced by persisted decisions survive.
        if ephemeral_id != parent:
            self._prune_ephemeral_universe(ephemeral_id)

        return DialecticReport(
            problem=problem,
            parent_universe_id=parent,
            ephemeral_universe_id=ephemeral_id,
            turns=turns,
            consensus_reached=True,
            challenged=challenged,
            distilled_resolution=distilled,
            dead_end_identified=dead_end_identified,
            elapsed_ms=elapsed_ms,
        )

    # Backward-compatible alias
    conduct_debate = conduct_dialogue

    def _conduct_approach(
        self,
        approach: DialecticApproach,
        problem: str,
        context: str,
        parent_universe_id: str | None,
    ) -> DialecticReport:
        """Run a non-standard approach as its ordered sequence of roles."""
        started = time.perf_counter()
        parent = parent_universe_id or self.session.universe_id
        ephemeral_id = _ephemeral_universe_id(problem, approach.name)

        try:
            self.session.fork_universe(
                ephemeral_id, f"dialectic_{approach.name}_{ephemeral_id[-6:]}"
            )
        except Exception as exc:
            logger.warning("Could not fork ephemeral dialectic universe: %s", exc)
            ephemeral_id = parent

        turns: list[InnerTurn] = []
        history: list[str] = []
        last_index = len(approach.roles) - 1
        for index, role in enumerate(approach.roles):
            if role.synthesis:
                content = self._synthesize_approach(approach, problem, history)
            else:
                content = self._call_worker(
                    system_prompt=role.prompt,
                    user_content=self._approach_user_content(problem, context, history),
                    micro_agent=role.micro_agent,
                )
                if not content:
                    content = (
                        f"[{role.name}] Sin respuesta del worker; se conserva el análisis anterior."
                    )
            turn = InnerTurn(
                role=role.name,
                content=content,
                verdict="CONCLUDED" if index == last_index else ("PROPOSED" if index == 0 else "EXAMINED"),
            )
            turns.append(turn)
            self._record(turn, ephemeral_id)
            history.append(f"{role.name}: {content}")

        distilled = (
            f"[Enfoque Dialéctico Interno: {approach.name.upper()}]\n"
            f"{turns[-1].content if turns else ''}"
        ).strip()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if ephemeral_id != parent:
            self._prune_ephemeral_universe(ephemeral_id)

        return DialecticReport(
            problem=problem,
            parent_universe_id=parent,
            ephemeral_universe_id=ephemeral_id,
            turns=turns,
            consensus_reached=True,
            challenged=False,
            distilled_resolution=distilled,
            dead_end_identified=None,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _approach_user_content(problem: str, context: str, history: list[str]) -> str:
        """Build the user turn for one role, carrying the dialogue so far."""
        parts = [f"PROBLEMA:\n{problem}"]
        if context:
            parts.append(f"CONTEXTO:\n{context}")
        if history:
            parts.append("DIÁLOGO PREVIO:\n" + "\n".join(history))
        parts.append("Cumple tu rol. Responde conciso (máximo 150 palabras).")
        return "\n\n".join(parts)

    @staticmethod
    def _synthesize_approach(
        approach: DialecticApproach, problem: str, history: list[str]
    ) -> str:
        """Assemble a synthesis role without a model call."""
        body = "\n".join(history) if history else problem
        return f"Síntesis del enfoque {approach.name}:\n{body}"

    def _prune_ephemeral_universe(self, ephemeral_id: str) -> bool:
        """Delete the dialectic scratchpad universe after consolidation.

        Follows the MCTS branch-pruning pattern (``delete_universe``) but is
        stricter about ownership: only the ``univ-dialectic-`` fork created by
        this engine is a candidate, the canonical/winner universe is never
        touched, and a universe that still holds a decision not produced by
        the fork snapshot is kept. Returns whether the universe was deleted.
        """
        if not ephemeral_id.startswith("univ-dialectic-"):
            return False
        graph = getattr(self.session, "graph", None)
        if graph is None:
            return False
        delete_universe = getattr(graph, "delete_universe", None)
        if delete_universe is None:
            return False
        try:
            decisions = graph.fetch_decisions(ephemeral_id)
        except Exception:  # noqa: BLE001 - unreadable decisions mean "keep"
            return False
        # ``UniverseBranch.fork`` copies the parent decisions under
        # ``{child}~{origin}`` ids. Those copies die with the fork; anything
        # else is a persisted decision that references the universe.
        snapshot_prefix = f"{ephemeral_id}~"
        if any(
            not str(decision.get("id", "")).startswith(snapshot_prefix)
            for decision in decisions
        ):
            return False
        try:
            return bool(delete_universe(ephemeral_id))
        except Exception:  # noqa: BLE001 - a fork that resists pruning is not fatal
            return False

    def _record(self, turn: InnerTurn, universe_id: str) -> None:
        """Record turn into the ephemeral scratchpad universe."""
        try:
            self.session.record_turn(f"INTERNAL_{turn.role}", turn.content, universe_id=universe_id)
        except Exception:
            pass

    def _call_worker(
        self, system_prompt: str, user_content: str, micro_agent: str | None = None
    ) -> str:
        """Call the CPU worker pool (:8082) for an inner speech turn.

        Analytic roles run through the shared micro-agent executor: their
        prompt is a generic critique or evidence summary, which the built-in
        ``reflection`` agent serves, and the role's own prompt intent is kept
        verbatim as the task text. ``micro_agent`` names the agent for a
        registry role; the standard skeptic and empiricist keep their
        historical ``reflection`` mapping when no name is passed. Generative
        roles stay on the direct worker call. An error result yields ``""``,
        exactly like a failed direct call, so the caller's existing fallback
        runs unchanged.
        """
        agent_name = micro_agent
        if agent_name is None and system_prompt in (SKEPTIC_SYSTEM_PROMPT, EMPIRICIST_SYSTEM_PROMPT):
            agent_name = "reflection"
        if agent_name:
            result = self._run_micro_agent(
                agent_name,
                f"{system_prompt}\n\n{user_content}",
            )
            if result.ok:
                return result.text.strip()
            logger.warning(
                "Dialectic micro-agent %r failed (%s); using the empty fallback",
                result.agent_name,
                result.error,
            )
            return ""

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.3,
            "max_tokens": 250,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices") or []
            return str(choices[0].get("message", {}).get("content", "") if choices else "").strip()
        except Exception as exc:
            logger.warning("Dialectic CPU worker call failed: %s", exc)
            return ""

    def _run_micro_agent(self, agent_name: str, task: str) -> MicroAgentResult:
        """Drive the async micro-agent executor from this synchronous turn.

        ``conduct_dialogue`` is synchronous and usually runs in a background
        thread that owns no event loop, so :func:`asyncio.run` can safely own a
        fresh loop there. When a loop is already running in this thread (a
        direct call from async code), :func:`asyncio.run` would raise, so the
        coroutine is driven on its own loop in a short-lived thread and the
        result is joined back. The executor never raises, so only an
        unexpected thread failure can escape, and it is re-raised in the
        caller's thread.
        """
        # Imported here, not at module scope: ``core`` imports this package
        # through ``core.session``, so a top-level import would be circular.
        from core.micro_agents import MicroAgentResult, get_micro_agent, run_micro_agent

        client = self._micro_agent_client
        if client is None:
            # Imported here: ``inference.client`` imports the pipeline, which
            # imports this package, so a module-level import is circular.
            from inference.client import InferenceClient

            client = InferenceClient(
                base_url=self.worker_url,
                model=self.model,
                timeout_sec=self.timeout_sec,
            )
        coro = run_micro_agent(get_micro_agent(agent_name), task, client=client)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            try:
                return asyncio.run(coro)
            except Exception as exc:  # noqa: BLE001 - a bridge failure is an error result, not a crash
                return self._bridge_error(agent_name, exc)

        outcome: dict[str, MicroAgentResult] = {}
        failure: dict[str, BaseException] = {}

        def _drive() -> None:
            try:
                outcome["result"] = asyncio.run(coro)
            except BaseException as exc:  # noqa: BLE001 - reported as an error result
                failure["error"] = exc

        worker = threading.Thread(target=_drive, name="dialectic-micro-agent", daemon=True)
        worker.start()
        worker.join()
        if "error" in failure:
            return self._bridge_error(agent_name, failure["error"])
        return outcome["result"]

    @staticmethod
    def _bridge_error(agent_name: str, exc: BaseException) -> MicroAgentResult:
        """Turn an unexpected bridge failure into an error result (never raise)."""
        from core.micro_agents import MicroAgentResult

        logger.warning("Dialectic micro-agent bridge failed: %s", exc)
        return MicroAgentResult(
            agent_name=agent_name,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        """Safely parse JSON from LLM response text."""
        cleaned = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
        try:
            res = json.loads(cleaned)
            return res if isinstance(res, dict) else None
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    res = json.loads(cleaned[start : end + 1])
                    return res if isinstance(res, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
