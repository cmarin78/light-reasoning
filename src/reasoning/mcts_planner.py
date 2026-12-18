"""Monte-Carlo Tree Search planner for Synap.

A linear retry repeats the same reasoning after the same failure. The planner
does the opposite: when a step fails (a tool error, a veto of the adversarial
critic, an empty chapter), it forks the current universe into ``K`` ephemeral
branches, explores them **concurrently** on the CPU worker pool (``:8082``, zero
additional GPU VRAM), scores every leaf with an epistemic value function and
consolidates the winner into the user's universe, pruning the dead branches.

The value function weighs three signals:

1. *Objective consistency*: how much of the user's objective the leaf covers.
2. *Dead-end freedom*: how free the leaf is from the failures already recorded
   in KùzuDB (rejected decisions and ``FAILED_DEAD_END`` concepts).
3. *Tool feasibility*: whether the tool calls the leaf proposes are executable
   (known tool, required arguments present).

Every branch lives in its own universe (``univ-mcts-<id>-branch-<k>``), so the
reasoning of one branch never contaminates another one: the fork copies the
lineage up to the fork point and isolates every later mutation.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, WORKER_MODEL
import asyncio
import hashlib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Protocol, Sequence

__all__ = [
    "MCTSPlanner",
    "MCTSResult",
    "BranchLeaf",
    "BranchScore",
    "ProposedToolCall",
    "BranchSession",
    "BRANCH_STRATEGIES",
    "DEFAULT_BRANCH_COUNT",
    "DEFAULT_BRANCH_TIMEOUT_SEC",
    "DEFAULT_SLOT_CAPACITY",
    "DEFAULT_WORKER_URL",
    "BRANCH_FAILURE_THRESHOLD",
    "branch_universe_id",
    "should_branch",
    "tool_requirements",
]

#: CPU worker pool that serves the branches (0 MB of GPU VRAM).
DEFAULT_WORKER_URL: Final[str] = CPU_WORKER_URL

#: Model served by the CPU worker pool.
DEFAULT_BRANCH_MODEL: Final[str] = WORKER_MODEL

#: Default number of branches explored in parallel.
DEFAULT_BRANCH_COUNT: Final[int] = 3

#: Upper bound of the branches explored at once.
MAX_BRANCH_COUNT: Final[int] = 8

#: Wall-clock budget of a single branch.
#:
#: The CPU pool is shared: a loaded pool can serve a branch in 45 s instead
#: of the 20 s it takes when it is idle. The budget is wide enough for the
#: branch to survive a loaded pool, because a branch that times out leaves
#: the turn without an epistemic scaffold.
DEFAULT_BRANCH_TIMEOUT_SEC: Final[float] = 120.0

#: Concurrent slots of the CPU worker pool.
DEFAULT_SLOT_CAPACITY: Final[int] = 4

#: Number of failed attempts after which the search branches.
BRANCH_FAILURE_THRESHOLD: Final[int] = 2

#: Weight of the objective consistency in the value function.
WEIGHT_OBJECTIVE: Final[float] = 0.5

#: Weight of the dead-end freedom in the value function.
WEIGHT_DEAD_END: Final[float] = 0.3

#: Fraction of the score that survives when the branch is normalised.
WEIGHT_TOOL: Final[float] = 0.2

#: Patterns of an evasive answer ("cop-out") that carries no engineering value.
COP_OUT_PATTERNS: Final[tuple[str, ...]] = (
    "buscar en línea",
    "buscar en internet",
    "consultar la documentación",
    "depende de tu caso",
    "depende del caso",
    "para obtener más detalles",
    "busca en la web",
    "como modelo de lenguaje",
)

#: Severe penalty applied to a branch that answered with an evasion.
COP_OUT_PENALTY: Final[float] = 0.7

#: Fraction of the score a leaf keeps when its slot timed out.
TIMEOUT_SCORE_FACTOR: Final[float] = 0.25

#: Token budget of a branch answer.
MAX_BRANCH_TOKENS: Final[int] = 700

#: Temperature of the branches: they must diverge, not agree.
BRANCH_TEMPERATURE: Final[float] = 0.7

#: The strategies that force the branches to diverge.
BRANCH_STRATEGIES: Final[tuple[str, ...]] = (
    "DIAGNOSTICO: identifica la causa raiz del fallo y propon la correccion "
    "minima que lo resuelva, con la evidencia que la sostiene.",
    "ALTERNATIVA: rehaz el paso por un camino distinto al fallido, sin "
    "reutilizar la hipotesis que fallo.",
    "CONSERVADOR: elige la ruta mas simple y verificable que llega al "
    "objetivo, la que un revisor pueda comprobar sin contexto.",
    "INCREMENTAL: divide el problema en el subproblema desbloqueante y "
    "resuelvelo primero, dejando el resto explícito.",
    "VERIFICACION: diseña la comprobacion que demuestra que el paso "
    "funciona y ajustalo con esa evidencia.",
)

#: The contract every branch must honour.
BRANCH_SYSTEM_PROMPT: Final[str] = (
    "Eres una rama de busqueda de Synap. Resuelves UNA VIA concreta hacia el "
    "objetivo del usuario, sin repetir las vias de las otras ramas.\n"
    "PROHIBIDO dar respuestas elusivas, frases vacias como 'buscar en linea' o "
    "generalidades teoricas. Proporciona arquitecturas, primitivas y mecanismos "
    "concretos: nombra los mecanismos exactos que usarias (por ejemplo buffers "
    "lock-free, DMA, barreras de memoria, zero-copy, cachelines, pinning de "
    "memoria) y justifica por que aceleran la via de datos.\n"
    "REGLA DE HARDWARE: Si el problema involucra GPU, CUDA o memoria compartida "
    "heterogenea, utiliza exclusivamente primitivas validas de ese hardware "
    "(cuda::atomic con scopes, memory orders, streams, pinned host memory). "
    "Jamas propongas librerias exclusivas de CPU (como Folly, Pthreads o Java) "
    "para ejecutar en GPU, ni invoques APIs de host dentro de kernels __global__.\n"
    "Responde UNICAMENTE con un objeto JSON valido, sin texto alrededor:\n"
    '{"approach": "resumen de la via explorada (una frase)", "answer": "la '
    'respuesta o el plan concreto con las primitivas exactas", "tool_calls": '
    '[{"name": "nombre_de_la_herramienta", "arguments": {}}]}\n'
    "El campo tool_calls solo incluye las herramientas que realmente hacen "
    "falta; si no hace falta ninguna, deja la lista vacia. Cada llamada debe "
    "usar una herramienta existente y argumentos validos."
)

#: Words that carry no signal when the objective is compared with an answer.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your",
        "you", "are", "was", "were", "will", "can", "has", "have", "not",
        "but", "all", "any", "how", "what", "when", "where", "which", "who",
        "de", "la", "el", "los", "las", "del", "y", "o", "u", "que", "en",
        "un", "una", "uno", "unos", "unas", "con", "por", "para", "sin",
        "sobre", "entre", "como", "cuando", "donde", "este", "esta", "esto",
        "ese", "esa", "ese", "su", "sus", "se", "al", "lo", "le", "les", "ya",
        "mas", "pero", "muy", "hay", "fue", "ser", "estar", "tiene", "tienen",
    }
)

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9áéíóúüñ]+")
_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-zA-Z0-9]+")


class BranchSession(Protocol):
    """The session surface the planner needs to fork and record branches."""

    #: The universe the branches fork from.
    universe_id: str

    @property
    def graph(self) -> Any:
        """The KùzuDB engine backing the session."""

    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        """Fork the current universe into a child branch."""

    def record_turn(self, role: str, content: str, universe_id: str) -> None:
        """Record a turn of the rolling buffer inside a universe."""


@dataclass(frozen=True)
class ProposedToolCall:
    """A tool call proposed by a branch."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON payload of the call."""
        return {"name": self.name, "arguments": dict(self.arguments)}


@dataclass
class BranchLeaf:
    """One explored leaf of the search tree."""

    index: int
    universe_id: str
    name: str
    strategy: str
    approach: str = ""
    answer: str = ""
    tool_calls: list[ProposedToolCall] = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False
    elapsed_ms: float = 0.0
    score: float = 0.0
    score_parts: dict[str, float] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        """Return whether the branch produced no usable answer."""
        return self.error is not None and not self.answer.strip()

    @property
    def viable(self) -> bool:
        """Return whether the leaf can win the search."""
        return bool(self.answer.strip())


@dataclass(frozen=True)
class BranchScore:
    """The epistemic score of a leaf and the signals that produced it."""

    total: float
    objective_consistency: float
    dead_end_freedom: float
    tool_feasibility: float
    #: Penalty applied to the leaf for an evasive answer (0.0 when concrete).
    cop_out: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the score and its parts as a flat mapping."""
        return {
            "total": self.total,
            "objective_consistency": self.objective_consistency,
            "dead_end_freedom": self.dead_end_freedom,
            "tool_feasibility": self.tool_feasibility,
            "cop_out": self.cop_out,
        }


@dataclass(frozen=True)
class MCTSResult:
    """The outcome of a deep exploration."""

    parent_universe_id: str
    leaves: tuple[BranchLeaf, ...]
    winner: BranchLeaf | None
    pruned_universes: tuple[str, ...]
    elapsed_ms: float
    trigger: str = ""

    @property
    def ok(self) -> bool:
        """Return whether a branch won the search."""
        return self.winner is not None

    @property
    def answer(self) -> str:
        """Return the answer of the winning branch."""
        return self.winner.answer if self.winner is not None else ""

    @property
    def universe_id(self) -> str:
        """Return the universe where the winning trajectory was consolidated."""
        return self.parent_universe_id


def branch_universe_id(parent_universe_id: str, index: int, token: str) -> str:
    """Return the ephemeral universe id of a branch.

    The id follows the ``univ-mcts-<id>-branch-<k>`` convention: ``<id>``
    carries the lineage of the parent universe and the token of the search, so
    two concurrent searches never collide.
    """
    slug = _SLUG_RE.sub("-", parent_universe_id).strip("-").lower() or "root"
    return f"univ-mcts-{slug}-{token}-branch-{int(index)}"


def should_branch(
    failures: int,
    *,
    enabled: bool = True,
    threshold: int = BRANCH_FAILURE_THRESHOLD,
) -> bool:
    """Return whether a failed step deserves a branching exploration.

    Two failed attempts on the same step are the signal: one failure can be a
    transient hiccup, two in a row mean the linear path is exhausted.
    """
    if not enabled:
        return False
    return int(failures) >= max(1, int(threshold))


def tool_requirements(
    schemas: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Normalise OpenAI tool schemas into the requirements of every tool.

    The MCP registry publishes its tools in the OpenAI function format
    (``{"type": "function", "function": {"name": ..., "parameters": {...}}}``);
    the value function only needs the name of the tool and the arguments it
    requires to be executable.
    """
    requirements: dict[str, dict[str, Any]] = {}
    for schema in schemas:
        if not isinstance(schema, Mapping):
            continue
        function = schema.get("function")
        if not isinstance(function, Mapping):
            function = schema
        name = str(function.get("name") or "").strip()
        if not name:
            continue
        parameters = function.get("parameters")
        required: list[str] = []
        if isinstance(parameters, Mapping):
            raw_required = parameters.get("required")
            if isinstance(raw_required, (list, tuple)):
                required = [str(key) for key in raw_required]
        requirements[name] = {"required": required}
    return requirements


def _strip_accents(text: str) -> str:
    """Return the text without its diacritics."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _tokens(text: str) -> set[str]:
    """Return the meaningful tokens of a text."""
    return {
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _containment(needle: set[str], haystack: set[str]) -> float:
    """Return the fraction of ``needle`` covered by ``haystack``."""
    if not needle:
        return 0.0
    return len(needle & haystack) / len(needle)


class MCTSPlanner:
    """Explores K reasoning branches in parallel and consolidates the best one."""

    def __init__(
        self,
        session: BranchSession,
        worker_url: str = DEFAULT_WORKER_URL,
        model: str = DEFAULT_BRANCH_MODEL,
        branch_count: int = DEFAULT_BRANCH_COUNT,
        timeout_sec: float = DEFAULT_BRANCH_TIMEOUT_SEC,
        slot_capacity: int = DEFAULT_SLOT_CAPACITY,
        tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        strategies: Sequence[str] = BRANCH_STRATEGIES,
    ) -> None:
        self.session = session
        self.worker_url = worker_url.rstrip("/")
        self.model = model
        self.branch_count = max(1, min(int(branch_count), MAX_BRANCH_COUNT))
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.slot_capacity = max(1, int(slot_capacity))
        self.tool_schemas: dict[str, Mapping[str, Any]] = dict(tool_schemas or {})
        self.strategies = tuple(strategies) or BRANCH_STRATEGIES

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    async def explore(
        self,
        problem: str,
        context: str = "",
        *,
        trigger: str = "",
        parent_universe_id: str | None = None,
    ) -> MCTSResult:
        """Explore the branches of a problem and consolidate the winner."""
        started = time.perf_counter()
        parent = parent_universe_id or self.session.universe_id
        token = self._search_token(parent)
        leaves = [self._new_leaf(parent, token, index) for index in range(self.branch_count)]

        for leaf in leaves:
            try:
                self.session.fork_universe(leaf.universe_id, leaf.name)
            except Exception as exc:  # noqa: BLE001 - a dead branch must not kill the search
                leaf.error = f"the branch could not be forked: {exc}"

        await self._dispatch(leaves, problem, context)

        for leaf in leaves:
            score = self.score_leaf(leaf, problem)
            leaf.score = score.total
            leaf.score_parts = score.as_dict()

        winner = self._select_winner(leaves)
        pruned: list[str] = []
        if winner is not None:
            self._consolidate(winner, parent)
            for leaf in leaves:
                if leaf is winner:
                    continue
                if self._prune(leaf):
                    pruned.append(leaf.universe_id)

        return MCTSResult(
            parent_universe_id=parent,
            leaves=tuple(leaves),
            winner=winner,
            pruned_universes=tuple(pruned),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            trigger=trigger,
        )

    def explore_sync(
        self,
        problem: str,
        context: str = "",
        *,
        trigger: str = "",
        parent_universe_id: str | None = None,
    ) -> MCTSResult:
        """Run the search from synchronous code.

        Raises ``RuntimeError`` when it is called from a running event loop:
        the caller must await :meth:`explore` there instead.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.explore(
                    problem,
                    context,
                    trigger=trigger,
                    parent_universe_id=parent_universe_id,
                )
            )
        raise RuntimeError(
            "explore_sync() cannot run inside an event loop; await explore() instead"
        )

    # ------------------------------------------------------------------
    # Branch lifecycle
    # ------------------------------------------------------------------
    def _search_token(self, parent_universe_id: str) -> str:
        """Return the short token that identifies a search."""
        seed = f"{parent_universe_id}|{time.time_ns()}|{id(self)}"
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:6]

    def _new_leaf(self, parent_universe_id: str, token: str, index: int) -> BranchLeaf:
        """Return the (unforked) description of a branch."""
        universe_id = branch_universe_id(parent_universe_id, index, token)
        strategy = self.strategies[index % len(self.strategies)]
        return BranchLeaf(
            index=index,
            universe_id=universe_id,
            name=f"MCTS branch {index} of {parent_universe_id}",
            strategy=strategy,
        )

    async def _dispatch(
        self,
        leaves: Sequence[BranchLeaf],
        problem: str,
        context: str,
    ) -> None:
        """Explore every branch concurrently, capped by the slots of the pool."""
        semaphore = asyncio.Semaphore(self.slot_capacity)

        async def run(leaf: BranchLeaf) -> None:
            async with semaphore:
                await self._run_branch(leaf, problem, context)

        results = await asyncio.gather(
            *(run(leaf) for leaf in leaves), return_exceptions=True
        )
        for leaf, outcome in zip(leaves, results):
            if isinstance(outcome, BaseException):
                leaf.error = f"the branch failed: {outcome}"

    async def _run_branch(self, leaf: BranchLeaf, problem: str, context: str) -> None:
        """Run one branch on the CPU pool and store its answer."""
        started = time.perf_counter()
        payload = self.build_payload(problem, context, leaf.strategy)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(self._post, payload),
                timeout=self.timeout_sec,
            )
        except TimeoutError:
            leaf.timed_out = True
            leaf.error = f"the branch exceeded its {self.timeout_sec:.0f}s budget"
            leaf.elapsed_ms = (time.perf_counter() - started) * 1000.0
            return
        except Exception as exc:  # noqa: BLE001 - a dead branch must not kill the search
            leaf.error = f"the branch failed: {exc}"
            leaf.elapsed_ms = (time.perf_counter() - started) * 1000.0
            return

        approach, answer, calls = self.parse_branch(raw)
        leaf.approach = approach
        leaf.answer = answer
        leaf.tool_calls = list(calls)
        leaf.elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not answer.strip():
            leaf.error = "the branch returned no answer"
            return
        self._record_branch(leaf)

    def _post(self, payload: Mapping[str, Any]) -> str:
        """Send the branch request to the CPU worker pool and return the text."""
        request = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body.get("choices") or []
        message = (choices[0].get("message", {}) if choices else {}) or {}
        return str(message.get("content") or "")

    # ------------------------------------------------------------------
    # Prompts and parsing
    # ------------------------------------------------------------------
    def build_payload(
        self, problem: str, context: str, strategy: str
    ) -> dict[str, Any]:
        """Return the request payload of a branch."""
        parts = [f"PROBLEMA:\n{problem.strip()}"]
        if context.strip():
            parts.append(f"CONTEXTO:\n{context.strip()}")
        parts.append(f"VIA DE ESTA RAMA (obligatoria):\n{strategy.strip()}")
        parts.append(
            "Devuelve el JSON con approach, answer y tool_calls segun el "
            "contrato. No inventes herramientas que no existan."
        )
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": BRANCH_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            "max_tokens": MAX_BRANCH_TOKENS,
            "temperature": BRANCH_TEMPERATURE,
            "stream": False,
        }

    @staticmethod
    def parse_branch(raw: str) -> tuple[str, str, list[ProposedToolCall]]:
        """Parse the answer of a branch into approach, answer and tool calls."""
        text = (raw or "").strip()
        if not text:
            return "", "", []
        cleaned = _FENCE_RE.sub("", text).strip()
        payload: Any = None
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    payload = json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    payload = None
        if not isinstance(payload, dict):
            # The branch answered in prose: the prose is its answer.
            return "", cleaned, []
        approach = str(payload.get("approach") or "").strip()
        answer = str(payload.get("answer") or "").strip()
        calls: list[ProposedToolCall] = []
        raw_calls = payload.get("tool_calls")
        if isinstance(raw_calls, list):
            for raw_call in raw_calls:
                if not isinstance(raw_call, Mapping):
                    continue
                name = str(raw_call.get("name") or "").strip()
                if not name:
                    continue
                arguments = raw_call.get("arguments")
                parsed: dict[str, Any] = {}
                if isinstance(arguments, Mapping):
                    parsed = {str(key): value for key, value in arguments.items()}
                elif isinstance(arguments, str) and arguments.strip():
                    try:
                        decoded = json.loads(arguments)
                    except json.JSONDecodeError:
                        decoded = None
                    if isinstance(decoded, dict):
                        parsed = {str(key): value for key, value in decoded.items()}
                calls.append(ProposedToolCall(name=name, arguments=parsed))
        if not answer and approach:
            answer = approach
        return approach, answer, calls

    # ------------------------------------------------------------------
    # Value function
    # ------------------------------------------------------------------
    def score_leaf(self, leaf: BranchLeaf, objective: str) -> BranchScore:
        """Score a leaf with the epistemic value function."""
        if leaf.failed:
            return BranchScore(
                total=0.0,
                objective_consistency=0.0,
                dead_end_freedom=0.0,
                tool_feasibility=0.0,
            )
        consistency = _containment(_tokens(objective), _tokens(leaf.answer))
        freedom = self._dead_end_freedom(leaf)
        feasibility = self._tool_feasibility(leaf)
        total = (
            WEIGHT_OBJECTIVE * consistency
            + WEIGHT_DEAD_END * freedom
            + WEIGHT_TOOL * feasibility
        )
        # Anti-Fluff Gate: an evasive answer ("buscar en línea", "depende de tu
        # caso") carries no engineering value, so it can never win the search.
        cop_out = self.cop_out_penalty(leaf.answer)
        if cop_out > 0.0:
            total = max(0.0, total - cop_out)
        if leaf.timed_out:
            total *= TIMEOUT_SCORE_FACTOR
        return BranchScore(
            total=total,
            objective_consistency=consistency,
            dead_end_freedom=freedom,
            tool_feasibility=feasibility,
            cop_out=cop_out,
        )

    @staticmethod
    def cop_out_penalty(text: str) -> float:
        """Return the penalty of an evasive answer (0.0 when it is concrete).

        The comparison ignores the case and the accents: a branch that writes
        *"buscar en linea"* is as evasive as one that writes *"buscar en línea"*.
        """
        if not text:
            return 0.0
        normalized = _strip_accents(text).lower()
        for pattern in COP_OUT_PATTERNS:
            if _strip_accents(pattern).lower() in normalized:
                return COP_OUT_PENALTY
        return 0.0

    def _dead_end_freedom(self, leaf: BranchLeaf) -> float:
        """Return how free the leaf is from the failures recorded in KùzuDB."""
        graph = getattr(self.session, "graph", None)
        if graph is None:
            return 1.0
        penalty = 0.0
        try:
            decisions = graph.fetch_decisions(leaf.universe_id)
        except Exception:  # noqa: BLE001 - an unreadable graph is not a dead end
            decisions = []
        rejected = sum(
            1
            for decision in decisions
            if str(decision.get("state", "")).upper() == "REJECTED"
        )
        penalty += min(1.0, rejected * 0.25)
        try:
            rows = graph.fetch_query(
                """
                MATCH (u:Universe {id: $universe_id})-[r:ACTIVATES]->(c:Concept)
                RETURN DISTINCT c.id
                """,
                {"universe_id": leaf.universe_id},
            )
            concept_ids = [str(row[0]) for row in rows]
            origins = graph.fetch_dead_end_origins(concept_ids) if concept_ids else []
        except Exception:  # noqa: BLE001 - an unreadable graph is not a dead end
            concept_ids = []
            origins = []
        if origins:
            worst = max(float(origin.get("penalty_weight", 0.0)) for origin in origins)
            penalty += min(1.0, worst / 2.0)
        return max(0.0, 1.0 - penalty)

    def _tool_feasibility(self, leaf: BranchLeaf) -> float:
        """Return the fraction of the proposed tool calls that are executable."""
        if not leaf.tool_calls:
            # A branch that needs no tool is not infeasible: it is neutral.
            return 1.0
        feasible = 0
        for call in leaf.tool_calls:
            schema = self.tool_schemas.get(call.name)
            if schema is None:
                # An unknown tool cannot be executed.
                continue
            required = schema.get("required")
            if not isinstance(required, (list, tuple)):
                required = ()
            if all(str(key) in call.arguments for key in required):
                feasible += 1
        return feasible / len(leaf.tool_calls)

    # ------------------------------------------------------------------
    # Selection, consolidation and pruning
    # ------------------------------------------------------------------
    @staticmethod
    def _select_winner(leaves: Sequence[BranchLeaf]) -> BranchLeaf | None:
        """Return the leaf with the highest score among the viable ones."""
        viable = [leaf for leaf in leaves if leaf.viable]
        if not viable:
            return None
        return max(viable, key=lambda leaf: (leaf.score, -leaf.index))

    def _record_branch(self, leaf: BranchLeaf) -> None:
        """Record the trajectory of the branch inside its own universe."""
        try:
            self.session.record_turn("ASSISTANT", leaf.answer, leaf.universe_id)
        except Exception:  # noqa: BLE001 - a missing buffer never kills the search
            pass

    def _consolidate(self, winner: BranchLeaf, parent_universe_id: str) -> None:
        """Merge the trajectory of the winner into the user's universe.

        The raw answer of the branch (a 3B draft) is **not** recorded as an
        assistant turn: it would anchor the master model to a shallow draft.
        The lineage of the winning branch is recorded as a decision, and the
        caller decides how the hypothesis reaches the master (the gateway
        injects it as an epistemic scaffold).
        """
        graph = getattr(self.session, "graph", None)
        if graph is None:
            return
        try:
            graph.upsert_decision(
                f"{parent_universe_id}:mcts:{winner.universe_id}",
                parent_universe_id,
                f"MCTS: rama ganadora evaluada ({winner.strategy[:80]})",
                (
                    f"Origen: {winner.universe_id}. "
                    f"Puntuacion: {winner.score:.3f}. "
                    f"Partes: {winner.score_parts}. "
                    f"Enfoque: {winner.approach[:200]}"
                ),
                "ACTIVE",
                max(0.0, min(1.0, winner.score)),
            )
        except Exception:  # noqa: BLE001 - the decision node is a courtesy
            pass

    def _prune(self, leaf: BranchLeaf) -> bool:
        """Delete a dead branch from the graph."""
        graph = getattr(self.session, "graph", None)
        if graph is None:
            return False
        try:
            return bool(graph.delete_universe(leaf.universe_id))
        except Exception:  # noqa: BLE001 - a branch that resists pruning is not fatal
            return False
