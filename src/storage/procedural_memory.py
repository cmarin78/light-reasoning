"""Procedural Memory Engine for Synap (Dual-Memory Cognitive Architecture).

In human cognition, Procedural Memory ("knowing HOW") works in parallel with
Declarative Memory ("knowing WHAT"):
* Declarative Memory (Hippocampus/Cortex): Facts, entities, concepts, episodic events.
* Procedural Memory (Basal Ganglia/Striatum): Learned heuristics, recipes,
  tool sequences, execution policies, and dead-end antipattern avoidance.

This engine maintains the procedural knowledge graph in KùzuDB:
* (TaskPattern)-[:RESOLVED_BY]->(Recipe)
* (Recipe)-[:OPERATES_ON]->(Concept)

It retrieves relevant operational recipes and antipatterns to inject into
Zone 2 of the context assembler, and provides reinforcement mechanisms to
learn from execution outcomes (successes and errors).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import unicodedata
from typing import Any, Final, Mapping, Protocol, Sequence

from storage.graph.constants import STATE_FAILED_DEAD_END, STATE_VALIDATED
from storage.vector_index import VectorIndex

logger = logging.getLogger("synap.procedural")

__all__ = [
    "ProceduralMemoryEngine",
    "BASELINE_PATTERNS",
    "BASELINE_RECIPES",
    "HEURISTIC_MIN_CONFIDENCE",
]

#: Token splitting pattern for intent signature matching.
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+")

#: Stopwords excluded from lexical grounding gate to avoid false-positive overlaps.
_STOP_WORDS: Final[frozenset[str]] = frozenset({
    "a", "al", "ante", "bajo", "cabe", "con", "contra", "de", "del", "desde",
    "durante", "en", "entre", "hacia", "hasta", "mediante", "para", "por",
    "segun", "sin", "so", "sobre", "tras", "versus", "via",
    "el", "la", "los", "las", "un", "una", "unos", "unas", "lo",
    "y", "e", "ni", "que", "o", "u", "pero", "mas", "sino", "porque",
    "como", "cuando", "donde", "quien", "cual", "cuyo", "este", "esta",
    "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
    "su", "sus", "mi", "mis", "tu", "tus", "nuestro", "nuestra",
    "se", "te", "me", "nos", "le", "les",
    "es", "son", "fue", "era", "ser", "estar", "hay", "hacer",
    # English stopwords
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "and", "or", "but", "is", "are", "was", "were",
    "be", "been", "that", "this", "it", "as", "if", "not",
})

#: A heuristic below this confidence is never injected into a turn.
HEURISTIC_MIN_CONFIDENCE: Final[float] = 0.35

#: Gentle reinforcement of a consolidated heuristic. A lesson starts around 0.5
#: and the injection floor is 0.35, so one noisy failure must not erase it.
HEURISTIC_REWARD_DELTA: Final[float] = 0.05
HEURISTIC_PENALTY_DELTA: Final[float] = 0.1

#: Dimensions of the heuristic embedding index.
HEURISTIC_INDEX_DIMENSIONS: Final[int] = 384


class HeuristicEmbedder(Protocol):
    """The embedder used to index the consolidated heuristics."""

    def embed(self, text: str) -> Any:
        """Return the embedding of ``text`` as a 1-D float32 array."""
        ...


class ProceduralGraph(Protocol):
    """The graph operations procedural memory owns.

    The storage engine implements them through its procedural mixins; typing
    the dependency here keeps this module independent of the engine facade.
    """

    def upsert_task_pattern(
        self,
        pattern_id: str,
        name: str,
        signature: str,
        domain: str = "general",
        success_count: int = 0,
        failure_count: int = 0,
    ) -> None: ...

    def upsert_recipe(
        self,
        recipe_id: str,
        name: str,
        tool_sequence: list[str] | str,
        guidelines: str,
        state: str = STATE_VALIDATED,
        reward_weight: float = 1.0,
        penalty_weight: float = 0.0,
        execution_count: int = 0,
    ) -> None: ...

    def link_resolved_by(
        self,
        pattern_id: str,
        recipe_id: str,
        weight: float = 1.0,
        success_rate: float = 1.0,
    ) -> None: ...

    def link_operates_on(
        self,
        recipe_id: str,
        concept_id: str,
        relevance: float = 1.0,
    ) -> None: ...

    def get_recipes_for_pattern(self, pattern_id: str) -> list[dict[str, Any]]: ...

    def get_all_procedural_recipes(self) -> list[dict[str, Any]]: ...

    def reinforce_recipe(
        self,
        recipe_id: str,
        success: bool,
        reward_delta: float = 0.2,
        penalty_delta: float = 0.5,
    ) -> None: ...

    def upsert_procedural_heuristic(
        self,
        heuristic_id: str,
        trigger: str,
        lesson: str,
        avoid: str,
        action: str,
        confidence: float = 0.5,
        universe_id: str = "",
        source: str = "post-mortem",
    ) -> None: ...

    def fetch_procedural_heuristics(
        self,
        universe_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...

    def get_procedural_heuristic(self, heuristic_id: str) -> dict[str, Any] | None: ...

    def mark_procedural_heuristic_used(self, heuristic_id: str) -> None: ...

    def reinforce_procedural_heuristic(
        self,
        heuristic_id: str,
        success: bool,
        reward_delta: float = HEURISTIC_REWARD_DELTA,
        penalty_delta: float = HEURISTIC_PENALTY_DELTA,
    ) -> None: ...

    def purge_procedural_heuristics(self, query: str) -> int: ...




def _tokenize(text: str) -> set[str]:
    """Tokenize text into lowercase tokens with diacritics stripped.

    Spanish prompts carry accents ("capítulos", "datos"), while the intent
    signatures are plain ASCII. Normalizing both sides keeps matching
    accent-insensitive instead of splitting accented words into fragments.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return {token.lower() for token in _TOKEN_PATTERN.findall(stripped)}


def _domain_tokens(text: str) -> set[str]:
    """Extract informative non-stopword tokens of length >= 3 for lexical grounding."""
    return {
        tok for tok in _tokenize(text)
        if len(tok) >= 3 and tok not in _STOP_WORDS
    }

BASELINE_PATTERNS: Final[list[dict[str, Any]]] = [
    {
        "id": "pattern_fs_inspection",
        "name": "File and Directory Inspection",
        "signature": "archivos archivo carpeta directorio list ls dir tree find read inspect leer buscar_archivos",
        "domain": "filesystem",
    },
    {
        "id": "pattern_web_research",
        "name": "Live Web Search & External Intelligence",
        "signature": "buscar web search internet noticias info documentacion online latest",
        "domain": "web",
    },
    {
        "id": "pattern_code_fix",
        "name": "Bug Diagnosis and Code Repair",
        "signature": "fix bug error traceback fallo test fallo exception parche repair arreglar",
        "domain": "engineering",
    },
    {
        "id": "pattern_architecture_design",
        "name": "First-Principles Conceptual Design",
        "signature": "que es como funciona explain arquitectura patrones solid diseño teoria concepto",
        "domain": "architecture",
    },
    {
        "id": "pattern_bulk_data_generation",
        "name": "Bulk and Synthetic Data Generation",
        "signature": "csv tabla filas datos sinteticos dataset registros masivo bulk synthetic rows dataframe",
        "domain": "data_engineering",
    },
    {
        "id": "pattern_long_form_authoring",
        "name": "Long-Form Multi-Chapter Authoring",
        "signature": "capitulos capitulo libro exhaustivo documento completo historia novela partes dense chapters book manual",
        "domain": "authoring",
    },
    {
        "id": "pattern_complex_deduction",
        "name": "Complex Deductive and Mathematical Reasoning",
        "signature": "acertijo deduccion prueba teorema probabilidad puzzle marbles satisfaccion razonamiento matematico logic riddle",
        "domain": "reasoning",
    },
    {
        "id": "pattern_codebase_audit",
        "name": "Autonomous Technical and Architectural Codebase Audit",
        "signature": "revisar estado proyecto arquitectura codigo espectativas auditoria audit review inspect health",
        "domain": "engineering",
    },
]

#: The anti-stall/anti-deflection wording of these recipes stays local on
#: purpose: the storage layer must not import ``inference`` (AEL layered
#: architecture), so it cannot share ``inference.prompt_fragments``.
BASELINE_RECIPES: Final[list[dict[str, Any]]] = [
    {
        "id": "recipe_autonomous_fs_inspection",
        "pattern_id": "pattern_fs_inspection",
        "name": "Direct Autonomous File & Directory Inspection",
        "tool_sequence": ["host_cli", "read_file"],
        "guidelines": (
            "Execute tools immediately to inspect directory structure or read files. "
            "Never ask conversational permission before read-only discovery. "
            "Present concrete findings directly."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.5,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_conversational_stalling_deadend",
        "pattern_id": "pattern_fs_inspection",
        "name": "Conversational Permission Stalling Antipattern",
        "tool_sequence": [],
        "guidelines": (
            "Antipattern: Asking '¿Estás de acuerdo?' or promising 'Comenzaré por listar...' "
            "without invoking tools freezes autonomous progress and causes execution failure."
        ),
        "state": STATE_FAILED_DEAD_END,
        "reward_weight": 0.0,
        "penalty_weight": 3.0,
    },
    {
        "id": "recipe_web_search_synthesis",
        "pattern_id": "pattern_web_research",
        "name": "Targeted Web Search & Source Synthesis",
        "tool_sequence": ["web_search"],
        "guidelines": (
            "Execute targeted queries with the web_search tool. "
            "Synthesize verifiable findings directly with source citations. "
            "Never invent facts or hallucinate external information."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.0,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_hypothesis_driven_fix",
        "pattern_id": "pattern_code_fix",
        "name": "Hypothesis-Driven Reproduce, Patch, and Verify",
        "tool_sequence": ["host_cli", "read_file", "edit_file"],
        "guidelines": (
            "Examine failure symptoms and logs first. Formulate root-cause hypothesis, "
            "apply minimal surgical fix, and execute unit tests to prove regression freedom."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.2,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_first_principles_architecture",
        "pattern_id": "pattern_architecture_design",
        "name": "First-Principles Conceptual Architecture",
        "tool_sequence": [],
        "guidelines": (
            "Explain problem from first principles, propose concrete architectural solution, "
            "use precise real-world analogies, keep response concise, and ask at most one clarifying question."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.0,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_procedural_bulk_generator",
        "pattern_id": "pattern_bulk_data_generation",
        "name": "Procedural Bulk Data Generator",
        "tool_sequence": ["docker_sandbox", "workspace_exec"],
        "guidelines": (
            "For bulk tabular or synthetic data generation (>100 records), NEVER stream raw rows "
            "into chat or hardcode large literal arrays inside tool calls. Write a compact "
            "algorithmic/procedural Python script and execute it via docker_sandbox or "
            "workspace_exec to output directly to disk. Report generation metrics and file path "
            "upon completion."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.5,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_bulk_data_hardcode_deadend",
        "pattern_id": "pattern_bulk_data_generation",
        "name": "Hardcoded Bulk Data Emission Antipattern",
        "tool_sequence": [],
        "guidelines": (
            "Antipattern: Hardcoding large literal lists or attempting single-turn chat emission "
            "of thousands of rows causes token budget overflow, truncation mid-JSON, and "
            "execution failure."
        ),
        "state": STATE_FAILED_DEAD_END,
        "reward_weight": 0.0,
        "penalty_weight": 3.0,
    },
    {
        "id": "recipe_stateful_long_form_authoring",
        "pattern_id": "pattern_long_form_authoring",
        "name": "Stateful Long-Form Authoring with Checkpoints",
        "tool_sequence": ["workspace_write", "workspace_exec"],
        "guidelines": (
            "For extensive multi-chapter documents or books, do not attempt monolithic generation in chat, "
            "and NEVER stop after chapter 1 or ask conversational permission ('¿deseas que continúe?'). "
            "Create target markdown files on disk, maintain a progress checkpoint ledger, generate dense batches, "
            "append to disk, and either chain consecutive tool calls or execute an automated generation script via "
            "workspace_exec/host_cli until the entire volume is completed on disk."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.5,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_deep_reasoning_delegation",
        "pattern_id": "pattern_complex_deduction",
        "name": "Deep Reasoning Engine Delegation",
        "tool_sequence": ["deep_reasoning"],
        "guidelines": (
            "For complex multi-step logic riddles, probability puzzles, mathematical proofs, "
            "or constraint satisfaction problems, delegate formal deduction directly to "
            "the deep_reasoning tool. Never guess or hallucinate logic shortcuts. Once the "
            "deep_reasoning observation arrives, synthesize the solution clearly and concisely."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.5,
        "penalty_weight": 0.0,
    },
    {
        "id": "recipe_deep_codebase_audit",
        "pattern_id": "pattern_codebase_audit",
        "name": "Autonomous Technical and Architectural Codebase Audit",
        "tool_sequence": ["workspace_map", "host_cli", "workspace_inspect"],
        "guidelines": (
            "When tasked with reviewing, auditing, or determining whether a codebase meets "
            "expectations, never stop at line 100 or ask conversational permission. "
            "First map project structure, execute test suites via host_cli (e.g. pytest), "
            "inspect architecture documentation, and examine the critical execution pipeline "
            "before synthesizing a definitive architectural verdict."
        ),
        "state": STATE_VALIDATED,
        "reward_weight": 2.5,
        "penalty_weight": 0.0,
    },
]


class ProceduralMemoryEngine:
    """Manages procedural recipes, task patterns, and outcome reinforcement."""

    def __init__(
        self,
        graph: ProceduralGraph,
        embedder: HeuristicEmbedder | None = None,
        index_path: str | None = None,
        dimensions: int = HEURISTIC_INDEX_DIMENSIONS,
        min_confidence: float = HEURISTIC_MIN_CONFIDENCE,
    ) -> None:
        self.graph = graph
        self.embedder = embedder
        self.min_confidence = float(min_confidence)
        # The consolidated heuristics live in their own HNSW index: the
        # concept index answers "what do I know", this one answers "what
        # worked the last time this happened".
        self.heuristic_index = VectorIndex(dimensions=dimensions, capacity=20_000)
        self._index_path = index_path
        if index_path and os.path.isfile(index_path):
            try:
                self.heuristic_index.load(index_path)
            except Exception as exc:  # noqa: BLE001 - a lost index is rebuilt
                logger.warning("the heuristic index could not be loaded: %s", exc)
        self.ensure_baseline_recipes()

    def ensure_baseline_recipes(self) -> None:
        """Seed foundational task patterns and recipes if not present."""
        try:
            for pattern in BASELINE_PATTERNS:
                self.graph.upsert_task_pattern(
                    pattern_id=pattern["id"],
                    name=pattern["name"],
                    signature=pattern["signature"],
                    domain=pattern.get("domain", "general"),
                )

            for recipe in BASELINE_RECIPES:
                self.graph.upsert_recipe(
                    recipe_id=recipe["id"],
                    name=recipe["name"],
                    tool_sequence=recipe.get("tool_sequence", []),
                    guidelines=recipe["guidelines"],
                    state=recipe.get("state", STATE_VALIDATED),
                    reward_weight=float(recipe.get("reward_weight", 1.0)),
                    penalty_weight=float(recipe.get("penalty_weight", 0.0)),
                )
                pattern_id = recipe.get("pattern_id")
                if pattern_id:
                    self.graph.link_resolved_by(
                        pattern_id=pattern_id,
                        recipe_id=recipe["id"],
                        weight=float(recipe.get("reward_weight", 1.0)),
                        success_rate=1.0 if recipe.get("state") == STATE_VALIDATED else 0.0,
                    )
        except Exception as exc:
            logger.warning("failed to seed procedural baseline recipes: %s", exc)

    def match_patterns(self, text: str) -> list[str]:
        """Match query text against task pattern signatures."""
        tokens = _tokenize(text)
        matched: list[tuple[int, str]] = []

        for pattern in BASELINE_PATTERNS:
            sig_tokens = _tokenize(str(pattern["signature"]))
            overlap = len(tokens & sig_tokens)
            if overlap > 0:
                matched.append((overlap, pattern["id"]))

        matched.sort(key=lambda item: -item[0])
        return [pattern_id for _, pattern_id in matched]

    def retrieve_heuristics(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve the most relevant operational recipes and dead-end antipatterns."""
        matched_pattern_ids = self.match_patterns(query)
        recipes: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # Fetch recipes linked to matched patterns first
        for pid in matched_pattern_ids:
            pattern_recipes = self.graph.get_recipes_for_pattern(pid)
            for rec in pattern_recipes:
                if rec["id"] not in seen_ids:
                    seen_ids.add(rec["id"])
                    recipes.append(rec)

        # Fallback to general high-ranking recipes if no pattern matched
        if not recipes:
            all_recipes = self.graph.get_all_procedural_recipes()
            for rec in all_recipes[:top_k]:
                if rec["id"] not in seen_ids:
                    seen_ids.add(rec["id"])
                    recipes.append(rec)

        # Sort: active verified recipes first, then antipatterns
        recipes.sort(
            key=lambda r: (
                0 if r.get("state") == STATE_FAILED_DEAD_END else 1,
                float(r.get("reward_weight", 1.0)) - float(r.get("penalty_weight", 0.0)),
            ),
            reverse=True,
        )
        return recipes[:top_k]

    def record_outcome(
        self,
        recipe_id: str,
        success: bool,
        reward_delta: float = 0.2,
        penalty_delta: float = 0.5,
    ) -> None:
        """Reinforce a successful recipe or penalize a failure."""
        try:
            self.graph.reinforce_recipe(
                recipe_id=recipe_id,
                success=success,
                reward_delta=reward_delta,
                penalty_delta=penalty_delta,
            )
        except Exception as exc:
            logger.warning("failed to reinforce procedural recipe %s: %s", recipe_id, exc)

    def link_recipe_to_concepts(self, recipe_id: str, concept_ids: Sequence[str]) -> None:
        """Create cross-memory links from procedural recipe to declarative concepts."""
        for cid in concept_ids:
            try:
                self.graph.link_operates_on(recipe_id=recipe_id, concept_id=cid)
            except Exception as exc:
                logger.debug("failed to link recipe %s to concept %s: %s", recipe_id, cid, exc)

    # ------------------------------------------------------------------
    # Consolidated heuristics (post-mortem)
    # ------------------------------------------------------------------
    @staticmethod
    def heuristic_id(heuristic: Mapping[str, Any]) -> str:
        """Return the deterministic identifier of a consolidated heuristic.

        The identity is the content: the same lesson learned twice is the same
        heuristic, so the store never accumulates duplicates.
        """
        seed = "|".join(
            str(heuristic.get(field, "")).strip().lower()
            for field in ("trigger", "lesson", "action")
        )
        return f"heur:{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def heuristic_text(heuristic: Mapping[str, Any]) -> str:
        """Return the text that represents a heuristic in the embedding space."""
        return " ".join(
            str(heuristic.get(field, "")).strip()
            for field in ("trigger", "lesson", "avoid", "action")
        ).strip()

    def store_heuristic(
        self,
        heuristic: Mapping[str, Any],
        universe_id: str = "",
        source: str = "post-mortem",
    ) -> str:
        """Persist a consolidated heuristic and index its embedding.

        The heuristic is written to KùzuDB and its embedding is added to the
        HNSW index, so a later turn can retrieve it by semantic similarity in
        sub-millisecond time.
        """
        heuristic_id = self.heuristic_id(heuristic)
        self.graph.upsert_procedural_heuristic(
            heuristic_id=heuristic_id,
            trigger=str(heuristic.get("trigger", "")).strip(),
            lesson=str(heuristic.get("lesson", "")).strip(),
            avoid=str(heuristic.get("avoid", "")).strip(),
            action=str(heuristic.get("action", "")).strip(),
            confidence=float(heuristic.get("confidence", 0.5)),
            universe_id=universe_id,
            source=source,
        )
        if self.embedder is not None:
            try:
                vector = self.embedder.embed(self.heuristic_text(heuristic))
                self.heuristic_index.add(heuristic_id, vector)
            except Exception as exc:
                logger.warning("the heuristic %s could not be indexed: %s", heuristic_id, exc)
        return heuristic_id

    def retrieve_experiences(
        self,
        query: str,
        top_k: int = 2,
        min_similarity: float = 0.50,
    ) -> list[dict[str, Any]]:
        """Return the consolidated heuristics that match a query.

        The retrieval is bi-modal (semantic + lexical gate): the query is
        embedded and searched in the HNSW index of the heuristics; candidates
        must survive the confidence and similarity thresholds AND exhibit token
        overlap with the heuristic's trigger, lesson, or avoid condition to
        prevent false-positive memory poisoning across disjoint domains.
        """
        if self.embedder is None or top_k <= 0:
            return []
        if not len(self.heuristic_index):
            return []
        try:
            vector = self.embedder.embed(query)
        except Exception as exc:
            logger.warning("the heuristic retrieval could not embed the query: %s", exc)
            return []
        matches = self.heuristic_index.search(vector, top_k=max(top_k * 4, 8))
        query_tokens = _domain_tokens(query)
        experiences: list[dict[str, Any]] = []
        for key, similarity in matches:
            if similarity < min_similarity:
                continue
            row = self.graph.get_procedural_heuristic(key)
            if row is None:
                continue
            if float(row.get("confidence", 0.0)) < self.min_confidence:
                continue
            # Lexical Grounding Gate: reject semantic drift when query and heuristic share zero domain tokens
            heur_tokens = _domain_tokens(f"{row.get('trigger', '')} {row.get('avoid', '')} {row.get('lesson', '')}")
            if query_tokens and heur_tokens and not (query_tokens & heur_tokens):
                continue
            row["similarity"] = float(similarity)
            experiences.append(row)
            if len(experiences) >= top_k:
                break
        return experiences

    def note_experience_usage(
        self, experiences: Sequence[Mapping[str, Any]]
    ) -> None:
        """Record that the given consolidated heuristics were injected into a turn.

        The usage counter is updated through the graph, so a lesson that keeps
        being retrieved can be told apart from one that was learned once and
        never used again.
        """
        for experience in experiences:
            heuristic_id = str(experience.get("id", "")).strip()
            if not heuristic_id:
                continue
            try:
                self.graph.mark_procedural_heuristic_used(heuristic_id)
            except Exception as exc:
                logger.warning(
                    "the usage of heuristic %s could not be recorded: %s",
                    heuristic_id,
                    exc,
                )

    def record_experience_outcome(
        self,
        experiences: Sequence[Mapping[str, Any]],
        success: bool,
        reward_delta: float = HEURISTIC_REWARD_DELTA,
        penalty_delta: float = HEURISTIC_PENALTY_DELTA,
    ) -> None:
        """Reinforce or decay the heuristics used in a turn from its outcome.

        A failed reuse lowers the confidence (clamped to ``[0, 1]``) so the
        lesson stops being injected once it crosses the minimum-confidence
        filter; a success gently reinforces it. A heuristic is never deleted
        implicitly: only an explicit purge removes it.
        """
        for experience in experiences:
            heuristic_id = str(experience.get("id", "")).strip()
            if not heuristic_id:
                continue
            try:
                self.graph.reinforce_procedural_heuristic(
                    heuristic_id,
                    success=success,
                    reward_delta=reward_delta,
                    penalty_delta=penalty_delta,
                )
            except Exception as exc:
                logger.warning(
                    "the outcome of heuristic %s could not be recorded: %s",
                    heuristic_id,
                    exc,
                )

    def purge_heuristics(self, query: str) -> int:
        """Purge heuristics matching query or ID from KùzuDB and rebuild the vector index."""
        deleted = self.graph.purge_procedural_heuristics(query)
        if deleted > 0:
            self.rebuild_heuristic_index()
        return deleted

    def rebuild_heuristic_index(self) -> None:
        """Rebuild the vector index from all active heuristics in KùzuDB."""
        self.heuristic_index = VectorIndex(
            dimensions=self.heuristic_index.dimensions, capacity=20_000
        )
        if self.embedder is not None:
            for item in self.graph.fetch_procedural_heuristics(limit=10_000):
                hid = item["id"]
                text = self.heuristic_text(item)
                try:
                    vec = self.embedder.embed(text)
                    self.heuristic_index.add(hid, vec)
                except Exception:
                    pass
        self.save_heuristic_index()

    def save_heuristic_index(self) -> None:
        """Persist the HNSW index of the consolidated heuristics."""
        if not self._index_path:
            return
        try:
            self.heuristic_index.save(self._index_path)
        except Exception as exc:
            logger.warning("the heuristic index could not be saved: %s", exc)
