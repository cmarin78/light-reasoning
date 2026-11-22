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

import logging
import re
import unicodedata
from typing import Any, Final, Sequence

from storage.kuzu_graph import (
    STATE_FAILED_DEAD_END,
    STATE_VALIDATED,
    KuzuGraphEngine,
)

logger = logging.getLogger("synap.procedural")

__all__ = ["ProceduralMemoryEngine", "BASELINE_PATTERNS", "BASELINE_RECIPES"]

#: Token splitting pattern for intent signature matching.
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> set[str]:
    """Tokenize text into lowercase tokens with diacritics stripped.

    Spanish prompts carry accents ("capítulos", "datos"), while the intent
    signatures are plain ASCII. Normalizing both sides keeps matching
    accent-insensitive instead of splitting accented words into fragments.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return {token.lower() for token in _TOKEN_PATTERN.findall(stripped)}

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

    def __init__(self, graph: KuzuGraphEngine) -> None:
        self.graph = graph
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
