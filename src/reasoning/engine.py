"""Deterministic Symbolic Rule Engine for Synap.

Executes forward-chaining deduction, invariant enforcement, and cross-universe
negative knowledge propagation over KùzuDB knowledge graphs at zero token cost
and sub-millisecond execution times.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Final, Mapping, Sequence

from storage.kuzu_graph import STATE_FAILED_DEAD_END
from storage.ports import GraphStore
from reasoning.rules import (
    Fact,
    InferenceResult,
    Rule,
    RuleType,
    parse_fact_string,
    unify_pattern,
)

logger = logging.getLogger("synap.reasoning.engine")

#: Default cognitive rules pre-installed in every engine instance.
DEFAULT_RULES: Final[list[Rule]] = [
    Rule(
        rule_id="RULE-INV-001",
        name="DeadEndDecisionConflict",
        conditions=[
            'Decision(?d, state="COMMITTED")',
            "Activates(?d, ?c)",
            'Concept(?c, state="FAILED_DEAD_END")',
        ],
        conclusions=[
            'InvalidateDecision(?d, reason="Decision adopted disproven dead-end concept", fatal_concept=?c)'
        ],
        rule_type=RuleType.INVARIANT,
        confidence=1.0,
        priority=100,
        description="A committed decision must never depend on a concept proven fatal.",
    ),
    Rule(
        rule_id="RULE-RET-002",
        name="SupersededDecisionRetraction",
        conditions=[
            "Supersedes(?d_win, ?d_lose)",
            'Decision(?d_lose, state="COMMITTED")',
        ],
        conclusions=[
            'RetractDecisionState(?d_lose, state="SUPERSEDED", winner=?d_win)'
        ],
        rule_type=RuleType.RETRACTION,
        confidence=1.0,
        priority=90,
        description="A decision superseded by empirical evidence must be retracted from COMMITTED to SUPERSEDED.",
    ),
    Rule(
        rule_id="RULE-PROP-003",
        name="DeadEndTransitivePropagation",
        conditions=[
            'Concept(?c1, state="FAILED_DEAD_END")',
            "CorrelatesWith(?c1, ?c2)",
            'Concept(?c2, state="HYPOTHESIS")',
        ],
        conclusions=[
            "PenalizeConcept(?c2, penalty=1.2, source=?c1)"
        ],
        rule_type=RuleType.PROPAGATION,
        confidence=0.85,
        priority=80,
        description="Hypotheses strongly correlated with proven dead ends inherit exploratory penalties.",
    ),
    Rule(
        rule_id="RULE-INV-004",
        name="RecipeSafetyAudit",
        conditions=[
            "Recipe(?r)",
            "OperatesOn(?r, ?c)",
            'Concept(?c, state="FAILED_DEAD_END")',
        ],
        conclusions=[
            'DeprecateRecipe(?r, reason="Procedural recipe references dead-end concept", concept=?c)'
        ],
        rule_type=RuleType.INVARIANT,
        confidence=0.95,
        priority=70,
        description="Procedural heuristics operating on disproven components are deprecated.",
    ),
]


class DeterministicRuleEngine:
    """Zero-GPU forward-chaining rule engine with bidirectional KùzuDB sync."""

    def __init__(self, rules: Sequence[Rule] | None = None) -> None:
        self._rules: list[Rule] = list(rules) if rules is not None else list(DEFAULT_RULES)
        self._rules.sort(key=lambda r: -r.priority)
        self._working_memory: set[Fact] = set()
        self._facts_by_pred: dict[str, list[Fact]] = defaultdict(list)
        self._inferences: list[InferenceResult] = []
        self._fired_activations: set[tuple[str, tuple[tuple[str, Any], ...]]] = set()

    # ------------------------------------------------------------------
    # Rule and Fact Management
    # ------------------------------------------------------------------
    def add_rule(self, rule: Rule) -> None:
        """Register a new symbolic rule and keep rules sorted by priority."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: -r.priority)

    def add_fact(self, fact: Fact | str) -> bool:
        """Add a ground fact to working memory. Returns True if newly added."""
        parsed = parse_fact_string(fact) if isinstance(fact, str) else fact
        if parsed in self._working_memory:
            return False
        self._working_memory.add(parsed)
        self._facts_by_pred[parsed.predicate].append(parsed)
        return True

    def add_facts(self, facts: Sequence[Fact | str]) -> int:
        """Add multiple facts. Returns count of newly inserted facts."""
        added = 0
        for f in facts:
            if self.add_fact(f):
                added += 1
        return added

    def clear(self) -> None:
        """Reset working memory, activations, and inferences."""
        self._working_memory.clear()
        self._facts_by_pred.clear()
        self._inferences.clear()
        self._fired_activations.clear()

    @property
    def facts(self) -> set[Fact]:
        return set(self._working_memory)

    @property
    def inferences(self) -> list[InferenceResult]:
        return list(self._inferences)

    # ------------------------------------------------------------------
    # Forward Chaining Algorithm
    # ------------------------------------------------------------------
    def forward_chain(self, max_iterations: int = 50) -> list[InferenceResult]:
        """Apply rules to working memory until reaching a fixpoint or iteration limit.

        Algorithm:
        1. Evaluates rules in priority order.
        2. Backtracking pattern matcher matches multi-condition conjuncts.
        3. Fired activations are recorded to prevent infinite loops.
        4. Newly derived facts are added to working memory and feed subsequent iterations.
        """
        new_inferences_total: list[InferenceResult] = []

        for iteration in range(1, max_iterations + 1):
            derived_in_pass: list[InferenceResult] = []

            for rule in self._rules:
                activations = self._match_rule_conditions(rule)
                for bindings, triggering_facts in activations:
                    # Deduplicate activation: (rule_id, canonical_bindings)
                    sorted_bindings = tuple(sorted(bindings.items()))
                    activation_key = (rule.rule_id, sorted_bindings)
                    if activation_key in self._fired_activations:
                        continue
                    self._fired_activations.add(activation_key)

                    # Generate derived conclusions
                    for concl_pattern in rule.conclusions:
                        derived_fact = self._substitute_pattern(concl_pattern, bindings)
                        self.add_fact(derived_fact)

                        inf = InferenceResult(
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            derived_fact=derived_fact,
                            triggering_facts=triggering_facts,
                            bindings=bindings,
                            confidence=rule.confidence,
                        )
                        derived_in_pass.append(inf)
                        self._inferences.append(inf)
                        new_inferences_total.append(inf)

            # Fixpoint reached: no new facts derived in this pass
            if not derived_in_pass:
                logger.debug("Rule engine reached fixpoint at iteration %d", iteration)
                break

        return new_inferences_total

    def _match_rule_conditions(
        self, rule: Rule
    ) -> list[tuple[dict[str, Any], list[Fact]]]:
        """Find all variable assignments satisfying all conditions of a rule."""
        if not rule.conditions:
            return []

        # Start with empty binding
        solutions: list[tuple[dict[str, Any], list[Fact]]] = [({}, [])]

        for cond in rule.conditions:
            pred = cond.split("(", 1)[0].strip()
            candidate_facts = self._facts_by_pred.get(pred, [])
            next_solutions: list[tuple[dict[str, Any], list[Fact]]] = []

            for current_bindings, current_triggers in solutions:
                for fact in candidate_facts:
                    updated_bindings = unify_pattern(cond, fact, current_bindings)
                    if updated_bindings is not None:
                        next_solutions.append(
                            (updated_bindings, current_triggers + [fact])
                        )
            solutions = next_solutions
            if not solutions:
                break

        return solutions

    def _substitute_pattern(
        self, pattern_str: str, bindings: Mapping[str, Any]
    ) -> Fact:
        """Instantiate a conclusion pattern with bound variable values."""
        clean = pattern_str.strip()
        if "(" not in clean:
            return Fact.create(clean)

        pred, raw_args = clean.split("(", 1)
        pred = pred.strip()
        raw_args = raw_args.rstrip(")").strip()

        # Parse args template
        from reasoning.rules import _parse_args_string

        p_args, p_kwargs = _parse_args_string(raw_args)

        inst_args: list[Any] = []
        for a in p_args:
            if isinstance(a, str) and a.startswith("?"):
                var_name = a[1:]
                inst_args.append(bindings.get(var_name, a))
            else:
                inst_args.append(a)

        inst_kwargs: dict[str, Any] = {}
        for k, v in p_kwargs.items():
            if isinstance(v, str) and v.startswith("?"):
                var_name = v[1:]
                inst_kwargs[k] = bindings.get(var_name, v)
            else:
                inst_kwargs[k] = v

        return Fact.create(pred, *inst_args, **inst_kwargs)

    # ------------------------------------------------------------------
    # KùzuDB Graph Integration
    # ------------------------------------------------------------------
    def sync_from_kuzu(
        self, kuzu_engine: GraphStore, universe_id: str | None = None
    ) -> int:
        """Ingest nodes and edges from KùzuDB into working memory as ground facts.

        Populates:
        - Concept(id, state=state, penalty_weight=w)
        - Decision(id, state=state, universe_id=u)
        - Activates(decision_id, concept_id)
        - Supersedes(winner_id, loser_id)
        - CorrelatesWith(concept1, concept2, weight=w)
        - Recipe(recipe_id)
        - OperatesOn(recipe_id, concept_id)
        """
        initial_count = len(self._working_memory)

        # 1. Ingest Concepts
        concept_query = "MATCH (c:Concept) RETURN c.id, c.state, c.penalty_weight"
        for row in kuzu_engine.fetch_query(concept_query):
            cid, state, penalty = str(row[0]), str(row[1]), float(row[2])
            self.add_fact(
                Fact.create("Concept", cid, state=state, penalty_weight=penalty)
            )

        # 2. Ingest Decisions
        if universe_id:
            dec_query = (
                f"MATCH (d:Decision) WHERE d.universe_id = '{universe_id}' "
                "RETURN d.id, d.state, d.universe_id, d.confidence"
            )
        else:
            dec_query = "MATCH (d:Decision) RETURN d.id, d.state, d.universe_id, d.confidence"
        for row in kuzu_engine.fetch_query(dec_query):
            did, state, uid, conf = str(row[0]), str(row[1]), str(row[2]), float(row[3])
            self.add_fact(
                Fact.create("Decision", did, state=state, universe_id=uid, confidence=conf)
            )

        # 3. Ingest ACTIVATES (Decision -> Concept)
        act_query = "MATCH (d:Decision)-[a:ACTIVATES]->(c:Concept) RETURN d.id, c.id, a.weight"
        try:
            for row in kuzu_engine.fetch_query(act_query):
                did, cid, weight = str(row[0]), str(row[1]), float(row[2])
                self.add_fact(Fact.create("Activates", did, cid, weight=weight))
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            # Optional enrichment: a missing relation table must not abort the
            # sync, but the failure stays observable instead of silent.
            logger.debug("could not ingest ACTIVATES relations: %s", exc)

        # 4. Ingest SUPERSEDES
        sup_query = "MATCH (d1:Decision)-[s:SUPERSEDES]->(d2:Decision) RETURN d1.id, d2.id"
        try:
            for row in kuzu_engine.fetch_query(sup_query):
                self.add_fact(Fact.create("Supersedes", str(row[0]), str(row[1])))
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            logger.debug("could not ingest SUPERSEDES relations: %s", exc)

        # 5. Ingest CORRELATES_WITH
        corr_query = "MATCH (c1:Concept)-[r:CORRELATES_WITH]->(c2:Concept) RETURN c1.id, c2.id, r.weight"
        try:
            for row in kuzu_engine.fetch_query(corr_query):
                c1, c2, w = str(row[0]), str(row[1]), float(row[2])
                self.add_fact(Fact.create("CorrelatesWith", c1, c2, weight=w))
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            logger.debug("could not ingest CORRELATES_WITH relations: %s", exc)

        # 6. Ingest Procedural Recipes
        try:
            for r in kuzu_engine.get_all_procedural_recipes():
                rid = str(r["id"])
                self.add_fact(Fact.create("Recipe", rid, name=r.get("name", "")))
            # OperatesOn relations
            rec_edges = "MATCH (r:Recipe)-[o:OPERATES_ON]->(c:Concept) RETURN r.id, c.id"
            for row in kuzu_engine.fetch_query(rec_edges):
                self.add_fact(Fact.create("OperatesOn", str(row[0]), str(row[1])))
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            logger.debug("could not ingest procedural recipes: %s", exc)

        added = len(self._working_memory) - initial_count
        logger.debug("Synced %d ground facts from KùzuDB", added)
        return added

    def apply_to_kuzu(
        self, kuzu_engine: GraphStore, universe_id: str | None = None
    ) -> list[InferenceResult]:
        """Sync from KùzuDB, run forward chaining, and write back state mutations.

        Executes:
        - InvalidateDecision: sets decision state in Kùzu to 'REJECTED'
        - RetractDecisionState: sets decision state in Kùzu to 'SUPERSEDED'
        - PenalizeConcept: sets concept state to 'FAILED_DEAD_END' with specified penalty
        """
        self.sync_from_kuzu(kuzu_engine, universe_id=universe_id)
        new_inferences = self.forward_chain()

        for inf in new_inferences:
            fact = inf.derived_fact
            pred = fact.predicate

            if pred in ("InvalidateDecision", "RetractDecisionState"):
                if fact.args:
                    did = str(fact.args[0])
                    new_state = str(fact.get_kwarg("state", "REJECTED"))
                    # Update decision state in KùzuDB
                    try:
                        kuzu_engine.upsert_decision(
                            decision_id=did,
                            universe_id=str(fact.get_kwarg("universe_id", universe_id or "default")),
                            summary=f"[RULE ENFORCED] {fact.get_kwarg('reason', 'Invariant violation')}",
                            rationale=inf.format_explanation(),
                            state=new_state,
                            confidence=0.0,
                        )
                        logger.info("Enforced rule mutation: Decision %s -> %s", did, new_state)
                    except Exception as exc:
                        logger.warning("Failed to update decision %s in Kùzu: %s", did, exc)

            elif pred == "PenalizeConcept":
                if fact.args:
                    cid = str(fact.args[0])
                    penalty = float(fact.get_kwarg("penalty", 1.2))
                    try:
                        kuzu_engine.set_concept_state(
                            concept_id=cid,
                            state=STATE_FAILED_DEAD_END,
                            penalty_weight=penalty,
                        )
                        logger.info("Enforced rule mutation: Concept %s penalized (%.2f)", cid, penalty)
                    except Exception as exc:
                        logger.warning("Failed to penalize concept %s in Kùzu: %s", cid, exc)

        return new_inferences

    # ------------------------------------------------------------------
    # Explainability & Audit Trails
    # ------------------------------------------------------------------
    def explain_all(self) -> list[str]:
        """Return formatted derivation explanations for all inferences."""
        return [inf.format_explanation() for inf in self._inferences]
