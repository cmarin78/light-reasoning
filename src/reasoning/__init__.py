"""Deterministic Symbolic Reasoning Engine for Synap.

Provides forward-chaining deduction, invariant checking, and cross-universe
negative knowledge propagation at zero token cost.
"""

from __future__ import annotations

from reasoning.engine import DEFAULT_RULES, DeterministicRuleEngine
from reasoning.adversarial_critic import AdversarialCritic, CriticVerdict
from reasoning.mcts_planner import (
    BranchLeaf,
    MCTSPlanner,
    MCTSResult,
    ProposedToolCall,
    branch_universe_id,
    should_branch,
)
from reasoning.post_mortem_consolidator import (
    ConsolidationReport,
    Heuristic,
    PostMortemConsolidator,
)
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    GoalTask,
    GoalVerificationReport,
    WorkerSlotState,
)
from reasoning.reflective_investigator import (
    DoubtAssessment,
    DoubtDetector,
    InvestigationPlanner,
    InvestigationRecommendation,
    ReflectiveEvaluator,
    ReflectiveSynthesisScore,
)
from reasoning.curiosity_engine import (
    CuriosityEngine,
    CuriosityExplorationReport,
    CuriositySeed,
)
from reasoning.inner_dialogue import (
    DialecticReport,
    InnerDialogueEngine,
    InnerTurn,
    ROLE_EMPIRICIST,
    ROLE_EXECUTIVE,
    ROLE_PROPOSER,
    ROLE_SKEPTIC,
)
from reasoning.dream_loop import (
    AutonomousDreamLoop,
    DreamCycleReport,
)
from reasoning.rules import (
    Fact,
    InferenceResult,
    Rule,
    RuleType,
    parse_fact_string,
    unify_pattern,
)

__all__ = [
    "AdversarialCritic",
    "CriticVerdict",
    "Fact",
    "Rule",
    "RuleType",
    "InferenceResult",
    "DEFAULT_RULES",
    "DeterministicRuleEngine",
    "parse_fact_string",
    "unify_pattern",
    "BranchLeaf",
    "MCTSPlanner",
    "MCTSResult",
    "ProposedToolCall",
    "branch_universe_id",
    "should_branch",
    "ConsolidationReport",
    "Heuristic",
    "PostMortemConsolidator",
    "GoalOrchestrator",
    "GoalPlan",
    "GoalTask",
    "GoalProgressSnapshot",
    "GoalVerificationReport",
    "GoalExecutionResult",
    "WorkerSlotState",
    "DoubtAssessment",
    "DoubtDetector",
    "InvestigationRecommendation",
    "InvestigationPlanner",
    "ReflectiveEvaluator",
    "ReflectiveSynthesisScore",
    "CuriosityEngine",
    "CuriosityExplorationReport",
    "CuriositySeed",
    "InnerDialogueEngine",
    "DialecticReport",
    "InnerTurn",
    "ROLE_PROPOSER",
    "ROLE_SKEPTIC",
    "ROLE_EMPIRICIST",
    "ROLE_EXECUTIVE",
    "AutonomousDreamLoop",
    "DreamCycleReport",
]
