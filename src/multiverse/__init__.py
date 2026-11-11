"""Synap Phase 4 multiverse: isolated universes, canonical bridges, negative transfer."""

from .conflict_arbitration import (
    ASSERTION_CONTRACT,
    ConflictArbitrator,
    EvidenceTier,
)
from .cross_universe_bridge import (
    CANONICAL_ALIASES,
    CrossUniverseBridge,
    canonical_key,
)
from .dead_end_propagation import (
    DEAD_END_MARKER,
    DEAD_END_STATE,
    DeadEndPropagator,
)
from .engine import MultiverseEngine, TransferQuery
from .universe_branch import UniverseBranch

__all__ = [
    "ASSERTION_CONTRACT",
    "CANONICAL_ALIASES",
    "ConflictArbitrator",
    "CrossUniverseBridge",
    "DEAD_END_MARKER",
    "DEAD_END_STATE",
    "DeadEndPropagator",
    "EvidenceTier",
    "MultiverseEngine",
    "TransferQuery",
    "UniverseBranch",
    "canonical_key",
]
