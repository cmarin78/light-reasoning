"""Hebbian synaptic decay and compaction (Synap, Phase 2).

Implements the temporal weight law of the memory architecture doc::

    W_ij(t) = W_ij(0) * exp(-lambda * dt) + alpha * ln(1 + co_occurrences_ij)

with ``dt`` the elapsed time in hours since the last co-activation.

Reinforcement gating: the Hebbian term is a bonus that a pair *earns* when it
co-activates. It is therefore granted only when the edge co-activated since
the previous cycle (detected through the ``co_occurrences`` counter); a
synapse that has not co-activated decays purely exponentially. This keeps the
cycle stable -- an unconditional bonus would saturate every edge at 1.0 after
a handful of cycles -- and lets stale synapses fall below the prune
threshold, which is what the compaction pass collects.

The previous ``co_occurrences`` counts (the baseline the gate compares
against) are kept per universe and persisted through the graph store, so a
restarted process still knows which pairs co-activated since its last cycle
and interleaved universes never overwrite each other's baseline.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Final, Mapping

from storage.graph.penalty import clamp
from storage.ports import GraphStore

__all__ = ["HebbianDecayEngine", "updated_weight", "MS_PER_HOUR"]

#: Milliseconds in one hour; graph timestamps are epoch milliseconds.
MS_PER_HOUR: Final[float] = 3_600_000.0

#: Lower bound of the admissible synaptic weight range.
MIN_EDGE_WEIGHT: Final[float] = 0.01

#: Upper bound of the admissible synaptic weight range.
MAX_EDGE_WEIGHT: Final[float] = 1.0


def updated_weight(
    weight: float,
    decay_lambda: float,
    co_occurrences: int,
    delta_hours: float,
    alpha: float,
    reinforced: bool = True,
) -> float:
    """Return the decayed (and, when reinforced, boosted) weight of a synapse.

    ``reinforced`` controls whether the Hebbian term ``alpha * ln(1 + N)`` is
    granted; it is only granted when the pair co-activated since the previous
    cycle.
    """
    elapsed = delta_hours if delta_hours > 0.0 else 0.0
    decayed = weight * math.exp(-decay_lambda * elapsed)
    if not reinforced:
        return decayed
    return decayed + alpha * math.log(1.0 + max(co_occurrences, 0))


class HebbianDecayEngine:
    """Applies the Hebbian decay cycle to the ``CORRELATES_WITH`` edges."""

    def __init__(
        self,
        kuzu_engine: GraphStore,
        default_lambda: float = 0.015,
        alpha: float = 0.12,
        prune_threshold: float = 0.01,
    ) -> None:
        if default_lambda < 0.0:
            raise ValueError("default_lambda must be non-negative")
        if alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        if prune_threshold < 0.0:
            raise ValueError("prune_threshold must be non-negative")
        self.kuzu_engine = kuzu_engine
        self.default_lambda = default_lambda
        self.alpha = alpha
        self.prune_threshold = prune_threshold
        self._lock = threading.Lock()
        self._co_occurrence_baseline: dict[str, dict[tuple[str, str], int]] = {}
        self.cycles_run = 0
        self.edges_updated = 0
        self.edges_pruned = 0

    def _baseline_for(self, universe_id: str) -> dict[tuple[str, str], int]:
        """Return the baseline of one universe, loading it once on demand."""
        if universe_id not in self._co_occurrence_baseline:
            self._co_occurrence_baseline[universe_id] = self._load_baseline(
                universe_id
            )
        return self._co_occurrence_baseline[universe_id]

    def _load_baseline(self, universe_id: str) -> dict[tuple[str, str], int]:
        """Read the persisted baseline, tolerating a missing or corrupt one."""
        loader = getattr(self.kuzu_engine, "load_hebbian_baseline", None)
        if loader is None:
            return {}
        try:
            persisted = loader(universe_id)
        except Exception:
            return {}
        if not isinstance(persisted, Mapping):
            return {}
        baseline: dict[tuple[str, str], int] = {}
        for key, count in persisted.items():
            try:
                source, target = key
                baseline[(str(source), str(target))] = int(count)
            except (TypeError, ValueError):
                continue
        return baseline

    def _persist_baseline(
        self, universe_id: str, baseline: Mapping[tuple[str, str], int]
    ) -> None:
        """Write the baseline back, best effort: it never stops the cycle."""
        saver = getattr(self.kuzu_engine, "save_hebbian_baseline", None)
        if saver is None:
            return
        try:
            saver(universe_id, baseline)
        except Exception:
            return

    def decay_cycle(self, universe_id: str, current_time: int) -> dict[str, int]:
        """Run one decay + compaction cycle over a universe's correlation edges.

        Returns ``{"updated_edges": int, "pruned_edges": int}``.
        """
        with self._lock:
            edges = self.kuzu_engine.fetch_correlation_edges(universe_id)
            baseline = self._baseline_for(universe_id)
            updates: list[dict[str, Any]] = []
            pruned: list[tuple[str, str]] = []
            observed: dict[tuple[str, str], int] = {}
            for edge in edges:
                source_id = str(edge["source_id"])
                target_id = str(edge["target_id"])
                key = (source_id, target_id)
                co_occurrences = int(edge["co_occurrences"])
                previous = baseline.get(key)
                reinforced = previous is not None and co_occurrences > previous
                observed[key] = co_occurrences

                last = int(edge["last_co_activation"])
                if last <= 0:
                    delta_hours = 0.0
                else:
                    delta_hours = max(0.0, (current_time - last) / MS_PER_HOUR)
                decay_lambda = float(edge["decay_lambda"]) or self.default_lambda
                raw = updated_weight(
                    weight=float(edge["weight"]),
                    decay_lambda=decay_lambda,
                    co_occurrences=co_occurrences,
                    delta_hours=delta_hours,
                    alpha=self.alpha,
                    reinforced=reinforced,
                )
                if raw < self.prune_threshold:
                    pruned.append((source_id, target_id))
                    continue
                bounded = clamp(raw, MIN_EDGE_WEIGHT, MAX_EDGE_WEIGHT)
                updates.append(
                    {
                        "source_id": source_id,
                        "target_id": target_id,
                        "weight": bounded,
                        "last_co_activation": int(current_time),
                    }
                )

            updated = self.kuzu_engine.update_correlation_weights(updates) if updates else 0
            prune_count = (
                self.kuzu_engine.delete_correlation_edges(pruned) if pruned else 0
            )
            self._co_occurrence_baseline[universe_id] = observed
            self._persist_baseline(universe_id, observed)

            self.cycles_run += 1
            self.edges_updated += updated
            self.edges_pruned += prune_count
            return {"updated_edges": updated, "pruned_edges": prune_count}

    def stats(self) -> Mapping[str, int]:
        """Return cumulative counters for observability."""
        with self._lock:
            return {
                "cycles_run": self.cycles_run,
                "edges_updated": self.edges_updated,
                "edges_pruned": self.edges_pruned,
            }
