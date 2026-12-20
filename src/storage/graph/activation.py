"""Spreading-activation walk over the Kùzu graph."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping

from .base import GraphPrimitives
from .constants import (
    DEAD_END_SURFACE_ACTIVATION,
    DEFAULT_DEAD_END_CLASS,
    DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    FRONTIER_MIN_ACTIVATION,
    STATE_FAILED_DEAD_END,
    STATE_SUPERSEDED,
    SUPERSEDED_GAMMA,
)
from .dead_ends import (
    dead_end_confirmed_at,
    effective_dead_end_penalty,
    is_stale_dead_end,
    normalize_negative_knowledge_policy,
)
from .penalty import suppression


class ActivationGraphMixin(GraphPrimitives):
    """Activation methods of KuzuGraphEngine."""

    def traverse_spreading_activation(
        self,
        seed_scores: Mapping[str, float],
        damping: float = 0.65,
        max_hops: int = 2,
        threshold: float = 0.42,
        *,
        negative_policy: str = DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
        current_fingerprint: str = "",
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run the two-hop spreading activation walk with dead-end suppression.

        Implements (architecture doc, section 4.2)::

            A_i^(k+1) = sigma(A_i^(k) + d * sum_j W_ji/sqrt(deg(j)) * A_j^(k)
                              - gamma_i * P_i)

        Nodes in state ``FAILED_DEAD_END`` receive a ``gamma = 1.5`` penalty
        proportional to the penalty a policy assigns them; they are excluded
        from the returned frontier and never propagate energy further.

        ``negative_policy`` selects how the penalty of a dead end is computed
        (see :mod:`storage.graph.dead_ends`). It never relaxes the propagation
        rule: under every policy a dead end is a terminal node of the walk.
        ``current_fingerprint`` and ``now_ms`` feed the staleness and age of
        environmental dead ends; both are injectable for determinism.
        """
        if not seed_scores:
            return []
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        resolved_policy = normalize_negative_knowledge_policy(negative_policy)
        now = self._now_ms() if now_ms is None else int(now_ms)

        activation: dict[str, float] = {
            node_id: float(score) for node_id, score in seed_scores.items()
        }
        metadata: dict[str, tuple[str, str, float]] = {}
        dead_ends: set[str] = set()
        hop_of: dict[str, int] = {node_id: 0 for node_id in activation}

        # Seed metadata (names/states) so the frontier is self-describing.
        for row in self._fetch(
            """
            MATCH (c:Concept)
            WHERE c.id IN $ids
            RETURN c.id, c.name, c.state, coalesce(c.penalty_weight, 0.0)
            """,
            {"ids": list(seed_scores.keys())},
        ):
            node_id = str(row[0])
            if node_id not in activation:
                continue
            metadata[node_id] = (str(row[1]), str(row[2]), float(row[3]))
            if row[2] == STATE_FAILED_DEAD_END:
                dead_ends.add(node_id)

        frontier: set[str] = {
            node_id
            for node_id, score in activation.items()
            if score > FRONTIER_MIN_ACTIVATION and node_id not in dead_ends
        }

        for hop in range(1, max_hops + 1):
            if not frontier:
                break
            rows = self._fetch(
                """
                MATCH (s:Concept)-[r:CORRELATES_WITH]->(t:Concept)
                WHERE s.id IN $frontier
                RETURN s.id, t.id, t.name, t.state,
                       coalesce(t.penalty_weight, 0.0), r.weight,
                       coalesce(t.dead_end_class, ''),
                       coalesce(t.environment_fingerprint, ''),
                       coalesce(t.recorded_at, 0),
                       coalesce(t.revalidated_at, 0)
                """,
                {"frontier": sorted(frontier)},
            )
            if not rows:
                break

            # Out-degree of the frontier sources, used for the sqrt(deg(j))
            # normalisation that prevents hub dominance.
            degree: Counter[str] = Counter()
            for row in rows:
                degree[str(row[0])] += 1

            incoming: dict[str, float] = {}
            new_metadata: dict[str, tuple[str, str, float]] = {}
            dead_end_energy: dict[str, float] = {}
            for (
                source_id,
                target_id,
                name,
                state,
                penalty,
                weight,
                dead_end_class,
                fingerprint,
                recorded_at,
                revalidated_at,
            ) in rows:
                src = str(source_id)
                tgt = str(target_id)
                if src in dead_ends:
                    continue
                source_energy = activation.get(src, 0.0)
                if source_energy <= 0.0:
                    continue
                norm = math.sqrt(max(degree[src], 1))
                transfer = (source_energy * float(weight) / norm) * damping
                if transfer <= 0.0:
                    continue
                incoming[tgt] = incoming.get(tgt, 0.0) + transfer
                new_metadata[tgt] = (str(name), str(state), float(penalty))
                if state == STATE_FAILED_DEAD_END:
                    resolved_class = str(dead_end_class or "") or DEFAULT_DEAD_END_CLASS
                    stale = is_stale_dead_end(
                        resolved_class,
                        str(fingerprint or ""),
                        current_fingerprint,
                    )
                    age_ms = max(
                        0,
                        now
                        - dead_end_confirmed_at(
                            int(recorded_at or 0), int(revalidated_at or 0)
                        ),
                    )
                    dead_end_energy[tgt] = suppression(
                        effective_dead_end_penalty(
                            float(penalty),
                            resolved_class,
                            stale,
                            policy=resolved_policy,
                            surface=DEAD_END_SURFACE_ACTIVATION,
                            age_ms=age_ms,
                        )
                    )

            if not incoming:
                break

            next_frontier: set[str] = set()
            for target_id, energy in incoming.items():
                name, state, penalty = new_metadata[target_id]
                penalty_energy = 0.0
                if state == STATE_FAILED_DEAD_END:
                    penalty_energy = dead_end_energy.get(target_id, suppression(penalty))
                elif state == STATE_SUPERSEDED:
                    penalty_energy = SUPERSEDED_GAMMA * penalty
                prior = activation.get(target_id, 0.0)
                value = prior + energy - penalty_energy
                activation[target_id] = 1.0 / (1.0 + math.exp(-value))
                metadata[target_id] = (name, state, penalty)
                if state == STATE_FAILED_DEAD_END:
                    dead_ends.add(target_id)
                    continue
                if target_id not in hop_of:
                    hop_of[target_id] = hop
                if activation[target_id] > FRONTIER_MIN_ACTIVATION:
                    next_frontier.add(target_id)

            frontier = next_frontier

        results: list[dict[str, Any]] = []
        for node_id, score in activation.items():
            if node_id in dead_ends:
                continue
            if score < threshold:
                continue
            name, state, penalty = metadata.get(node_id, (node_id, "", 0.0))
            results.append(
                {
                    "id": node_id,
                    "node_id": node_id,
                    "name": name,
                    "state": state,
                    "score": float(score),
                    "penalty": float(penalty),
                    "hops": int(hop_of.get(node_id, 0)),
                }
            )
        results.sort(key=lambda item: (-float(item["score"]), str(item["node_id"])))
        return results
