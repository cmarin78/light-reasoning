"""Dead-end aggregate: origins, environment awareness and bounded revalidation.

A dead end is negative knowledge: a branch that was already proven fatal. It is
not always universal. A logical or safety truth (unsafe deserialization) holds
in every environment, but a runtime failure (a tool that crashed on one model
version) may stop applying once the environment changes. Every dead end
therefore records the environment fingerprint that learned it and a class:

* ``durable`` -- a logical/safety truth; always keeps its full penalty.
* ``environmental`` -- runtime/version/tooling dependent; when the current
  fingerprint differs from the recorded one it is *stale*: it still warns, at a
  reduced penalty (:data:`STALE_PENALTY_FACTOR`), so it informs without
  blocking.

Revalidation is explicit and bounded. It never deletes a dead end: it either
refreshes the recorded fingerprint (the dead end still holds in this
environment) or, on verified success, hands the concept to the existing
``SUPERSEDES`` reconciliation.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping
from typing import Any, Final, Sequence

from .base import GraphPrimitives
from .constants import (
    DEAD_END_CLASS_DURABLE,
    DEAD_END_CLASS_ENVIRONMENTAL,
    DEAD_END_CLASSES,
    DEAD_END_SURFACE_ACTIVATION,
    DEAD_END_SURFACE_WARNING,
    DEAD_END_SURFACES,
    DEFAULT_DEAD_END_CLASS,
    DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    DURABLE_RATIONALE_HINTS,
    ENVIRONMENTAL_REVALIDATION_TTL_MS,
    EVIDENCE_DECAY_FLOOR,
    EVIDENCE_DECAY_HALF_LIFE_MS,
    NEGATIVE_KNOWLEDGE_POLICIES,
    NEGATIVE_KNOWLEDGE_POLICY_BASELINE,
    NEGATIVE_KNOWLEDGE_POLICY_CLASS_TTL,
    NEGATIVE_KNOWLEDGE_POLICY_EVIDENCE_DECAY,
    NEGATIVE_KNOWLEDGE_POLICY_STALE_AWARE,
    STALE_PENALTY_FACTOR,
    STATE_FAILED_DEAD_END,
)

__all__ = [
    "DeadEndGraphMixin",
    "classify_dead_end",
    "dead_end_confirmed_at",
    "dead_end_needs_revalidation",
    "effective_dead_end_penalty",
    "evidence_decay_factor",
    "is_stale_dead_end",
    "normalize_dead_end_class",
    "normalize_dead_end_surface",
    "normalize_negative_knowledge_policy",
    "staleness_sort_key",
]

#: Columns that describe a dead end's environment. They are read together so a
#: row shape stays in one place.
_DEAD_END_ENV_COLUMNS: Final[str] = (
    "coalesce(c.dead_end_class, ''), "
    "coalesce(c.environment_fingerprint, ''), "
    "coalesce(c.revalidated_at, 0), "
    "coalesce(c.recorded_at, 0)"
)


def _fold(text: str) -> str:
    """Lower-case and strip accents so hints match regardless of spelling."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c)).lower()


def normalize_dead_end_class(explicit: str | None) -> str | None:
    """Return a validated class, or ``None`` when nothing was requested.

    Raises:
        ValueError: when ``explicit`` is not one of :data:`DEAD_END_CLASSES`.
    """
    if explicit is None:
        return None
    value = explicit.strip().lower()
    if not value:
        return None
    if value not in DEAD_END_CLASSES:
        allowed = ", ".join(DEAD_END_CLASSES)
        raise ValueError(f"unknown dead-end class {explicit!r}; expected one of: {allowed}")
    return value


def classify_dead_end(
    rationale: str,
    *,
    concept_name: str = "",
    explicit: str | None = None,
) -> str:
    """Return the class of a dead end.

    An explicit override always wins. Otherwise a rationale that names a
    logical/safety hazard is durable, and anything unknown defaults to
    environmental: a missing explanation is not evidence that a failure is
    universal.
    """
    override = normalize_dead_end_class(explicit)
    if override is not None:
        return override
    text = _fold(f"{concept_name} {rationale}")
    if any(hint in text for hint in DURABLE_RATIONALE_HINTS):
        return DEAD_END_CLASS_DURABLE
    return DEFAULT_DEAD_END_CLASS


def is_stale_dead_end(
    dead_end_class: str,
    recorded_fingerprint: str,
    current_fingerprint: str,
) -> bool:
    """Return whether an environmental dead end was learned elsewhere.

    Durable dead ends are never stale. An empty recorded fingerprint means the
    dead end predates fingerprinting or has no environment: it is treated as
    not stale so existing knowledge is never retroactively downgraded.
    """
    if dead_end_class != DEAD_END_CLASS_ENVIRONMENTAL:
        return False
    if not recorded_fingerprint or not current_fingerprint:
        return False
    return recorded_fingerprint != current_fingerprint


def normalize_negative_knowledge_policy(explicit: str | None) -> str:
    """Return a validated negative-knowledge policy.

    ``None`` or an empty value selects the product default.

    Raises:
        ValueError: when ``explicit`` is not one of
            :data:`NEGATIVE_KNOWLEDGE_POLICIES`.
    """
    if explicit is None:
        return DEFAULT_NEGATIVE_KNOWLEDGE_POLICY
    value = explicit.strip().lower()
    if not value:
        return DEFAULT_NEGATIVE_KNOWLEDGE_POLICY
    if value not in NEGATIVE_KNOWLEDGE_POLICIES:
        allowed = ", ".join(NEGATIVE_KNOWLEDGE_POLICIES)
        raise ValueError(
            f"unknown negative-knowledge policy {explicit!r}; expected one of: {allowed}"
        )
    return value


def normalize_dead_end_surface(explicit: str | None) -> str:
    """Return a validated penalty surface name (defaults to warnings).

    Raises:
        ValueError: when ``explicit`` is not one of :data:`DEAD_END_SURFACES`.
    """
    if explicit is None:
        return DEAD_END_SURFACE_WARNING
    value = explicit.strip().lower()
    if not value:
        return DEAD_END_SURFACE_WARNING
    if value not in DEAD_END_SURFACES:
        allowed = ", ".join(DEAD_END_SURFACES)
        raise ValueError(f"unknown dead-end surface {explicit!r}; expected one of: {allowed}")
    return value


def dead_end_confirmed_at(recorded_at: int, revalidated_at: int) -> int:
    """Return when a dead end was last confirmed.

    A revalidation is a newer confirmation than the original recording, so the
    most recent of the two timestamps wins. Both may be zero for legacy rows.
    """
    return max(int(recorded_at), int(revalidated_at))


def evidence_decay_factor(age_ms: int) -> float:
    """Return the evidence-decay multiplier for an age in milliseconds.

    The factor halves every :data:`EVIDENCE_DECAY_HALF_LIFE_MS` and never drops
    below :data:`EVIDENCE_DECAY_FLOOR`, so old knowledge warns forever instead
    of silently disappearing. A non-positive age means just confirmed: 1.0.
    """
    if age_ms <= 0:
        return 1.0
    halvings = float(age_ms) / float(EVIDENCE_DECAY_HALF_LIFE_MS)
    decayed: float = 0.5**halvings
    return max(EVIDENCE_DECAY_FLOOR, decayed)


def effective_dead_end_penalty(
    penalty: float,
    dead_end_class: str,
    stale: bool,
    *,
    policy: str = DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    surface: str = DEAD_END_SURFACE_WARNING,
    age_ms: int = 0,
) -> float:
    """Return the penalty a dead end contributes on one surface.

    Every policy protects durable dead ends: they are a safety truth and keep
    the full weight. For environmental dead ends:

    * ``baseline`` -- the warning surface halves a stale penalty; activation
      keeps the raw weight (the current behaviour).
    * ``stale_aware`` -- both surfaces halve a stale penalty.
    * ``evidence_decay`` -- the penalty is multiplied by the staleness factor
      and by :func:`evidence_decay_factor` of ``age_ms``, floored at
      :data:`EVIDENCE_DECAY_FLOOR`.
    * ``class_ttl`` -- both surfaces behave like ``stale_aware``; the TTL only
      changes which dead ends revalidation selects.
    """
    resolved_policy = normalize_negative_knowledge_policy(policy)
    resolved_surface = normalize_dead_end_surface(surface)
    raw = float(penalty)
    environmental = dead_end_class == DEAD_END_CLASS_ENVIRONMENTAL
    if not environmental:
        return raw

    if resolved_policy == NEGATIVE_KNOWLEDGE_POLICY_BASELINE:
        if resolved_surface == DEAD_END_SURFACE_ACTIVATION:
            return raw
        return raw * STALE_PENALTY_FACTOR if stale else raw

    if resolved_policy in (
        NEGATIVE_KNOWLEDGE_POLICY_STALE_AWARE,
        NEGATIVE_KNOWLEDGE_POLICY_CLASS_TTL,
    ):
        return raw * STALE_PENALTY_FACTOR if stale else raw

    # evidence_decay
    factor = evidence_decay_factor(age_ms)
    if stale:
        factor *= STALE_PENALTY_FACTOR
    return raw * max(EVIDENCE_DECAY_FLOOR, factor)


def dead_end_needs_revalidation(
    dead_end_class: str,
    recorded_fingerprint: str,
    current_fingerprint: str,
    *,
    policy: str = DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
    recorded_at: int = 0,
    revalidated_at: int = 0,
    now_ms: int = 0,
) -> bool:
    """Return whether a dead end is due for revalidation under a policy.

    Durable dead ends never are. Environmental dead ends are due when stale;
    ``class_ttl`` additionally makes them due once
    :data:`ENVIRONMENTAL_REVALIDATION_TTL_MS` passed since the last
    confirmation, even if the fingerprint did not change.
    """
    if dead_end_class != DEAD_END_CLASS_ENVIRONMENTAL:
        return False
    if is_stale_dead_end(dead_end_class, recorded_fingerprint, current_fingerprint):
        return True
    if normalize_negative_knowledge_policy(policy) == NEGATIVE_KNOWLEDGE_POLICY_CLASS_TTL:
        confirmed = dead_end_confirmed_at(recorded_at, revalidated_at)
        return int(now_ms) - confirmed >= ENVIRONMENTAL_REVALIDATION_TTL_MS
    return False


def staleness_sort_key(entry: Mapping[str, Any]) -> tuple[int, int, int, str]:
    """Order dead ends by how much they need revalidation.

    Stale first, then the ones never revalidated, then the oldest recorded, and
    finally the id so the order is total and deterministic.
    """
    return (
        0 if entry.get("stale") else 1,
        int(entry.get("revalidated_at", 0)),
        int(entry.get("recorded_at", 0)),
        str(entry.get("concept_id", "")),
    )


class DeadEndGraphMixin(GraphPrimitives):
    """Dead ends methods of KuzuGraphEngine."""

    # ------------------------------------------------------------------
    # Environment metadata
    # ------------------------------------------------------------------
    def annotate_dead_end(
        self,
        concept_id: str,
        *,
        dead_end_class: str,
        environment_fingerprint: str,
        revalidated_at: int = 0,
    ) -> bool:
        """Record the class and environment fingerprint of a dead end.

        The lifecycle state and the penalty are left untouched: this is
        metadata, never a resurrection. ``revalidated_at`` is only advanced
        when a non-zero value is supplied. Returns whether the concept exists.
        """
        resolved_class = normalize_dead_end_class(dead_end_class) or DEFAULT_DEAD_END_CLASS
        self._execute(
            """
            MATCH (c:Concept {id: $concept_id})
            SET c.dead_end_class = $dead_end_class,
                c.environment_fingerprint = $environment_fingerprint,
                c.revalidated_at = CASE
                    WHEN $revalidated_at <> 0 THEN CAST($revalidated_at AS INT64)
                    ELSE coalesce(c.revalidated_at, 0)
                END
            """,
            {
                "concept_id": concept_id,
                "dead_end_class": resolved_class,
                "environment_fingerprint": environment_fingerprint,
                "revalidated_at": int(revalidated_at),
            },
        )
        return bool(
            self._fetch(
                "MATCH (c:Concept {id: $concept_id}) RETURN c.id",
                {"concept_id": concept_id},
            )
        )

    def _fetch_dead_end_environments(self) -> list[dict[str, Any]]:
        """Return every dead end with its environment metadata."""
        rows = self._fetch(
            f"""
            MATCH (c:Concept)
            WHERE c.state = $state
            RETURN c.id, c.name, coalesce(c.penalty_weight, 0.0),
                   {_DEAD_END_ENV_COLUMNS}
            """,
            {"state": STATE_FAILED_DEAD_END},
        )
        return [
            {
                "concept_id": str(row[0]),
                "concept_name": str(row[1]),
                "penalty_weight": float(row[2] or 0.0),
                "dead_end_class": str(row[3] or "") or DEFAULT_DEAD_END_CLASS,
                "environment_fingerprint": str(row[4] or ""),
                "revalidated_at": int(row[5] or 0),
                "recorded_at": int(row[6] or 0),
            }
            for row in rows
        ]

    def fetch_dead_end_environments(
        self,
        current_fingerprint: str,
        *,
        policy: str = DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return every dead end annotated with staleness and effective penalty.

        ``policy`` selects which negative-knowledge design computes the
        effective penalty and the revalidation urgency; the default is the
        evaluated product policy. ``now_ms`` is injectable so age-dependent
        policies stay deterministic in tests.
        """
        resolved_policy = normalize_negative_knowledge_policy(policy)
        now = self._now_ms() if now_ms is None else int(now_ms)
        entries = self._fetch_dead_end_environments()
        for entry in entries:
            stale = is_stale_dead_end(
                entry["dead_end_class"],
                entry["environment_fingerprint"],
                current_fingerprint,
            )
            confirmed = dead_end_confirmed_at(
                entry["recorded_at"], entry["revalidated_at"]
            )
            age_ms = max(0, now - confirmed)
            entry["stale"] = stale
            entry["age_ms"] = age_ms
            entry["effective_penalty_weight"] = effective_dead_end_penalty(
                entry["penalty_weight"],
                entry["dead_end_class"],
                stale,
                policy=resolved_policy,
                surface=DEAD_END_SURFACE_WARNING,
                age_ms=age_ms,
            )
            entry["needs_revalidation"] = dead_end_needs_revalidation(
                entry["dead_end_class"],
                entry["environment_fingerprint"],
                current_fingerprint,
                policy=resolved_policy,
                recorded_at=entry["recorded_at"],
                revalidated_at=entry["revalidated_at"],
                now_ms=now,
            )
        entries.sort(key=staleness_sort_key)
        return entries

    def fetch_stale_environmental_dead_ends(
        self, current_fingerprint: str, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return the stalest environmental dead ends, most urgent first."""
        stale = [
            entry
            for entry in self.fetch_dead_end_environments(current_fingerprint)
            if entry["stale"]
        ]
        if limit is not None and limit > 0:
            return stale[:limit]
        return stale

    def dead_end_environment_stats(self, current_fingerprint: str) -> dict[str, int]:
        """Count dead ends by class, staleness, revalidation and supersession."""
        entries = self.fetch_dead_end_environments(current_fingerprint)
        superseded_rows = self._fetch(
            "MATCH (:Decision)-[r:SUPERSEDES]->(:Decision) RETURN count(r)"
        )
        return {
            "dead_ends": len(entries),
            "durable": sum(
                1 for entry in entries if entry["dead_end_class"] == DEAD_END_CLASS_DURABLE
            ),
            "environmental": sum(
                1
                for entry in entries
                if entry["dead_end_class"] == DEAD_END_CLASS_ENVIRONMENTAL
            ),
            "stale": sum(1 for entry in entries if entry["stale"]),
            "revalidated": sum(1 for entry in entries if entry["revalidated_at"] > 0),
            "superseded": int(superseded_rows[0][0]) if superseded_rows else 0,
        }

    # ------------------------------------------------------------------
    # Bounded revalidation
    # ------------------------------------------------------------------
    def revalidate_dead_ends(
        self,
        current_fingerprint: str,
        *,
        limit: int = 10,
        verifier: Callable[[Mapping[str, Any]], bool] | None = None,
        reconcile: Callable[[str], Mapping[str, Any] | None] | None = None,
        policy: str = DEFAULT_NEGATIVE_KNOWLEDGE_POLICY,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Re-check at most ``limit`` stale environmental dead ends.

        For each selected dead end:

        * ``verifier`` (when given) gets the entry and may prove the path now
          succeeds. A verified success is handed to ``reconcile`` -- the
          existing ``SUPERSEDES`` arbitration -- and never deleted here.
        * otherwise the recorded fingerprint is refreshed to the current one
          (``revalidated_at`` is stamped), so the dead end stops being stale
          but stays a dead end with its state and penalty intact.

        Durable dead ends are never selected, so they can never be downgraded.
        The operation is bounded by ``limit`` and returns a small report.
        ``policy`` selects the candidate set: every policy revalidates stale
        environmental dead ends, and ``class_ttl`` also revalidates the ones
        whose confirmation is older than the TTL.
        """
        resolved_policy = normalize_negative_knowledge_policy(policy)
        durable = sum(
            1
            for entry in self._fetch_dead_end_environments()
            if entry["dead_end_class"] == DEAD_END_CLASS_DURABLE
        )
        candidates = [
            entry
            for entry in self.fetch_dead_end_environments(
                current_fingerprint, policy=resolved_policy, now_ms=now_ms
            )
            if entry["needs_revalidation"]
        ]
        if limit > 0:
            candidates = candidates[:limit]
        report: dict[str, Any] = {
            "current_fingerprint": current_fingerprint,
            "policy": resolved_policy,
            "limit": int(limit),
            "examined": len(candidates),
            "revalidated": 0,
            "superseded": 0,
            "protected": durable,
        }
        timestamp = self._now_ms() if now_ms is None else int(now_ms)
        for entry in candidates:
            concept_id = str(entry["concept_id"])
            verified = bool(verifier(entry)) if verifier is not None else False
            if verified and reconcile is not None:
                resolution = reconcile(concept_id)
                if resolution:
                    report["superseded"] += 1
                    continue
            self.annotate_dead_end(
                concept_id,
                dead_end_class=str(entry["dead_end_class"]),
                environment_fingerprint=current_fingerprint,
                revalidated_at=timestamp,
            )
            report["revalidated"] += 1
        return report

    # ------------------------------------------------------------------
    # Origins
    # ------------------------------------------------------------------
    def fetch_dead_end_origins(
        self,
        concept_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Return the failure provenance of the dead-end concepts.

        Each entry describes the universe that proved the path fatal, the
        rationale of the rejected decision, the applied penalty and the
        environment that learned it (class, fingerprint and last
        revalidation). Staleness itself is judged by the consumer that knows the
        current runtime, because the storage layer must not depend on the
        inference configuration that computes it. The dead ends are resolved
        first and their provenance second, so the rel tables are only joined
        for the concepts that actually failed.
        """
        if not concept_ids:
            return []
        dead_ends = self._fetch(
            f"""
            MATCH (c:Concept)
            WHERE c.id IN $ids AND c.state = $dead_end_state
            RETURN c.id, c.name, coalesce(c.penalty_weight, 0.0),
                   {_DEAD_END_ENV_COLUMNS}
            """,
            {"ids": list(concept_ids), "dead_end_state": STATE_FAILED_DEAD_END},
        )
        if not dead_ends:
            return []
        dead_ids = [str(row[0]) for row in dead_ends]
        names = {str(row[0]): str(row[1]) for row in dead_ends}
        penalties = {str(row[0]): float(row[2] or 0.0) for row in dead_ends}
        environments: dict[str, dict[str, Any]] = {}
        for row in dead_ends:
            concept_id = str(row[0])
            environments[concept_id] = {
                "dead_end_class": str(row[3] or "") or DEFAULT_DEAD_END_CLASS,
                "environment_fingerprint": str(row[4] or ""),
                "revalidated_at": int(row[5] or 0),
            }

        rows = self._fetch(
            """
            MATCH (d:Decision)-[r:ACTIVATES]->(c:Concept)
            WHERE c.id IN $ids
            RETURN c.id, d.universe_id, d.summary, d.rationale
            """,
            {"ids": dead_ids},
        )
        origins: list[dict[str, Any]] = []
        found_ids: set[str] = set()
        for row in rows:
            concept_id = str(row[0])
            found_ids.add(concept_id)
            origins.append(
                {
                    "concept_id": concept_id,
                    "concept_name": names.get(concept_id, concept_id),
                    "origin_universe_id": str(row[1]),
                    "summary": str(row[2]),
                    "rationale": str(row[3]),
                    "penalty_weight": penalties.get(concept_id, 0.0),
                    "outcome_status": "FAILED_DEAD_END",
                    **environments.get(concept_id, {}),
                }
            )
        for dead_id in dead_ids:
            if dead_id not in found_ids:
                origins.append(
                    {
                        "concept_id": dead_id,
                        "concept_name": names.get(dead_id, dead_id),
                        "origin_universe_id": "global",
                        "summary": f"Dead-end concept: {names.get(dead_id, dead_id)}",
                        "rationale": "Prohibited antipattern or security hazard.",
                        "penalty_weight": penalties.get(dead_id, 2.0),
                        "outcome_status": "FAILED_DEAD_END",
                        **environments.get(dead_id, {}),
                    }
                )
        return origins

    def fetch_all_dead_ends(self) -> list[dict[str, Any]]:
        """Return all concepts recorded in state FAILED_DEAD_END with failure origins."""
        rows = self._fetch(
            """
            MATCH (c:Concept)
            WHERE c.state = $state
            RETURN c.id
            """,
            {"state": STATE_FAILED_DEAD_END},
        )
        if not rows:
            return []
        ids = [str(row[0]) for row in rows]
        return self.fetch_dead_end_origins(ids)
