"""Negative knowledge transfer across universes (Synap, Phase 4).

The most valuable cross-session capability is preventing repeated
catastrophes. When a path is proven fatal in one universe, the failure is
recorded on the global ontology — concept state, penalty weight, rejected
decision and the ``RESULTED_IN`` edge with outcome ``DEAD_END`` — and other
universes receive a high-priority warning marker when the activation
traversal approaches the same concept.

The transfer carries *negative heuristics only*: no episodic turn of the
origin universe is ever read or copied.
"""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from typing import Any, Final, Mapping

from retrieval.text import STOPWORDS
from inference.config import environment_fingerprint
from storage.graph.dead_ends import effective_dead_end_penalty, is_stale_dead_end
from storage.graph.penalty import reinforced_penalty
from storage.ports import GraphStore

__all__ = ["DeadEndPropagator", "DEAD_END_MARKER", "DEAD_END_STATE"]

#: Lifecycle state of a disproven concept.
DEAD_END_STATE: Final[str] = "FAILED_DEAD_END"

#: Marker injected into the Zone 2 context compiler.
DEAD_END_MARKER: Final[str] = "⚠️ KNOWN DEAD-END"


def _content_tokens(text: str) -> set[str]:
    """Return the normalized content tokens (no stop-words, no short words)."""
    normalized = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    ).lower()
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", normalized)
        if len(token) > 2 and token not in STOPWORDS
    }


def _shares_domain_token(user_text: str, origin: Mapping[str, Any]) -> bool:
    """Return whether the query and the dead end speak about the same domain.

    The vector index gives recall, not evidence: an embedding-only match is
    accepted only when the query shares a content token (or a 5-char stem)
    with the dead end's name, summary or rationale.
    """
    query_tokens = _content_tokens(user_text)
    if not query_tokens:
        return False
    origin_tokens = _content_tokens(
        " ".join(
            str(origin.get(field_name, ""))
            for field_name in ("concept_name", "summary", "rationale")
        )
    )
    if query_tokens & origin_tokens:
        return True
    query_stems = {token[:5] for token in query_tokens if len(token) >= 5}
    origin_stems = {token[:5] for token in origin_tokens if len(token) >= 5}
    return bool(query_stems & origin_stems)



class DeadEndPropagator:
    """Records failures globally and warns other universes about them."""

    def __init__(self, kuzu_engine: GraphStore) -> None:
        self.kuzu_engine = kuzu_engine

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def record_failure(
        self,
        origin_universe_id: str,
        concept_id: str,
        failed_decision_summary: str,
        rationale: str,
        penalty_weight: float = 1.8,
    ) -> None:
        """Record a proven dead end on the global ontology.

        The concept is marked ``FAILED_DEAD_END`` with the penalty weight, a
        ``REJECTED`` decision carries the rationale and an episodic event in
        the *origin* universe records the failure; the decision is linked to
        that event with ``RESULTED_IN`` / ``DEAD_END``.
        """
        if not origin_universe_id:
            raise ValueError("origin_universe_id must be a non-empty string")
        if not concept_id:
            raise ValueError("concept_id must be a non-empty string")
        if not failed_decision_summary.strip():
            raise ValueError("failed_decision_summary must be a non-empty string")
        if penalty_weight < 0.0:
            raise ValueError("penalty_weight must be non-negative")

        concept = self.kuzu_engine.get_concept(concept_id)
        if concept is None:
            raise ValueError(f"unknown concept: {concept_id}")

        effective_penalty = reinforced_penalty(
            float(concept["penalty_weight"]), float(penalty_weight)
        )
        self.kuzu_engine.set_concept_state(
            concept_id, DEAD_END_STATE, effective_penalty
        )

        timestamp = int(time.time() * 1000)
        decision_id = f"{origin_universe_id}:failure:{concept_id}"
        self.kuzu_engine.upsert_decision(
            decision_id,
            origin_universe_id,
            failed_decision_summary,
            rationale,
            "REJECTED",
            0.0,
        )

        content_hash = hashlib.sha256(
            f"{failed_decision_summary}\n{rationale}".encode("utf-8")
        ).hexdigest()
        event_id = f"{origin_universe_id}:dead_end:{concept_id}"
        self.kuzu_engine.upsert_episodic_event(
            event_id,
            origin_universe_id,
            -1,
            "SYSTEM",
            content_hash,
            f"dead_end://{origin_universe_id}/{concept_id}",
        )

        self.kuzu_engine.link_activates(
            "Decision", decision_id, concept_id, weight=effective_penalty
        )
        self.kuzu_engine.link_resulted_in(
            decision_id,
            "EpisodicEvent",
            event_id,
            impact_score=-effective_penalty,
            outcome_status="DEAD_END",
        )
        self.kuzu_engine.link_universe_contains_bulk(
            origin_universe_id, "Decision", [decision_id]
        )
        self.kuzu_engine.link_universe_contains_bulk(
            origin_universe_id, "EpisodicEvent", [event_id]
        )

    # ------------------------------------------------------------------
    # Warning retrieval
    # ------------------------------------------------------------------
    def get_transferable_warnings(
        self,
        target_universe_id: str,
        candidate_concept_ids: list[str],
        *,
        include_local: bool = False,
        include_neighbours: bool = True,
        user_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the dead-end warnings that apply to a universe.

        A warning is raised when a candidate concept — or one of its 1-hop
        neighbours — is a proven dead end. Warnings originating in the target
        universe itself are excluded unless ``include_local`` is set: they are
        not transfers, the universe already knows them.
        """
        if not target_universe_id:
            raise ValueError("target_universe_id must be a non-empty string")

        candidates = list(dict.fromkeys(candidate_concept_ids))
        seed_candidates = set(candidates)
        explicit_hits: set[str] = set()

        # Check explicit concept name or id matches in the user's prompt text
        if user_text:
            norm_q = "".join(
                c
                for c in unicodedata.normalize("NFKD", user_text)
                if not unicodedata.combining(c)
            ).lower()
            all_dead = self.kuzu_engine.fetch_all_dead_ends()
            for de in all_dead:
                cid = str(de.get("concept_id", "")).lower().strip()
                cname = str(de.get("concept_name", "")).lower().strip()
                cid_match = bool(cid and re.search(rf"\b{re.escape(cid)}\b", norm_q))
                cname_match = bool(cname and re.search(rf"\b{re.escape(cname)}\b", norm_q))
                if cid_match or cname_match:
                    explicit_hits.add(str(de.get("concept_id", "")))
                    if cid not in candidates:
                        candidates.append(cid)

        if not candidates:
            return []

        checked = set(candidates)
        bridged: set[str] = set()
        if include_neighbours:
            for neighbour in self.kuzu_engine.fetch_concept_neighbours(candidates):
                if neighbour not in checked:
                    checked.add(neighbour)
                    candidates.append(neighbour)
                    bridged.add(neighbour)

        origins = self.kuzu_engine.fetch_dead_end_origins(candidates)
        current_fingerprint = environment_fingerprint()
        warnings: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for origin in origins:
            origin_universe = str(origin["origin_universe_id"])
            cross_universe = origin_universe != target_universe_id
            if not cross_universe and not include_local:
                continue
            raw_penalty = float(origin["penalty_weight"])
            # A stale environmental dead end still warns, at a reduced penalty,
            # so it informs without blocking. Durable dead ends keep full weight.
            dead_end_class = str(origin.get("dead_end_class", "environmental"))
            stale = is_stale_dead_end(
                dead_end_class,
                str(origin.get("environment_fingerprint", "")),
                current_fingerprint,
            )
            effective_penalty = effective_dead_end_penalty(
                raw_penalty, dead_end_class, stale
            )
            # A dead end without penalty carries no negative evidence: it is
            # informative only when the user explicitly names it, never when it
            # merely sits near the query in the embedding space.
            if raw_penalty <= 0.0 and str(origin["concept_id"]) not in explicit_hits:
                continue
            # An embedding-only match is recall, not evidence: it is accepted
            # only when it is explicitly named, reached through a trigger
            # concept, or shares the dead end's own vocabulary. Without a
            # query there is nothing to gate on.
            concept_id = str(origin["concept_id"])
            if (
                user_text is not None
                and concept_id not in explicit_hits
                and concept_id in seed_candidates
                and concept_id not in bridged
                and not _shares_domain_token(user_text, origin)
            ):
                continue
            key = (str(origin["concept_id"]), origin_universe)
            if key in seen:
                continue
            seen.add(key)
            warnings.append(
                {
                    "concept_id": str(origin["concept_id"]),
                    "concept_name": str(origin["concept_name"]),
                    "origin_universe_id": origin_universe,
                    "outcome_status": str(origin["outcome_status"]),
                    "penalty_weight": effective_penalty,
                    "recorded_penalty_weight": raw_penalty,
                    "stale": stale,
                    "dead_end_class": dead_end_class,
                    "environment_fingerprint": str(
                        origin.get("environment_fingerprint", "")
                    ),
                    "summary": str(origin["summary"]),
                    "rationale": str(origin["rationale"]),
                    "cross_universe": cross_universe,
                    "marker": DEAD_END_MARKER,
                    "direct_hit": str(origin["concept_id"]) in set(candidate_concept_ids),
                }
            )
        warnings.sort(
            key=lambda warning: (
                not bool(warning["direct_hit"]),
                -float(warning["penalty_weight"]),
                str(warning["concept_id"]),
            )
        )
        return warnings

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    @staticmethod
    def render_warning_block(warnings: list[dict[str, Any]]) -> str:
        """Render the Zone 2 warning block of the multiverse architecture doc."""
        if not warnings:
            return ""
        lines = [
            "### ⚠️ KNOWN DEAD-ENDS & NEGATIVE HEURISTICS (CROSS-UNIVERSE TRANSFER)"
        ]
        for warning in warnings:
            lines.append(f"- **Concept:** `{warning['concept_id']}`")
            lines.append(f"- **Origin Universe:** `{warning['origin_universe_id']}`")
            lines.append(
                f"- **Outcome Status:** `{warning['outcome_status']}` "
                f"(Penalty: {float(warning['penalty_weight']):.2f})"
            )
            if warning.get("stale"):
                lines.append(
                    "- **Environment:** stale — learned in another runtime "
                    f"(`{warning.get('environment_fingerprint', '')}`), so its "
                    "penalty is reduced. Re-check it before trusting it fully."
                )
            elif warning.get("dead_end_class") == "durable":
                lines.append(
                    "- **Environment:** durable — a logical/safety truth that "
                    "holds in every runtime."
                )
            lines.append(
                f"- **Verified Rationale:** {warning['rationale']} "
                "Do not propose or re-attempt."
            )
        return "\n".join(lines)
