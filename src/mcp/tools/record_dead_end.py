"""Record Dead-End tool for Synap: persists disproven paths and antipatterns into KùzuDB and USearch."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Final, Sequence

from inference.config import environment_fingerprint
from storage.graph.dead_ends import classify_dead_end
from storage.graph.penalty import reinforced_penalty

logger = logging.getLogger("synap.mcp.record_dead_end")

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")

#: Known domain trigger concepts for common antipatterns and hazardous libraries
_DOMAIN_DEFAULT_TRIGGERS: Final[dict[str, list[str]]] = {
    "pickle": [
        "serializar",
        "serializacion",
        "deserializar",
        "deserializacion",
        "unpickle",
        "guardar_objeto",
        "caching",
        "serialization",
        "deserialization",
    ],
    "global_database_lock": [
        "lock",
        "database_lock",
        "bloqueo",
        "concurrencia",
        "mutex",
        "sincronizacion",
        "table_lock",
    ],
}


def _normalize(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _slugify(text: str) -> str:
    cleaned = _SLUG_RE.sub("_", _normalize(text).strip()).strip("_")
    return cleaned[:48] or "unnamed_dead_end"


def _extract_triggers(
    concept_name: str,
    rationale: str,
    explicit_triggers: Sequence[str] | str | None = None,
) -> list[str]:
    """Collect explicit and auto-inferred trigger concepts for graph bridging."""
    triggers: list[str] = []

    # 1. Add explicit triggers
    if explicit_triggers:
        if isinstance(explicit_triggers, str):
            parts = [p.strip() for p in explicit_triggers.split(",") if p.strip()]
            triggers.extend(parts)
        else:
            triggers.extend([str(t).strip() for t in explicit_triggers if str(t).strip()])

    # 2. Add domain defaults for well-known concepts
    name_slug = _slugify(concept_name)
    if name_slug in _DOMAIN_DEFAULT_TRIGGERS:
        for t in _DOMAIN_DEFAULT_TRIGGERS[name_slug]:
            if t not in triggers:
                triggers.append(t)

    # 3. Extract key operation nouns/verbs from rationale
    norm_rat = _normalize(rationale)
    candidate_words = re.findall(r"[a-z0-9_]{5,}", norm_rat)
    for word in candidate_words:
        if any(
            stem in word
            for stem in (
                "serializ",
                "deserializ",
                "bloqueo",
                "concurren",
                "sincroniz",
                "overflow",
                "injection",
            )
        ):
            if word not in triggers:
                triggers.append(word)

    return triggers


def record_dead_end(
    concept_name: str,
    rationale: str,
    penalty_weight: float = 2.0,
    domain: str = "failure",
    session: Any | None = None,
    universe_id: str = "univ-default",
    trigger_keywords: Sequence[str] | str | None = None,
    dead_end_class: str | None = None,
) -> dict[str, Any]:
    """Persist a disproven path, antipattern or prohibited library into the cognitive graph.

    ``dead_end_class`` overrides the automatic classification. Without it, a
    rationale that names a logical/safety hazard is ``durable`` and anything
    else defaults to ``environmental`` (see
    :func:`storage.graph.dead_ends.classify_dead_end`). The environment
    fingerprint that learned the dead end is recorded with it, so a later
    runtime can tell whether it still applies.
    """
    clean_name = concept_name.strip()
    clean_rationale = rationale.strip()
    if not clean_name:
        return {"status": "error", "error": "concept_name cannot be empty"}
    if not clean_rationale:
        return {"status": "error", "error": "rationale cannot be empty"}

    try:
        classification = classify_dead_end(
            clean_rationale, concept_name=clean_name, explicit=dead_end_class
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    fingerprint = environment_fingerprint()
    penalty = reinforced_penalty(0.0, penalty_weight)
    concept_id = _slugify(clean_name)
    triggers = _extract_triggers(clean_name, clean_rationale, trigger_keywords)

    if session is not None:
        retrieval = getattr(session, "retrieval", None)
        try:
            # 1. Ensure the dead-end concept exists in KùzuDB in state FAILED_DEAD_END
            if hasattr(session, "graph"):
                session.graph.upsert_concept(
                    concept_id=concept_id,
                    name=clean_name,
                    domain=domain,
                    state="FAILED_DEAD_END",
                    penalty_weight=penalty,
                )

                # 1b. Record the environment that learned this dead end and its
                # class, so a later runtime can tell whether it still applies.
                annotate = getattr(session, "annotate_dead_end", None)
                if callable(annotate):
                    annotate(
                        concept_id,
                        dead_end_class=classification,
                        environment_fingerprint=fingerprint,
                    )

                # 2. Topologically bridge related trigger concepts via CORRELATES_WITH edges
                for trigger in triggers:
                    trig_slug = _slugify(trigger)
                    if trig_slug != concept_id and len(trig_slug) >= 3:
                        session.graph.upsert_concept(
                            concept_id=trig_slug,
                            name=trigger,
                            domain=domain,
                            state="ACTIVE",
                            penalty_weight=0.0,
                        )
                        session.graph.link_concepts(trig_slug, concept_id, weight=1.0)
                        session.graph.link_concepts(concept_id, trig_slug, weight=1.0)
                        if retrieval is not None:
                            session.retrieval.vector_index.add(
                                trig_slug, session.retrieval.embedder.embed(trigger)
                            )

            # 3. Add embedding to USearch vector index with triggers included
            if retrieval is not None:
                triggers_text = " ".join(triggers)
                embed_text = f"{clean_name} {triggers_text}: {clean_rationale}"
                vector = session.retrieval.embedder.embed(embed_text)
                session.retrieval.vector_index.add(concept_id, vector)

            # 4. Propagate to multiverse dead-end tables (cross-universe transfer)
            if hasattr(session, "multiverse"):
                session.multiverse.record_failure(
                    origin_universe_id=universe_id,
                    concept_id=concept_id,
                    failed_decision_summary=f"Prohibited dead-end: {clean_name}",
                    rationale=clean_rationale,
                    penalty_weight=penalty,
                )

            logger.info(
                "Dead-end '%s' (id: %s) recorded in universe '%s' with penalty %.2f and triggers: %s",
                clean_name,
                concept_id,
                universe_id,
                penalty,
                triggers,
            )
            return {
                "status": "success",
                "concept_id": concept_id,
                "name": clean_name,
                "penalty_weight": penalty,
                "universe_id": universe_id,
                "triggers": triggers,
                "dead_end_class": classification,
                "environment_fingerprint": fingerprint,
                "message": (
                    f"Dead-end '{clean_name}' successfully recorded and topologically "
                    f"bridged with triggers {triggers} across all universes."
                ),
            }
        except Exception as exc:
            logger.exception("Failed to persist dead-end '%s': %s", clean_name, exc)
            return {
                "status": "error",
                "error": f"Failed to record dead end in cognitive graph: {exc}",
            }

    # Fallback if no active session is attached: nothing is persisted, so the
    # report must not claim success. The computed identity is still returned so
    # a caller can log it or retry once a session exists.
    return {
        "status": "skipped",
        "concept_id": concept_id,
        "name": clean_name,
        "penalty_weight": penalty,
        "universe_id": universe_id,
        "triggers": triggers,
        "dead_end_class": classification,
        "environment_fingerprint": fingerprint,
        "message": f"Dead-end '{clean_name}' not persisted (session-less mode).",
        "error": "no active cognitive session: the dead-end was not persisted",
    }


RECORD_DEAD_END_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "record_dead_end",
        "description": (
            "Permanently record a prohibited library, flawed architectural approach, antipattern, "
            "or security vulnerability into the cognitive reasoning graph (KùzuDB & USearch). "
            "Once recorded, spreading activation automatically penalizes and warns against this "
            "approach across ALL current and future universes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "concept_name": {
                    "type": "string",
                    "description": "The name of the prohibited approach, library or antipattern (e.g. 'pickle', 'global_database_lock').",
                },
                "rationale": {
                    "type": "string",
                    "description": "Detailed explanation of why this path failed, security vulnerabilities, or performance bottlenecks.",
                },
                "penalty_weight": {
                    "type": "number",
                    "description": "Penalty scalar gamma to suppress activation (default: 2.0, range: 1.0 to 3.0).",
                    "default": 2.0,
                },
                "domain": {
                    "type": "string",
                    "description": "Domain category (e.g. 'security', 'architecture', 'database', 'performance').",
                    "default": "security",
                },
                "trigger_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Related concepts, operations, functions, or trigger terms associated with this dead-end "
                        "(e.g. ['serializar', 'serializacion', 'deserializacion', 'guardar objeto', 'unpickle']). "
                        "These terms form topological CORRELATES_WITH edges in the graph and vector associations, "
                        "ensuring questions about the problem domain immediately trigger warnings."
                    ),
                },
                "dead_end_class": {
                    "type": "string",
                    "enum": ["durable", "environmental"],
                    "description": (
                        "Whether the dead end is a durable logical/safety truth ('durable', "
                        "e.g. unsafe deserialization) or depends on the runtime that learned it "
                        "('environmental', e.g. a tool that failed on one model version). "
                        "Defaults to environmental unless the rationale names a safety hazard."
                    ),
                },
            },
            "required": ["concept_name", "rationale"],
        },
    },
}
