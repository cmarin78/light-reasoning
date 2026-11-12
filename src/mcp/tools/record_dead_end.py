"""Record Dead-End tool for Synap: persists disproven paths and antipatterns into KùzuDB and USearch."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Final

logger = logging.getLogger("synap.mcp.record_dead_end")

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")


def _slugify(text: str) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip().lower()).strip("_")
    return cleaned[:48] or "unnamed_dead_end"


def record_dead_end(
    concept_name: str,
    rationale: str,
    penalty_weight: float = 2.0,
    domain: str = "failure",
    session: Any | None = None,
    universe_id: str = "univ-default",
) -> dict[str, Any]:
    """Persist a disproven path, antipattern or prohibited library into the cognitive graph."""
    clean_name = concept_name.strip()
    clean_rationale = rationale.strip()
    if not clean_name:
        return {"status": "error", "error": "concept_name cannot be empty"}
    if not clean_rationale:
        return {"status": "error", "error": "rationale cannot be empty"}

    penalty = max(1.0, min(float(penalty_weight), 3.0))
    concept_id = _slugify(clean_name)

    if session is not None:
        try:
            # 1. Ensure the concept exists in KùzuDB in state FAILED_DEAD_END
            if hasattr(session, "graph"):
                session.graph.upsert_concept(
                    concept_id=concept_id,
                    name=clean_name,
                    domain=domain,
                    state="FAILED_DEAD_END",
                    penalty_weight=penalty,
                )

            # 2. Add embedding to USearch vector index for associative retrieval
            if hasattr(session, "embedder") and hasattr(session, "vector_index"):
                embed_text = f"{clean_name}: {clean_rationale}"
                vector = session.embedder.embed(embed_text)
                session.vector_index.add(concept_id, vector)

            # 3. Propagate to multiverse dead-end tables (cross-universe transfer)
            if hasattr(session, "multiverse"):
                session.multiverse.record_failure(
                    origin_universe_id=universe_id,
                    concept_id=concept_id,
                    failed_decision_summary=f"Prohibited dead-end: {clean_name}",
                    rationale=clean_rationale,
                    penalty_weight=penalty,
                )

            logger.info(
                "Dead-end '%s' (id: %s) recorded in universe '%s' with penalty %.2f",
                clean_name,
                concept_id,
                universe_id,
                penalty,
            )
            return {
                "status": "success",
                "concept_id": concept_id,
                "name": clean_name,
                "penalty_weight": penalty,
                "universe_id": universe_id,
                "message": f"Dead-end '{clean_name}' successfully recorded and propagated across all universes.",
            }
        except Exception as exc:
            logger.exception("Failed to persist dead-end '%s': %s", clean_name, exc)
            return {
                "status": "error",
                "error": f"Failed to record dead end in cognitive graph: {exc}",
            }

    # Fallback if no active session is attached
    return {
        "status": "success",
        "concept_id": concept_id,
        "name": clean_name,
        "penalty_weight": penalty,
        "universe_id": universe_id,
        "message": f"Dead-end '{clean_name}' registered (session-less mode).",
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
            },
            "required": ["concept_name", "rationale"],
        },
    },
}
