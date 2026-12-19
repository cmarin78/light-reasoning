"""User Learning & Behavioral Adaptation Engine for Synap.

Captures, extracts, and consolidates explicit user feedback, corrections,
and behavioural mandates (e.g. 'debes ser más expeditivo', 'no me recomiendes sitios, busca vos')
into KùzuDB UserIdentity nodes and ProceduralMemory heuristics.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Mapping, Sequence

logger = logging.getLogger("synap.reasoning.user_learning")

__all__ = [
    "UserCorrection",
    "UserLearningEngine",
]

# Patterns detecting user behavioral feedback, corrections, or mandates
_CORRECTION_PATTERNS = [
    # debes ser más X / tenés que ser más X
    re.compile(
        r"(?:debes|debés|tienes que|tenés que|necesito que)\s+(?:ser|hacer|estar|actuar|responder)\s+([^.,;!?\n]+)",
        re.IGNORECASE,
    ),
    # no debes X / no recomiendes X / no me mandes a X
    re.compile(
        r"(?:no\s+(?:debes|debés|tienes que|tenés que|recomiendes|sugieras|me mandes a|pongas))\s+([^.,;!?\n]+)",
        re.IGNORECASE,
    ),
    # sé más X / se mas X
    re.compile(
        r"(?:sé|se)\s+(?:más|mas)\s+([^.,;!?\n]+)",
        re.IGNORECASE,
    ),
    # no X sino Y (e.g. no debes recomendar consulta sino ser autogestivo)
    re.compile(
        r"no\s+([^.,;!?\n]+?)\s+sino\s+([^.,;!?\n]+)",
        re.IGNORECASE,
    ),
]


class UserCorrection:
    """Represents a structured behavioral correction extracted from a user utterance."""

    def __init__(
        self,
        raw_text: str,
        action: str,
        avoid: str,
        trigger: str,
        confidence: float = 0.95,
    ) -> None:
        self.raw_text = raw_text
        self.action = action
        self.avoid = avoid
        self.trigger = trigger
        self.confidence = confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger": self.trigger,
            "action": self.action,
            "avoid": self.avoid,
            "lesson": f"Directiva de comportamiento del usuario: {self.action} (evitar: {self.avoid})",
            "confidence": self.confidence,
            "source": "user_correction",
        }


class UserLearningEngine:
    """Extracts, persists, and recalls personalized behavioral directives for recognized users."""

    def __init__(self) -> None:
        pass

    def extract_corrections(self, text: str) -> list[UserCorrection]:
        """Parse user message to extract any direct behavioral corrections or mandates."""
        clean = text.strip()
        if len(clean) < 8:
            return []

        corrections: list[UserCorrection] = []

        # Check 'no X sino Y' pattern first (strong contrast)
        m_sino = re.search(r"no\s+(?:debes\s+)?([^.,;!?\n]+?)\s+sino\s+([^.,;!?\n]+)", clean, re.IGNORECASE)
        if m_sino:
            avoid = m_sino.group(1).strip()
            action = m_sino.group(2).strip()
            corrections.append(
                UserCorrection(
                    raw_text=clean,
                    action=action,
                    avoid=avoid,
                    trigger="interacción y respuesta a consultas del usuario",
                )
            )
            return corrections

        # Check 'debes ser más X' or 'sé más X'
        m_exp = re.search(r"(?:debes|debés|sé|se)\s+(?:ser\s+)?(?:más|mas)\s+([^.,;!?\n]+)", clean, re.IGNORECASE)
        if m_exp:
            quality = m_exp.group(1).strip()
            corrections.append(
                UserCorrection(
                    raw_text=clean,
                    action=f"ser más {quality}",
                    avoid="respuestas lentas, evasivas, dilatorias o condescendientes",
                    trigger="respuestas y análisis para el usuario",
                )
            )

        # Check 'no recomiendes / no me mandes a'
        m_no = re.search(r"no\s+(?:debes|debés)?\s*(?:recomiendes|sugieras|mandes)\s+([^.,;!?\n]+)", clean, re.IGNORECASE)
        if m_no:
            avoid_item = m_no.group(1).strip()
            corrections.append(
                UserCorrection(
                    raw_text=clean,
                    action="resolver y buscar la información directamente de forma autogestiva",
                    avoid=f"recomendar {avoid_item}",
                    trigger="consultas de búsqueda o investigación del usuario",
                )
            )

        return corrections

    def process_and_persist(
        self,
        text: str,
        user_id: str,
        user_name: str,
        session: Any,
    ) -> list[dict[str, Any]]:
        """Extract corrections and persist them into ProceduralMemory and KùzuDB UserIdentity."""
        corrections = self.extract_corrections(text)
        if not corrections:
            return []

        persisted: list[dict[str, Any]] = []
        for corr in corrections:
            h_data = corr.to_dict()
            h_data["user_id"] = user_id

            # 1. Persist to ProceduralMemory
            try:
                if hasattr(session, "procedural"):
                    h_id = session.procedural.store_heuristic(
                        h_data,
                        universe_id=getattr(session, "universe_id", "univ-default"),
                        source="user_correction",
                    )
                    logger.info("Persisted user correction heuristic %s for user %s: %s", h_id, user_name, h_data["action"])
            except Exception as exc:
                logger.warning("Failed to store heuristic from user correction: %s", exc)

            # 2. Update UserIdentity node metadata in KùzuDB
            try:
                if hasattr(session, "graph"):
                    identity = session.graph.get_user_identity(user_id) or {}
                    meta = dict(identity.get("metadata", {}))
                    directives = list(meta.get("directives", []))
                    directive_text = f"{corr.action} (evitar: {corr.avoid})"
                    if directive_text not in directives:
                        directives.append(directive_text)
                    meta["directives"] = directives
                    session.graph.upsert_user_identity(
                        user_id=user_id,
                        name=user_name,
                        metadata=meta,
                    )
                    logger.info("Updated UserIdentity %s with directive: %s", user_name, directive_text)
            except Exception as exc:
                logger.warning("Failed to update UserIdentity metadata: %s", exc)

            persisted.append(h_data)

        return persisted

    def get_user_directives_prompt(self, user_id: str, session: Any) -> str:
        """Return a formatted prompt injection of the user's active behavioral directives."""
        if not hasattr(session, "graph"):
            return ""
        try:
            directives = self.consolidate_directives(user_id, session)
            if not directives:
                return ""
            identity = session.graph.get_user_identity(user_id) or {}
            user_name = identity.get("name", user_id.capitalize())
            directives_str = " | ".join(f"«{d}»" for d in directives)
            return (
                f"[MANDATOS ACTIVOS DE COMPORTAMIENTO (Usuario {user_name}): "
                f"El usuario exige expresamente: {directives_str}. "
                f"Aplica estas pautas de forma prioritaria en tu respuesta sin cuestionarlas ni ignorarlas.]"
            )
        except Exception as exc:
            logger.debug("Could not retrieve user directives: %s", exc)
            return ""

    @staticmethod
    def _directive_text(action: str, avoid: str) -> str:
        return f"{action} (evitar: {avoid})"

    def consolidate_directives(self, user_id: str, session: Any) -> list[str]:
        """Return the canonical behavioral directives of a user.

        The durable UserIdentity list and the user-correction heuristics of
        the procedural memory are merged, so a directive still applies when
        one of the two stores missed it. The comparison is case-insensitive
        and the first spelling wins.
        """
        directives: list[str] = []
        seen: set[str] = set()

        def add(text: str) -> None:
            clean = " ".join(text.split()).strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                directives.append(clean)

        graph = getattr(session, "graph", None)
        if graph is None:
            return directives

        try:
            identity = graph.get_user_identity(user_id) or {}
            for directive in (identity.get("metadata") or {}).get("directives", []):
                add(str(directive))
        except Exception as exc:
            logger.debug("Could not read the identity directives: %s", exc)

        fetch = getattr(graph, "fetch_procedural_heuristics", None)
        if fetch is not None:
            try:
                for heuristic in fetch(limit=200):
                    if str(heuristic.get("source", "")) != "user_correction":
                        continue
                    add(
                        self._directive_text(
                            str(heuristic.get("action", "")),
                            str(heuristic.get("avoid", "")),
                        )
                    )
            except Exception as exc:
                logger.debug("Could not read the user-correction heuristics: %s", exc)

        return directives
