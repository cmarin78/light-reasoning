"""Relational triple extraction contract for Synap (Phase 2).

The extractor owns the ``MiniMaxTripleExtractionResponse`` contract defined in
``docs/architecture/04_agent_protocol_agy_minimax.md``:

* it validates payloads emitted by a MiniMax worker (or by the offline
  heuristic fallback) before anything is written to the graph;
* it builds the extraction prompt dispatched to the worker;
* it provides a deterministic, rule-based extractor for offline operation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.error
import urllib.request
import uuid
from typing import Any, Final, Mapping, Sequence

logger = logging.getLogger("synap.pipeline.triple_extractor")

__all__ = [
    "TripleExtractor",
    "ExtractionValidationError",
    "CONCEPT_STATES",
    "DECISION_STATES",
    "RELATION_TYPES",
    "OUTCOME_STATUSES",
    "EXTRACTION_RESPONSE_SCHEMA",
]

CONCEPT_STATES: Final[frozenset[str]] = frozenset(
    {"HYPOTHESIS", "ACTIVE", "VALIDATED", "FAILED_DEAD_END"}
)
DECISION_STATES: Final[frozenset[str]] = frozenset(
    {"PROPOSED", "COMMITTED", "SUPERSEDED", "REJECTED"}
)
RELATION_TYPES: Final[frozenset[str]] = frozenset(
    {"ACTIVATES", "CORRELATES_WITH", "RESULTED_IN"}
)
OUTCOME_STATUSES: Final[frozenset[str]] = frozenset({"SUCCESS", "PARTIAL", "DEAD_END"})

#: The audit-gate contract, reproduced verbatim from the agent protocol doc.
EXTRACTION_RESPONSE_SCHEMA: Final[dict[str, Any]] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "MiniMaxTripleExtractionResponse",
    "type": "object",
    "required": ["task_id", "concepts", "decisions", "relations"],
    "properties": {
        "task_id": {"type": "string"},
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "name", "domain", "state", "penalty_weight"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "domain": {"type": "string"},
                    "state": {"type": "string", "enum": sorted(CONCEPT_STATES)},
                    "penalty_weight": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                },
            },
        },
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "summary", "rationale", "state"],
                "properties": {
                    "id": {"type": "string"},
                    "summary": {"type": "string"},
                    "rationale": {"type": "string"},
                    "state": {"type": "string", "enum": sorted(DECISION_STATES)},
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source_id", "target_id", "relation_type", "weight"],
                "properties": {
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "relation_type": {"type": "string", "enum": sorted(RELATION_TYPES)},
                    "weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "outcome_status": {"type": "string", "enum": sorted(OUTCOME_STATUSES)},
                },
            },
        },
    },
}

_SLUG_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^0-9a-zA-Z]+")
_CODE_BLOCK_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL
)
_BACKTICK_PATTERN: Final[re.Pattern[str]] = re.compile(r"`([^`\n]{1,64})`")
_SENTENCE_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")
_TITLE_CASE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Z][a-zA-Z0-9]*(?:[ -][A-Z][a-zA-Z0-9]*)+)\b"
)
_DECISION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(decided|decision:|we will|we'll|chose|choosing|adopt|adopting|"
    r"switch(?:ed|ing)? to|migrat(?:e|ed|ing) to|going with|opted for|"
    r"revert(?:ed|ing)?|roll(?:ed|ing)? back|abandon(?:ed|ing)?)\b",
    re.IGNORECASE,
)
_FAILURE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(traceback|exception|error|failed|failure|regression|crash|"
    r"timed out|timeout|dead ?lock|panic)\b",
    re.IGNORECASE,
)
_REJECTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(revert|reverted|rejected|rollback|rolled back|abandoned)\b", re.IGNORECASE
)


class ExtractionValidationError(ValueError):
    """Raised when a payload violates the ``MiniMaxTripleExtractionResponse``."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        detail = "; ".join(self.problems)
        super().__init__(f"extraction payload failed contract validation: {detail}")


def _slugify(value: str) -> str:
    """Normalise a human label into a stable snake_case identifier."""
    slug = _SLUG_PATTERN.sub("_", value.strip().lower()).strip("_")
    return re.sub(r"_{2,}", "_", slug)


class TripleExtractor:
    """Validating front-end for the relational triple extraction contract."""

    def __init__(
        self,
        task_id: str | None = None,
        *,
        worker_url: str | None = None,
        worker_timeout: float = 45.0,
    ) -> None:
        self.task_id = task_id
        self.worker_url = worker_url.rstrip("/") if worker_url else None
        self.worker_timeout = max(1.0, worker_timeout)

    def extract(self, text: str, universe_id: str) -> dict[str, Any]:
        """Extract relational triples via CPU LLM worker when online, else heuristics."""
        if self.worker_url and text.strip():
            llm_payload = self._extract_via_worker(text, universe_id)
            if llm_payload is not None:
                return llm_payload
        return self.heuristic_extract(text, universe_id)

    def _extract_via_worker(self, text: str, universe_id: str) -> dict[str, Any] | None:
        """Dispatch a JSON-constrained extraction call to the CPU llama-server worker."""
        if not self.worker_url:
            return None
        task_id = self.task_id or f"extract-{uuid.uuid4().hex[:12]}"
        system_prompt = (
            "You are a lossless relational knowledge-graph extractor. "
            "Extract typed entities and decisions strictly as a single JSON object matching:\n"
            '{"task_id": "<id>", "concepts": [{"id": "snake_case", "name": "...", "domain": "...", '
            '"state": "HYPOTHESIS|ACTIVE|VALIDATED|FAILED_DEAD_END", "penalty_weight": 0.0}], '
            '"decisions": [{"id": "snake_case", "summary": "...", "rationale": "...", '
            '"state": "PROPOSED|COMMITTED|SUPERSEDED|REJECTED"}], '
            '"relations": [{"source_id": "snake_case", "target_id": "snake_case", '
            '"relation_type": "ACTIVATES|CORRELATES_WITH|RESULTED_IN", "weight": 0.8}]}\n'
            "Output ONLY compact single-line JSON (no indentation, no markdown fences, max 5 concepts)."
        )
        body = {
            "model": "qwen2.5-3b-instruct",
            "temperature": 0.0,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"task_id={task_id}\nuniverse_id={universe_id}\n\nTranscript:\n{text[:6000]}",
                },
            ],
        }
        req = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.worker_timeout) as resp:
                if int(resp.status) != 200:
                    return None
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
            return None

        try:
            choices = raw.get("choices") or []
            content = str(choices[0]["message"]["content"]).strip()
            # Strip accidental markdown json fences if the model emitted them
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                parsed.setdefault("task_id", task_id)
                parsed.setdefault("concepts", [])
                parsed.setdefault("decisions", [])
                parsed.setdefault("relations", [])
                return self.parse_and_validate(parsed)
        except Exception as exc:
            logger.debug("CPU worker extraction fallback to heuristics: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def parse_and_validate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and normalise an extraction payload.

        Returns a normalised payload with exactly the contract fields. Raises
        :class:`ExtractionValidationError` listing every violation found.
        """
        problems: list[str] = []
        if not isinstance(payload, Mapping):
            raise ExtractionValidationError(["payload is not a JSON object"])

        for key in ("task_id", "concepts", "decisions", "relations"):
            if key not in payload:
                problems.append(f"missing required key '{key}'")
        if problems:
            raise ExtractionValidationError(problems)

        task_id = payload["task_id"]
        if not isinstance(task_id, str) or not task_id.strip():
            problems.append("'task_id' must be a non-empty string")

        concepts = self._validate_concepts(payload["concepts"], problems)
        decisions = self._validate_decisions(payload["decisions"], problems)
        relations = self._validate_relations(payload["relations"], problems)

        if problems:
            raise ExtractionValidationError(problems)

        return {
            "task_id": str(task_id),
            "concepts": concepts,
            "decisions": decisions,
            "relations": relations,
        }

    def _validate_concepts(
        self,
        raw: Any,
        problems: list[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            problems.append("'concepts' must be an array")
            return []
        concepts: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                problems.append(f"concepts[{index}] must be an object")
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                problems.append(f"concepts[{index}].name must be a non-empty string")
                continue
            raw_id = item.get("id")
            if raw_id is not None and not isinstance(raw_id, str):
                problems.append(f"concepts[{index}].id must be a string")
                continue
            concept_id = _slugify(raw_id) if isinstance(raw_id, str) and raw_id.strip() else ""
            if not concept_id:
                concept_id = _slugify(name)
            if not concept_id:
                problems.append(f"concepts[{index}] id could not be normalised")
                continue
            domain = item.get("domain")
            if not isinstance(domain, str) or not domain.strip():
                problems.append(f"concepts[{index}].domain must be a non-empty string")
                continue
            state = item.get("state")
            if state not in CONCEPT_STATES:
                problems.append(
                    f"concepts[{index}].state must be one of {sorted(CONCEPT_STATES)}"
                )
                continue
            penalty = item.get("penalty_weight")
            if not isinstance(penalty, (int, float)) or isinstance(penalty, bool):
                problems.append(f"concepts[{index}].penalty_weight must be a number")
                continue
            if not 0.0 <= float(penalty) <= 2.0:
                problems.append(
                    f"concepts[{index}].penalty_weight must be within [0.0, 2.0]"
                )
                continue
            if concept_id in seen:
                continue
            seen.add(concept_id)
            concepts.append(
                {
                    "id": concept_id,
                    "name": name.strip(),
                    "domain": domain.strip(),
                    "state": str(state),
                    "penalty_weight": float(penalty),
                }
            )
        return concepts

    def _validate_decisions(
        self,
        raw: Any,
        problems: list[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            problems.append("'decisions' must be an array")
            return []
        decisions: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                problems.append(f"decisions[{index}] must be an object")
                continue
            summary = item.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                problems.append(f"decisions[{index}].summary must be a non-empty string")
                continue
            rationale = item.get("rationale")
            if not isinstance(rationale, str):
                problems.append(f"decisions[{index}].rationale must be a string")
                continue
            state = item.get("state")
            if state not in DECISION_STATES:
                problems.append(
                    f"decisions[{index}].state must be one of {sorted(DECISION_STATES)}"
                )
                continue
            raw_id = item.get("id")
            if raw_id is not None and not isinstance(raw_id, str):
                problems.append(f"decisions[{index}].id must be a string")
                continue
            decision_id = _slugify(raw_id) if isinstance(raw_id, str) and raw_id.strip() else ""
            if not decision_id:
                decision_id = _slugify(summary)
            if not decision_id:
                problems.append(f"decisions[{index}] id could not be normalised")
                continue
            if decision_id in seen:
                continue
            seen.add(decision_id)
            decisions.append(
                {
                    "id": decision_id,
                    "summary": summary.strip(),
                    "rationale": rationale.strip(),
                    "state": str(state),
                }
            )
        return decisions

    def _validate_relations(
        self,
        raw: Any,
        problems: list[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            problems.append("'relations' must be an array")
            return []
        relations: list[dict[str, Any]] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                problems.append(f"relations[{index}] must be an object")
                continue
            source = item.get("source_id")
            target = item.get("target_id")
            if not isinstance(source, str) or not source.strip():
                problems.append(f"relations[{index}].source_id must be a non-empty string")
                continue
            if not isinstance(target, str) or not target.strip():
                problems.append(f"relations[{index}].target_id must be a non-empty string")
                continue
            relation_type = item.get("relation_type")
            if relation_type not in RELATION_TYPES:
                problems.append(
                    f"relations[{index}].relation_type must be one of {sorted(RELATION_TYPES)}"
                )
                continue
            weight = item.get("weight")
            if not isinstance(weight, (int, float)) or isinstance(weight, bool):
                problems.append(f"relations[{index}].weight must be a number")
                continue
            if not 0.0 <= float(weight) <= 1.0:
                problems.append(f"relations[{index}].weight must be within [0.0, 1.0]")
                continue
            outcome_status = item.get("outcome_status")
            if outcome_status is not None:
                if outcome_status not in OUTCOME_STATUSES:
                    problems.append(
                        f"relations[{index}].outcome_status must be one of "
                        f"{sorted(OUTCOME_STATUSES)}"
                    )
                    continue
            relation: dict[str, Any] = {
                "source_id": _slugify(source),
                "target_id": _slugify(target),
                "relation_type": str(relation_type),
                "weight": float(weight),
            }
            if outcome_status is not None:
                relation["outcome_status"] = str(outcome_status)
            relations.append(relation)
        return relations

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    def build_extraction_prompt(
        self,
        evicted_turns: Sequence[Mapping[str, Any]],
        universe_id: str,
    ) -> str:
        """Build the zero-shot extraction prompt for a MiniMax worker."""
        turns = [
            {
                "id": str(turn.get("id", "")),
                "role": str(turn.get("role", "")),
                "content": str(turn.get("content", "")),
                "timestamp": int(turn.get("timestamp", 0)),
            }
            for turn in evicted_turns
        ]
        schema = json.dumps(EXTRACTION_RESPONSE_SCHEMA, indent=2, sort_keys=True)
        return "\n".join(
            [
                "You are the MiniMax relational extraction worker for Synap.",
                "Convert the evicted dialogue turns into typed graph triples.",
                "",
                f"UNIVERSE_ID: {universe_id}",
                f"TASK_ID: {self.task_id or uuid.uuid4()}",
                "",
                "OUTPUT CONTRACT (JSON object, no prose, no markdown fences):",
                schema,
                "",
                "RULES:",
                "1. `id` fields are snake_case identifiers derived from the entity name.",
                "2. `state` must be one of the enumerated lifecycle states; use "
                "FAILED_DEAD_END with a penalty_weight > 0.0 for disproven paths.",
                "3. `penalty_weight` is 0.0 for healthy concepts and between 0.5 and "
                "2.0 for failure paths.",
                "4. `relations[].relation_type` is ACTIVATES (event/decision -> "
                "concept), CORRELATES_WITH (concept -> concept) or RESULTED_IN "
                "(decision -> event/decision).",
                "5. `relations[].weight` is within [0.0, 1.0]; `outcome_status` is "
                "SUCCESS, PARTIAL or DEAD_END and is only emitted for RESULTED_IN.",
                "6. Emit no relationship that is not evidenced by the dialogue.",
                "",
                "EVICTED TURNS:",
                json.dumps(turns, indent=2, ensure_ascii=False),
                "",
                "Return the JSON payload now.",
            ]
        )

    # ------------------------------------------------------------------
    # Offline heuristic extraction
    # ------------------------------------------------------------------
    def heuristic_extract(self, turn_text: str, universe_id: str) -> dict[str, Any]:
        """Deterministic rule-based extraction used when no worker is reachable.

        Detects decisions, code blocks, failure signals and salient terms, and
        links entities that co-occur inside the same sentence.
        """
        text = turn_text or ""
        concepts: dict[str, dict[str, Any]] = {}
        decisions: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []

        def _concept(
            name: str,
            domain: str,
            state: str,
            penalty_weight: float = 0.0,
        ) -> str:
            concept_id = _slugify(name)
            if not concept_id:
                return ""
            existing = concepts.get(concept_id)
            if existing is None:
                concepts[concept_id] = {
                    "id": concept_id,
                    "name": name.strip(),
                    "domain": domain,
                    "state": state,
                    "penalty_weight": float(penalty_weight),
                }
            else:
                if state == "FAILED_DEAD_END" and existing["state"] != "FAILED_DEAD_END":
                    existing["state"] = state
                    existing["penalty_weight"] = max(
                        float(existing["penalty_weight"]), float(penalty_weight)
                    )
            return concept_id

        # 1. Code blocks.
        for language, _body in _CODE_BLOCK_PATTERN.findall(text):
            label = language.strip() or "code block"
            _concept(label, "code", "ACTIVE")

        # 2. Backticked identifiers.
        for identifier in _BACKTICK_PATTERN.findall(text):
            cleaned = identifier.strip()
            if cleaned and " " not in cleaned:
                _concept(cleaned, "code", "HYPOTHESIS")

        # 3. Multi-word title-case entities.
        for phrase in _TITLE_CASE_PATTERN.findall(text):
            _concept(phrase.strip(), "general", "HYPOTHESIS")

        # 4. Sentence level analysis: decisions, failures and co-occurrence.
        sentences = [part.strip() for part in _SENTENCE_PATTERN.split(text) if part.strip()]
        for index, sentence in enumerate(sentences):
            sentence_concepts: list[str] = []
            for phrase in _TITLE_CASE_PATTERN.findall(sentence):
                concept_id = _concept(phrase.strip(), "general", "HYPOTHESIS")
                if concept_id:
                    sentence_concepts.append(concept_id)
            for identifier in _BACKTICK_PATTERN.findall(sentence):
                cleaned = identifier.strip()
                if cleaned and " " not in cleaned:
                    concept_id = _concept(cleaned, "code", "HYPOTHESIS")
                    if concept_id:
                        sentence_concepts.append(concept_id)

            is_failure = bool(_FAILURE_PATTERN.search(sentence))
            if is_failure:
                failure_id = _concept(sentence, "failure", "FAILED_DEAD_END", 1.0)
                if failure_id:
                    sentence_concepts.append(failure_id)

            if _DECISION_PATTERN.search(sentence):
                state = "REJECTED" if _REJECTION_PATTERN.search(sentence) else "PROPOSED"
                decisions.append(
                    {
                        "id": _slugify(sentence) or f"decision_{index}",
                        "summary": sentence,
                        "rationale": sentence,
                        "state": state,
                    }
                )

            unique = list(dict.fromkeys(sentence_concepts))
            for position, source_id in enumerate(unique):
                for target_id in unique[position + 1 :]:
                    weight = 0.6 if source_id in concepts and target_id in concepts else 0.4
                    relations.append(
                        {
                            "source_id": source_id,
                            "target_id": target_id,
                            "relation_type": "CORRELATES_WITH",
                            "weight": weight,
                        }
                    )

        payload = {
            "task_id": self._deterministic_task_id(universe_id, text),
            "concepts": list(concepts.values()),
            "decisions": decisions,
            "relations": relations,
        }
        return payload

    def _deterministic_task_id(self, universe_id: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"synap:{universe_id}:{digest}"))
