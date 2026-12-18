"""Epistemic Curiosity Engine for Synap.

Provides autonomous, intrinsic motivation-driven knowledge harvesting and
distillation. Instead of a passive RAG database, the curiosity engine:
1. Detects epistemic knowledge gaps, unresolved dead-ends, and technical doubts
   from ongoing conversations.
2. Registers high-priority Curiosity Cues in KùzuDB.
3. Conducts autonomous background investigation using SearXNG web search and the
   CPU worker pool (Qwen 2.5 3B on :8082) without touching GPU VRAM.
4. Distills structured declarative concepts and procedural heuristics directly
   into KùzuDB and the USearch HNSW vector index.
5. Enables serendipitous just-in-time context recall via spreading activation.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL
import asyncio
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

from mcp.tools.web_search import web_search
from reasoning.reflective_investigator import DoubtDetector
from storage.kuzu_graph import (
    STATE_CURIOUS_DISCARDED,
    STATE_CURIOUS_EXPLORING,
    STATE_CURIOUS_PENDING,
    STATE_CURIOUS_RESOLVED,
    STATE_VALIDATED,
)
from storage.ports import GraphStore
from storage.procedural_memory import ProceduralMemoryEngine

logger = logging.getLogger("synap.reasoning.curiosity")

__all__ = [
    "CuriosityEngine",
    "CuriosityExplorationReport",
    "CuriositySeed",
    "DEFAULT_CURIOUS_WORKER_URL",
    "DEFAULT_CURIOUS_MODEL",
]

DEFAULT_CURIOUS_WORKER_URL: Final[str] = CPU_WORKER_URL
DEFAULT_CURIOUS_MODEL: Final[str] = "models/qwen2.5-3b-instruct-q8_0.gguf"

CURIOUS_SYSTEM_PROMPT: Final[str] = (
    "Eres el Motor de Curiosidad Epistémica de Synap. Tu objetivo es destilar "
    "conocimiento técnico riguroso a partir de resultados de investigación para "
    "expandir la memoria permanente del sistema.\n"
    "A partir del tema investigado y la evidencia recopilada, debes generar un "
    "concepto declarativo riguroso, una heurística procedural concreta (con "
    "primitivas verificables de hardware o arquitectura, evitando generalidades), "
    "y una nueva pregunta/duda profunda que surja de este aprendizaje para continuar investigando.\n"
    "Responde ÚNICAMENTE con un objeto JSON válido, sin texto adicional:\n"
    "{\n"
    '  "concept": {\n'
    '    "name": "Nombre conciso del concepto o patrón",\n'
    '    "domain": "dominio (ej: concurrency, cuda, filesystem, networking)",\n'
    '    "definition": "Definición técnica precisa y mecanismo causal"\n'
    "  },\n"
    '  "heuristic": {\n'
    '    "trigger": "situación o condición técnica en que aplica",\n'
    '    "action": "acción recomendada con primitivas concretas",\n'
    '    "avoid": "lo que falla o debe evitarse",\n'
    '    "lesson": "lección técnica aprendida",\n'
    '    "confidence": 0.85\n'
    "  },\n"
    '  "next_doubt": {\n'
    '    "question": "pregunta profunda, límite no resuelto o duda técnica surgida",\n'
    '    "domain": "dominio de la duda",\n'
    '    "rationale": "por qué es crítico dudar o verificar esto empíricamente"\n'
    "  }\n"
    "}"
)


@dataclass(frozen=True)
class CuriositySeed:
    """An identified gap or topic of curiosity."""

    topic: str
    domain: str
    rationale: str
    priority: float = 0.5
    source_universe: str = "univ-default"


@dataclass(frozen=True)
class CuriosityExplorationReport:
    """The outcome of an autonomous curiosity exploration cycle."""

    cue_id: str
    topic: str
    success: bool
    concept_id: str | None = None
    heuristic_id: str | None = None
    search_queries: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    error: str = ""
    elapsed_ms: float = 0.0


class CuriosityEngine:
    """Orchestrates epistemic curiosity cue harvesting, research, and distillation."""

    def __init__(
        self,
        graph: GraphStore,
        procedural: ProceduralMemoryEngine | None = None,
        worker_url: str = DEFAULT_CURIOUS_WORKER_URL,
        model: str = DEFAULT_CURIOUS_MODEL,
        timeout_sec: float = 20.0,
    ) -> None:
        self.graph = graph
        self.procedural = procedural
        self.worker_url = worker_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.doubt_detector = DoubtDetector()

    # ------------------------------------------------------------------
    # 1. Harvesting gaps from conversation and memory
    # ------------------------------------------------------------------
    def harvest_cues_from_turns(
        self,
        turns: Sequence[Mapping[str, Any]],
        universe_id: str = "univ-default",
    ) -> list[dict[str, Any]]:
        """Identify knowledge gaps, doubts, and technical frontiers from turns."""
        created_cues: list[dict[str, Any]] = []
        existing_cues = {c["topic"].lower(): c for c in self.graph.fetch_curiosity_cues(limit=200)}

        for turn in turns:
            content = str(turn.get("content", "")).strip()
            if not content:
                continue

            assessment = self.doubt_detector.assess(content)
            # If domain boundary or doubt detected, extract potential curiosity topic
            if assessment.requires_external_verification or assessment.is_domain_boundary:
                # Extract clean candidate topic (first line or question)
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                candidate_topic = lines[0] if lines else content
                if len(candidate_topic) > 120:
                    candidate_topic = candidate_topic[:120].rsplit(" ", 1)[0]

                topic_key = candidate_topic.lower()
                if topic_key in existing_cues:
                    continue

                cue_id = f"cue_{hashlib.sha256(topic_key.encode()).hexdigest()[:12]}"
                priority = 0.8 if assessment.is_domain_boundary else 0.5
                domain = "concurrency" if "gpu" in topic_key or "cuda" in topic_key else "system"

                self.graph.upsert_curiosity_cue(
                    cue_id=cue_id,
                    topic=candidate_topic,
                    domain=domain,
                    rationale=assessment.rationale,
                    priority=priority,
                    state=STATE_CURIOUS_PENDING,
                    source_universe=universe_id,
                )
                cue_record = self.graph.get_curiosity_cue(cue_id)
                if cue_record:
                    created_cues.append(cue_record)
                    existing_cues[topic_key] = cue_record

        return created_cues

    # ------------------------------------------------------------------
    # 2. Autonomous Exploration
    # ------------------------------------------------------------------
    def explore_cue(self, cue_id: str) -> CuriosityExplorationReport:
        """Autonomously research a curiosity cue and distill concepts/heuristics."""
        started = time.perf_counter()
        cue = self.graph.get_curiosity_cue(cue_id)
        if cue is None:
            return CuriosityExplorationReport(
                cue_id=cue_id,
                topic="",
                success=False,
                error="Curiosity cue not found in graph.",
                elapsed_ms=0.0,
            )

        topic = str(cue["topic"])
        self.graph.upsert_curiosity_cue(
            cue_id=cue_id,
            topic=topic,
            domain=str(cue["domain"]),
            rationale=str(cue["rationale"]),
            priority=float(cue["priority"]),
            state=STATE_CURIOUS_EXPLORING,
            source_universe=str(cue["source_universe"]),
        )

        # 1. Gather external evidence via SearXNG
        search_query = f"{topic} technical architecture specification"
        evidence_snippets: list[str] = []
        sources: list[str] = []

        try:
            search_res = web_search(search_query, max_results=3)
            results = search_res.get("results") or []
            for item in results:
                title = str(item.get("title", ""))
                snippet = str(item.get("snippet", "") or item.get("content", ""))
                url = str(item.get("url", ""))
                if url:
                    sources.append(url)
                if snippet:
                    evidence_snippets.append(f"- [{title}]: {snippet}")
        except Exception as exc:
            logger.warning("SearXNG curiosity research failed for %s: %s", topic, exc)

        evidence_text = "\n".join(evidence_snippets) if evidence_snippets else f"Conocimiento sobre: {topic}"

        # 2. Distill knowledge using CPU worker pool
        prompt = (
            f"TEMA INVESTIGADO:\n{topic}\n\n"
            f"EVIDENCIA RECOPILADA:\n{evidence_text}\n\n"
            "Destila el concepto y la heurística correspondiente en formato JSON."
        )

        synthesis = self._call_cpu_worker(prompt)
        concept_data = synthesis.get("concept") if synthesis else None
        grounded_synthesis = isinstance(concept_data, dict) and bool(
            str(concept_data.get("name", "")).strip()
        )

        if not evidence_snippets and not grounded_synthesis:
            # No external evidence and no grounded distillation: the only text
            # available is the topic itself. Never persist it as validated
            # knowledge nor report the cue as resolved. Return the cue to
            # PENDING (instead of DISCARDED) so a later cycle retries when the
            # search service or the worker recovers; the existing state machine
            # has no place to persist a discard reason, so a retry keeps the
            # original rationale intact.
            self.graph.upsert_curiosity_cue(
                cue_id=cue_id,
                topic=topic,
                domain=str(cue["domain"]),
                rationale=str(cue["rationale"]),
                priority=float(cue["priority"]),
                state=STATE_CURIOUS_PENDING,
                source_universe=str(cue["source_universe"]),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.warning(
                "Curiosity cue %s left pending: no usable search evidence and no grounded synthesis",
                cue_id,
            )
            return CuriosityExplorationReport(
                cue_id=cue_id,
                topic=topic,
                success=False,
                search_queries=[search_query],
                sources=sources,
                error=(
                    "No grounding: web search returned no usable evidence and the "
                    "worker synthesis failed."
                ),
                elapsed_ms=elapsed_ms,
            )

        if not synthesis:
            # The worker synthesis failed. Evidence gathered from search is kept
            # in the report below, but it is not knowledge on its own: nothing
            # is fabricated from the topic and the cue is not resolved.
            synthesis = {}

        # 3. Ingest into Declarative and Procedural Memory
        concept_data = synthesis.get("concept") or {}
        heuristic_data = synthesis.get("heuristic") or {}

        concept_id: str | None = None
        if concept_data and concept_data.get("name"):
            c_name = str(concept_data["name"])
            concept_id = f"concept_{hashlib.sha256(c_name.encode()).hexdigest()[:12]}"
            domain = str(concept_data.get("domain") or cue.get("domain", "general"))
            self.graph.upsert_concept(
                concept_id=concept_id,
                name=c_name,
                domain=domain,
                state=STATE_VALIDATED,
            )
            self.graph.link_grounded_by(concept_id, cue_id, relevance=1.0)

        heuristic_id: str | None = None
        if self.procedural is not None and heuristic_data and heuristic_data.get("action"):
            heuristic_dict = {
                "trigger": str(heuristic_data.get("trigger", f"al abordar {topic}")),
                "lesson": str(heuristic_data.get("lesson", "")),
                "avoid": str(heuristic_data.get("avoid", "")),
                "action": str(heuristic_data.get("action", "")),
                "confidence": float(heuristic_data.get("confidence", 0.8)),
            }
            heuristic_id = self.procedural.store_heuristic(
                heuristic_dict,
                universe_id=str(cue.get("source_universe", "univ-default")),
            )

        if concept_id is None and heuristic_id is None:
            # Nothing reached memory: neither a concept nor a heuristic was
            # persisted. Return the cue to PENDING so a later cycle retries and
            # keep the gathered evidence in the report instead of resolving it.
            self.graph.upsert_curiosity_cue(
                cue_id=cue_id,
                topic=topic,
                domain=str(cue["domain"]),
                rationale=str(cue["rationale"]),
                priority=float(cue["priority"]),
                state=STATE_CURIOUS_PENDING,
                source_universe=str(cue["source_universe"]),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.warning(
                "Curiosity cue %s left pending: the synthesis had no concept or heuristic to persist",
                cue_id,
            )
            return CuriosityExplorationReport(
                cue_id=cue_id,
                topic=topic,
                success=False,
                search_queries=[search_query],
                sources=sources,
                error=(
                    "The worker synthesis produced neither a concept nor a "
                    "heuristic to persist."
                ),
                elapsed_ms=elapsed_ms,
            )

        # 4. Sprout recursive next doubt / curiosity cue if discovered
        next_doubt = synthesis.get("next_doubt")
        if next_doubt and isinstance(next_doubt, dict):
            dq = str(next_doubt.get("question", "")).strip()
            if len(dq) > 12:
                d_id = f"cue_{hashlib.sha256(dq.lower().encode()).hexdigest()[:12]}"
                d_domain = str(next_doubt.get("domain", cue.get("domain", "system"))).strip()
                d_rat = str(next_doubt.get("rationale", f"Duda derivada de la investigación de {topic}")).strip()
                try:
                    self.graph.upsert_curiosity_cue(
                        cue_id=d_id,
                        topic=dq,
                        domain=d_domain,
                        rationale=d_rat,
                        priority=0.88,
                        state=STATE_CURIOUS_PENDING,
                        source_universe=str(cue.get("source_universe", "univ-default")),
                    )
                    logger.info("Sprouted recursive nocturnal curiosity cue: %s", dq)
                except Exception as exc:
                    logger.warning("Failed to sprout next doubt cue: %s", exc)

        # 5. Mark cue resolved
        self.graph.resolve_curiosity_cue(cue_id, state=STATE_CURIOUS_RESOLVED)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return CuriosityExplorationReport(
            cue_id=cue_id,
            topic=topic,
            success=True,
            concept_id=concept_id,
            heuristic_id=heuristic_id,
            search_queries=[search_query],
            sources=sources,
            elapsed_ms=elapsed_ms,
        )

    def explore_next_pending_cue(self) -> CuriosityExplorationReport | None:
        """Pick the highest-priority pending curiosity cue and explore it."""
        pending = self.graph.fetch_curiosity_cues(state=STATE_CURIOUS_PENDING, limit=1)
        if not pending:
            return None
        cue_id = str(pending[0]["id"])
        return self.explore_cue(cue_id)

    # ------------------------------------------------------------------
    # Worker communication
    # ------------------------------------------------------------------
    def _call_cpu_worker(self, user_content: str) -> dict[str, Any] | None:
        """Call the CPU worker pool (:8082) to distill knowledge."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CURIOUS_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "max_tokens": 600,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices") or []
            content = str(choices[0].get("message", {}).get("content", "") if choices else "")
            return self._parse_json(content)
        except Exception as exc:
            logger.warning("CPU worker curiosity distillation call failed: %s", exc)
            return None

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        """Safely parse JSON from LLM response text."""
        cleaned = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
        try:
            res = json.loads(cleaned)
            return res if isinstance(res, dict) else None
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    res = json.loads(cleaned[start : end + 1])
                    return res if isinstance(res, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
