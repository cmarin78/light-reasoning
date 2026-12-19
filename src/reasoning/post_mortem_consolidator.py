"""Post-mortem consolidation: turn a finished session into reusable heuristics.

When a session ends (an interactive chat or an autonomous ``/goal``), the
trajectory it produced is read back and mined for three kinds of experience:

1. **Rectified errors**: a tool call that failed (or was vetoed by the
   adversarial critic) and was later corrected by a successful call.
2. **Success patterns**: the sequence of commands that actually resolved the
   problem.
3. **User corrections**: the explicit corrections of the user, which carry the
   highest signal of all: the human said what was wrong.

The extraction is deterministic, so it always works; the *synthesis* of the
lessons is delegated to the CPU worker pool (``:8082``, Qwen 2.5 3B) as an
asynchronous call at **0 MiB of GPU VRAM**. The result is a set of structured
heuristics::

    {"trigger": str, "lesson": str, "avoid": str, "action": str, "confidence": float}

The heuristics are persisted in the procedural memory (KùzuDB + a USearch
HNSW index) and retrieved by semantic similarity in the following turns.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, WORKER_MODEL
import asyncio
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Protocol, Sequence

logger = logging.getLogger("synap.reasoning.post_mortem")

__all__ = [
    "PostMortemConsolidator",
    "Heuristic",
    "ConsolidationReport",
    "DEFAULT_CONSOLIDATOR_URL",
    "DEFAULT_CONSOLIDATOR_MODEL",
    "DEFAULT_PERIODIC_EVICTIONS",
    "MAX_WAL_TURNS",
    "MAX_EPOCH_SUMMARIES",
    "EXPERIENCE_DIRECTIVE_PREFIX",
    "PeriodicConsolidation",
]

#: CPU worker pool that performs the post-session synthesis.
DEFAULT_CONSOLIDATOR_URL: Final[str] = CPU_WORKER_URL

#: Model served by the CPU worker pool.
DEFAULT_CONSOLIDATOR_MODEL: Final[str] = WORKER_MODEL

#: Budget of the synthesis call.
DEFAULT_CONSOLIDATOR_TIMEOUT_SEC: Final[float] = 20.0

#: Token budget of the synthesis answer.
MAX_SYNTHESIS_TOKENS: Final[int] = 900

#: Temperature of the synthesis: the lessons must be phrased, not copied.
SYNTHESIS_TEMPERATURE: Final[float] = 0.3

#: Prefix of the directive injected in the following turns.
EXPERIENCE_DIRECTIVE_PREFIX: Final[str] = "[EXPERIENCIA PREVIA CONSOLIDADA:"

#: Evictions between two mid-session consolidations of a long conversation.
DEFAULT_PERIODIC_EVICTIONS: Final[int] = 16

#: Upper bound on the verbatim turns read back from the episodic WAL. The
#: rolling buffer is the recent context, so this window reaches every evicted
#: turn of an ordinary session without an unbounded scan of a very long log:
#: a session longer than this mines its most recent window from the WAL plus
#: the whole resident buffer.
MAX_WAL_TURNS: Final[int] = 400

#: Upper bound on the hierarchical epoch summaries read back from the WAL.
MAX_EPOCH_SUMMARIES: Final[int] = 12


@dataclass(frozen=True)
class PeriodicConsolidation:
    """Decides when a long session consolidates its trajectory mid-flight.

    The eviction counter is the evidence: the consolidator reads the rolling
    buffer, so a batch of evicted turns means the buffer has moved on and its
    lessons can be stored before the session ends. The mid-session run is
    deterministic only; the LLM synthesis stays a close-time refinement.
    """

    interval_evictions: int = DEFAULT_PERIODIC_EVICTIONS

    def due(self, evicted_turns: int, last_consolidated: int) -> bool:
        """Return whether a consolidation is due."""
        if self.interval_evictions <= 0:
            return False
        return int(evicted_turns) - int(last_consolidated) >= self.interval_evictions


#: Markers that identify a correction of the user.
_CORRECTION_MARKERS: Final[tuple[str, ...]] = (
    "no, ",
    "no ",
    "incorrect",
    "mal ",
    "equivoc",
    "en realidad",
    "realmente",
    "eso no",
    "eso es",
    "no es ",
    "no era",
    "usa ",
    "usa el ",
    "usa la ",
    "deberia",
    "deberías",
    "cambia ",
    "corrige",
    "corregir",
    "another",
    "actually",
    "wrong",
    "instead",
    "not that",
    "you should",
    "the path is",
    "it is in",
    "look in",
    "try again",
    "fix that",
)

#: Markers that identify a tool error inside an observation.
_ERROR_MARKERS: Final[tuple[str, ...]] = (
    "error",
    "failed",
    "failure",
    "traceback",
    "exception",
    "not found",
    "no such file",
    "permission denied",
    "timeout",
    "timed out",
    "refused",
    "veto",
    "vetado",
    "objeta",
    "rejected",
)

_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^```(?:json)?\s*|\s*```$", re.IGNORECASE
)

#: The contract the synthesiser must honour.
SYNTHESIS_SYSTEM_PROMPT: Final[str] = (
    "Eres el consolidador post-sesion de Synap. Recibes los eventos de una "
    "sesion ya terminada y extraes las EXPERIENCIAS que la sesion dejo: lo que "
    "fallo y como se corrigio, lo que funciono, y lo que el usuario corrigio.\n"
    "Responde UNICAMENTE con un objeto JSON valido, sin texto alrededor:\n"
    '{"heuristics": [{"trigger": "cuando ocurre esto", "lesson": "lo que se '
    'aprendio", "avoid": "la accion que fallo o debe evitarse", "action": "la '
    'accion que funciono o debe seguirse", "confidence": 0.0}]}\n'
    "confidence entre 0.0 y 1.0 segun cuan firme es la leccion. No inventes "
    "eventos que no aparecen en la entrada. Si no hay nada aprendible, devuelve "
    '{"heuristics": []}.'
)


class ConsolidatorSession(Protocol):
    """The session surface the consolidator needs."""

    #: The universe whose trajectory is consolidated.
    universe_id: str

    @property
    def procedural(self) -> Any:
        """The procedural memory engine that stores the heuristics."""

    def monitor_for(self, universe_id: str) -> Any:
        """Return the rolling buffer of a universe."""


@dataclass(frozen=True)
class Heuristic:
    """One consolidated experience."""

    trigger: str
    lesson: str
    avoid: str
    action: str
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        """Return the structured payload of the heuristic."""
        return {
            "trigger": self.trigger,
            "lesson": self.lesson,
            "avoid": self.avoid,
            "action": self.action,
            "confidence": float(self.confidence),
        }

    @property
    def is_substantive(self) -> bool:
        """Return whether the heuristic carries an actionable lesson."""
        return bool(self.action.strip() or self.lesson.strip())


@dataclass
class ConsolidationReport:
    """The outcome of a post-mortem consolidation."""

    heuristics: list[dict[str, Any]] = field(default_factory=list)
    stored_ids: list[str] = field(default_factory=list)
    events_analysed: int = 0
    synthesized: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def count(self) -> int:
        """Return the number of consolidated heuristics."""
        return len(self.heuristics)


class PostMortemConsolidator:
    """Reads the trajectory of a session and consolidates it into heuristics."""

    def __init__(
        self,
        session: ConsolidatorSession,
        worker_url: str = DEFAULT_CONSOLIDATOR_URL,
        model: str = DEFAULT_CONSOLIDATOR_MODEL,
        timeout_sec: float = DEFAULT_CONSOLIDATOR_TIMEOUT_SEC,
    ) -> None:
        self.session = session
        self.worker_url = worker_url.rstrip("/")
        self.model = model
        self.timeout_sec = max(1.0, float(timeout_sec))

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------
    def collect_turns(self, universe_id: str | None = None) -> list[dict[str, Any]]:
        """Return the turns of the trajectory to analyse.

        The rolling buffer only holds the recent context, so the trajectory is
        completed from the episodic WAL: the verbatim turns already evicted
        from the buffer and the hierarchical epoch summaries. Both sources are
        merged in chronological order and deduplicated by turn identity, so an
        evicted turn is still mined and a resident turn is not mined twice.

        The WAL read is bounded (``MAX_WAL_TURNS`` verbatim turns and
        ``MAX_EPOCH_SUMMARIES`` summaries): a session longer than that mines
        its most recent window rather than growing without limit. A session
        without a WAL (or an unreadable one) degrades to the buffer alone.
        """
        target = universe_id or self.session.universe_id
        turns = self._wal_turns(target)
        turns.extend(self._buffer_turns(target))
        return self._dedupe_turns(turns, target)

    def _buffer_turns(self, target: str) -> list[dict[str, Any]]:
        """Return the turns still resident in the rolling buffer."""
        try:
            monitor = self.session.monitor_for(target)
            return [dict(turn) for turn in monitor.get_active_buffer()]
        except Exception as exc:  # noqa: BLE001 - an unreadable buffer is empty
            logger.warning("the trajectory of %s could not be read: %s", target, exc)
            return []

    def _wal_turns(self, target: str) -> list[dict[str, Any]]:
        """Return the bounded verbatim turns and epoch summaries of the WAL."""
        wal = getattr(self.session, "wal", None)
        if wal is None:
            return []
        turns: list[dict[str, Any]] = []
        try:
            turns.extend(
                dict(turn) for turn in wal.fetch_turns(target, limit=MAX_WAL_TURNS)
            )
        except Exception as exc:  # noqa: BLE001 - an unreadable log is empty
            logger.warning("the episodic log of %s could not be read: %s", target, exc)
        try:
            summaries = wal.fetch_epoch_summaries(target, limit=MAX_EPOCH_SUMMARIES)
        except Exception as exc:  # noqa: BLE001 - an unreadable log is empty
            logger.warning(
                "the epoch summaries of %s could not be read: %s", target, exc
            )
            summaries = []
        for summary in summaries:
            turns.append(
                {
                    "id": f"epoch:{summary.get('id', '')}",
                    "role": "EPOCH_SUMMARY",
                    "content": str(summary.get("summary", "")),
                    "turn_index": int(summary.get("end_turn", 0) or 0),
                    "timestamp": int(summary.get("created_at", 0) or 0),
                }
            )
        return turns

    @staticmethod
    def _turn_identity(turn: Mapping[str, Any], universe_id: str) -> str:
        """Return the identity of a turn, from the buffer or from the WAL.

        The buffer names a turn ``<universe>:turn-0004`` while the ingestion
        pipeline stores it in the WAL as ``<universe>:<buffer id>``, so the
        repeated universe prefix is stripped before comparing. A turn without
        an id falls back to its role and content hash.
        """
        raw = str(turn.get("id") or "").strip()
        prefix = f"{universe_id}:"
        while raw.startswith(prefix):
            raw = raw[len(prefix) :]
        if raw:
            return raw
        role = str(turn.get("role", "")).upper()
        digest = hashlib.sha256(
            str(turn.get("content", "")).encode("utf-8")
        ).hexdigest()[:16]
        return f"{role}:{digest}"

    def _dedupe_turns(
        self, turns: Sequence[Mapping[str, Any]], universe_id: str
    ) -> list[dict[str, Any]]:
        """Keep the first occurrence of every turn identity."""
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for turn in turns:
            identity = self._turn_identity(turn, universe_id)
            if identity in seen:
                continue
            seen.add(identity)
            merged.append(dict(turn))
        return merged

    # ------------------------------------------------------------------
    # Deterministic extraction
    # ------------------------------------------------------------------
    @staticmethod
    def _observation_fields(content: str) -> tuple[str, str]:
        """Return the tool and the status of an observation."""
        tool = ""
        status = ""
        match = re.search(r"tool=([A-Za-z0-9_]+)\s+status=([A-Za-z_]+)", content)
        if match:
            return match.group(1), match.group(2)
        payload = content.strip()
        if payload.startswith("{") and payload.endswith("}"):
            try:
                decoded = json.loads(payload)
            except json.JSONDecodeError:
                return "", ""
            if isinstance(decoded, dict):
                return str(decoded.get("tool", "")), str(decoded.get("status", ""))
        return "", ""

    @staticmethod
    def _is_correction(text: str) -> bool:
        """Return whether a user turn corrects the previous work."""
        lowered = text.strip().lower()
        if not lowered:
            return False
        return any(marker in lowered for marker in _CORRECTION_MARKERS)

    @staticmethod
    def _looks_like_error(content: str) -> bool:
        """Return whether an observation reports a failure."""
        lowered = content.lower()
        return any(marker in lowered for marker in _ERROR_MARKERS)

    def extract(self, turns: Sequence[Mapping[str, Any]]) -> list[Heuristic]:
        """Mine the trajectory for experiences, deterministically.

        Three signals are read:

        * a failed tool call later followed by a successful call of the same
          tool becomes a *rectified error*;
        * a run of successful calls becomes a *success pattern*;
        * a user turn that corrects the assistant becomes a *user correction*.
        """
        heuristics: list[Heuristic] = []
        events = [dict(turn) for turn in turns]

        # 1. Rectified errors: a failure followed by a success of the same tool.
        failures: dict[str, str] = {}
        for event in events:
            role = str(event.get("role", "")).upper()
            content = str(event.get("content", ""))
            if role != "TOOL":
                continue
            tool, status = self._observation_fields(content)
            if not tool:
                continue
            if status and status != "success":
                failures.setdefault(tool, content)
            elif status == "success" and tool in failures:
                error_text = failures.pop(tool)
                heuristics.append(
                    Heuristic(
                        trigger=(
                            f"cuando la herramienta '{tool}' falla y hay que "
                            "reintentarla"
                        ),
                        lesson=(
                            f"el error de '{tool}' se corrigio repeating the call "
                            "con la referencia correcta"
                        ),
                        avoid=self._summarise_error(error_text),
                        action=(
                            f"reintentar '{tool}' con los argumentos corregidos "
                            "antes de abandonar la via"
                        ),
                        confidence=0.65,
                    )
                )

        # 2. Success patterns: consecutive successful calls.
        run: list[str] = []
        for event in events:
            role = str(event.get("role", "")).upper()
            content = str(event.get("content", ""))
            if role != "TOOL":
                if run:
                    heuristics.append(self._success_pattern(run))
                    run = []
                continue
            tool, status = self._observation_fields(content)
            if not tool:
                if run:
                    heuristics.append(self._success_pattern(run))
                    run = []
                continue
            if status == "success":
                run.append(tool)
            else:
                if run:
                    heuristics.append(self._success_pattern(run))
                    run = []

        if run:
            heuristics.append(self._success_pattern(run))

        # 3. User corrections: the human said what was wrong.
        for event in events:
            if str(event.get("role", "")).upper() != "USER":
                continue
            content = str(event.get("content", "")).strip()
            if not content or not self._is_correction(content):
                continue
            heuristics.append(
                Heuristic(
                    trigger=content[:160],
                    lesson=(
                        "el usuario corrigio la ruta o el dato: su correccion "
                        "prevalece sobre la suposicion del asistente"
                    ),
                    avoid="seguir la suposicion que el usuario corrigio",
                    action=content[:400],
                    confidence=0.8,
                )
            )

        return heuristics

    @staticmethod
    def _success_pattern(tools: Sequence[str]) -> Heuristic:
        """Return the heuristic of a successful sequence of tools."""
        unique: list[str] = []
        for tool in tools:
            if tool not in unique:
                unique.append(tool)
        sequence = " -> ".join(unique)
        return Heuristic(
            trigger=f"cuando hay que resolver una tarea con las herramientas {sequence}",
            lesson=f"la secuencia {sequence} resolvio la tarea sin intervención",
            avoid="cambiar el orden de las herramientas sin motivo",
            action=f"ejecutar {sequence} en ese orden",
            confidence=0.55,
        )

    @staticmethod
    def _summarise_error(observation: str) -> str:
        """Return a short description of a failed observation."""
        match = re.search(r'"error"\s*:\s*"([^"]{0,180})', observation)
        if match:
            return match.group(1).strip()
        return observation[:180].strip() or "la llamada fallo"

    # ------------------------------------------------------------------
    # Synthesis on the CPU pool
    # ------------------------------------------------------------------
    def build_payload(self, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return the request payload of the synthesis."""
        lines: list[str] = []
        for event in events:
            role = str(event.get("role", "")).upper()
            content = str(event.get("content", "")).strip()
            if not content:
                continue
            lines.append(f"[{role}] {content[:600]}")
        transcript = "\n".join(lines[-40:])
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "TRANSCRIPCION DE LA SESION TERMINADA:\n"
                        f"{transcript}\n\n"
                        "Extrae las experiencias aprendidas en este formato JSON."
                    ),
                },
            ],
            "max_tokens": MAX_SYNTHESIS_TOKENS,
            "temperature": SYNTHESIS_TEMPERATURE,
            "stream": False,
        }

    async def synthesize(
        self, events: Sequence[Mapping[str, Any]]
    ) -> list[Heuristic]:
        """Ask the CPU pool to synthesise the lessons of the trajectory.

        Returns an empty list when the pool is unreachable or answers with an
        unreadable payload: the deterministic extraction is the floor, never a
        fabricated lesson.
        """
        payload = self.build_payload(events)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(self._post, payload), timeout=self.timeout_sec
            )
        except TimeoutError:
            logger.info("the post-mortem synthesis exceeded its budget")
            return []
        except Exception as exc:  # noqa: BLE001 - the pool may be offline
            logger.info("the post-mortem synthesis could not run: %s", exc)
            return []
        return self.parse_synthesis(raw)

    def _post(self, payload: Mapping[str, Any]) -> str:
        """Send the synthesis request to the CPU worker pool."""
        request = urllib.request.Request(
            f"{self.worker_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body.get("choices") or []
        message = (choices[0].get("message", {}) if choices else {}) or {}
        return str(message.get("content") or "")

    @staticmethod
    def parse_synthesis(raw: str) -> list[Heuristic]:
        """Parse the answer of the synthesiser into heuristics."""
        text = (raw or "").strip()
        if not text:
            return []
        cleaned = _FENCE_RE.sub("", text).strip()
        payload: Any = None
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    payload = json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    payload = None
        if not isinstance(payload, dict):
            return []
        raw_heuristics = payload.get("heuristics")
        if not isinstance(raw_heuristics, list):
            return []
        heuristics: list[Heuristic] = []
        for item in raw_heuristics:
            if not isinstance(item, Mapping):
                continue
            try:
                confidence = float(item.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            heuristics.append(
                Heuristic(
                    trigger=str(item.get("trigger", "")).strip(),
                    lesson=str(item.get("lesson", "")).strip(),
                    avoid=str(item.get("avoid", "")).strip(),
                    action=str(item.get("action", "")).strip(),
                    confidence=max(0.0, min(1.0, confidence)),
                )
            )
        return heuristics

    # ------------------------------------------------------------------
    # Consolidation
    # ------------------------------------------------------------------
    async def consolidate(
        self,
        turns: Sequence[Mapping[str, Any]] | None = None,
        universe_id: str | None = None,
        *,
        synthesize: bool = True,
    ) -> ConsolidationReport:
        """Consolidate the trajectory into heuristics and store them.

        The deterministic extraction always runs; the synthesis of the CPU
        pool refines the lessons when it is available.
        """
        started = time.perf_counter()
        target = universe_id or self.session.universe_id
        events = list(turns) if turns is not None else self.collect_turns(target)
        report = ConsolidationReport(events_analysed=len(events))

        extracted = self.extract(events)
        refined: list[Heuristic] = []
        if synthesize and events:
            refined = await self.synthesize(events)

        merged: dict[str, Heuristic] = {}
        for heuristic in extracted:
            key = hashlib.sha256(
                f"{heuristic.trigger}|{heuristic.action}".encode("utf-8")
            ).hexdigest()[:16]
            merged[key] = heuristic
        for heuristic in refined:
            key = hashlib.sha256(
                f"{heuristic.trigger}|{heuristic.action}".encode("utf-8")
            ).hexdigest()[:16]
            previous = merged.get(key)
            if previous is None:
                merged[key] = heuristic
                continue
            # The synthesis keeps the confidence of the extraction and refines
            # the wording of the lesson.
            merged[key] = Heuristic(
                trigger=heuristic.trigger or previous.trigger,
                lesson=heuristic.lesson or previous.lesson,
                avoid=heuristic.avoid or previous.avoid,
                action=heuristic.action or previous.action,
                confidence=max(previous.confidence, heuristic.confidence),
            )
        report.synthesized = bool(refined)

        for heuristic in merged.values():
            if not heuristic.is_substantive:
                continue
            payload = heuristic.to_dict()
            report.heuristics.append(payload)
            try:
                stored_id = self.session.procedural.store_heuristic(
                    payload, universe_id=target, source="post-mortem"
                )
                report.stored_ids.append(stored_id)
            except Exception as exc:  # noqa: BLE001 - the store may be locked
                logger.warning("the heuristic could not be stored: %s", exc)
                report.error = str(exc)

        report.elapsed_ms = (time.perf_counter() - started) * 1000.0
        return report

    def consolidate_sync(
        self,
        turns: Sequence[Mapping[str, Any]] | None = None,
        universe_id: str | None = None,
        *,
        synthesize: bool = True,
    ) -> ConsolidationReport:
        """Run the consolidation from synchronous code."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.consolidate(turns, universe_id, synthesize=synthesize)
            )
        raise RuntimeError(
            "consolidate_sync() cannot run inside an event loop; await consolidate()"
        )
