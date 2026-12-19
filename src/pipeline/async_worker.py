"""Asynchronous multi-threaded extraction and ingestion pipeline (Synap, Phase 2).

Evicted turns leave the synchronous working context and are digested in the
background: raw turns are durably written to the episodic WAL by a dedicated
writer thread (independent from extraction), relational triples are extracted
(by a MiniMax worker or by the offline heuristic fallback) and the result is
committed to the KùzuDB graph.

The pipeline never blocks the inference loop: ``enqueue_evicted_turns`` only
hands the batch over to two queues (durable WAL persistence and bounded
extraction), and the background threads do the heavy lifting.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

import duckdb
import numpy as np

from reasoning.engine import DeterministicRuleEngine
from storage.episodic_log import EpisodicWAL
from storage.ports import GraphStore
from storage.vector_index import VectorIndex

from .hebbian_decay import HebbianDecayEngine
from .triple_extractor import TripleExtractor
from .unit_of_work import MemoryUnitOfWork

logger = logging.getLogger("synap.pipeline.async_worker")

__all__ = ["AsyncExtractionPipeline", "ExtractionBatch"]

#: Default number of background workers dedicated to extraction/ingestion.
DEFAULT_MAX_WORKERS: Final[int] = 8

#: Default capacity of the ingestion queue.
DEFAULT_QUEUE_SIZE: Final[int] = 1000

#: Number of processed batches between two Hebbian decay cycles.
DEFAULT_DECAY_INTERVAL: Final[int] = 10

#: Number of evicted turns rolled up into one Level-1 hierarchical epoch summary.
DEFAULT_EPOCH_TURNS: Final[int] = 20

#: Number of Level-1 epochs rolled up into one Level-2 macro-chapter summary.
DEFAULT_CHAPTER_EPOCHS: Final[int] = 5

#: Upper bound of the in-memory event id cache (the graph stays authoritative).
_MAX_CACHED_EVENT_IDS: Final[int] = 20_000

#: Attempts of one WAL append before it is reported as a persistence failure.
_PERSISTENCE_ATTEMPTS: Final[int] = 3

#: Base backoff between two persistence attempts, multiplied by the attempt.
_PERSISTENCE_RETRY_SECONDS: Final[float] = 0.01


@dataclass(frozen=True)
class ExtractionBatch:
    """A unit of background work: evicted turns plus an optional raw payload."""

    universe_id: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    raw_payload: dict[str, Any] | None = None
    enqueued_at: float = field(default_factory=time.perf_counter)


class AsyncExtractionPipeline:
    """Non-blocking background digestion of evicted conversational turns."""

    def __init__(
        self,
        kuzu_engine: GraphStore,
        episodic_wal: EpisodicWAL,
        max_workers: int = DEFAULT_MAX_WORKERS,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        *,
        extractor: TripleExtractor | None = None,
        decay_engine: HebbianDecayEngine | None = None,
        decay_interval_batches: int = DEFAULT_DECAY_INTERVAL,
        reasoning_engine: DeterministicRuleEngine | None = None,
        audit_interval_batches: int = DEFAULT_DECAY_INTERVAL,
        epoch_interval_turns: int = DEFAULT_EPOCH_TURNS,
        vector_index: VectorIndex | None = None,
        embed: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")

        self.kuzu_engine = kuzu_engine
        self.episodic_wal = episodic_wal
        self.max_workers = max_workers
        self.queue_size = queue_size
        self.extractor = extractor if extractor is not None else TripleExtractor()
        self.decay_engine = (
            decay_engine if decay_engine is not None else HebbianDecayEngine(kuzu_engine)
        )
        self.decay_interval_batches = max(1, decay_interval_batches)
        self.reasoning_engine = (
            reasoning_engine
            if reasoning_engine is not None
            else DeterministicRuleEngine()
        )
        self.audit_interval_batches = max(1, audit_interval_batches)
        self.epoch_interval_turns = max(4, epoch_interval_turns)
        self._vector_index = vector_index
        self._embed = embed
        self._epoch_buffers: dict[str, list[dict[str, Any]]] = {}
        self._epoch_entities: dict[str, list[str]] = {}
        self._epoch_lock = threading.Lock()

        self._queue: queue.Queue[ExtractionBatch | None] = queue.Queue(
            maxsize=queue_size
        )
        self._executor: ThreadPoolExecutor | None = None
        self._stop_event = threading.Event()
        self._started = False
        self._metrics_lock = threading.Lock()
        self._turn_index: dict[str, int] = {}
        # Re-entrant: the append path holds it while it allocates an index and
        # writes to the WAL, and ``_next_turn_index`` is called from there.
        self._turn_index_lock = threading.RLock()
        # Dedicated WAL writer: evicted turns are persisted independently from
        # extraction so a dropped or failed batch can never lose a raw turn.
        self._persistence_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = (
            queue.Queue()
        )
        self._persistence_thread: threading.Thread | None = None
        self._persistence_lock = threading.Lock()
        self._persistence_closed = False
        self._persistence_pending = 0
        self._known_concepts: set[str] = set()
        self._known_decisions: set[str] = set()
        self._known_events: set[str] = set()
        self._last_error: str | None = None
        self._in_flight = 0
        self._batches_since_decay = 0
        self._batches_since_audit = 0
        self._metrics: dict[str, int] = {
            "batches_enqueued": 0,
            "audits_executed": 0,
            "inferences_derived": 0,
            "epochs_summarized": 0,
            "batches_processed": 0,
            "batches_failed": 0,
            "batches_retried": 0,
            "batches_dropped": 0,
            "turns_persisted_at_eviction": 0,
            "persistence_failures": 0,
            "persistence_retries": 0,
            "turns_processed": 0,
            "events_ingested": 0,
            "concepts_ingested": 0,
            "decisions_ingested": 0,
            "relations_ingested": 0,
            "decay_cycles": 0,
            "max_turn_latency_ms": 0,
            "max_end_to_end_turn_latency_ms": 0,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the background worker pool (idempotent)."""
        if self._started:
            return
        self._stop_event.clear()
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="synap-extract",
        )
        for _ in range(self.max_workers):
            self._executor.submit(self._worker_loop)
        self._started = True

    def shutdown(self, wait: bool = True) -> None:
        """Stop the background threads; drains both queues when ``wait`` is true."""
        if self._started:
            self._stop_event.set()
            executor = self._executor
            self._executor = None
            self._started = False
            if executor is not None:
                for _ in range(self.max_workers):
                    try:
                        self._queue.put_nowait(None)
                    except queue.Full:  # pragma: no cover - queue is draining
                        pass
                executor.shutdown(wait=wait)
        # The WAL writer is stopped after the extraction pool so every turn
        # handed over before the shutdown is durably persisted before we return.
        self._stop_persistence(wait)

    def __enter__(self) -> "AsyncExtractionPipeline":
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Queueing
    # ------------------------------------------------------------------
    def enqueue_evicted_turns(
        self,
        universe_id: str,
        turns: Sequence[Mapping[str, Any]],
        raw_payload: dict[str, Any] | None = None,
    ) -> None:
        """Hand an evicted batch over to the background workers.

        The raw turns are first handed to the durable WAL writer and only then
        to the bounded extraction queue. This call stays allocation-only: it
        never touches the database and never blocks, so the synchronous
        inference loop stays responsive and a saturated extraction queue can
        drop a batch without losing its turns.
        """
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        batch = ExtractionBatch(
            universe_id=universe_id,
            turns=[dict(turn) for turn in turns],
            raw_payload=dict(raw_payload) if raw_payload is not None else None,
        )
        for turn in batch.turns:
            self._dispatch_persistence(universe_id, turn)
        try:
            self._queue.put_nowait(batch)
        except queue.Full:
            # The queue is saturated: shed the oldest batch so the freshest
            # context is always processed, and account for the loss. The shed
            # batch's turns are already safe in the WAL writer queue.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:  # pragma: no cover - racing consumer
                pass
            self._queue.put_nowait(batch)
            self._increment("batches_dropped")
        self._increment("batches_enqueued")

    def pending_tasks(self) -> int:
        """Number of batches queued plus batches currently being processed."""
        with self._metrics_lock:
            in_flight = self._in_flight
            persistence_pending = self._persistence_pending
        return self._queue.qsize() + in_flight + persistence_pending

    def submit_background(self, job: Callable[[], None]) -> None:
        """Run one maintenance job in the worker pool without blocking.

        The job shares the extraction pool so no second set of threads is
        opened; when the pipeline is stopped the job is dropped.
        """
        executor = self._executor
        if executor is None:
            return
        executor.submit(job)

    def stats(self) -> dict[str, int]:
        """Return a snapshot of the pipeline counters."""
        with self._metrics_lock:
            return dict(self._metrics)

    def last_error(self) -> str | None:
        """Return the last worker error, if any."""
        with self._metrics_lock:
            return self._last_error

    def _reset_known_ids(self) -> None:
        """Drop the id caches after a failure; the graph is authoritative."""
        with self._metrics_lock:
            self._known_concepts.clear()
            self._known_decisions.clear()
            self._known_events.clear()

    # ------------------------------------------------------------------
    # Durable WAL persistence (independent from extraction)
    # ------------------------------------------------------------------
    def _dispatch_persistence(self, universe_id: str, turn: Mapping[str, Any]) -> None:
        """Hand one evicted turn to the dedicated WAL writer (non-blocking)."""
        with self._persistence_lock:
            if self._persistence_closed:
                thread_running = False
            else:
                thread_running = True
                if self._persistence_thread is None:
                    thread = threading.Thread(
                        target=self._persistence_loop,
                        name="synap-wal-writer",
                        daemon=True,
                    )
                    self._persistence_thread = thread
                    thread.start()
        if not thread_running:
            # The pipeline is already shut down: persist inline rather than
            # silently losing a turn that arrives late.
            self._persist_turn_reliably(universe_id, turn)
            return
        with self._metrics_lock:
            self._persistence_pending += 1
        self._persistence_queue.put((universe_id, dict(turn)))

    def _persistence_loop(self) -> None:
        """Drain the persistence queue until the shutdown sentinel arrives."""
        while True:
            item = self._persistence_queue.get()
            try:
                if item is None:
                    return
                universe_id, turn = item
                try:
                    self._persist_turn_reliably(universe_id, turn)
                finally:
                    with self._metrics_lock:
                        self._persistence_pending -= 1
            finally:
                self._persistence_queue.task_done()

    def _stop_persistence(self, wait: bool) -> None:
        """Send the writer sentinel once and optionally join it."""
        with self._persistence_lock:
            if self._persistence_closed:
                return
            self._persistence_closed = True
            thread = self._persistence_thread
        if thread is None:
            return
        self._persistence_queue.put(None)
        if wait:
            thread.join()

    def _persist_turn_reliably(self, universe_id: str, turn: Mapping[str, Any]) -> None:
        """Persist one turn with bounded retries, reporting a final failure."""
        for attempt in range(1, _PERSISTENCE_ATTEMPTS + 1):
            try:
                self._append_turn(universe_id, turn)
                self._increment("turns_persisted_at_eviction")
                return
            except Exception as error:  # noqa: BLE001 - one turn must not kill the writer
                if attempt < _PERSISTENCE_ATTEMPTS:
                    self._increment("persistence_retries")
                    time.sleep(_PERSISTENCE_RETRY_SECONDS * attempt)
                    continue
                with self._metrics_lock:
                    self._last_error = f"{type(error).__name__}: {error}"
                self._increment("persistence_failures")
                logger.warning("could not persist evicted turn to the WAL: %s", error)
                return

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        """Consume batches until the pipeline is shut down."""
        while True:
            try:
                batch = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            if batch is None:
                self._queue.task_done()
                return
            with self._metrics_lock:
                self._in_flight += 1
            try:
                self._process_batch(batch)
                self._increment("batches_processed")
            except Exception as error:
                with self._metrics_lock:
                    self._last_error = f"{type(error).__name__}: {error}"
                # The batch may have been rolled back: the id caches are only a
                # fast path over the graph, so drop them instead of trusting
                # entries the rollback removed.
                self._reset_known_ids()
                # One retry: every step of the batch is idempotent (MERGE for
                # nodes and edges, duplicate-tolerant WAL append).
                try:
                    time.sleep(0.05)
                    self._process_batch(batch)
                    self._increment("batches_retried")
                    self._increment("batches_processed")
                except Exception as retry_error:
                    with self._metrics_lock:
                        self._last_error = (
                            f"{type(retry_error).__name__}: {retry_error}"
                        )
                    self._reset_known_ids()
                    self._increment("batches_failed")
            finally:
                with self._metrics_lock:
                    self._in_flight -= 1
                self._queue.task_done()

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------
    def _process_batch(self, batch: ExtractionBatch) -> None:
        started = time.perf_counter()
        turns = batch.turns
        universe_id = batch.universe_id

        # 1-3. One unit of work over the three stores: the WAL is the durable
        # intent log, the graph writes commit atomically and the vector index
        # is applied after the commit because it is a derived index.
        with MemoryUnitOfWork(
            self.kuzu_engine, self.episodic_wal, self._vector_index
        ) as unit:
            # 1. Lossless episodic log.
            event_rows = self._persist_events(universe_id, turns)

            # 2. Relational extraction (LLM CPU worker when reachable, heuristic fallback).
            payload = batch.raw_payload
            if payload is None:
                text = "\n".join(str(turn.get("content", "")) for turn in turns)
                payload = self.extractor.extract(text, universe_id)
            validated = self.extractor.parse_and_validate(payload)

            # 3. Graph ingestion.
            ingested = self._ingest(universe_id, validated, event_rows, unit)
            unit.commit()

        # 4. Periodic synaptic decay.
        with self._metrics_lock:
            self._batches_since_decay += 1
            due = self._batches_since_decay >= self.decay_interval_batches
            if due:
                self._batches_since_decay = 0
        if due:
            self.decay_engine.decay_cycle(universe_id, int(time.time() * 1000))
            self._increment("decay_cycles")

        # 5. Deterministic symbolic invariant audit (zero token cost, <1ms).
        with self._metrics_lock:
            self._batches_since_audit += 1
            audit_due = self._batches_since_audit >= self.audit_interval_batches
            if audit_due:
                self._batches_since_audit = 0
        if audit_due:
            inferences = self.reasoning_engine.apply_to_kuzu(
                self.kuzu_engine, universe_id=universe_id
            )
            with self._metrics_lock:
                self._metrics["audits_executed"] += 1
                self._metrics["inferences_derived"] += len(inferences)

        # 6. Hierarchical epoch summary roll-up (Level-1 blocks -> Level-2 chapters).
        self._maybe_rollup_epoch(universe_id, event_rows, turns, validated)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        end_to_end_ms = (time.perf_counter() - batch.enqueued_at) * 1000.0
        turn_count = max(1, len(turns))
        with self._metrics_lock:
            self._metrics["turns_processed"] += len(turns)
            self._metrics["events_ingested"] += ingested["events"]
            self._metrics["concepts_ingested"] += ingested["concepts"]
            self._metrics["decisions_ingested"] += ingested["decisions"]
            self._metrics["relations_ingested"] += ingested["relations"]
            per_turn_ms = int(elapsed_ms / turn_count)
            if per_turn_ms > self._metrics["max_turn_latency_ms"]:
                self._metrics["max_turn_latency_ms"] = per_turn_ms
            end_to_end_turn_ms = int(end_to_end_ms / turn_count)
            if end_to_end_turn_ms > self._metrics["max_end_to_end_turn_latency_ms"]:
                self._metrics["max_end_to_end_turn_latency_ms"] = end_to_end_turn_ms

    def _persist_events(
        self,
        universe_id: str,
        turns: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Durably log the raw turns and register episodic event nodes.

        The WAL append is idempotent by event id and reuses the ``turn_index``
        of a row that already exists, so the ``raw_ref`` of the graph node
        always points at a real WAL row: the turn may have been persisted when
        it was evicted, or by a previous attempt of this batch.
        """
        rows = [self._append_turn(universe_id, turn) for turn in turns]
        if rows:
            self.kuzu_engine.upsert_episodic_events_bulk(rows)
            # Scope the events to their universe so that the isolation query
            # of the multiverse architecture doc returns them exclusively.
            self.kuzu_engine.link_universe_contains_bulk(
                universe_id, "EpisodicEvent", [str(row["id"]) for row in rows]
            )
        return rows

    def _append_turn(
        self, universe_id: str, turn: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Append one turn to the WAL exactly once and return its graph row.

        The turn index is allocated through the existing monotonic counter;
        when the event id is already logged, the stored row (and its index) is
        reused instead of allocating a new one.
        """
        content = str(turn.get("content", ""))
        role = str(turn.get("role", "USER"))
        turn_id = turn.get("id")
        with self._turn_index_lock:
            if turn_id is not None:
                event_id = f"{universe_id}:{turn_id}"
                existing = self.episodic_wal.fetch_event(event_id)
                if existing is not None:
                    return self._event_row(
                        event_id,
                        universe_id,
                        int(existing["turn_index"]),
                        str(existing["role"]),
                        hashlib.sha256(
                            str(existing["content"]).encode("utf-8")
                        ).hexdigest(),
                    )
            turn_index = self._next_turn_index(universe_id)
            event_id = f"{universe_id}:{turn.get('id', turn_index)}"
            try:
                content_hash = self.episodic_wal.append_event(
                    event_id, universe_id, turn_index, role, content
                )
            except duckdb.ConstraintException:
                # Another writer logged the turn first: reuse its row.
                stored = self.episodic_wal.fetch_event(event_id)
                self._release_turn_index(universe_id, turn_index)
                if stored is None:
                    raise
                return self._event_row(
                    event_id,
                    universe_id,
                    int(stored["turn_index"]),
                    str(stored["role"]),
                    hashlib.sha256(str(stored["content"]).encode("utf-8")).hexdigest(),
                )
            except Exception:
                # The index was never written: give it back so the next turn
                # cannot leave a hole that a restart would mistake for a free
                # slot (the turn_index is not a unique column).
                self._release_turn_index(universe_id, turn_index)
                raise
        return self._event_row(
            event_id, universe_id, turn_index, role, content_hash
        )

    @staticmethod
    def _event_row(
        event_id: str,
        universe_id: str,
        turn_index: int,
        role: str,
        content_hash: str,
    ) -> dict[str, Any]:
        return {
            "id": event_id,
            "universe_id": universe_id,
            "turn_index": turn_index,
            "role": role,
            "content_hash": content_hash,
            "raw_ref": f"wal://{universe_id}/{turn_index}",
        }

    def _release_turn_index(self, universe_id: str, turn_index: int) -> None:
        """Undo the last allocation when its WAL insert did not happen."""
        with self._turn_index_lock:
            if self._turn_index.get(universe_id) == turn_index + 1:
                self._turn_index[universe_id] = turn_index

    def _next_turn_index(self, universe_id: str) -> int:
        """Return the next monotonic turn index of a universe."""
        with self._turn_index_lock:
            index = self._turn_index.get(universe_id)
            if index is None:
                index = self.episodic_wal.count_events(universe_id)
            self._turn_index[universe_id] = index + 1
            return index

    def _ingest(
        self,
        universe_id: str,
        validated: Mapping[str, Any],
        event_rows: Sequence[Mapping[str, Any]],
        unit: MemoryUnitOfWork,
    ) -> dict[str, int]:
        """Commit concepts, decisions and relations to the graph."""
        concepts = list(validated.get("concepts", []))
        decisions = list(validated.get("decisions", []))
        relations = list(validated.get("relations", []))

        if concepts:
            self.kuzu_engine.upsert_concepts_bulk(concepts)
            self.kuzu_engine.link_universe_contains_bulk(
                universe_id, "Concept", [str(concept["id"]) for concept in concepts]
            )
            with self._metrics_lock:
                self._known_concepts.update(str(concept["id"]) for concept in concepts)
            if self._vector_index is not None and self._embed is not None:
                for concept in concepts:
                    try:
                        vector = self._embed(
                            f"{concept['name']} {concept['domain']}"
                        )
                    except Exception as exc:
                        logger.warning(
                            "could not embed concept %s: %s", concept["id"], exc
                        )
                        continue
                    unit.stage_vector(str(concept["id"]), vector)

        for decision in decisions:
            decision_id = str(decision["id"])
            self.kuzu_engine.upsert_decision(
                decision_id,
                universe_id,
                str(decision["summary"]),
                str(decision["rationale"]),
                str(decision["state"]),
                0.5,
            )
        if decisions:
            self.kuzu_engine.link_universe_contains_bulk(
                universe_id, "Decision", [str(decision["id"]) for decision in decisions]
            )
            with self._metrics_lock:
                self._known_decisions.update(str(decision["id"]) for decision in decisions)

        endpoint_ids = {str(relation["source_id"]) for relation in relations}
        endpoint_ids.update(str(relation["target_id"]) for relation in relations)
        known_concepts, known_decisions, event_ids = self._resolve_endpoints(endpoint_ids)
        with self._metrics_lock:
            event_ids.update(str(row["id"]) for row in event_rows)
            self._known_events.update(str(row["id"]) for row in event_rows)
            if len(self._known_events) > _MAX_CACHED_EVENT_IDS:
                # The cache is only a fast path; the graph remains the source
                # of truth, so dropping it is safe.
                self._known_events.clear()

        correlations: list[dict[str, Any]] = []
        activations = 0
        results = 0
        for relation in relations:
            source_id = str(relation["source_id"])
            target_id = str(relation["target_id"])
            relation_type = str(relation["relation_type"])
            weight = float(relation["weight"])
            if relation_type == "CORRELATES_WITH":
                if source_id in known_concepts and target_id in known_concepts:
                    correlations.append(
                        {
                            "source_id": source_id,
                            "target_id": target_id,
                            "weight": weight,
                        }
                    )
            elif relation_type == "ACTIVATES":
                if source_id in event_ids and target_id in known_concepts:
                    self.kuzu_engine.link_activates(
                        "EpisodicEvent", source_id, target_id, weight
                    )
                    activations += 1
                elif source_id in known_decisions and target_id in known_concepts:
                    self.kuzu_engine.link_activates(
                        "Decision", source_id, target_id, weight
                    )
                    activations += 1
            elif relation_type == "RESULTED_IN":
                if source_id not in known_decisions:
                    continue
                outcome = str(relation.get("outcome_status", "SUCCESS"))
                if target_id in event_ids:
                    self.kuzu_engine.link_resulted_in(
                        source_id, "EpisodicEvent", target_id, weight, outcome
                    )
                    results += 1
                elif target_id in known_decisions:
                    self.kuzu_engine.link_resulted_in(
                        source_id, "Decision", target_id, weight, outcome
                    )
                    results += 1

        if correlations:
            self.kuzu_engine.link_concepts_bulk(correlations)

        return {
            "events": len(event_rows),
            "concepts": len(concepts),
            "decisions": len(decisions),
            "relations": len(correlations) + activations + results,
        }

    def _resolve_endpoints(
        self,
        endpoint_ids: set[str],
    ) -> tuple[set[str], set[str], set[str]]:
        """Resolve relation endpoints to concepts, decisions and events.

        The pipeline caches the ids it has written, so the graph is only
        queried for endpoints it has not seen yet.
        """
        with self._metrics_lock:
            known_concepts = set(self._known_concepts)
            known_decisions = set(self._known_decisions)
            known_events = set(self._known_events)
        if not endpoint_ids:
            return known_concepts, known_decisions, known_events

        unknown = sorted(
            endpoint_ids - known_concepts - known_decisions - known_events
        )
        if unknown:
            found_concepts = set(self.kuzu_engine.fetch_ids("Concept", unknown))
            found_decisions = set(self.kuzu_engine.fetch_ids("Decision", unknown))
            found_events = set(self.kuzu_engine.fetch_ids("EpisodicEvent", unknown))
            with self._metrics_lock:
                self._known_concepts.update(found_concepts)
                self._known_decisions.update(found_decisions)
                self._known_events.update(found_events)
            known_concepts.update(found_concepts)
            known_decisions.update(found_decisions)
            known_events.update(found_events)
        return known_concepts, known_decisions, known_events

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------
    def _increment(self, key: str, amount: int = 1) -> None:
        with self._metrics_lock:
            self._metrics[key] = self._metrics.get(key, 0) + amount

    def _maybe_rollup_epoch(
        self,
        universe_id: str,
        event_rows: Sequence[Mapping[str, Any]],
        turns: Sequence[Mapping[str, Any]],
        validated: Mapping[str, Any],
    ) -> None:
        """Roll up evicted turns into deterministic Level-1 and Level-2 epoch summaries."""
        if not event_rows:
            return
        concepts = [str(c.get("name", "")) for c in validated.get("concepts", []) if c.get("name")]
        decisions = [str(d.get("summary", "")) for d in validated.get("decisions", []) if d.get("summary")]
        new_items: list[dict[str, Any]] = []
        for row, turn in zip(event_rows, turns):
            new_items.append(
                {
                    "turn_index": int(row["turn_index"]),
                    "role": str(turn.get("role", "USER")).upper(),
                    "content": str(turn.get("content", "")).strip(),
                }
            )
        block_to_flush: list[dict[str, Any]] | None = None
        entities_to_flush: list[str] = []
        with self._epoch_lock:
            buf = self._epoch_buffers.setdefault(universe_id, [])
            ent = self._epoch_entities.setdefault(universe_id, [])
            buf.extend(new_items)
            ent.extend(concepts)
            ent.extend(decisions)
            if len(buf) >= self.epoch_interval_turns:
                block_to_flush = buf[: self.epoch_interval_turns]
                self._epoch_buffers[universe_id] = buf[self.epoch_interval_turns :]
                entities_to_flush = list(dict.fromkeys(ent))[:12]
                self._epoch_entities[universe_id] = []

        if not block_to_flush:
            return

        start_t = int(block_to_flush[0]["turn_index"])
        end_t = int(block_to_flush[-1]["turn_index"])
        user_highlights: list[str] = []
        for item in block_to_flush:
            if item["role"] == "USER" and item["content"]:
                first_line = item["content"].splitlines()[0].strip()
                if first_line and first_line not in user_highlights:
                    user_highlights.append(first_line[:110])
            if len(user_highlights) >= 3:
                break
        summary_parts: list[str] = []
        if entities_to_flush:
            summary_parts.append(f"Topics/Decisions: {'; '.join(entities_to_flush[:8])}")
        if user_highlights:
            summary_parts.append(f"Highlights: {' | '.join(user_highlights)}")
        summary_text = " — ".join(summary_parts) or f"Turns {start_t}-{end_t} archived."
        epoch_id = f"{universe_id}:L1:{start_t}-{end_t}"
        self.episodic_wal.append_epoch_summary(
            epoch_id, universe_id, 1, start_t, end_t, summary_text, entities_to_flush
        )
        self._increment("epochs_summarized")

        # Level-2 Macro Chapter rollup every DEFAULT_CHAPTER_EPOCHS Level-1 epochs
        l1_count = self.episodic_wal.count_epoch_summaries(universe_id, level=1)
        if l1_count > 0 and l1_count % DEFAULT_CHAPTER_EPOCHS == 0:
            recent_l1 = self.episodic_wal.fetch_epoch_summaries(
                universe_id, level=1, limit=DEFAULT_CHAPTER_EPOCHS
            )
            if recent_l1:
                ch_start = int(recent_l1[0]["start_turn"])
                ch_end = int(recent_l1[-1]["end_turn"])
                ch_entities: list[str] = []
                ch_snippets: list[str] = []
                for ep in recent_l1:
                    for e in str(ep.get("key_entities", "")).split(","):
                        clean_e = e.strip()
                        if clean_e and clean_e not in ch_entities:
                            ch_entities.append(clean_e)
                    ch_snippets.append(f"[{ep['start_turn']}-{ep['end_turn']}] {str(ep['summary'])[:140]}")
                ch_text = " || ".join(ch_snippets)
                ch_id = f"{universe_id}:L2:{ch_start}-{ch_end}"
                self.episodic_wal.append_epoch_summary(
                    ch_id, universe_id, 2, ch_start, ch_end, ch_text, ch_entities[:15]
                )
                self._increment("epochs_summarized")
