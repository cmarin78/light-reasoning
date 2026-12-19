"""Dispatch primitives: worker slots, schedulable tasks and the dispatcher."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Final

#: A queued task waits for a physical slot; a chapter can take minutes, so the
#: wait is long enough that the pool never shrinks below its real concurrency.
DISPATCH_ACQUIRE_TIMEOUT_SEC: Final[float] = 900.0


@dataclass
class DispatchSlot:
    """A physical worker slot with its relative throughput weight."""

    slot_id: int
    name: str
    endpoint_url: str
    weight: float = 1.0
    is_gpu: bool = False
    busy: bool = False
    tasks_done: int = 0
    deficit: float = 0.0
    speed_tok_s: float = 0.0


@dataclass(frozen=True)
class RoutingDecision:
    """One per-turn dispatch decision of the hybrid pool."""

    turn: int
    slot_id: int
    slot_name: str
    endpoint_url: str
    is_gpu: bool
    weight: float


class RoutingLedger:
    """Bounded, thread-safe record of the dispatch decisions.

    A goal runs in its own thread, so the gateway status endpoint can only
    expose how turns were routed through a shared ledger.
    """

    def __init__(self, capacity: int = 32) -> None:
        self._lock = threading.Lock()
        self._capacity = max(1, capacity)
        self._decisions: list[RoutingDecision] = []

    def record(self, decision: RoutingDecision) -> None:
        """Append one decision, dropping the oldest beyond the capacity."""
        with self._lock:
            self._decisions.append(decision)
            del self._decisions[: -self._capacity]

    def last(self) -> RoutingDecision | None:
        """Return the most recent decision, if any."""
        with self._lock:
            return self._decisions[-1] if self._decisions else None

    def recent(self, limit: int = 5) -> list[RoutingDecision]:
        """Return the last ``limit`` decisions, oldest first."""
        with self._lock:
            return self._decisions[-max(1, limit) :]

    def clear(self) -> None:
        """Forget every recorded decision."""
        with self._lock:
            self._decisions.clear()


#: Process-wide ledger read by the gateway status endpoint.
ROUTING_LEDGER: Final[RoutingLedger] = RoutingLedger()


class ThroughputDispatcher:
    """Weighted dispatcher for the hybrid GPU/CPU pool.

    Tasks wait in a single pending queue and every free slot competes for the
    next one through a weighted fair-queueing virtual clock: finishing a task
    advances the slot's virtual time by ``1 / weight``. A slot three times
    faster therefore absorbs three times as many tasks, while the slower slots
    keep a fair share and never starve.

    A slot that frees up while tasks are pending takes one immediately, so the
    GPU master never idles with work waiting.
    """

    def __init__(
        self,
        slots: list[DispatchSlot],
        ledger: RoutingLedger | None = None,
    ) -> None:
        self._slots: dict[int, DispatchSlot] = {slot.slot_id: slot for slot in slots}
        self._pending: list[GoalTask] = []
        self._inflight = 0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._gpu_tasks = 0
        self._cpu_tasks = 0
        self._ledger = ledger if ledger is not None else ROUTING_LEDGER
        self._turn = 0

    @property
    def slots(self) -> list[DispatchSlot]:
        """Return the known slots."""
        return list(self._slots.values())

    @property
    def gpu_tasks_absorbed(self) -> int:
        """Number of tasks dispatched to the GPU master."""
        return self._gpu_tasks

    @property
    def cpu_tasks_absorbed(self) -> int:
        """Number of tasks dispatched to the CPU pool."""
        return self._cpu_tasks

    @property
    def pending(self) -> int:
        """Number of tasks waiting for a slot."""
        return len(self._pending)

    def submit(self, task: GoalTask) -> None:
        """Enqueue a task for dispatch."""
        with self._cv:
            self._pending.append(task)
            self._cv.notify_all()

    def acquire(
        self, timeout: float = DISPATCH_ACQUIRE_TIMEOUT_SEC
    ) -> tuple[GoalTask, DispatchSlot] | None:
        """Take the next task and the slot that should run it.

        Blocks until a slot frees up, or returns ``None`` when the queue is
        drained and nothing is in flight. A chapter can take minutes, so the
        wait is not bounded by a short deadline: returning early would shrink
        the pool below the number of physical slots.
        """
        deadline = time.monotonic() + max(timeout, 1.0)
        with self._cv:
            while True:
                free = [slot for slot in self._slots.values() if not slot.busy]
                if self._pending and free:
                    slot = min(free, key=lambda item: (item.deficit, item.slot_id))
                    task = self._pending.pop(0)
                    slot.busy = True
                    slot.deficit += 1.0 / max(slot.weight, 0.01)
                    slot.tasks_done += 1
                    self._inflight += 1
                    if slot.is_gpu:
                        self._gpu_tasks += 1
                    else:
                        self._cpu_tasks += 1
                    self._turn += 1
                    self._ledger.record(
                        RoutingDecision(
                            turn=self._turn,
                            slot_id=slot.slot_id,
                            slot_name=slot.name,
                            endpoint_url=slot.endpoint_url,
                            is_gpu=slot.is_gpu,
                            weight=slot.weight,
                        )
                    )
                    return task, slot
                if not self._pending and self._inflight == 0:
                    return None
                if time.monotonic() > deadline:
                    # Safety net only: the queue is empty and nothing is running.
                    return None
                self._cv.wait(0.25)

    def release(self, slot_id: int) -> None:
        """Return a slot to the pool and wake the waiting runners."""
        with self._cv:
            slot = self._slots.get(slot_id)
            if slot is not None:
                slot.busy = False
            self._inflight = max(0, self._inflight - 1)
            self._cv.notify_all()

    def effective_speedup(self) -> float:
        """Return the cluster throughput ratio against the fastest single slot.

        The value is the aggregate throughput of every busy slot divided by the
        throughput of the fastest slot: 1.0 means the cluster is no faster than
        one worker, 2.0 means it is twice as fast.
        """
        speeds = [slot.speed_tok_s for slot in self._slots.values() if slot.speed_tok_s > 0]
        if not speeds:
            return 1.0
        return round(sum(speeds) / max(speeds), 2)

@dataclass
class WorkerSlotState:
    """Real-time telemetry and state of a worker in the execution pool."""

    slot_id: int
    name: str  # e.g. 'CPU Slot 1 (:8082)' or 'GPU Master (:8081)'
    state: str = "idle"  # idle, working, completed, error, standby, supervising
    current_task: str = "[Waiting]"
    tokens_processed: int = 0
    speed_tok_s: float = 0.0

@dataclass
class GoalTask:
    """A discrete unit of work within an autonomous goal."""

    task_id: str
    title: str
    filename: str
    prompt: str
    path: str
    min_words: int = 1000
    status: str = "pending"  # pending, running, completed, failed
    words_written: int = 0
    bytes_written: int = 0
    error: str | None = None
    latency_ms: float = 0.0
    assigned_worker: str = ""
    activity: str = "pending"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_sec: float = 0.0
