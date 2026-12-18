"""Synap Autonomous Goal Orchestrator.

Decomposes complex, long-running objectives into structured task plans,
dispatches execution across the CPU worker pool (:8082, 4 concurrent slots)
or GPU master (:8081), and enforces deterministic filesystem assertions
(word count, non-empty files, mathematical/structural validity).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Final, Sequence

from .adversarial_critic import AdversarialCritic
from .mcts_planner import MCTSPlanner
import urllib.request

logger = logging.getLogger("synap.reasoning.goal_orchestrator")

DEFAULT_MASTER_URL: Final[str] = "http://127.0.0.1:8081"
DEFAULT_WORKER_URL: Final[str] = "http://127.0.0.1:8082"
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"

#: Observed throughput of the GPU master (14B) in tokens per second.
DEFAULT_GPU_SPEED: Final[float] = 38.0

#: Observed throughput of a single CPU worker slot (3B) in tokens per second.
DEFAULT_CPU_SPEED: Final[float] = 10.0

#: Budget of the adversarial critic over a goal plan. A goal is a batch job
#: (not an interactive stream), so the review can afford the latency of the
#: CPU worker: the verdict arrives before a single chapter is dispatched.
DEFAULT_GOAL_CRITIC_TIMEOUT_SEC: Final[float] = 15.0

#: Minimum wall-clock budget of a planning call against the GPU master.
MIN_PLANNING_TIMEOUT_SEC: Final[float] = 45.0

#: Default wall-clock budget of a planning call against the GPU master.
DEFAULT_PLANNING_TIMEOUT_SEC: Final[float] = 120.0


#: System block shared by every task of a plan, on every backend. It is the
#: first thing llama-server sees, so keeping it stable is what makes the
#: prefix cache hit.
SHARED_SYSTEM_PROMPT: Final[str] = (
    "Eres un autor académico senior. Tu labor es redactar material educativo y "
    "técnico exhaustivo de la más alta calidad, con ejemplos y ejercicios "
    "resueltos paso a paso. Entrega directamente el texto en formato Markdown."
)


def probe_prefix_cache(base_urls: Sequence[str], timeout: float = 5.0) -> float:
    """Return the prefix-cache hit rate of the given llama-server endpoints.

    The rate is ``cached / (cached + freshly processed)`` prompt tokens, read
    from the Prometheus counters each server exposes. The timeout bounds a
    status probe: telemetry must never block a request.
    """
    cached_total = 0.0
    processed_total = 0.0
    for base_url in base_urls:
        try:
            request = urllib.request.Request(f"{base_url.rstrip('/')}/metrics")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - telemetry must never break a run
            logger.debug("prefix cache probe failed for %s: %s", base_url, exc)
            continue
        for line in body.splitlines():
            if line.startswith("llamacpp:prompt_tokens_cached_total "):
                cached_total += _metric_value(line)
            elif line.startswith("llamacpp:prompt_tokens_total "):
                processed_total += _metric_value(line)
    denominator = cached_total + processed_total
    if denominator <= 0:
        return 0.0
    return round(cached_total / denominator, 4)


def _metric_value(line: str) -> float:
    """Return the numeric value of a Prometheus counter line."""
    parts = line.rsplit(" ", 1)
    if len(parts) != 2:
        return 0.0
    try:
        return float(parts[1])
    except ValueError:
        return 0.0


def routing_status(
    master_url: str = DEFAULT_MASTER_URL,
    worker_url: str = DEFAULT_WORKER_URL,
    *,
    max_workers: int = 4,
    gpu_speed: float = DEFAULT_GPU_SPEED,
    cpu_speed: float = DEFAULT_CPU_SPEED,
    prefix_cache_probe: Callable[[], float] | None = None,
    ledger: RoutingLedger | None = None,
) -> dict[str, Any]:
    """Describe how a turn is routed between the GPU master and the CPU pool.

    The dispatch is weighted fair queueing: the GPU master and every CPU slot
    carry a weight proportional to their observed throughput. The prefix-cache
    probe is injected so a status endpoint can bound its timeout and a test can
    avoid the network.
    """
    slots = max(1, int(max_workers))
    total_weight = float(gpu_speed) + float(cpu_speed) * slots
    probe = prefix_cache_probe or (
        lambda: probe_prefix_cache((master_url, worker_url))
    )
    decisions = (ledger if ledger is not None else ROUTING_LEDGER).recent(5)
    return {
        "policy": "weighted-fair-queueing",
        "gpu_master": {
            "endpoint": master_url,
            "weight": float(gpu_speed),
            "share": round(float(gpu_speed) / total_weight, 4) if total_weight else 0.0,
        },
        "cpu_pool": {
            "endpoint": worker_url,
            "slots": slots,
            "weight": float(cpu_speed),
            "share": (
                round(float(cpu_speed) * slots / total_weight, 4)
                if total_weight
                else 0.0
            ),
        },
        "prefix_cache_hit_rate": round(float(probe()), 4),
        "recent_decisions": [
            {
                "turn": decision.turn,
                "slot": decision.slot_name,
                "endpoint": decision.endpoint_url,
                "is_gpu": decision.is_gpu,
                "weight": decision.weight,
            }
            for decision in decisions
        ],
    }








from reasoning.goal.dispatch import (
    DispatchSlot as DispatchSlot,
    GoalTask as GoalTask,
    ROUTING_LEDGER as ROUTING_LEDGER,
    RoutingLedger as RoutingLedger,
    ThroughputDispatcher as ThroughputDispatcher,
    WorkerSlotState as WorkerSlotState,
)
from reasoning.goal.models import (
    DEFAULT_DOMAIN_PROFILE_KEY as DEFAULT_DOMAIN_PROFILE_KEY,
    DOMAIN_PROFILES as DOMAIN_PROFILES,
    WORDS_PER_PAGE as WORDS_PER_PAGE,
    DomainProfile as DomainProfile,
    GoalExecutionResult as GoalExecutionResult,
    GoalPlan as GoalPlan,
    GoalProgressSnapshot as GoalProgressSnapshot,
    GoalVerificationReport as GoalVerificationReport,
    profile_for as profile_for,
)
from reasoning.goal.planning import (
    DELIVERY_CONTRACT as DELIVERY_CONTRACT,
    GENERIC_TOPIC_WORDS as GENERIC_TOPIC_WORDS,
    META_PLACEHOLDER_TOPICS as META_PLACEHOLDER_TOPICS,
    MIN_OBJECTIVE_TOKENS_FOR_CROSSCHECK as MIN_OBJECTIVE_TOKENS_FOR_CROSSCHECK,
    TOPIC_STOPWORDS as TOPIC_STOPWORDS,
    GoalCriticRejection as GoalCriticRejection,
    PlanningMixin as PlanningMixin,
    SemanticSanityError as SemanticSanityError,
    _any_marker as _any_marker,
    _semantic_tokens as _semantic_tokens,
    detect_domain_profile as detect_domain_profile,
)
from reasoning.goal.verification import (
    VerificationMixin as VerificationMixin,
)


class GoalOrchestrator(PlanningMixin, VerificationMixin):
    """Autonomous goal engine for Synap."""

    def __init__(
        self,
        master_url: str = DEFAULT_MASTER_URL,
        worker_url: str = DEFAULT_WORKER_URL,
        gateway_url: str = DEFAULT_GATEWAY_URL,
        max_workers: int = 4,
        gpu_speed: float = DEFAULT_GPU_SPEED,
        cpu_speed: float = DEFAULT_CPU_SPEED,
        planning_timeout_sec: float = DEFAULT_PLANNING_TIMEOUT_SEC,
        critic_timeout_sec: float = DEFAULT_GOAL_CRITIC_TIMEOUT_SEC,
        mcts_planner: MCTSPlanner | None = None,
    ) -> None:
        self.master_url = master_url.rstrip("/")
        self.worker_url = worker_url.rstrip("/")
        self.gateway_url = gateway_url.rstrip("/")
        self.max_workers = max_workers
        # Relative throughput of the two backends, used by the weighted
        # dispatcher: the GPU master is roughly three times faster than one
        # CPU slot, so it must absorb proportionally more chapters.
        self.gpu_speed = max(0.01, float(gpu_speed))
        self.cpu_speed = max(0.01, float(cpu_speed))
        # A planning call reasons over the whole objective: it needs a
        # generous budget, never a short one that silently falls back.
        self.planning_timeout_sec = max(
            MIN_PLANNING_TIMEOUT_SEC, float(planning_timeout_sec)
        )
        # Adversarial critic: reviews the plan on the CPU pool before any
        # chapter is dispatched. The budget is wider than the live-stream one
        # because a goal is a batch job, not an interactive stream.
        self.critic = AdversarialCritic(
            worker_url=self.worker_url, timeout_sec=critic_timeout_sec
        )
        # Branching planner: when a chapter fails on every endpoint, the
        # orchestrator explores alternative approaches instead of giving the
        # chapter up. It needs a session (it forks universes), so it is
        # optional: without it the goal keeps its linear behaviour.
        self.mcts_planner = mcts_planner

    def execute_task(
        self,
        task: GoalTask,
        plan: GoalPlan,
        endpoint_url: str | None = None,
    ) -> bool:
        """Execute a single task by invoking inference and writing to disk."""
        target_url = endpoint_url or self.worker_url
        task.status = "running"
        start_time = time.perf_counter()

        # Prepare messages. The system block is byte-identical for every task
        # and for both backends, so the first tokens of the prompt are served
        # from the llama-server prefix cache.
        messages = [
            {
                "role": "system",
                "content": SHARED_SYSTEM_PROMPT,
            },
            {"role": "user", "content": task.prompt},
        ]

        is_gpu = (target_url == self.master_url)
        model_name = (
            "Qwen2.5-14B-Instruct-Q4_K_M" if is_gpu else "qwen2.5-3b-instruct-q8_0"
        )

        max_tokens = 8192 if is_gpu else 7168
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "stream": False,
        }

        # Try designated worker pool first, fallback to opposite endpoint if needed
        urls_to_try = [target_url]
        fallback_url = (
            self.worker_url if target_url == self.master_url else self.master_url
        )
        urls_to_try.append(fallback_url)

        content = ""
        last_error = ""

        for base_url in urls_to_try:
            try:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    choices = resp_data.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = str(msg.get("content") or "").strip()
                        usage = resp_data.get("usage") or {}
                        task.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        task.completion_tokens = int(usage.get("completion_tokens") or 0)
                        task.total_tokens = int(
                            usage.get("total_tokens")
                            or (task.prompt_tokens + task.completion_tokens)
                        )
                        if content:
                            break
            except Exception as exc:  # noqa: BLE001
                last_error = f"{base_url}: {exc}"
                continue

        if not content:
            # The linear path is exhausted: every endpoint failed. The planner
            # explores alternative approaches for this chapter instead of
            # giving it up.
            recovered = self._explore_alternative(task, plan)
            if recovered:
                content = recovered
            else:
                task.status = "failed"
                task.error = (
                    f"Inference failed on all endpoints. Last error: {last_error}"
                )
                task.latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                return False

        if task.completion_tokens == 0 and content:
            task.completion_tokens = max(1, int(len(content.split()) * 1.33))
            task.total_tokens = task.prompt_tokens + task.completion_tokens

        latency_sec = time.perf_counter() - start_time
        task.latency_ms = round(latency_sec * 1000.0, 2)
        if latency_sec > 0 and task.completion_tokens > 0:
            task.tokens_per_sec = round(task.completion_tokens / latency_sec, 1)

        # Write directly to disk (never pre-touch empty files)
        try:
            file_path = Path(task.path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            clean_content = self._sanitize_markdown_output(content)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(clean_content)

            words = len(clean_content.split())
            bytes_len = len(clean_content.encode("utf-8"))

            task.status = "completed"
            task.words_written = words
            task.bytes_written = bytes_len
            task.error = None
            return True
        except Exception as exc:  # noqa: BLE001
            task.status = "failed"
            task.error = f"File write error: {exc}"
            return False

    def _explore_alternative(self, task: GoalTask, plan: GoalPlan) -> str:
        """Explore alternative approaches for a chapter that failed everywhere.

        The planner forks the universe into parallel branches, evaluates them
        and returns the answer of the winning branch. An empty string means
        that no branch produced a usable answer.
        """
        if self.mcts_planner is None:
            return ""
        problem = (
            f"Capitulo fallido: {task.title}\n"
            f"Objetivo del trabajo: {plan.objective}\n"
            f"Directorio de destino: {plan.target_dir}"
        )
        context = task.prompt[:2000]
        try:
            outcome = self.mcts_planner.explore_sync(
                problem, context, trigger="task-failure"
            )
        except RuntimeError as exc:
            # The orchestrator runs the slots on threads, so the synchronous
            # bridge is available; an event loop here means the caller must
            # await the planner itself.
            logger.warning("the branching exploration could not run: %s", exc)
            return ""
        if not outcome.ok:
            logger.info(
                "no branch produced a usable answer for %s", task.filename
            )
            return ""
        logger.info(
            "branching exploration recovered %s (score %.3f)",
            task.filename,
            outcome.winner.score if outcome.winner is not None else 0.0,
        )
        return outcome.answer

    def audit_and_refine_directive(
        self,
        task: GoalTask,
        plan: GoalPlan,
        current_content: str,
    ) -> str:
        """GPU Master audits the current chapter draft and formulates refined directives."""
        words = len(current_content.split())
        deficit = max(0, task.min_words - words)

        audit_payload = {
            "model": "Qwen2.5-14B-Instruct-Q4_K_M",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Eres el Auditor y Revisor Académico Principal. Analiza el borrador del capítulo "
                        "y genera directivas concretas de profundización matemática, demostraciones y ejercicios "
                        "para que los redactores lo amplíen hasta cumplir con el rigor y extensión requeridos."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Capítulo: '{task.title}' de la obra sobre {plan.topic}.\n"
                        f"Palabras actuales: {words}. Meta requerida: {task.min_words} palabras (déficit: {deficit} palabras).\n\n"
                        f"Borrador actual:\n```markdown\n{current_content[:1500]}...\n```\n\n"
                        f"Genera directivas de refinamiento pedagógico y matemático concretas para este capítulo."
                    ),
                },
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
            "stream": False,
        }

        refined_directive = ""
        try:
            req = urllib.request.Request(
                f"{self.master_url}/v1/chat/completions",
                data=json.dumps(audit_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                choices = resp_data.get("choices") or []
                if choices:
                    refined_directive = str(choices[0].get("message", {}).get("content") or "").strip()
        except Exception:  # noqa: BLE001
            pass

        if not refined_directive:
            refined_directive = (
                f"- Ampliar las demostraciones formales de los teoremas centrales con notación rigurosa en LaTeX.\n"
                f"- Añadir al menos 4 ejercicios prácticos y teóricos resueltos de forma exhaustiva paso a paso.\n"
                f"- Incorporar análisis asintótico, interpretaciones geométricas y aplicaciones computacionales en ingeniería."
            )

        worker_prompt = (
            f"Eres un autor académico senior especializado en {plan.topic}.\n"
            f"Capítulo: {task.title}.\n"
            f"El capítulo cuenta actualmente con una base inicial de {words} palabras. "
            f"Debes redactar una sección de ampliación profunda para alcanzar al menos {task.min_words} palabras en total.\n\n"
            f"DIRECTIVAS DEL AUDITOR PRINCIPAL (GPU MASTER):\n"
            f"{refined_directive}\n\n"
            f"MISIÓN:\n"
            f"Redacta el contenido de la sección avanzada con definiciones formales, demostraciones completas "
            f"y ejercicios resueltos paso a paso con LaTeX. Entrega directamente el texto en formato Markdown."
        )
        return worker_prompt

    def execute_refinement_task(
        self,
        task: GoalTask,
        plan: GoalPlan,
        refined_prompt: str,
        endpoint_url: str | None = None,
    ) -> bool:
        """Execute a refinement task: generate advanced sections and append to chapter."""
        target_url = endpoint_url or self.worker_url

        messages = [
            {
                "role": "system",
                "content": (
                    "Eres un autor académico senior y revisor de contenido técnico. "
                    "Tu labor es profundizar, resolver ejercicios avanzados y extender con rigor matemático "
                    "y notación LaTeX el material educativo existente. Entrega directamente el contenido Markdown "
                    "sin preámbulos introductorios ni repeticiones."
                ),
            },
            {"role": "user", "content": refined_prompt},
        ]

        is_gpu = (target_url == self.master_url)
        model_name = (
            "Qwen2.5-14B-Instruct-Q4_K_M" if is_gpu else "qwen2.5-3b-instruct-q8_0"
        )
        max_tokens = 8192 if is_gpu else 7168
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "stream": False,
        }

        urls_to_try = [target_url]
        fallback_url = (
            self.worker_url if target_url == self.master_url else self.master_url
        )
        urls_to_try.append(fallback_url)

        content = ""
        for base_url in urls_to_try:
            try:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    choices = resp_data.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = str(msg.get("content") or "").strip()
                        usage = resp_data.get("usage") or {}
                        p_tok = int(usage.get("prompt_tokens") or 0)
                        c_tok = int(usage.get("completion_tokens") or 0)
                        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                        task.prompt_tokens += p_tok
                        task.completion_tokens += c_tok
                        task.total_tokens += t_tok
                        if content:
                            break
            except Exception:  # noqa: BLE001
                continue

        if not content:
            return False

        # Append expansion to existing chapter file
        try:
            file_path = Path(task.path)
            sep = (
                "\n\n---\n\n"
                "### Secciones Avanzadas y Ejercicios Resueltos Adicionales (Revisión Editorial)\n\n"
            )
            clean_content = self._sanitize_markdown_output(content)
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(sep + clean_content)

            total_content = file_path.read_text(encoding="utf-8")
            task.words_written = len(total_content.split())
            task.bytes_written = len(total_content.encode("utf-8"))
            return True
        except Exception as exc:  # noqa: BLE001
            task.error = f"Refinement write error: {exc}"
            return False

    def execute(
        self,
        plan: GoalPlan,
        progress_callback: Callable[..., None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> GoalExecutionResult:
        """Execute the plan using the hybrid cooperative stack (GPU Master + CPU pool).

        ``cancel_event`` lets the owner stop the run between tasks. The
        gateway sets it on shutdown so no goal thread can keep using the
        session while its KùzuDB database is being closed.
        """
        def cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()
        # Semantic gate: never burn the cluster on a plan that does not name a
        # verifiable subject.
        self._assert_plan_semantics(plan, plan.objective)
        # Adversarial critic: the plan is reviewed on the CPU pool before any
        # chapter is dispatched. On a veto the master rectifies the plan once.
        plan = self._review_and_rectify_plan(plan)
        start_time = time.perf_counter()
        Path(plan.target_dir).mkdir(parents=True, exist_ok=True)

        lock = threading.Lock()
        # Throughput-weighted dispatch: one pending queue, every physical slot
        # competes for the next task through a virtual clock, so the GPU master
        # absorbs proportionally more work without starving the CPU pool.
        dispatch_slots: list[DispatchSlot] = [
            DispatchSlot(
                slot_id=0,
                name="GPU Master (:8081)",
                endpoint_url=self.master_url,
                weight=self.gpu_speed,
                is_gpu=True,
            )
        ]
        for i in range(1, self.max_workers + 1):
            dispatch_slots.append(
                DispatchSlot(
                    slot_id=i,
                    name=f"CPU Slot {i} (:8082)",
                    endpoint_url=self.worker_url,
                    weight=self.cpu_speed,
                )
            )
        dispatcher = ThroughputDispatcher(dispatch_slots)

        slots_state: dict[int, WorkerSlotState] = {
            slot.slot_id: WorkerSlotState(
                slot_id=slot.slot_id,
                name=slot.name,
                state="idle",
                current_task="[Waiting]",
            )
            for slot in dispatch_slots
        }

        # The prefix-cache probe is a blocking HTTP read of both servers'
        # metrics: probe it once per run, never on every progress snapshot.
        prefix_cache_hit: float | None = None
        prefix_probe_lock = threading.Lock()

        def _probe_once() -> float:
            nonlocal prefix_cache_hit
            with prefix_probe_lock:
                if prefix_cache_hit is None:
                    prefix_cache_hit = probe_prefix_cache(
                        (self.master_url, self.worker_url)
                    )
                return prefix_cache_hit

        def emit_snapshot(event: str) -> None:
            if not progress_callback:
                return
            completed = sum(1 for t in plan.tasks if t.status == "completed")
            completed_tasks_list = [t for t in plan.tasks if t.status == "completed"]
            avg_speed = (
                round(
                    sum(t.tokens_per_sec for t in completed_tasks_list)
                    / len(completed_tasks_list),
                    1,
                )
                if completed_tasks_list
                else 0.0
            )
            snapshot = GoalProgressSnapshot(
                plan=plan,
                completed_tasks=completed,
                total_tasks=len(plan.tasks),
                total_words_written=sum(t.words_written for t in plan.tasks),
                total_tokens_consumed=sum(t.total_tokens for t in plan.tasks),
                current_speed_tok_s=avg_speed,
                worker_slots=[slots_state[i] for i in range(self.max_workers + 1)],
                latest_event=event,
                gpu_tasks_absorbed=dispatcher.gpu_tasks_absorbed,
                cpu_tasks_absorbed=dispatcher.cpu_tasks_absorbed,
                effective_speedup_ratio=dispatcher.effective_speedup(),
                prefix_cache_hit_rate=_probe_once(),
            )
            try:
                progress_callback(snapshot)
            except TypeError:
                pass

        def run_slot_task(task: GoalTask, slot: DispatchSlot) -> bool:
            """Execute a task on the slot the dispatcher selected."""
            worker_label = (
                "GPU Master (:8081) [14B]"
                if slot.is_gpu
                else f"CPU Slot {slot.slot_id} (:8082) [3B]"
            )
            task.assigned_worker = worker_label
            task.activity = "Generating markdown content"
            with lock:
                slots_state[slot.slot_id].state = "working"
                slots_state[slot.slot_id].current_task = f"{task.title[:32]}..."
                emit_snapshot(f"Delegated {task.filename} to {worker_label}")

            res = self.execute_task(task, plan, endpoint_url=slot.endpoint_url)

            with lock:
                slots_state[slot.slot_id].tokens_processed += task.total_tokens
                slots_state[slot.slot_id].speed_tok_s = task.tokens_per_sec
                slot.speed_tok_s = task.tokens_per_sec
                slots_state[slot.slot_id].state = "completed" if res else "error"
                slots_state[slot.slot_id].current_task = (
                    f"{task.filename} ({task.words_written}w)"
                )
                emit_snapshot(f"{worker_label} finished {task.filename}")
            return res

        def run_runner() -> None:
            """Runner loop: take the next (task, slot) pair until the plan drains."""
            while not cancelled():
                assignment = dispatcher.acquire()
                if assignment is None:
                    return
                task, slot = assignment
                if cancelled():
                    dispatcher.release(slot.slot_id)
                    return
                try:
                    run_slot_task(task, slot)
                except Exception as exc:  # noqa: BLE001 - a failed task is data
                    task.status = "failed"
                    task.error = str(exc)
                finally:
                    dispatcher.release(slot.slot_id)

        emit_snapshot("Initialized hybrid cooperative stack (GPU Master 14B + 4x CPU slots 3B)")
        for task in plan.tasks:
            dispatcher.submit(task)

        # Dispatch tasks across the Hybrid Stack (1 GPU + 4 CPU = 5 slots).
        # Every runner competes for the pending queue, so the GPU master takes
        # a chapter the moment it frees its slot.
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers + 1) as executor:
            futures = [executor.submit(run_runner) for _ in range(self.max_workers + 1)]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        if progress_callback:
            for task in plan.tasks:
                try:
                    progress_callback(task, plan)
                except TypeError:
                    pass

        # Reset GPU slot state to standby supervision when tasks complete
        with lock:
            slots_state[0].state = "standby"
            slots_state[0].current_task = "[Supervising & Invariants]"

        # Deterministic Verification Gate
        verification = self.verify(plan)

        # Retry once for any failed or empty files if needed
        failed_tasks = [
            t for t in plan.tasks if t.status == "failed" or t.words_written == 0
        ]
        if failed_tasks and not cancelled():
            emit_snapshot(f"Retrying {len(failed_tasks)} incomplete tasks via GPU Master")
            for task in failed_tasks:
                slots_state[0].state = "working"
                slots_state[0].current_task = f"Retrying {task.filename}"
                emit_snapshot(f"GPU Master retrying {task.filename}")
                self.execute_task(task, plan, endpoint_url=self.master_url)
                slots_state[0].state = "standby"
                slots_state[0].current_task = "[Supervising & Invariants]"
                emit_snapshot(f"Master finished retry for {task.filename}")
            verification = self.verify(plan)

        # Phase 2 & 3: Audit, Directive Refinement and Worker Expansion
        tasks_needing_improvement = [
            t
            for t in plan.tasks
            if t.status == "completed" and t.words_written < t.min_words
        ]
        if tasks_needing_improvement and not cancelled():
            emit_snapshot(
                f"Auditing and refining directives for {len(tasks_needing_improvement)} chapters via GPU Master"
            )
            for t in tasks_needing_improvement:
                file_p = Path(t.path)
                curr_text = (
                    file_p.read_text(encoding="utf-8") if file_p.exists() else ""
                )
                with lock:
                    slots_state[0].state = "working"
                    slots_state[0].current_task = f"Auditing {t.filename}"
                emit_snapshot(
                    f"GPU Master auditing and refining directives for {t.filename}"
                )
                t.prompt = self.audit_and_refine_directive(t, plan, curr_text)
                with lock:
                    slots_state[0].state = "standby"
                    slots_state[0].current_task = "[Supervising & Invariants]"

            emit_snapshot(
                f"Dispatching refinement across worker pool for {len(tasks_needing_improvement)} chapters"
            )

            def run_refinement_slot(task: GoalTask, slot: DispatchSlot) -> bool:
                """Refine a chapter on the slot the dispatcher selected."""
                worker_label = (
                    "GPU Master (:8081) [14B]"
                    if slot.is_gpu
                    else f"CPU Slot {slot.slot_id} (:8082) [3B]"
                )
                task.assigned_worker = worker_label
                task.activity = "Expanding and refining chapter content"
                with lock:
                    slots_state[slot.slot_id].state = "working"
                    slots_state[slot.slot_id].current_task = (
                        f"Refining {task.title[:24]}..."
                    )
                    emit_snapshot(
                        f"Delegated refinement of {task.filename} to {worker_label}"
                    )

                res = self.execute_refinement_task(
                    task,
                    plan,
                    refined_prompt=task.prompt,
                    endpoint_url=slot.endpoint_url,
                )

                with lock:
                    slots_state[slot.slot_id].tokens_processed += task.total_tokens
                    slots_state[slot.slot_id].speed_tok_s = task.tokens_per_sec
                    slot.speed_tok_s = task.tokens_per_sec
                    slots_state[slot.slot_id].state = "completed"
                    slots_state[slot.slot_id].current_task = (
                        f"{task.filename} ({task.words_written}w)"
                    )
                    emit_snapshot(
                        f"{worker_label} finished refinement of {task.filename}"
                    )
                return res

            def run_refinement_runner() -> None:
                """Refinement runner loop over the shared dispatcher."""
                while True:
                    assignment = dispatcher.acquire()
                    if assignment is None:
                        return
                    task, slot = assignment
                    try:
                        run_refinement_slot(task, slot)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Refinement failed for %s: %s", task.filename, exc)
                    finally:
                        dispatcher.release(slot.slot_id)

            for t in tasks_needing_improvement:
                dispatcher.submit(t)

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers + 1
            ) as executor:
                refine_futures = {
                    executor.submit(run_refinement_runner): t
                    for t in tasks_needing_improvement
                }
                for future in concurrent.futures.as_completed(refine_futures):
                    t = refine_futures[future]
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Refinement failed for %s: %s", t.filename, exc)
                    if progress_callback:
                        try:
                            progress_callback(t, plan)
                        except TypeError:
                            pass

            with lock:
                slots_state[0].state = "standby"
                slots_state[0].current_task = "[Supervising & Invariants]"

            verification = self.verify(plan)

        if verification.passed and plan.target_dir:
            try:
                from workspace.indexer import default_workspace_indexer

                default_workspace_indexer.index_workspace(plan.target_dir)
            except Exception:
                pass

        elapsed = time.perf_counter() - start_time
        completed_count = sum(1 for t in plan.tasks if t.status == "completed")
        failed_count = sum(1 for t in plan.tasks if t.status == "failed")
        total_p_tokens = sum(t.prompt_tokens for t in plan.tasks)
        total_c_tokens = sum(t.completion_tokens for t in plan.tasks)
        total_tok = sum(t.total_tokens for t in plan.tasks)
        completed_tasks_list = [t for t in plan.tasks if t.status == "completed"]
        avg_speed = (
            round(
                sum(t.tokens_per_sec for t in completed_tasks_list)
                / len(completed_tasks_list),
                1,
            )
            if completed_tasks_list
            else 0.0
        )

        return GoalExecutionResult(
            plan=plan,
            success=verification.passed,
            verification=verification,
            elapsed_sec=elapsed,
            tasks_completed=completed_count,
            tasks_failed=failed_count,
            total_prompt_tokens=total_p_tokens,
            total_completion_tokens=total_c_tokens,
            total_tokens=total_tok,
            avg_speed_tok_s=avg_speed,
        )
