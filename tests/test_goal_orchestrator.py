"""Tests for Synap Autonomous Goal Orchestrator and CLI integration."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from cli.main import app
from reasoning.goal_orchestrator import (
    GoalExecutionResult,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    GoalTask,
    GoalVerificationReport,
)

runner = CliRunner()


def test_decompose_algebra_lineal_objective() -> None:
    """Verify parsing and task decomposition for linear algebra objective."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir un libro de de algebra lineal de no menos de 15 capitlos y no menos de 300 paginas "
        "en formato .md con formulas, ejercicios resueltos. Dejar el resultado en ~/Documents/Algebra_Lineal1"
    )
    plan = orchestrator.decompose(objective)

    assert any(w in plan.topic.lower() for w in ("álgebra", "algebra"))
    assert plan.min_total_files == 15
    assert len(plan.tasks) == 15
    assert plan.estimated_pages == 300
    assert plan.min_total_words == 75000  # 300 * 250
    assert plan.target_dir.endswith("Documents/Algebra_Lineal1")

    # Verify task 1 properties
    t1 = plan.tasks[0]
    assert t1.task_id == "task_01"
    assert t1.filename == "capitulo_01.md"
    assert any(w in t1.title.lower() for w in ("vectores", "álgebra", "algebra", "fundamentos"))
    assert "LaTeX" in t1.prompt
    assert t1.min_words == 5000  # 75000 // 15


def test_decompose_quimica_objective() -> None:
    """Verify parsing and task decomposition for chemistry objective."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un libro de quimica de 15 capitulos y 300 paginas en ~/Documents/Quimica2"
    plan = orchestrator.decompose(objective)

    assert any(w in plan.topic.lower() for w in ("química", "quimica"))
    assert len(plan.tasks) == 15
    assert plan.tasks[0].filename == "capitulo_01.md"
    assert any(w in plan.tasks[0].title.lower() for w in ("química", "quimica", "atómica", "atomica", "fundamentos"))


def test_decompose_calculo_guia_objective() -> None:
    """Verify parsing and task decomposition for calculus study guide objective."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir en el directorio ~/Documents/Calculo1 una guia de estudio de calculo "
        "en formato markdown dividida en capitulos por temas varios que sean al menos 10 capitulos "
        "y al menos 150 paginas."
    )
    plan = orchestrator.decompose(objective)

    assert any(w in plan.topic.lower() for w in ("cálculo", "calculo"))
    assert len(plan.tasks) == 10
    assert plan.min_total_files == 10
    assert plan.estimated_pages == 150
    assert plan.min_total_words == 37500
    assert plan.target_dir.endswith("Documents/Calculo1")
    assert any(w in plan.tasks[0].title.lower() for w in ("cálculo", "calculo", "límites", "limites", "fundamentos"))
    assert plan.tasks[1].filename == "capitulo_02.md"


def test_decompose_generic_objective(tmp_path: Path) -> None:
    """Verify generic objective fallback."""
    orchestrator = GoalOrchestrator()
    out_dir = str(tmp_path / "custom_output")
    objective = f"crear documentacion de arquitectura de 5 capitulos en {out_dir}"
    plan = orchestrator.decompose(objective)

    assert len(plan.tasks) == 5
    assert plan.min_total_files == 5
    assert plan.target_dir == out_dir


def test_decompose_specific_topic_vector_gradiente() -> None:
    """Verify directory path does not pollute topic and chapter count derives from pages."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir un texto de 25 paginas sobre el vector gradiente con rigor academico "
        "en el directorio ~/Documents/Calculo1"
    )
    plan = orchestrator.decompose(objective)

    assert plan.target_dir.endswith("Documents/Calculo1")
    assert "gradiente" in plan.topic.lower()
    assert plan.estimated_pages == 25
    assert plan.min_total_words == 6250  # 25 * 250
    assert len(plan.tasks) == 5  # Derived for 25 pages (5 chapters x 5 pages)
    assert plan.min_total_files == 5
    assert plan.tasks[0].min_words == 1250

    # Ensure curriculum is specific to vector gradient, not 1D calculus limits
    chapter_titles = " ".join(t.title for t in plan.tasks).lower()
    assert "gradiente" in chapter_titles or "parciales" in chapter_titles
    assert "límites y continuidad" not in chapter_titles


def test_decompose_teoria_cuerdas_astrofisica() -> None:
    """Verify topic extraction with typo ('curdas' -> Cuerdas) and standalone path isolation."""
    orchestrator = GoalOrchestrator()
    objective = "crear un documento de 25 paginas sobre teoria de curdas en ~/Documents/Astrofisica"
    plan = orchestrator.decompose(objective)

    assert any(p in plan.target_dir for p in ("Documents/Astrofisica", "Documents/Astrofísica"))
    assert any(w in plan.topic.lower() for w in ("cuerdas", "curdas"))
    assert "desarrollo temático" not in plan.topic.lower()
    assert plan.estimated_pages == 25
    assert len(plan.tasks) >= 5

    # Fallback path test (ensures regex also never falls back to generic theme)
    det_plan = orchestrator._decompose_deterministic(objective)
    assert det_plan.target_dir.endswith("Documents/Astrofisica")
    assert any(w in det_plan.topic.lower() for w in ("cuerdas", "curdas"))
    assert "desarrollo temático" not in det_plan.topic.lower()


def test_verification_gate_detects_empty_and_missing_files(tmp_path: Path) -> None:
    """Deterministic verification gate must fail on empty or missing files."""
    orchestrator = GoalOrchestrator()
    target_dir = str(tmp_path / "test_goal")
    Path(target_dir).mkdir(parents=True, exist_ok=True)

    t1_path = str(Path(target_dir) / "capitulo_01.md")
    t2_path = str(Path(target_dir) / "capitulo_02.md")
    t3_path = str(Path(target_dir) / "capitulo_03.md")

    # t1: valid file with words
    Path(t1_path).write_text("Palabra " * 1000, encoding="utf-8")
    # t2: empty file (0 bytes) - common failure mode
    Path(t2_path).write_text("", encoding="utf-8")
    # t3: not created (missing)

    plan = GoalPlan(
        objective="test",
        topic="test",
        target_dir=target_dir,
        tasks=[
            GoalTask("t1", "Ch 1", "capitulo_01.md", "prompt", t1_path, min_words=1000),
            GoalTask("t2", "Ch 2", "capitulo_02.md", "prompt", t2_path, min_words=1000),
            GoalTask("t3", "Ch 3", "capitulo_03.md", "prompt", t3_path, min_words=1000),
        ],
        min_total_files=3,
        min_total_words=3000,
        estimated_pages=12,
    )

    report = orchestrator.verify(plan)
    assert not report.passed
    assert report.files_present == 2
    assert "capitulo_02.md" in report.empty_files
    assert report.total_words == 1000


def test_verification_gate_passes_when_all_files_meet_criteria(tmp_path: Path) -> None:
    """Verification gate must pass when all files are non-empty and meet word budget."""
    orchestrator = GoalOrchestrator()
    target_dir = str(tmp_path / "test_goal_valid")
    Path(target_dir).mkdir(parents=True, exist_ok=True)

    tasks: list[GoalTask] = []
    for i in range(1, 4):
        fn = f"capitulo_{i:02d}.md"
        p = str(Path(target_dir) / fn)
        Path(p).write_text("Palabra de prueba matematicas " * 500, encoding="utf-8")
        tasks.append(GoalTask(f"t{i}", f"Ch {i}", fn, "prompt", p, min_words=1000))

    plan = GoalPlan(
        objective="test valid",
        topic="test valid",
        target_dir=target_dir,
        tasks=tasks,
        min_total_files=3,
        min_total_words=3000,
        estimated_pages=12,
    )

    report = orchestrator.verify(plan)
    assert report.passed
    assert report.files_present == 3
    assert len(report.empty_files) == 0
    assert report.total_words == 6000  # 4 * 500 * 3
    assert report.estimated_pages == 24.0


def test_execute_task_writes_file_directly(tmp_path: Path) -> None:
    """execute_task must write generated content directly to file without pre-touching."""
    orchestrator = GoalOrchestrator()
    target_dir = str(tmp_path / "test_exec")
    file_path = str(Path(target_dir) / "capitulo_01.md")

    task = GoalTask(
        task_id="t1",
        title="Capítulo 1: Vectores",
        filename="capitulo_01.md",
        prompt="Escribe vectores",
        path=file_path,
        min_words=50,
    )
    plan = GoalPlan(
        objective="test",
        topic="test",
        target_dir=target_dir,
        tasks=[task],
        min_total_files=1,
        min_total_words=50,
        estimated_pages=1,
    )

    mock_response = MagicMock()
    mock_payload = {
        "choices": [
            {
                "message": {
                    "content": "# Capítulo 1: Vectores\n\nDefinición formal de un vector en $\\mathbb{R}^n$..."
                }
            }
        ]
    }
    mock_response.read.return_value = json.dumps(mock_payload).encode("utf-8")
    mock_response.__enter__.return_value = mock_response

    with patch("urllib.request.urlopen", return_value=mock_response):
        success = orchestrator.execute_task(task, plan)

    assert success
    assert task.status == "completed"
    assert Path(file_path).exists()
    assert Path(file_path).stat().st_size > 0
    content = Path(file_path).read_text(encoding="utf-8")
    assert "Capítulo 1: Vectores" in content
    assert task.words_written > 5


def test_cli_goal_command_runner(tmp_path: Path) -> None:
    """Test `synap goal` CLI invocation with mocked orchestrator."""
    out_dir = str(tmp_path / "cli_goal_output")
    with patch("cli.main.GoalOrchestrator") as mock_orch_cls:
        mock_instance = MagicMock()
        mock_orch_cls.return_value = mock_instance

        mock_plan = GoalPlan(
            objective="test",
            topic="Álgebra Lineal",
            target_dir=out_dir,
            tasks=[
                GoalTask("t1", "Capítulo 1", "capitulo_01.md", "prompt", f"{out_dir}/capitulo_01.md", min_words=100)
            ],
            min_total_files=1,
            min_total_words=100,
            estimated_pages=1,
        )
        mock_instance.decompose.return_value = mock_plan

        mock_ver = GoalVerificationReport(
            passed=True,
            files_checked=1,
            files_present=1,
            empty_files=[],
            under_length_files=[],
            total_words=500,
            total_bytes=3000,
            estimated_pages=2.0,
            details=[{"filename": "capitulo_01.md", "status": "ok", "words": 500, "bytes": 3000}],
        )
        mock_result = GoalExecutionResult(
            plan=mock_plan,
            success=True,
            verification=mock_ver,
            elapsed_sec=1.5,
            tasks_completed=1,
            tasks_failed=0,
        )
        mock_instance.execute.return_value = mock_result

        result = runner.invoke(app, ["goal", f"libro de algebra lineal en {out_dir}"])
        assert result.exit_code == 0
        assert "SYNAP AUTONOMOUS GOAL ORCHESTRATOR" in result.output
        assert "GOAL ACCOMPLISHED" in result.output


def test_execute_plan_emits_snapshots_and_telemetry(tmp_path: Path) -> None:
    """Orchestrator must emit progress snapshots with worker slot states and token telemetry."""
    orchestrator = GoalOrchestrator(max_workers=2)
    target_dir = str(tmp_path / "test_telemetry")
    task1 = GoalTask("t1", "Capítulo 1", "capitulo_01.md", "prompt", f"{target_dir}/capitulo_01.md", min_words=10)
    task2 = GoalTask("t2", "Capítulo 2", "capitulo_02.md", "prompt", f"{target_dir}/capitulo_02.md", min_words=10)
    plan = GoalPlan(
        objective="test",
        topic="Test Topic",
        target_dir=target_dir,
        tasks=[task1, task2],
        min_total_files=2,
        min_total_words=20,
        estimated_pages=1,
    )

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{
            "message": {
                "content": "Contenido generado con formulas y teoremas completos que cubren exhaustivamente el tema requerido sin omisiones."
            }
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 150, "total_tokens": 200},
    }).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    snapshots: list[GoalProgressSnapshot] = []

    def on_snapshot(snap: Any, *args: Any) -> None:
        if isinstance(snap, GoalProgressSnapshot):
            snapshots.append(snap)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        res = orchestrator.execute(plan, progress_callback=on_snapshot)

    assert res.success
    assert res.total_tokens == 400
    assert res.total_completion_tokens == 300
    assert len(snapshots) > 0
    last_snap = snapshots[-1]
    assert last_snap.completed_tasks == 2
    assert len(last_snap.worker_slots) >= 3


def test_hybrid_stack_dispatches_gpu_and_cpu(tmp_path: Path) -> None:
    """Hybrid stack must dispatch tasks to both GPU Master (:8081) and CPU workers (:8082)."""
    orchestrator = GoalOrchestrator(max_workers=2)
    target_dir = str(tmp_path / "test_hybrid")
    t1 = GoalTask("t1", "Capítulo 1", "capitulo_01.md", "prompt", f"{target_dir}/capitulo_01.md", min_words=10)
    t2 = GoalTask("t2", "Capítulo 2", "capitulo_02.md", "prompt", f"{target_dir}/capitulo_02.md", min_words=10)
    t3 = GoalTask("t3", "Capítulo 3", "capitulo_03.md", "prompt", f"{target_dir}/capitulo_03.md", min_words=10)
    plan = GoalPlan(
        objective="test",
        topic="Test Topic",
        target_dir=target_dir,
        tasks=[t1, t2, t3],
        min_total_files=3,
        min_total_words=30,
        estimated_pages=1,
    )

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{
            "message": {
                "content": "Contenido generado en stack hibrido con suficientes palabras tecnicas para satisfacer el requerimiento minimo de verificacion rigurosa."
            }
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 150, "total_tokens": 200},
    }).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        res = orchestrator.execute(plan)

    assert res.success
    assigned = [t.assigned_worker for t in plan.tasks]
    assert any("GPU Master" in a for a in assigned)
    assert any("CPU Slot" in a for a in assigned)


def test_audit_and_refinement_loop_expands_underlength_chapters(tmp_path: Path) -> None:
    """Audit and refinement loop must detect under-length drafts and expand them."""
    orchestrator = GoalOrchestrator(max_workers=2)
    target_dir = str(tmp_path / "test_refinement")
    t1 = GoalTask("t1", "Capítulo 1", "capitulo_01.md", "prompt", f"{target_dir}/capitulo_01.md", min_words=20)
    t2 = GoalTask("t2", "Capítulo 2", "capitulo_02.md", "prompt", f"{target_dir}/capitulo_02.md", min_words=20)
    plan = GoalPlan(
        objective="test",
        topic="Cálculo Avanzado",
        target_dir=target_dir,
        tasks=[t1, t2],
        min_total_files=2,
        min_total_words=40,
        estimated_pages=1,
    )

    # Mock response returns 12 words per generation call
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{
            "message": {
                "content": "Borrador de capitulo con doce palabras tecnicas para verificar la expansion subsecuente adecuada."
            }
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 150, "total_tokens": 200},
    }).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        res = orchestrator.execute(plan)

    assert res.success
    assert res.verification.passed
    assert t1.words_written >= 20
    assert t2.words_written >= 20
    # Confirm content on disk was expanded with the editorial section
    c1 = Path(t1.path).read_text(encoding="utf-8")
    assert "Secciones Avanzadas y Ejercicios Resueltos Adicionales" in c1



# --------------------------------------------------------------------------
# Adaptive throughput dispatch
# --------------------------------------------------------------------------
def _dispatcher(
    gpu_speed: float = 38.0, cpu_speed: float = 10.0, cpu_slots: int = 4
) -> Any:
    """Build a dispatcher with one GPU slot and N CPU slots."""
    from reasoning.goal_orchestrator import DispatchSlot, ThroughputDispatcher

    slots = [
        DispatchSlot(
            slot_id=0,
            name="GPU Master (:8081)",
            endpoint_url="http://gpu",
            weight=gpu_speed,
            is_gpu=True,
        )
    ]
    for index in range(1, cpu_slots + 1):
        slots.append(
            DispatchSlot(
                slot_id=index,
                name=f"CPU Slot {index} (:8082)",
                endpoint_url="http://cpu",
                weight=cpu_speed,
            )
        )
    return ThroughputDispatcher(slots)


def _task(index: int) -> GoalTask:
    """Build a minimal task."""
    return GoalTask(
        task_id=f"task_{index:02d}",
        title=f"Capítulo {index}",
        filename=f"capitulo_{index:02d}.md",
        prompt="prompt",
        path=f"/tmp/capitulo_{index:02d}.md",
    )


def test_throughput_dispatcher_gives_the_gpu_more_tasks() -> None:
    """A slot three times faster must absorb proportionally more tasks."""
    dispatcher = _dispatcher(gpu_speed=30.0, cpu_speed=10.0)
    for index in range(10):
        dispatcher.submit(_task(index))

    per_slot: dict[int, int] = {}
    while True:
        assignment = dispatcher.acquire(timeout=1.0)
        if assignment is None:
            break
        task, slot = assignment
        per_slot[slot.slot_id] = per_slot.get(slot.slot_id, 0) + 1
        dispatcher.release(slot.slot_id)

    assert sum(per_slot.values()) == 10
    assert dispatcher.gpu_tasks_absorbed == per_slot.get(0, 0)
    assert dispatcher.cpu_tasks_absorbed == 10 - dispatcher.gpu_tasks_absorbed

    gpu_tasks = per_slot.get(0, 0)
    cpu_tasks = [count for slot_id, count in per_slot.items() if slot_id != 0]
    assert gpu_tasks > max(cpu_tasks), (
        f"the GPU must absorb more tasks than any CPU slot: {per_slot}"
    )
    # The CPU pool keeps a share and no slot starves.
    assert all(count >= 1 for count in cpu_tasks), f"a CPU slot starved: {per_slot}"
    assert dispatcher.gpu_tasks_absorbed >= 3, (
        f"the GPU must absorb at least a 3:1 share: {per_slot}"
    )


def test_throughput_dispatcher_keeps_cpu_slots_busy() -> None:
    """The dispatcher must never leave a CPU slot idle while work waits."""
    dispatcher = _dispatcher(gpu_speed=30.0, cpu_speed=10.0)
    for index in range(5):
        dispatcher.submit(_task(index))

    first = dispatcher.acquire(timeout=1.0)
    assert first is not None
    task, slot = first
    dispatcher.release(slot.slot_id)

    # The four CPU slots are still free and must get the pending work.
    cpu_slots_taken = 0
    for _ in range(4):
        assignment = dispatcher.acquire(timeout=1.0)
        assert assignment is not None
        _, cpu_slot = assignment
        if not cpu_slot.is_gpu:
            cpu_slots_taken += 1
        dispatcher.release(cpu_slot.slot_id)
    assert cpu_slots_taken >= 3, "the CPU pool must not be starved"


def test_throughput_dispatcher_returns_none_when_drained() -> None:
    """An empty plan must release every runner."""
    dispatcher = _dispatcher()
    assert dispatcher.acquire(timeout=0.5) is None
    dispatcher.submit(_task(1))
    assignment = dispatcher.acquire(timeout=1.0)
    assert assignment is not None
    dispatcher.release(assignment[1].slot_id)
    assert dispatcher.acquire(timeout=0.5) is None


def test_effective_speedup_ratio_reports_the_cluster_gain() -> None:
    """The cluster speedup is the aggregate throughput over the fastest slot."""
    dispatcher = _dispatcher()
    for slot in dispatcher.slots:
        slot.speed_tok_s = 10.0
    dispatcher.slots[0].speed_tok_s = 38.0
    assert dispatcher.effective_speedup() == 2.05


def test_shared_prompt_prefix_is_identical_across_chapters() -> None:
    """Every task must share the same prefix so the prefix cache hits."""
    from reasoning.goal_orchestrator import SHARED_AUTHOR_PREFIX

    orchestrator = GoalOrchestrator()
    plan = orchestrator.decompose(
        "escribir un libro de algebra lineal de 15 capitulos en formato .md"
    )
    assert len(plan.tasks) >= 2
    prefixes = {task.prompt[: len(SHARED_AUTHOR_PREFIX)] for task in plan.tasks}
    assert prefixes == {SHARED_AUTHOR_PREFIX}, "the shared prefix must be identical"
    # The variable part lives at the end, after the shared block.
    assert all(task.prompt.startswith(SHARED_AUTHOR_PREFIX) for task in plan.tasks)
    assert len({task.prompt for task in plan.tasks}) == len(plan.tasks)


def test_snapshot_reports_the_cluster_balance_metrics() -> None:
    """The live snapshot must carry the dispatch and cache telemetry."""
    orchestrator = GoalOrchestrator(max_workers=2)
    target_dir = "/tmp/snapshot_balance"
    tasks = [_task(index) for index in range(4)]
    plan = GoalPlan(
        objective="test",
        topic="Test",
        target_dir=target_dir,
        tasks=tasks,
        min_total_files=4,
        min_total_words=40,
        estimated_pages=1,
    )

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{"message": {"content": "contenido"}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 150, "total_tokens": 200},
    }).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    snapshots: list[GoalProgressSnapshot] = []

    def on_snapshot(snap: Any, *args: Any) -> None:
        if isinstance(snap, GoalProgressSnapshot):
            snapshots.append(snap)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        orchestrator.execute(plan, progress_callback=on_snapshot)

    assert snapshots
    last = snapshots[-1]
    # The counters are cumulative across the execution phases (a refinement
    # pass re-dispatches the under-length chapters), so they count every
    # dispatch, not only the first one.
    assert last.gpu_tasks_absorbed + last.cpu_tasks_absorbed >= len(plan.tasks)
    assert last.gpu_tasks_absorbed >= 1
    assert last.effective_speedup_ratio >= 1.0
    assert 0.0 <= last.prefix_cache_hit_rate <= 1.0


def test_prefix_cache_probe_reads_the_prometheus_counters() -> None:
    """The cache probe must turn the server counters into a hit rate."""
    from reasoning.goal_orchestrator import probe_prefix_cache

    body = (
        "# HELP llamacpp:prompt_tokens_total x\n"
        "llamacpp:prompt_tokens_total 100\n"
        "llamacpp:prompt_tokens_cached_total 300\n"
    )
    mock_resp = MagicMock()
    mock_resp.read.return_value = body.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        rate = probe_prefix_cache(["http://worker:8082"])
    assert rate == 0.75


def test_execute_dispatches_more_work_to_the_faster_gpu(tmp_path: Path) -> None:
    """Ten tasks with a 3x faster GPU: the GPU absorbs more, the CPU never starves."""
    orchestrator = GoalOrchestrator(max_workers=4, gpu_speed=30.0, cpu_speed=10.0)
    target_dir = str(tmp_path / "dispatch")
    tasks = [_task(index) for index in range(10)]
    for task in tasks:
        task.path = str(Path(target_dir) / task.filename)
    plan = GoalPlan(
        objective="test",
        topic="Test",
        target_dir=target_dir,
        tasks=tasks,
        min_total_files=10,
        min_total_words=100,
        estimated_pages=1,
    )

    # Simulate the speed disparity: a task on the GPU takes a third of the time
    # of the same task on a CPU slot.
    def fake_execute_task(
        task: GoalTask, plan: GoalPlan, endpoint_url: str | None = None
    ) -> bool:
        delay = 0.03 if endpoint_url == orchestrator.master_url else 0.09
        time.sleep(delay)
        task.status = "completed"
        task.words_written = 1200
        task.total_tokens = 1000
        task.tokens_per_sec = 30.0 if endpoint_url == orchestrator.master_url else 10.0
        Path(task.path).write_text("contenido " * 300, encoding="utf-8")
        return True

    with patch.object(GoalOrchestrator, "execute_task", side_effect=fake_execute_task):
        with patch("urllib.request.urlopen"):
            orchestrator.execute(plan)

    gpu_tasks = [t for t in plan.tasks if "GPU Master" in t.assigned_worker]
    cpu_tasks = [t for t in plan.tasks if "CPU Slot" in t.assigned_worker]
    assert len(gpu_tasks) + len(cpu_tasks) == 10
    assert len(gpu_tasks) >= 3, (
        f"the 3x faster GPU must absorb proportionally more tasks: {len(gpu_tasks)}"
    )
    # No CPU slot starves: every CPU slot took at least one chapter.
    used_slots = {t.assigned_worker for t in cpu_tasks}
    assert len(used_slots) == 4, f"a CPU slot starved: {used_slots}"


def test_dispatcher_runner_waits_instead_of_shrinking_the_pool() -> None:
    """A runner must wait for a busy slot while work is pending.

    A chapter takes minutes: a runner that gave up early would shrink the pool
    below the number of physical slots and leave the cluster idle.
    """
    from reasoning.goal_orchestrator import DispatchSlot, ThroughputDispatcher

    dispatcher = ThroughputDispatcher(
        [
            DispatchSlot(
                slot_id=0,
                name="GPU Master (:8081)",
                endpoint_url="http://gpu",
                weight=30.0,
                is_gpu=True,
            )
        ]
    )
    dispatcher.submit(_task(1))
    first = dispatcher.acquire(timeout=1.0)
    assert first is not None, "the first task must be dispatched"
    dispatcher.submit(_task(2))

    outcome: list[Any] = []

    def waiter() -> None:
        outcome.append(dispatcher.acquire())  # default timeout: waits for the slot

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    time.sleep(1.0)
    assert thread.is_alive(), "the runner must keep waiting while work is pending"
    assert outcome == [], "the runner must not give up on pending work"

    dispatcher.release(first[1].slot_id)
    thread.join(timeout=5)
    assert outcome and outcome[0] is not None, "the waiter must get the pending task"
