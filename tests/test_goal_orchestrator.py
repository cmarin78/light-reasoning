"""Tests for Synap Autonomous Goal Orchestrator and CLI integration."""

from __future__ import annotations

import io
import json
from pathlib import Path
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
    assert "Vectores" in t1.title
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
    assert "Atómica" in plan.tasks[0].title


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
    assert "Límites" in plan.tasks[0].title
    assert "Derivada" in plan.tasks[1].title


def test_decompose_generic_objective(tmp_path: Path) -> None:
    """Verify generic objective fallback."""
    orchestrator = GoalOrchestrator()
    out_dir = str(tmp_path / "custom_output")
    objective = f"crear documentacion de arquitectura de 5 capitulos en {out_dir}"
    plan = orchestrator.decompose(objective)

    assert len(plan.tasks) == 5
    assert plan.min_total_files == 5
    assert plan.target_dir == out_dir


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

