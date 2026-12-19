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
    SemanticSanityError,
    GoalOrchestrator,
    GoalPlan,
    GoalProgressSnapshot,
    GoalTask,
    GoalVerificationReport,
)

runner = CliRunner()


def _planner_payload(
    topic: str,
    target_dir: str | None,
    pages: int,
    chapters: list[tuple[str, str]],
    profile: str = "stem",
    num_chapters: int | None = None,
) -> dict[str, Any]:
    """Build the JSON contract the GPU master returns for a plan.

    ``num_chapters`` is the number of chapters the user asked for; the
    ``chapters`` array may be shorter, which is what the planner does in
    practice: the plan must still honour the request.
    """
    return {
        "topic": topic,
        "domain_profile": profile,
        "target_dir": target_dir,
        "estimated_pages": pages,
        "num_chapters": num_chapters if num_chapters is not None else len(chapters),
        "chapters": [{"title": title, "focus": focus} for title, focus in chapters],
    }


def _fake_master(
    planner: dict[str, Any], outline: list[dict[str, str]] | None = None
) -> Any:
    """Return a urlopen replacement that answers both planner calls.

    The planner call asks for a JSON object with a ``chapters`` array; the
    outline call asks for a bare array. The fake discriminates both so the
    tests stay deterministic and fast.
    """
    chapters = [
        {"title": title, "focus": focus}
        for title, focus in planner.get("chapters", [])
    ]

    def _urlopen(request: Any, *args: Any, **kwargs: Any) -> MagicMock:
        body = json.loads(request.data.decode("utf-8"))
        messages = body.get("messages") or []
        text = " ".join(str(message.get("content", "")) for message in messages)
        if "chapters" in text or "domain_profile" in text:
            content = json.dumps(planner)
        elif outline is not None:
            content = json.dumps(outline)
        else:
            content = json.dumps(chapters)
        response = MagicMock()
        response.read.return_value = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")
        response.__enter__.return_value = response
        return response

    return _urlopen


def _unreachable_master(*args: Any, **kwargs: Any) -> MagicMock:
    """Return a urlopen replacement that always fails (master offline)."""
    raise OSError("master offline")


def test_decompose_algebra_lineal_objective() -> None:
    """Verify parsing and task decomposition for linear algebra objective."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir un libro de de algebra lineal de no menos de 15 capitulos y no menos de 300 paginas "
        "en formato .md con formulas, ejercicios resueltos. Dejar el resultado en ~/Documents/Algebra_Lineal1"
    )
    planner = _planner_payload(
        "Álgebra Lineal",
        "~/Documents/Algebra_Lineal1",
        300,
        [
            (f"Capítulo {index}: {title}", f"Eje temático: {title}")
            for index, title in enumerate(
                [
                    "Vectores y espacios vectoriales",
                    "Bases y dependencia lineal",
                    "Transformaciones lineales",
                    "Determinantes",
                    "Valores propios",
                ],
                start=1,
            )
        ],
        profile="stem",
        num_chapters=15,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert "álgebra" in plan.topic.lower()
    assert plan.min_total_files == 15
    assert len(plan.tasks) == 15
    assert plan.estimated_pages == 300
    assert plan.min_total_words == 75000  # 300 * 250
    assert plan.target_dir.endswith("Documents/Algebra_Lineal1")
    assert plan.domain_profile == "stem"

    # Verify task 1 properties
    t1 = plan.tasks[0]
    assert t1.task_id == "task_01"
    assert t1.filename == "capitulo_01.md"
    assert "vectores" in t1.title.lower()
    assert "LaTeX" in t1.prompt
    assert t1.min_words == 5000  # 75000 // 15


def test_decompose_quimica_objective() -> None:
    """Verify parsing and task decomposition for chemistry objective."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un libro de quimica de 15 capitulos y 300 paginas en ~/Documents/Quimica2"
    planner = _planner_payload(
        "Química General",
        "~/Documents/Quimica2",
        300,
        [(f"Capítulo {index}: {title}", "Eje temático") for index, title in enumerate(
            ["Estructura atómica", "Enlace químico", "Termodinámica"], start=1)],
        profile="stem",
        num_chapters=15,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert "química" in plan.topic.lower()
    assert len(plan.tasks) == 15
    assert plan.tasks[0].filename == "capitulo_01.md"
    assert "estructura" in plan.tasks[0].title.lower()


def test_decompose_calculo_guia_objective() -> None:
    """Verify parsing and task decomposition for calculus study guide objective."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir en el directorio ~/Documents/Calculo1 una guia de estudio de calculo "
        "en formato markdown dividida en capitulos por temas varios que sean al menos 10 capitulos "
        "y al menos 150 paginas."
    )
    planner = _planner_payload(
        "Cálculo",
        "~/Documents/Calculo1",
        150,
        [(f"Capítulo {index}: {title}", "Eje temático") for index, title in enumerate(
            ["Límites y continuidad", "Derivadas", "Integrales"], start=1)],
        profile="stem",
        num_chapters=10,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert "cálculo" in plan.topic.lower()
    assert len(plan.tasks) == 10
    assert plan.min_total_files == 10
    assert plan.estimated_pages == 150
    assert plan.min_total_words == 37500
    assert plan.target_dir.endswith("Documents/Calculo1")
    assert "límites" in plan.tasks[0].title.lower()
    assert plan.tasks[1].filename == "capitulo_02.md"


def test_decompose_generic_objective(tmp_path: Path) -> None:
    """Verify generic objective fallback."""
    orchestrator = GoalOrchestrator()
    out_dir = str(tmp_path / "custom_output")
    objective = f"crear documentacion de arquitectura de 5 capitulos en {out_dir}"
    planner = _planner_payload(
        "Arquitectura de Software",
        out_dir,
        50,
        [(f"Capítulo {index}: {title}", "Eje temático") for index, title in enumerate(
            ["Visión general", "Componentes", "Despliegue"], start=1)],
        profile="software",
        num_chapters=5,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert len(plan.tasks) == 5
    assert plan.min_total_files == 5
    assert plan.target_dir == out_dir
    assert plan.domain_profile == "software"


def test_decompose_specific_topic_vector_gradiente() -> None:
    """Verify the chapter count derives from the requested pages."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir un texto de 25 paginas sobre el vector gradiente con rigor academico "
        "en el directorio ~/Documents/Calculo1"
    )
    planner = _planner_payload(
        "Vector Gradiente",
        "~/Documents/Calculo1",
        25,
        [(f"Capítulo {index}: {title}", "Eje temático") for index, title in enumerate(
            ["Derivadas parciales", "Gradiente y dirección de máximo crecimiento"], start=1)],
        profile="stem",
        num_chapters=5,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert plan.target_dir.endswith("Documents/Calculo1")
    assert "gradiente" in plan.topic.lower()
    assert plan.estimated_pages == 25
    assert plan.min_total_words == 6250  # 25 * 250
    assert len(plan.tasks) == 5  # Derived for 25 pages (5 chapters x 5 pages)
    assert plan.min_total_files == 5
    assert plan.tasks[0].min_words == 1250

    chapter_titles = " ".join(t.title for t in plan.tasks).lower()
    assert "gradiente" in chapter_titles or "parciales" in chapter_titles
    assert "límites y continuidad" not in chapter_titles


def test_decompose_teoria_cuerdas_astrofisica() -> None:
    """The planner resolves the typo using the destination as a contextual anchor."""
    orchestrator = GoalOrchestrator()
    objective = "crear un documento de 25 paginas sobre teoria de curdas en ~/Documents/Astrofisica"
    planner = _planner_payload(
        "Teoría de Cuerdas en Astrofísica",
        "~/Documents/Astrofisica",
        25,
        [(f"Capítulo {index}: {title}", "Eje temático") for index, title in enumerate(
            ["Tensiones en una cuerda", "Ondas"], start=1)],
        profile="stem",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert any(p in plan.target_dir for p in ("Documents/Astrofisica", "Documents/Astrofísica"))
    assert any(w in plan.topic.lower() for w in ("cuerdas", "curdas"))
    assert "desarrollo temático" not in plan.topic.lower()
    assert plan.estimated_pages == 25


def test_planner_receives_the_complete_objective_with_the_destination() -> None:
    """The planner must see the full objective: the path is a contextual anchor."""
    orchestrator = GoalOrchestrator()
    objective = (
        "escribir un libro de teoria de curdas de 12 capitulos en ~/Documents/Astrofisica"
    )
    seen: list[str] = []

    def _capture(request: Any, *args: Any, **kwargs: Any) -> MagicMock:
        body = json.loads(request.data.decode("utf-8"))
        seen.append(" ".join(str(m.get("content", "")) for m in body.get("messages", [])))
        response = MagicMock()
        response.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                _planner_payload(
                                    "Teoría de Cuerdas",
                                    "~/Documents/Astrofisica",
                                    120,
                                    [("Capítulo 1: Tensiones", "Eje")],
                                    profile="stem",
                                )
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")
        response.__enter__.return_value = response
        return response

    with patch("urllib.request.urlopen", side_effect=_capture):
        orchestrator.decompose(objective)

    assert seen, "the planner must be called"
    assert any("Astrofisica" in text for text in seen), (
        "the destination path must reach the planner as a contextual anchor"
    )


def test_domain_profile_directives_are_not_forced_across_domains() -> None:
    """A humanities or software plan must not receive mathematical formalism."""
    from reasoning.goal_orchestrator import DOMAIN_PROFILES

    stem = DOMAIN_PROFILES["stem"].directives
    software = DOMAIN_PROFILES["software"].directives
    humanities = DOMAIN_PROFILES["humanities"].directives

    assert "LaTeX" in stem
    assert "LaTeX" not in software
    assert "LaTeX" not in humanities
    assert "código ejecutable" in software
    assert "fuentes" in humanities


def test_plan_uses_the_domain_profile_selected_by_the_planner() -> None:
    """The workers must receive the directives of the deduced profile."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un manual de python para backend de 6 capitulos en ~/Documents/Python"
    planner = _planner_payload(
        "Python para Backend",
        "~/Documents/Python",
        60,
        [(f"Capítulo {index}: {title}", "Eje") for index, title in enumerate(
            ["Tipos y protocols", "Testing"], start=1)],
        profile="software",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert plan.domain_profile == "software"
    assert "código ejecutable" in plan.tasks[0].prompt
    assert "LaTeX" not in plan.tasks[0].prompt


def test_domain_profile_is_deduced_when_the_planner_omits_it() -> None:
    """Without a planner profile the objective itself decides the domain."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un ensayo sobre la historia de la economia en ~/Documents/Historia"
    planner = _planner_payload(
        "Historia de la Economía",
        "~/Documents/Historia",
        40,
        [(f"Capítulo {index}: {title}", "Eje") for index, title in enumerate(
            ["Revolución industrial", "Crisis"], start=1)],
        profile="",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(objective)

    assert plan.domain_profile == "humanities"
    assert "fuentes" in plan.tasks[0].prompt


def test_semantic_gate_aborts_a_meta_placeholder_topic() -> None:
    """A plan without a real subject must abort before burning any compute."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un libro de 10 capitulos en ~/Documents/Libro"
    planner = _planner_payload(
        "Desarrollo Temático y Especializado",
        "~/Documents/Libro",
        100,
        [(f"Capítulo {index}: {title}", "Eje") for index, title in enumerate(
            ["Fundamentos", "Aplicaciones"], start=1)],
        profile="general",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        with pytest.raises(SemanticSanityError) as excinfo:
            orchestrator.decompose(objective)
    message = str(excinfo.value)
    assert "tema" in message.lower()
    assert "no se ejecuta" in message.lower()


def test_semantic_gate_rejects_a_topic_without_evidence() -> None:
    """A topic unrelated to the objective and to the path must abort."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un libro de 10 capitulos en ~/Documents/Libro"
    planner = _planner_payload(
        "Biotecnología Molecular",
        "~/Documents/Libro",
        100,
        [(f"Capítulo {index}: {title}", "Eje") for index, title in enumerate(
            ["Genómica", "Proteínas"], start=1)],
        profile="stem",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        with pytest.raises(SemanticSanityError):
            orchestrator.decompose(objective)

    # The gate also protects the execution path for externally built plans.
    plan = GoalPlan(
        objective="escribir un libro de 10 capitulos en ~/Documents/Libro",
        topic="Biotecnología Molecular",
        target_dir="~/Documents/Libro",
        tasks=[],
        min_total_files=0,
        min_total_words=0,
        estimated_pages=1,
    )
    with pytest.raises(SemanticSanityError):
        orchestrator.execute(plan)


def test_deterministic_fallback_mirrors_the_literal_objective() -> None:
    """With the master offline the topic must reflect the user's own words."""
    orchestrator = GoalOrchestrator()
    objective = "escribir un libro dealgebra lineal de 10 capitulos en ~/Documents/Algebra"
    with patch("urllib.request.urlopen", side_effect=_unreachable_master):
        plan = orchestrator.decompose(objective)

    assert "algebra" in plan.topic.lower()
    assert "desarrollo" not in plan.topic.lower()
    assert plan.target_dir.endswith("Documents/Algebra")
    assert len(plan.tasks) == 10


def test_deterministic_fallback_uses_the_destination_as_anchor() -> None:
    """An ambiguous objective is anchored by the destination directory."""
    orchestrator = GoalOrchestrator()
    objective = "crear un documento de 25 paginas sobre teoria de curdas en ~/Documents/Astrofisica"
    with patch("urllib.request.urlopen", side_effect=_unreachable_master):
        plan = orchestrator.decompose(objective)

    assert plan.target_dir.endswith("Documents/Astrofisica")
    assert plan.topic  # a real subject, never an abstract label
    assert "desarrollo temático" not in plan.topic.lower()


def test_planning_timeout_is_generous() -> None:
    """The planning call must never use a short timeout."""
    orchestrator = GoalOrchestrator(planning_timeout_sec=5.0)
    assert orchestrator.planning_timeout_sec >= 45.0
    default = GoalOrchestrator()
    assert default.planning_timeout_sec >= 45.0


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
    with patch("cli.commands.chat.GoalOrchestrator") as mock_orch_cls:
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
        objective="escribir un libro de calculo avanzado en el directorio de destino",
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
    orchestrator = GoalOrchestrator()
    planner = _planner_payload(
        "Algebra Lineal",
        "~/Documents/Algebra",
        150,
        [(f"Capítulo {index}: {title}", "Eje") for index, title in enumerate(
            ["Vectores", "Bases"], start=1)],
        profile="stem",
    )
    with patch("urllib.request.urlopen", side_effect=_fake_master(planner)):
        plan = orchestrator.decompose(
            "escribir un libro de algebra lineal de 15 capitulos en formato .md"
        )
    assert len(plan.tasks) >= 2
    # The shared block is the profile directives plus the plan constants: it is
    # the common prefix of every prompt of the plan.
    shared = plan.tasks[0].prompt.split("## Capítulo:")[0]
    assert shared, "the plan must build a shared prefix"
    assert all(task.prompt.startswith(shared) for task in plan.tasks)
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


def test_sanitize_markdown_output_strips_outer_fences() -> None:
    """Accidental outer code fences emitted by LLMs must be stripped."""
    orchestrator = GoalOrchestrator()

    # Case 1: ```markdown ... ```
    raw_md = "```markdown\n# Capítulo 2\nContenido de prueba\n```"
    assert orchestrator._sanitize_markdown_output(raw_md) == "# Capítulo 2\nContenido de prueba"

    # Case 2: ```{=latex} ... ```
    raw_latex = "```{=latex}\n# Capítulo 4\nEcuación: $\\nabla f$\n```"
    assert orchestrator._sanitize_markdown_output(raw_latex) == "# Capítulo 4\nEcuación: $\\nabla f$"

    # Case 3: Clean markdown without outer fences preserved untouched
    clean_text = "# Capítulo 1\n```python\nprint('code block inside')\n```"
    assert orchestrator._sanitize_markdown_output(clean_text) == clean_text


def test_outline_payload_uses_the_configured_model() -> None:
    """The chapter-outline request must carry the single configured model identity."""
    orchestrator = GoalOrchestrator()
    captured: list[dict[str, Any]] = []

    def _urlopen(request: Any, *args: Any, **kwargs: Any) -> MagicMock:
        captured.append(json.loads(request.data.decode("utf-8")))
        outline = [{"title": f"Capítulo {i}", "focus": "Eje"} for i in range(1, 4)]
        response = MagicMock()
        response.read.return_value = json.dumps(
            {"choices": [{"message": {"content": json.dumps(outline)}}]}
        ).encode("utf-8")
        response.__enter__.return_value = response
        return response

    # Patching the identity proves the payload reads it instead of a literal.
    with patch("reasoning.goal.planning.MAIN_MODEL", "sentinel-model"), \
         patch("urllib.request.urlopen", side_effect=_urlopen):
        result = orchestrator._generate_subtopics_from_llm("tema", 3)

    assert result is not None
    assert captured, "the outline request must have been sent"
    assert captured[0]["model"] == "sentinel-model"
