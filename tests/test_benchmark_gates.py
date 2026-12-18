"""Unit tests for the 2.5M benchmark SLA gates and extraction density.

The benchmark script cannot run without the live stack, so the pure helpers it
exports are loaded by path and exercised here. Run with
``python -m pytest tests/test_benchmark_gates.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_BENCHMARK_PATH = Path(__file__).resolve().parent / "stress" / "benchmark_2_5m_full_stack.py"


def _load_benchmark() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_2_5m_full_stack", _BENCHMARK_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCH = _load_benchmark()


def _metrics(
    fast_path_p95_ms: float = 10.0,
    gpu_speed_tps: float = 30.0,
    gpu_ttft_warm_ms: float = 100.0,
) -> dict[str, float]:
    return {
        "fast_path_p95_ms": fast_path_p95_ms,
        "gpu_speed_tps": gpu_speed_tps,
        "gpu_ttft_warm_ms": gpu_ttft_warm_ms,
    }


def test_all_gates_pass_inside_the_promises() -> None:
    results = BENCH.evaluate_slas(_metrics())
    assert BENCH.slas_passed(results)
    assert [result["gate"] for result in results] == [
        "fast_path_p95",
        "generation_throughput",
        "warm_ttft",
    ]


def test_limits_are_inclusive() -> None:
    results = BENCH.evaluate_slas(
        _metrics(fast_path_p95_ms=50.0, gpu_speed_tps=20.0, gpu_ttft_warm_ms=800.0)
    )
    assert BENCH.slas_passed(results)


@pytest.mark.parametrize(
    ("metric", "value", "failing_gate"),
    [
        ("fast_path_p95_ms", 50.01, "fast_path_p95"),
        ("gpu_speed_tps", 19.99, "generation_throughput"),
        ("gpu_ttft_warm_ms", 800.01, "warm_ttft"),
    ],
)
def test_each_gate_fails_just_past_its_limit(metric: str, value: float, failing_gate: str) -> None:
    results = BENCH.evaluate_slas({**_metrics(), metric: value})
    by_gate = {result["gate"]: result for result in results}
    assert by_gate[failing_gate]["passed"] is False
    assert not BENCH.slas_passed(results)


def test_missing_metric_fails_closed() -> None:
    results = BENCH.evaluate_slas({"fast_path_p95_ms": 1.0})
    failed = {result["metric"]: result for result in results if not result["passed"]}
    assert set(failed) == {"gpu_speed_tps", "gpu_ttft_warm_ms"}
    assert all(result["value"] is None for result in failed.values())


def test_evaluation_does_not_mutate_the_metrics() -> None:
    metrics = _metrics()
    snapshot = dict(metrics)
    BENCH.evaluate_slas(metrics)
    assert metrics == snapshot


def test_extraction_density() -> None:
    assert BENCH.extraction_density(36, 4013) == pytest.approx(36 / 4013)
    assert BENCH.extraction_density(5, 0) == 0.0
