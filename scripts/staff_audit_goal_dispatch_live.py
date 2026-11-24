#!/usr/bin/env python3
"""Live validation of the hybrid goal dispatch and the prefix cache.

Runs a small real goal (a few chapters) against the live GPU master and CPU
worker pool and reports what the dispatch and the prefix cache actually did:
how many chapters each backend absorbed, the cluster speedup and the prefix
cache hit rate measured during the run.

Usage:
    python3 scripts/staff_audit_goal_dispatch_live.py [chapters] [output_json]
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasoning.goal_orchestrator import (  # noqa: E402
    GoalOrchestrator,
    GoalProgressSnapshot,
    probe_prefix_cache,
)


def main() -> int:
    chapters = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out_path = Path(
        sys.argv[2] if len(sys.argv) > 2 else "data/audit/staff_audit_goal_dispatch_live.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    orchestrator = GoalOrchestrator(max_workers=4)
    target_dir = tempfile.mkdtemp(prefix="synap_goal_dispatch_")
    plan = orchestrator.decompose(
        f"escribir un libro de algebra lineal de {chapters} capitulos en formato .md "
        f"con formulas y ejercicios resueltos. Dejar el resultado en {target_dir}"
    )
    plan.min_total_words = 0
    plan.estimated_pages = 0

    snapshots: list[GoalProgressSnapshot] = []

    def on_snapshot(snap: Any, *args: Any) -> None:
        if isinstance(snap, GoalProgressSnapshot):
            snapshots.append(snap)

    before_cache = probe_prefix_cache((orchestrator.master_url, orchestrator.worker_url))
    started = time.perf_counter()
    result = orchestrator.execute(plan, progress_callback=on_snapshot)
    elapsed = time.perf_counter() - started
    after_cache = probe_prefix_cache((orchestrator.master_url, orchestrator.worker_url))

    per_worker: dict[str, int] = {}
    for task in plan.tasks:
        per_worker[task.assigned_worker or "unassigned"] = (
            per_worker.get(task.assigned_worker or "unassigned", 0) + 1
        )
    report = {
        "chapters": len(plan.tasks),
        "target_dir": target_dir,
        "elapsed_sec": round(elapsed, 2),
        "success": result.success,
        "tasks_completed": result.tasks_completed,
        "tasks_failed": result.tasks_failed,
        "per_worker": per_worker,
        "gpu_tasks_absorbed": snapshots[-1].gpu_tasks_absorbed if snapshots else 0,
        "cpu_tasks_absorbed": snapshots[-1].cpu_tasks_absorbed if snapshots else 0,
        "effective_speedup_ratio": snapshots[-1].effective_speedup_ratio if snapshots else 1.0,
        "prefix_cache_hit_rate": after_cache,
        "prefix_cache_hit_rate_before": before_cache,
        "words_written": sum(t.words_written for t in plan.tasks),
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
