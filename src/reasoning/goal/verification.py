"""Verification concern: deterministic evidence audit of the goal output."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from reasoning.goal.models import WORDS_PER_PAGE, GoalPlan, GoalVerificationReport


class VerificationMixin:
    """Verification concern of :class:`GoalOrchestrator`."""

    def verify(self, plan: GoalPlan) -> GoalVerificationReport:
        """Inspect disk directly and verify deterministic assertions."""
        files_checked = len(plan.tasks)
        files_present = 0
        empty_files: list[str] = []
        under_length_files: list[str] = []
        total_words = 0
        total_bytes = 0
        details: list[dict[str, Any]] = []

        for task in plan.tasks:
            path = Path(task.path)
            if not path.exists():
                details.append({
                    "task_id": task.task_id,
                    "filename": task.filename,
                    "exists": False,
                    "bytes": 0,
                    "words": 0,
                    "status": "missing",
                })
                continue

            files_present += 1
            file_size = path.stat().st_size
            total_bytes += file_size

            if file_size == 0:
                empty_files.append(task.filename)
                details.append({
                    "task_id": task.task_id,
                    "filename": task.filename,
                    "exists": True,
                    "bytes": 0,
                    "words": 0,
                    "status": "empty",
                })
                continue

            try:
                content = path.read_text(encoding="utf-8")
                words = len(content.split())
            except Exception:  # noqa: BLE001
                words = 0

            total_words += words
            if words < (task.min_words // 2):
                under_length_files.append(task.filename)

            details.append({
                "task_id": task.task_id,
                "filename": task.filename,
                "exists": True,
                "bytes": file_size,
                "words": words,
                "status": "ok" if words >= (task.min_words // 2) else "under_length",
            })

        estimated_pages = round(total_words / WORDS_PER_PAGE, 1)

        # Deterministic Pass Criteria:
        # 1. No empty files.
        # 2. All files present.
        # 3. Minimum word threshold satisfied (at least 60% of target).
        min_acceptable_words = int(plan.min_total_words * 0.6)
        passed = (
            files_present == files_checked
            and len(empty_files) == 0
            and total_words >= min_acceptable_words
        )

        return GoalVerificationReport(
            passed=passed,
            files_checked=files_checked,
            files_present=files_present,
            empty_files=empty_files,
            under_length_files=under_length_files,
            total_words=total_words,
            total_bytes=total_bytes,
            estimated_pages=estimated_pages,
            details=details,
        )

    @staticmethod
    def _sanitize_markdown_output(content: str) -> str:
        """Strip accidental wrapping code block fences emitted by models."""
        text = content.strip()
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                first_line = text[:first_newline].strip()
                if re.match(r"^```(?:markdown|md|latex|{=latex}|text)?$", first_line, re.IGNORECASE):
                    trailing_fence = text.rfind("\n```")
                    if trailing_fence > first_newline:
                        text = text[first_newline + 1 : trailing_fence].strip()
                    elif text.endswith("```"):
                        text = text[first_newline + 1 : -3].strip()
                    else:
                        text = text[first_newline + 1 :].strip()
        return text
