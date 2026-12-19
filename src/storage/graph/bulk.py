"""Bulk staging helpers shared by the write aggregates."""

from __future__ import annotations

import csv
import os
import tempfile
from typing import Any, Sequence

from .base import GraphPrimitives


class BulkGraphMixin(GraphPrimitives):
    """Staging-table helpers shared by the aggregate mixins."""

    def _stage(
        self,
        table: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
    ) -> None:
        """Replace the content of a scratch table with ``rows``."""
        self._execute(f"MATCH (p:{table}) DELETE p")
        if rows:
            self._copy_into_table(table, columns, rows)

    def _stage_weight_rows(
        self,
        rows: Sequence[tuple[str, str, float, float, int]],
    ) -> None:
        """Stage correlation edges for the join-based update statements."""
        self._stage(
            "__synap_stage_weight",
            ("id", "src", "tgt", "weight", "decay_lambda", "last_co_activation"),
            [
                [
                    str(index),
                    source,
                    target,
                    weight,
                    decay_lambda,
                    last_co_activation,
                ]
                for index, (source, target, weight, decay_lambda, last_co_activation)
                in enumerate(rows)
            ],
        )

    def _copy_into_table(
        self,
        table: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
    ) -> None:
        """Bulk-load rows into a node table through KùzuDB's ``COPY`` loader."""
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            suffix=".csv",
            prefix="synap_stage_",
            delete=False,
            encoding="utf-8",
        )
        path = handle.name
        try:
            writer = csv.writer(handle)
            writer.writerow(list(columns))
            writer.writerows(rows)
            handle.close()
            self._execute(f"COPY {table} FROM '{path}' (HEADER)")
        finally:
            handle.close()
            try:
                os.unlink(path)
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass

    def _copy_edges(
        self,
        pairs: Sequence[tuple[str, str, float, float, int]],
        timestamp: int,
    ) -> None:
        """Bulk-load new edges through KùzuDB's ``COPY`` loader."""
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            suffix=".csv",
            prefix="agy_edges_",
            delete=False,
            encoding="utf-8",
        )
        path = handle.name
        try:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "source_id",
                    "target_id",
                    "weight",
                    "decay_lambda",
                    "last_co_activation",
                    "co_occurrences",
                ]
            )
            for source, target, weight, decay_lambda, last_co_activation in pairs:
                writer.writerow(
                    [
                        source,
                        target,
                        weight,
                        decay_lambda,
                        last_co_activation or timestamp,
                        1,
                    ]
                )
            handle.close()
            with self._transaction():
                self._execute(f"COPY CORRELATES_WITH FROM '{path}' (HEADER)")
        finally:
            handle.close()
            try:
                os.unlink(path)
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass
