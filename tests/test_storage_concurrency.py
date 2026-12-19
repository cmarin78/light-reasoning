"""Concurrency contract of the embedded Kùzu graph engine.

The AEL invariant ``single_writer_graph`` promises that writes to the KùzuDB
connection are serialized through one lock while reading threads use their own
connections. These tests keep eight reader threads and one writer on a single
engine and assert the three observable consequences of that promise:

* neither the readers nor the writer raise;
* the visible row count is monotonic (a commit is never rolled back or lost);
* a reader never observes a partially applied batch, and fully visible
  batches always form a prefix of the committed ones.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.kuzu_graph import KuzuGraphEngine

BATCH_SIZE = 6
BATCHES = 25
READERS = 8
JOIN_TIMEOUT_SEC = 120.0


def _concept_rows(batch: int) -> list[tuple[str, str, str, str, float]]:
    """Return one batch of concept rows, all sharing the batch prefix."""
    return [
        (f"b{batch:03d}_{index}", f"concept {batch} {index}", "concurrency", "ACTIVE", 0.0)
        for index in range(BATCH_SIZE)
    ]


def _visible_batches(ids: set[str]) -> tuple[list[int], list[tuple[int, int]]]:
    """Split the batch ids into fully visible batches and torn ones."""
    complete: list[int] = []
    torn: list[tuple[int, int]] = []
    for batch in range(BATCHES):
        present = sum(
            1 for index in range(BATCH_SIZE) if f"b{batch:03d}_{index}" in ids
        )
        if present == BATCH_SIZE:
            complete.append(batch)
        elif present:
            torn.append((batch, present))
    return complete, torn


def test_concurrent_readers_never_observe_a_partial_batch(tmp_path: Path) -> None:
    """Eight readers and one writer share the engine without torn reads."""
    engine = KuzuGraphEngine(
        db_path=str(tmp_path / "kuzu"), buffer_pool_gb=1, num_threads=4
    )
    stop = threading.Event()
    failures: list[BaseException] = []
    partial: list[tuple[int, int]] = []
    out_of_order: list[tuple[int, list[int]]] = []
    per_reader_counts: list[list[int]] = [[] for _ in range(READERS)]
    collected = threading.Lock()
    # Every reader and the writer start together: the test would be vacuous if
    # the readers only ran after the writer had already finished.
    start = threading.Barrier(READERS + 1)

    def reader(slot: int) -> None:
        try:
            start.wait(timeout=JOIN_TIMEOUT_SEC)
            while not stop.is_set():
                ids = {
                    str(row[0])
                    for row in engine.fetch_query("MATCH (c:Concept) RETURN c.id")
                }
                complete, torn = _visible_batches(ids)
                with collected:
                    per_reader_counts[slot].append(len(ids))
                    partial.extend(torn)
                    if complete != list(range(len(complete))):
                        out_of_order.append((slot, complete))
                # Exercise the other read helpers on the same per-thread
                # connection: counts and the bounded concept listing.
                engine.count_rows("Concept")
                engine.fetch_concepts(limit=4)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            failures.append(exc)

    def writer() -> None:
        try:
            start.wait(timeout=JOIN_TIMEOUT_SEC)
            for batch in range(BATCHES):
                # One logical batch made of many statements: the six concepts
                # and their edge must commit together, so a reader never sees
                # half of them.
                with engine.transaction():
                    for concept_id, name, domain, state, penalty in _concept_rows(batch):
                        engine.upsert_concept(concept_id, name, domain, state, penalty)
                    engine.link_concepts(f"b{batch:03d}_0", f"b{batch:03d}_1")
        except BaseException as exc:  # noqa: BLE001 - asserted below
            failures.append(exc)
        finally:
            stop.set()

    readers = [
        threading.Thread(target=reader, args=(slot,), name=f"reader-{slot}")
        for slot in range(READERS)
    ]
    writer_thread = threading.Thread(target=writer, name="writer")
    for thread in readers:
        thread.start()
    writer_thread.start()
    writer_thread.join(timeout=JOIN_TIMEOUT_SEC)
    for thread in readers:
        thread.join(timeout=JOIN_TIMEOUT_SEC)

    try:
        assert not writer_thread.is_alive(), "the writer did not finish"
        assert not any(thread.is_alive() for thread in readers), "a reader did not finish"
        assert failures == [], f"a worker raised: {failures!r}"
        assert partial == [], f"readers observed torn batches: {partial!r}"
        assert out_of_order == [], f"readers observed non-prefix batches: {out_of_order!r}"
        for slot, counts in enumerate(per_reader_counts):
            assert counts == sorted(counts), (
                f"reader-{slot} observed a decreasing row count: {counts!r}"
            )
        assert any(
            count < BATCHES * BATCH_SIZE
            for counts in per_reader_counts
            for count in counts
        ), "no reader overlapped the writer: the test would be vacuous"
        assert engine.count_rows("Concept") == BATCHES * BATCH_SIZE, (
            "every committed batch must remain visible"
        )
    finally:
        engine.close()

    # Closing the engine must release the database lock: the same path is
    # reopened and the committed rows are still there.
    reopened = KuzuGraphEngine(
        db_path=str(tmp_path / "kuzu"), buffer_pool_gb=1, num_threads=4
    )
    try:
        assert reopened.count_rows("Concept") == BATCHES * BATCH_SIZE
    finally:
        reopened.close()
