#!/usr/bin/env python3
"""Comprehensive test suite for the Universal Workspace Indexer & Multi-Format Explorer.

Tests cover:
1. Multi-format project ingestion (.py, .ts, .csv, .json, .jsonl, .txt, .md, .log) across 120+ files.
2. Incremental Blake2b delta hashing (skipping unchanged files, re-indexing modified files).
3. Tier 0 Atlas (workspace_map): structural overview, directory breakdown, and data schema catalog.
4. Tier 1 Compass (workspace_query):
   - mode='sql': DuckDB analytical aggregations over .csv and .jsonl datasets + read-only security guard.
   - mode='graph': Code symbol, signature, and import graph search across Python and TypeScript.
   - mode='semantic': CPU Cross-Encoder reranked chunk search across .txt, .md, and .log files.
5. Tier 2 Microscope (workspace_inspect): surgical line slicing, 150-line cap enforcement, and symbol jump.
6. MCPRegistry integration for workspace_index, workspace_map, workspace_query, and workspace_inspect.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcp import default_registry  # noqa: E402
from workspace.indexer import (  # noqa: E402
    MAX_INSPECT_LINES,
    MAX_SEMANTIC_CANDIDATES,
    SEMANTIC_RERANK_TOP_K,
    WorkspaceIndexer,
    _prefilter_candidates,
)


def _build_synthetic_multi_format_project(root: Path, bulk_txt_count: int = 110) -> None:
    """Populate a synthetic workspace with code, CSV, JSON, JSONL, Markdown, TXT, and logs."""
    # 1. Python source code
    src_dir = root / "src" / "payments"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "processor.py").write_text(
        '"""Payment processing engine with fraud detection."""\n\n'
        "import hashlib\n"
        "from decimal import Decimal\n\n"
        "class PaymentProcessor:\n"
        '    """Handles credit card authorization and settlement."""\n\n'
        "    def __init__(self, merchant_id: str) -> None:\n"
        "        self.merchant_id = merchant_id\n\n"
        "    def authorize(self, amount: float, currency: str = 'USD') -> bool:\n"
        '        """Authorize a payment transaction if below fraud threshold."""\n'
        "        digest = hashlib.sha256(self.merchant_id.encode()).hexdigest()\n"
        "        return amount > 0 and amount < 50000.0 and bool(digest)\n\n"
        "def reconcile_ledger(batch_id: int) -> dict[str, int]:\n"
        '    """Reconcile daily settlement batches."""\n'
        "    return {'batch_id': batch_id, 'settled': 1}\n",
        encoding="utf-8",
    )

    # 2. TypeScript source code
    web_dir = root / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    (web_dir / "client.ts").write_text(
        "import { HttpClient } from './http';\n\n"
        "export class CheckoutGateway {\n"
        "  async submitOrder(orderId: string): Promise<boolean> {\n"
        "    return true;\n"
        "  }\n"
        "}\n\n"
        "export async function validateCartToken(token: string): Promise<boolean> {\n"
        "  return token.length > 10;\n"
        "}\n",
        encoding="utf-8",
    )

    # 3. Structured Tabular CSV dataset
    data_dir = root / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_lines = ["transaction_id,customer,region,status,amount"]
    csv_lines.append("tx_001,Alice,LATAM,COMPLETED,1200.50")
    csv_lines.append("tx_002,Bob,LATAM,FAILED,15400.00")
    csv_lines.append("tx_003,Carlos,LATAM,FAILED,8900.00")
    csv_lines.append("tx_004,Diana,EU,COMPLETED,3400.00")
    csv_lines.append("tx_005,Elena,NA,FAILED,22000.00")
    (data_dir / "transactions_2026.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # 4. JSONL dataset & JSON configuration
    jsonl_lines = [
        json.dumps({"event_id": 1, "service": "auth", "latency_ms": 14.2, "ok": True}),
        json.dumps({"event_id": 2, "service": "billing", "latency_ms": 240.8, "ok": False}),
        json.dumps({"event_id": 3, "service": "billing", "latency_ms": 190.4, "ok": True}),
    ]
    (data_dir / "telemetry_events.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    (root / "config.json").write_text(
        json.dumps(
            {
                "cluster_name": "synap-prod-ar",
                "max_retry_attempts": 5,
                "SupportedRegions": ["AR", "UY", "CL"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 5. Markdown documentation & long file for line slicing
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "architecture_notes.md").write_text(
        "# Robotics Telemetry Protocol\n\n"
        "The ROS2 bridge communicates over UDP port 14550 using quaternion state vectors.\n\n"
        "## Emergency Stop Invariant\n\n"
        "If lidar heartbeat latency exceeds 120ms, the actuator controller triggers hardware brake.\n",
        encoding="utf-8",
    )

    long_lines = [f"Log entry {i:04d}: system nominal" for i in range(1, 301)]
    (docs_dir / "system_audit.log").write_text("\n".join(long_lines) + "\n", encoding="utf-8")

    # 6. Bulk text files (110+ files) to verify scale without saturation
    notes_dir = root / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(bulk_txt_count):
        (notes_dir / f"field_report_{idx:03d}.txt").write_text(
            f"Field report #{idx}: routine sensor calibration completed in sector {idx % 7}.\n",
            encoding="utf-8",
        )


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Build a valid single-font PDF whose pages carry the given text lines."""
    objects: list[bytes] = []
    font_obj_num = 3 + 2 * len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    for index, page_text in enumerate(pages):
        page_num = 3 + 2 * index
        content_num = page_num + 1
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_num} 0 R "
                f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> >>"
            ).encode()
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_workspace_pdf_pages_are_indexed_as_semantic_chunks(tmp_path: Path) -> None:
    """PDF documents are ingested as page-referenced semantic chunks."""
    pytest.importorskip("pypdf")

    ws_dir = tmp_path / "project"
    docs_dir = ws_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "architecture.pdf").write_bytes(
        _build_minimal_pdf(
            [
                "Synap architecture overview and design rationale",
                "The workspace indexer supports progressive zoom over documents",
                "Audit findings and remediation notes",
            ]
        )
    )
    (ws_dir / "notes.md").write_text("# Notes\n", encoding="utf-8")

    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")
    res = indexer.index_workspace(ws_dir)
    assert res["status"] == "success"
    assert res["modality_counts"]["pdf"] == 1
    assert res["pdf_errors"] == []

    cached = indexer._load_cached(ws_dir)
    assert cached is not None
    fmeta = cached["files"]["docs/architecture.pdf"]
    assert fmeta["modality"] == "pdf"
    assert fmeta["page_count"] == 3
    chunks = fmeta["chunks"]
    assert len(chunks) == 3
    assert chunks[0]["page"] == 1
    assert chunks[0]["start_line"] == 1
    assert chunks[2]["page"] == 3
    assert "design rationale" in chunks[0]["text"]
    assert "docs/architecture.pdf" in chunks[0]["text"]

    # Tier-1 semantic search must reach the PDF page content.
    semantic = indexer.query(
        "progressive zoom over documents",
        path=ws_dir,
        mode="semantic",
        top_k=5,
    )
    assert semantic["status"] == "success"
    hits = [r for r in semantic["results"] if r.get("file") == "docs/architecture.pdf"]
    assert hits, "the PDF page must be retrievable through semantic search"

    # Tier-2 inspection reads the requested page range.
    inspection = indexer.inspect("docs/architecture.pdf", start_line=2, end_line=3, workspace_path=ws_dir)
    assert inspection["status"] == "success"
    assert inspection["total_pages"] == 3
    assert inspection["start_page"] == 2
    assert "[page 2]" in inspection["content"]
    assert "[page 3]" in inspection["content"]
    assert "remediation notes" in inspection["content"]

    # Tier-0 atlas lists the PDF among the documentation files.
    atlas = indexer.get_map(ws_dir)
    assert any(f["file"] == "docs/architecture.pdf" for f in atlas["text_and_docs"])


def test_workspace_pdf_degrades_when_parser_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without pypdf the PDF is still indexed but reports a clear, actionable error."""
    ws_dir = tmp_path / "project"
    docs_dir = ws_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "manual.pdf").write_bytes(_build_minimal_pdf(["Manual content"]))

    monkeypatch.setitem(sys.modules, "pypdf", None)

    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")
    res = indexer.index_workspace(ws_dir)
    assert res["status"] == "success"
    assert res["modality_counts"]["pdf"] == 1
    assert len(res["pdf_errors"]) == 1
    assert "pypdf" in res["pdf_errors"][0]["error"]

    cached = indexer._load_cached(ws_dir)
    assert cached is not None
    fmeta = cached["files"]["docs/manual.pdf"]
    assert fmeta["chunks"] == []
    assert "pypdf" in fmeta["pdf_error"]

    inspection = indexer.inspect("docs/manual.pdf", workspace_path=ws_dir)
    assert inspection["status"] == "error"
    assert "pypdf" in inspection["error"]


def test_workspace_multi_format_indexing_and_incremental_delta(tmp_path: Path) -> None:
    """WorkspaceIndexer indexes 115+ multi-format files and reuses Blake2b cache on warm runs."""
    ws_dir = tmp_path / "project"
    cache_dir = tmp_path / "cache"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=110)

    indexer = WorkspaceIndexer(cache_dir=cache_dir)

    # Cold index
    res1 = indexer.index_workspace(ws_dir)
    assert res1["status"] == "success"
    assert res1["total_files"] == 117
    assert res1["newly_indexed"] == 117
    assert res1["reused_cached"] == 0
    assert res1["modality_counts"]["code"] == 2
    assert res1["modality_counts"]["tabular"] == 1
    assert res1["modality_counts"]["json"] == 2
    assert res1["modality_counts"]["text"] == 112
    assert res1["total_symbols"] >= 5
    assert res1["total_schemas"] == 3

    # Warm incremental index (0 files changed -> all 117 reused from Blake2b cache)
    res2 = indexer.index_workspace(ws_dir)
    assert res2["status"] == "success"
    assert res2["newly_indexed"] == 0
    assert res2["reused_cached"] == 117

    # Modify exactly 1 file -> 1 newly indexed, 116 reused
    (ws_dir / "notes" / "field_report_000.txt").write_text(
        "Updated report #0: critical anomaly detected in gyroscope.\n",
        encoding="utf-8",
    )
    res3 = indexer.index_workspace(ws_dir)
    assert res3["newly_indexed"] == 1
    assert res3["reused_cached"] == 116


def test_workspace_tier0_map_and_schemas(tmp_path: Path) -> None:
    """workspace_map returns a compact structural atlas including overview, docstrings, and CSV/JSON schemas."""
    ws_dir = tmp_path / "project"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=25)
    # Add an .egg-info directory that must be ignored and a test file that must be separated
    egg_dir = ws_dir / "pkg.egg-info"
    egg_dir.mkdir(parents=True, exist_ok=True)
    (egg_dir / "SOURCES.txt").write_text("ignored\n", encoding="utf-8")
    tests_dir = ws_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_processor.py").write_text(
        "def test_a() -> None: pass\ndef test_b() -> None: pass\n", encoding="utf-8"
    )

    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")

    atlas = indexer.get_map(ws_dir)
    assert atlas["status"] == "success"
    assert atlas["total_files"] == 33
    assert len(atlas["project_overview"]) >= 1
    assert atlas["test_suite_summary"]["test_file_count"] == 1
    # Production files appear before test files in key_code_files
    assert atlas["key_code_files"][0]["file"] == "src/payments/processor.py"
    assert "fraud detection" in atlas["key_code_files"][0].get("docstring", "")

    schemas = {s["table_alias"]: s for s in atlas["data_schemas_catalog"]}
    assert "transactions_2026" in schemas
    assert schemas["transactions_2026"]["row_count"] == 5
    assert any("amount" in col for col in schemas["transactions_2026"]["columns"])
    assert "telemetry_events" in schemas


def test_workspace_tier1_sql_analytical_queries_and_security(tmp_path: Path) -> None:
    """workspace_query(mode='sql') runs DuckDB aggregations over CSV/JSONL and blocks mutations."""
    ws_dir = tmp_path / "project"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=10)
    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")

    # Analytical SQL aggregation over CSV table alias
    sql_res = indexer.query(
        "SELECT region, COUNT(*) AS failed_cnt, SUM(amount) AS total_failed "
        "FROM transactions_2026 WHERE status = 'FAILED' GROUP BY region ORDER BY total_failed DESC",
        path=ws_dir,
        mode="auto",
    )
    assert sql_res["status"] == "success"
    assert sql_res["mode"] == "sql"
    assert sql_res["row_count"] == 2
    rows = sql_res["rows"]
    assert rows[0]["region"] == "LATAM"
    assert rows[0]["failed_cnt"] == 2
    assert float(rows[0]["total_failed"]) == 24300.0

    # Analytical SQL over JSONL table alias
    jsonl_res = indexer.query(
        "SELECT service, ROUND(AVG(latency_ms), 1) AS avg_lat FROM telemetry_events GROUP BY service ORDER BY avg_lat DESC",
        path=ws_dir,
        mode="sql",
    )
    assert jsonl_res["status"] == "success"
    assert jsonl_res["rows"][0]["service"] == "billing"

    # Security guard: destructive SQL must be rejected
    blocked = indexer.query("DROP TABLE transactions_2026", path=ws_dir, mode="sql")
    assert blocked["status"] == "error"
    assert "Security boundary" in blocked["error"]


def test_workspace_tier1_graph_and_semantic_queries(tmp_path: Path) -> None:
    """workspace_query supports symbol graph search and semantic text chunk search."""
    ws_dir = tmp_path / "project"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=30)
    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")

    # Graph mode: find PaymentProcessor.authorize symbol
    graph_res = indexer.query("authorize payment fraud", path=ws_dir, mode="graph", top_k=3)
    assert graph_res["status"] == "success"
    assert graph_res["mode"] == "graph"
    assert graph_res["total_found"] >= 1
    top_sym = graph_res["results"][0]
    assert "authorize" in top_sym["symbol"]
    assert "src/payments/processor.py" in top_sym["file"]

    # Semantic mode: find lidar heartbeat emergency brake in markdown docs
    sem_res = indexer.query(
        "lidar heartbeat latency actuator hardware brake",
        path=ws_dir,
        mode="semantic",
        top_k=3,
    )
    assert sem_res["status"] == "success"
    assert sem_res["mode"] == "semantic"
    assert any("architecture_notes.md" in r["file"] for r in sem_res["results"])


def test_semantic_query_bounds_the_cross_encoder_pool(tmp_path: Path) -> None:
    """The semantic query must cap the candidates that reach the cross-encoder."""
    ws_dir = tmp_path / "project"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=60)
    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")

    result = indexer.query(
        "lidar heartbeat latency actuator hardware brake",
        path=ws_dir,
        mode="semantic",
        top_k=5,
    )
    assert result["status"] == "success"
    assert result["candidates_scored"] > 0
    assert result["candidates_reranked"] <= SEMANTIC_RERANK_TOP_K
    assert result["candidates_reranked"] <= MAX_SEMANTIC_CANDIDATES
    assert result["candidates_truncated"] == (
        result["candidates_scored"] > result["candidates_reranked"]
    )
    # The bounded retrieval must still surface the relevant document.
    assert any("architecture_notes.md" in r["file"] for r in result["results"])


def test_semantic_prefilter_keeps_the_relevant_candidates(tmp_path: Path) -> None:
    """The cheap pre-filter must rank the relevant chunk inside the shortlist."""
    snippets = [
        "unrelated boilerplate about configuration files",
        "the workspace indexer extracts PDF pages into page-bounded chunks",
        "more unrelated text about database schemas",
        "PDF documents are chunked with pypdf page extraction",
    ]
    shortlist = _prefilter_candidates("how are PDF documents chunked?", snippets, 64)
    assert len(shortlist) == 4
    assert shortlist[0] in (1, 3)
    assert shortlist[1] in (1, 3)


def test_index_excludes_transient_clones_and_runtime_subtrees(tmp_path: Path) -> None:
    """Cloned audit targets and runtime state must never enter the index."""
    ws_dir = tmp_path / "project"
    (ws_dir / "src").mkdir(parents=True, exist_ok=True)
    (ws_dir / "src" / "app.py").write_text("print('app')\n", encoding="utf-8")

    clone = ws_dir / "lazydocker_repo"
    clone.mkdir()
    (clone / ".git").mkdir()
    (clone / "main.go").write_text("package main\n", encoding="utf-8")

    targets = ws_dir / "data" / "audit_targets" / "flask"
    targets.mkdir(parents=True)
    (targets / "flask.py").write_text("print('flask')\n", encoding="utf-8")

    runtime = ws_dir / "data" / "threads"
    runtime.mkdir(parents=True)
    (runtime / "thread.json").write_text('{"id": "t1"}\n', encoding="utf-8")

    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")
    result = indexer.index_workspace(ws_dir)
    assert result["status"] == "success"

    cached = indexer._load_cached(ws_dir)
    assert cached is not None
    indexed = set(cached["files"])
    assert "src/app.py" in indexed
    assert not any("lazydocker_repo" in path for path in indexed)
    assert not any("audit_targets" in path for path in indexed)
    assert not any(path.startswith("data/threads") for path in indexed)


def test_workspace_tier2_inspect_line_cap_and_symbol_jump(tmp_path: Path) -> None:
    """workspace_inspect jumps to exact symbol lines and caps large range reads at 150 lines."""
    ws_dir = tmp_path / "project"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=5)
    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")
    indexer.index_workspace(ws_dir)

    # Symbol jump
    sym_view = indexer.inspect(
        "src/payments/processor.py",
        symbol="authorize",
        workspace_path=ws_dir,
    )
    assert sym_view["status"] == "success"
    assert sym_view["matched_symbol"] is not None
    assert sym_view["matched_symbol"]["name"] == "PaymentProcessor.authorize"
    assert "def authorize" in sym_view["content"]

    # Line cap enforcement on 300-line log file
    capped_view = indexer.inspect(
        "docs/system_audit.log",
        start_line=1,
        end_line=300,
        workspace_path=ws_dir,
    )
    assert capped_view["status"] == "success"
    assert capped_view["total_lines"] == 300
    assert capped_view["lines_returned"] == MAX_INSPECT_LINES


def test_mcp_registry_workspace_tools_integration(tmp_path: Path) -> None:
    """All four workspace tools are registered in default_registry and execute cleanly."""
    ws_dir = tmp_path / "mcp_ws"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=5)

    for tool_name in ("workspace_index", "workspace_map", "workspace_query", "workspace_inspect"):
        assert tool_name in default_registry.tool_names

    idx_res = default_registry.execute("workspace_index", {"path": str(ws_dir)})
    assert idx_res["status"] == "success"

    map_res = default_registry.execute("workspace_map", {"path": str(ws_dir)})
    assert map_res["status"] == "success"

    q_res = default_registry.execute(
        "workspace_query",
        {"query": "SELECT COUNT(*) AS cnt FROM transactions_2026", "path": str(ws_dir), "mode": "sql"},
    )
    assert q_res["status"] == "success"
    assert q_res["rows"][0]["cnt"] == 5

    insp_res = default_registry.execute(
        "workspace_inspect",
        {"file_path": "config.json", "workspace_path": str(ws_dir)},
    )
    assert insp_res["status"] == "success"
    assert "synap-prod-ar" in insp_res["content"]


def test_workspace_smart_active_root_and_fallback_resolution(tmp_path: Path) -> None:
    """WorkspaceIndexer remembers the active root when subsequent calls use default path='.'."""
    ws_dir = tmp_path / "project_alpha"
    _build_synthetic_multi_format_project(ws_dir, bulk_txt_count=3)
    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")

    # Step 1: Call get_map with explicit path -> sets active_root
    map_res = indexer.get_map(ws_dir)
    assert map_res["status"] == "success"

    # Step 2: Call inspect with default workspace_path='.' -> resolves against active_root
    insp = indexer.inspect("config.json")
    assert insp["status"] == "success"
    assert "synap-prod-ar" in insp["content"]


def test_workspace_write_and_exec_integration(tmp_path: Path) -> None:
    """workspace_write creates files and workspace_exec executes safe tests."""
    ws_dir = tmp_path / "sandbox_project"
    ws_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write Python module
    code = (
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    res_w1 = default_registry.execute(
        "workspace_write",
        {"file_path": "math_mod.py", "content": code, "workspace_path": str(ws_dir)},
    )
    assert res_w1["status"] == "success"
    assert (ws_dir / "math_mod.py").is_file()

    # 2. Write unit test
    test_code = (
        "import unittest\n"
        "from math_mod import add\n\n"
        "class TestMath(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    res_w2 = default_registry.execute(
        "workspace_write",
        {"file_path": "test_math.py", "content": test_code, "workspace_path": str(ws_dir)},
    )
    assert res_w2["status"] == "success"
    assert (ws_dir / "test_math.py").is_file()

    # 3. Execute test via workspace_exec
    res_exec = default_registry.execute(
        "workspace_exec",
        {"command": "python3 -m unittest test_math.py", "workspace_path": str(ws_dir)},
    )
    assert res_exec["status"] == "success"
    assert res_exec["exit_code"] == 0
    assert "OK" in res_exec["stderr"] or "OK" in res_exec["stdout"]


def test_relation_aware_code_chunking_structural_integrity(tmp_path: Path) -> None:
    """Relation-aware chunking preserves function/method boundaries, class hierarchy, and preambles."""
    ws_dir = tmp_path / "relation_proj"
    ws_dir.mkdir(parents=True, exist_ok=True)

    py_content = (
        '"""High-frequency trading strategy module."""\n\n'
        "import math\n"
        "from typing import Sequence\n\n"
        "CACHE_TTL = 3600\n\n"
        "class OrderBook:\n"
        '    """Manages order book depth."""\n\n'
        "    def __init__(self, symbol: str) -> None:\n"
        "        self.symbol = symbol\n"
        "        self.bids: list[float] = []\n\n"
        "    def add_bid(self, price: float) -> None:\n"
        '        """Insert bid maintaining price-time priority."""\n'
        "        self.bids.append(price)\n"
        "        self.bids.sort(reverse=True)\n\n"
        "def compute_vwap(prices: Sequence[float], volumes: Sequence[float]) -> float:\n"
        '    """Calculate Volume-Weighted Average Price."""\n'
        "    return sum(p * v for p, v in zip(prices, volumes)) / max(1.0, sum(volumes))\n\n"
        "if __name__ == '__main__':\n"
        "    print('HFT strategy active')\n"
    )
    (ws_dir / "strategy.py").write_text(py_content, encoding="utf-8")

    indexer = WorkspaceIndexer(cache_dir=tmp_path / "cache")
    res = indexer.index_workspace(ws_dir)
    assert res["status"] == "success"

    cached = indexer._load_cached(ws_dir)
    assert cached is not None
    fmeta = cached["files"]["strategy.py"]
    chunks = fmeta["chunks"]

    # Verify preamble chunk exists and contains module docstring + imports
    preamble = next((c for c in chunks if c.get("kind") == "preamble"), None)
    assert preamble is not None
    assert "High-frequency trading strategy module" in preamble["text"]
    assert "CACHE_TTL" in preamble["text"]

    # Verify method chunks exist and contain class-relation breadcrumb
    add_bid_chunk = next((c for c in chunks if c.get("symbol") == "OrderBook.add_bid"), None)
    assert add_bid_chunk is not None
    assert "class OrderBook > def OrderBook.add_bid" in add_bid_chunk["text"]
    assert "def add_bid" in add_bid_chunk["text"]
    assert "self.bids.sort" in add_bid_chunk["text"]

    # Verify standalone function chunk exists and stays intact
    vwap_chunk = next((c for c in chunks if c.get("symbol") == "compute_vwap"), None)
    assert vwap_chunk is not None
    assert "def compute_vwap" in vwap_chunk["text"]
    assert "Calculate Volume-Weighted Average Price" in vwap_chunk["text"]

    # Verify epilogue chunk covers entrypoint
    epilogue = next((c for c in chunks if c.get("kind") == "epilogue"), None)
    assert epilogue is not None
    assert "__main__" in epilogue["text"]




def test_workspace_write_rejects_paths_outside_root(tmp_path: Path, monkeypatch: Any) -> None:
    """workspace_write must not escape the workspace root through sibling trees."""
    fake_home = tmp_path / "home"
    projects = fake_home / "Documents" / "Projects"
    sibling = projects / "other_project"
    sibling.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()

    res = default_registry.execute(
        "workspace_write",
        {
            "file_path": str(sibling / "evil.py"),
            "content": "print('escaped')\n",
            "workspace_path": str(ws_dir),
        },
    )

    assert res["status"] == "error"
    assert "Security boundary violation" in res["error"]
    assert not (sibling / "evil.py").exists()
