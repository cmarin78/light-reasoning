"""Integration tests for vision and face recognition endpoints in Synap Gateway."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway.server import create_app
from sensory.vision_engine import DEFAULT_ARCFACE_MODEL, DEFAULT_SCRFD_MODEL


def _require_vision_models() -> None:
    """Skip when onnxruntime or the SCRFD/ArcFace ONNX weights are absent."""
    pytest.importorskip("onnxruntime", reason="vision endpoints require onnxruntime")
    missing = [
        path
        for path in (DEFAULT_SCRFD_MODEL, DEFAULT_ARCFACE_MODEL)
        if not os.path.exists(path)
    ]
    if missing:
        pytest.skip("vision ONNX models missing: " + ", ".join(missing))


def test_vision_status_endpoint(tmp_path: Path) -> None:
    """Verify /api/vision/status reports correct sensory health."""
    _require_vision_models()
    app = create_app(
        db_path=str(tmp_path / "kuzu_test_vis1"),
        wal_path=str(tmp_path / "wal_test_vis1.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        resp = client.get("/api/vision/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "registered_users_count" in data
        assert data["scrfd_model_exists"] is True
        assert data["arcface_model_exists"] is True


def test_vision_register_and_identify_endpoints(tmp_path: Path) -> None:
    """Verify registration and identification endpoints with a real image."""
    _require_vision_models()
    sample_img = "data/uploads/1794442611105_Perfil.jpeg"
    if not os.path.exists(sample_img):
        pytest.skip(f"Sample image {sample_img} not found")

    with open(sample_img, "rb") as f:
        img_bytes = f.read()
    b64_img = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("utf-8")

    app = create_app(
        db_path=str(tmp_path / "kuzu_test_vis2"),
        wal_path=str(tmp_path / "wal_test_vis2.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        # 1. Register face
        reg_resp = client.post(
            "/api/vision/register",
            json={
                "name": "Carlos Gateway Test",
                "image": b64_img,
                "metadata": {"role": "architect"},
            },
        )
        assert reg_resp.status_code == 200
        reg_data = reg_resp.json()
        assert reg_data["status"] == "ok"
        assert reg_data["name"] == "Carlos Gateway Test"
        assert reg_data["embedding_dim"] == 512

        # 2. List users
        users_resp = client.get("/api/vision/users")
        assert users_resp.status_code == 200
        users_data = users_resp.json()
        assert users_data["count"] >= 1

        # 3. Identify face
        ident_resp = client.post(
            "/api/vision/identify",
            json={"image": b64_img, "threshold": 0.40},
        )
        assert ident_resp.status_code == 200
        ident_data = ident_resp.json()
        assert ident_data["status"] == "ok"
        assert ident_data["faces_count"] >= 1
        top_face = ident_data["faces"][0]
        assert top_face["identified"] is True
        assert top_face["name"] == "Carlos Gateway Test"
        assert top_face["confidence"] > 0.80


def test_chat_completions_with_visual_presence(tmp_path: Path) -> None:
    """Verify that X-Synap-User-Name header enriches the context with visual awareness."""
    app = create_app(
        db_path=str(tmp_path / "kuzu_test_vis3"),
        wal_path=str(tmp_path / "wal_test_vis3.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"X-Synap-User-Name": "Carlos"},
            json={
                "messages": [{"role": "user", "content": "Hola Synap"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "choices" in data
        assert len(data["choices"]) > 0


def test_vision_scene_endpoint(tmp_path: Path) -> None:
    """Verify /api/vision/scene performs multimodal scene perception and OCR."""
    _require_vision_models()
    sample_img = "data/uploads/1794442611105_Perfil.jpeg"
    if not os.path.exists(sample_img):
        pytest.skip(f"Sample image {sample_img} not found")

    with open(sample_img, "rb") as f:
        img_bytes = f.read()
    b64_img = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("utf-8")

    app = create_app(
        db_path=str(tmp_path / "kuzu_test_vis4"),
        wal_path=str(tmp_path / "wal_test_vis4.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        resp = client.post("/api/vision/scene", json={"image": b64_img})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "brightness" in data
        assert "lighting" in data
        assert "faces_count" in data
        assert "description" in data
        assert len(data["description"]) > 0
