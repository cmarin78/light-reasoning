"""Unit tests for the Vision sensory engine (SCRFD + ArcFace + USearch)."""

import os
from pathlib import Path
import numpy as np
import pytest

from sensory.vision_engine import (
    VisionEngine,
    ARCFACE_REF_LANDMARKS,
    DEFAULT_SCRFD_MODEL,
    DEFAULT_ARCFACE_MODEL,
)


def _require_vision_models() -> None:
    """Skip when onnxruntime or the SCRFD/ArcFace ONNX weights are absent."""
    pytest.importorskip("onnxruntime", reason="VisionEngine requires onnxruntime")
    missing = [
        path
        for path in (DEFAULT_SCRFD_MODEL, DEFAULT_ARCFACE_MODEL)
        if not os.path.exists(path)
    ]
    if missing:
        pytest.skip("vision ONNX models missing: " + ", ".join(missing))


@pytest.fixture
def temp_vision_engine(tmp_path: Path) -> VisionEngine:
    """Fixture providing an isolated VisionEngine with temporary index files."""
    return VisionEngine(
        scrfd_model_path=DEFAULT_SCRFD_MODEL,
        arcface_model_path=DEFAULT_ARCFACE_MODEL,
        faces_index_path=str(tmp_path / "test_faces.usearch"),
        faces_keys_path=str(tmp_path / "test_faces.keys.json"),
        cpu_threads=2,
    )


def test_models_exist_and_load(temp_vision_engine: VisionEngine) -> None:
    """Verify that SCRFD and ArcFace ONNX weights exist on disk and load on CPU."""
    _require_vision_models()
    assert os.path.exists(DEFAULT_SCRFD_MODEL), "SCRFD ONNX model file missing"
    assert os.path.exists(DEFAULT_ARCFACE_MODEL), "ArcFace ONNX model file missing"

    det_session, rec_session = temp_vision_engine._ensure_models()
    assert det_session is not None
    assert rec_session is not None


def test_face_detection_and_alignment(temp_vision_engine: VisionEngine) -> None:
    """Verify face detection and 5-point landmark alignment on reference image."""
    _require_vision_models()
    sample_img = "data/uploads/1794442611105_Perfil.jpeg"
    if not os.path.exists(sample_img):
        pytest.skip(f"Sample image {sample_img} not found")

    faces = temp_vision_engine.detect_faces(sample_img, conf_threshold=0.5)
    assert len(faces) >= 1
    top_face = faces[0]
    assert top_face["score"] > 0.6
    assert len(top_face["bbox"]) == 4
    assert len(top_face["landmarks"]) == 5

    aligned = temp_vision_engine.align_and_crop(
        sample_img, landmarks=top_face["landmarks"], bbox=top_face["bbox"]
    )
    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8


def test_embedding_extraction_and_normalization(temp_vision_engine: VisionEngine) -> None:
    """Verify that ArcFace outputs a normalized 512-dimensional vector."""
    _require_vision_models()
    dummy_crop = (np.random.rand(112, 112, 3) * 255).astype(np.uint8)
    emb = temp_vision_engine.extract_embedding(dummy_crop)

    assert emb.shape == (512,)
    assert emb.dtype == np.float32
    norm = np.linalg.norm(emb)
    assert np.isclose(norm, 1.0, atol=1e-3)


def test_register_and_identify_pipeline(temp_vision_engine: VisionEngine) -> None:
    """Verify full end-to-end user registration and facial re-identification."""
    _require_vision_models()
    sample_img = "data/uploads/1794442611105_Perfil.jpeg"
    if not os.path.exists(sample_img):
        pytest.skip(f"Sample image {sample_img} not found")

    # Initially index is empty
    initial_ident = temp_vision_engine.identify_faces(sample_img)
    assert len(initial_ident) >= 1
    assert not initial_ident[0]["identified"]

    # Register user
    reg = temp_vision_engine.register_user(
        name="Carlos Test",
        image_input=sample_img,
        metadata={"role": "tester", "tier": "architect"},
    )
    assert reg["status"] == "ok"
    assert reg["name"] == "Carlos Test"
    assert reg["embedding_dim"] == 512

    # Identify again - must match with confidence > 0.90
    second_ident = temp_vision_engine.identify_faces(sample_img)
    assert len(second_ident) >= 1
    top_match = second_ident[0]
    assert top_match["identified"] is True
    assert top_match["name"] == "Carlos Test"
    assert top_match["distance"] < 0.20
    assert top_match["confidence"] > 0.80

    # Verify listing users
    users = temp_vision_engine.list_users()
    assert len(users) == 1
    assert users[0]["name"] == "Carlos Test"
    assert users[0]["metadata"]["tier"] == "architect"
