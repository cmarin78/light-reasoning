"""Integration tests for audio sensory endpoints in Synap Gateway."""

from __future__ import annotations

import io
from pathlib import Path
from fastapi.testclient import TestClient
from gateway.server import create_app


def test_audio_voices_endpoint(tmp_path: Path) -> None:
    app = create_app(
        db_path=str(tmp_path / "kuzu_test"),
        wal_path=str(tmp_path / "wal_test.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        resp = client.get("/api/audio/voices")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert len(data["voices"]) > 0
        assert isinstance(data["default"], str) and data["default"]


def test_audio_synthesize_and_transcribe_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=str(tmp_path / "kuzu_test2"),
        wal_path=str(tmp_path / "wal_test2.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        # 1. Test speech synthesis endpoint
        payload = {
            "text": "Hola, probando la síntesis de audio.",
            "voice": "af_heart",
            "speed": 1.0,
            "lang": "es",
        }
        synth_resp = client.post("/api/audio/synthesize", json=payload)
        assert synth_resp.status_code == 200
        assert synth_resp.headers["content-type"] == "audio/wav"
        wav_bytes = synth_resp.content
        assert len(wav_bytes) > 500

        # 2. Test speech transcription endpoint with raw bytes
        trans_resp = client.post(
            "/api/audio/transcribe?language=es",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert trans_resp.status_code == 200
        trans_data = trans_resp.json()
        assert trans_data["status"] == "ok"
        assert "text" in trans_data
        assert trans_data["duration"] > 0.3

        # 3. Without a language hint Whisper auto-detects instead of receiving
        # a forced Spanish default.
        auto_resp = client.post(
            "/api/audio/transcribe",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert auto_resp.status_code == 200
        auto_data = auto_resp.json()
        assert auto_data["status"] == "ok"
        assert auto_data["language"]


def test_voice_ui_endpoint(tmp_path: Path) -> None:
    app = create_app(
        db_path=str(tmp_path / "kuzu_test3"),
        wal_path=str(tmp_path / "wal_test3.duckdb"),
        offline_simulation=True,
    )
    with TestClient(app) as client:
        resp = client.get("/voice")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Synap Voice" in resp.text
        assert "orb-canvas" in resp.text
