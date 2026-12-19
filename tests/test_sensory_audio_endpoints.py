"""Integration tests for audio sensory endpoints in Synap Gateway."""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gateway.server import create_app

from sensory import audio_engine as audio_engine_module


def _make_app(tmp_path: Path) -> FastAPI:
    return create_app(
        db_path=str(tmp_path / "kuzu_test"),
        wal_path=str(tmp_path / "wal_test.duckdb"),
        offline_simulation=True,
    )


def _require_voice_stack() -> None:
    """Skip when the real Kokoro voice models or dependencies are absent."""
    try:
        audio_engine_module.get_audio_engine().list_voices()
    except audio_engine_module.AudioUnavailableError as error:
        pytest.skip(f"voice stack unavailable: {error}")


def test_audio_voices_endpoint(tmp_path: Path) -> None:
    _require_voice_stack()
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
    _require_voice_stack()
    pytest.importorskip("soundfile", reason="synthesize requires soundfile")
    pytest.importorskip("faster_whisper", reason="transcribe requires faster-whisper")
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


def test_audio_endpoints_return_503_when_voice_models_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing Kokoro checkpoint is a 503 with a hint, not an unhandled 500."""
    missing_engine = audio_engine_module.AudioEngine(
        kokoro_model_path=str(tmp_path / "absent.onnx"),
        kokoro_voices_path=str(tmp_path / "absent.bin"),
    )
    monkeypatch.setattr(audio_engine_module, "get_audio_engine", lambda: missing_engine)

    app = _make_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        voices = client.get("/api/audio/voices")
        assert voices.status_code == 503
        assert "kokoro" in voices.json()["detail"].lower()

        synth = client.post("/api/audio/synthesize", json={"text": "Hola"})
        assert synth.status_code == 503

        briefing = client.post("/api/presence/briefing?audio=true")
        assert briefing.status_code == 503


def test_transcribe_returns_503_when_whisper_dependency_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing faster-whisper install is a 503 naming the voice extras."""
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    engine = audio_engine_module.AudioEngine()
    monkeypatch.setattr(audio_engine_module, "get_audio_engine", lambda: engine)

    app = _make_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/api/audio/transcribe",
            content=b"RIFF....WAVE",
            headers={"Content-Type": "audio/wav"},
        )
    assert resp.status_code == 503
    assert "synap[voice]" in resp.json()["detail"]


class _BrokenEngine:
    """Engine whose inference always fails, to pin the 500 contract."""

    default_voice = "em_alex"

    def synthesize(self, *args: Any, **kwargs: Any) -> bytes:
        raise RuntimeError("inference exploded")

    def transcribe(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("inference exploded")


def test_audio_endpoints_keep_500_for_inference_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Genuine inference failures stay 500, not 503."""
    monkeypatch.setattr(audio_engine_module, "get_audio_engine", _BrokenEngine)

    app = _make_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        synth = client.post("/api/audio/synthesize", json={"text": "Hola"})
        assert synth.status_code == 500
        transcribe = client.post(
            "/api/audio/transcribe",
            content=b"RIFF....WAVE",
            headers={"Content-Type": "audio/wav"},
        )
        assert transcribe.status_code == 500


def _request_synthesize(client: TestClient) -> Any:
    return client.post("/api/audio/synthesize", json={"text": "Hola"})


def _request_transcribe(client: TestClient) -> Any:
    return client.post(
        "/api/audio/transcribe",
        content=b"RIFF....WAVE",
        headers={"Content-Type": "audio/wav"},
    )


def _request_voices(client: TestClient) -> Any:
    return client.get("/api/audio/voices")


def _request_briefing(client: TestClient) -> Any:
    return client.post("/api/presence/briefing?audio=true")


@pytest.mark.parametrize(
    "request_call",
    [
        pytest.param(_request_synthesize, id="synthesize"),
        pytest.param(_request_transcribe, id="transcribe"),
        pytest.param(_request_voices, id="voices"),
        pytest.param(_request_briefing, id="briefing"),
    ],
)
def test_audio_work_runs_off_the_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_call: Any,
) -> None:
    """/health answers while a slow STT/TTS call is still running."""
    entered = threading.Event()
    release = threading.Event()

    class _SlowEngine:
        default_voice = "em_alex"

        @staticmethod
        def _block() -> None:
            entered.set()
            # Long enough that a /health request which *waited* for the audio
            # work would be caught by the bounded check below.
            release.wait(timeout=30)

        def synthesize(self, *args: Any, **kwargs: Any) -> bytes:
            self._block()
            return b"RIFF"

        def transcribe(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            self._block()
            return {"text": "", "language": "es", "duration": 1.0}

        def list_voices(self) -> list[str]:
            self._block()
            return ["em_alex"]

    monkeypatch.setattr(audio_engine_module, "get_audio_engine", lambda: _SlowEngine())

    app = _make_app(tmp_path)
    with TestClient(app) as client:
        responses: dict[str, Any] = {}
        worker = threading.Thread(target=lambda: responses.setdefault("slow", request_call(client)))
        worker.start()
        try:
            assert entered.wait(timeout=5)
            started = time.monotonic()
            health = client.get("/health")
            elapsed = time.monotonic() - started
        finally:
            release.set()
            worker.join(timeout=5)

    assert health.status_code == 200
    # The audio engine stays blocked for up to 30 s, so anything well below
    # that proves /health did not wait for it.  A generous bound keeps the
    # meaning (independent) without flaking on a loaded machine.
    assert elapsed < 5.0, f"/health waited {elapsed:.2f}s for the audio engine"
    assert responses["slow"].status_code == 200
