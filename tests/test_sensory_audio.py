"""Tests for AudioEngine (STT via Faster-Whisper and TTS via Kokoro-ONNX)."""

from __future__ import annotations

import io
from pathlib import Path
from sensory.audio_engine import AudioEngine, get_audio_engine


def test_audio_engine_singleton() -> None:
    engine1 = get_audio_engine()
    engine2 = get_audio_engine()
    assert engine1 is engine2


def test_kokoro_voices_listing() -> None:
    engine = get_audio_engine()
    voices = engine.list_voices()
    assert isinstance(voices, list)
    assert len(voices) > 0
    assert "af_bella" in voices or "af_heart" in voices or len(voices) > 5


def test_speech_synthesis_and_transcription_roundtrip(tmp_path: Path) -> None:
    engine = get_audio_engine()
    phrase = "Prueba de síntesis de voz en español para Synap."

    # 1. Synthesize WAV bytes
    wav_bytes = engine.synthesize(phrase, voice="af_heart", speed=1.0, lang="es")
    assert isinstance(wav_bytes, bytes)
    assert len(wav_bytes) > 1000

    # 2. Transcribe WAV bytes
    result = engine.transcribe(wav_bytes, language="es")
    assert "text" in result
    assert result["language"] == "es"
    assert result["duration"] > 0.5
    transcribed = result["text"].lower()
    # At least key semantic words should be recognized
    assert "prueba" in transcribed or "español" in transcribed or "synap" in transcribed
