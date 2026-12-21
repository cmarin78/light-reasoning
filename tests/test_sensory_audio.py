"""Tests for AudioEngine (STT via Faster-Whisper and TTS via Kokoro-ONNX)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from typing import Any

from sensory.audio_engine import (
    AudioEngine,
    AudioUnavailableError,
    get_audio_engine,
    resolve_transcription_language,
    resolve_voice,
    split_speech_chunks,
)


def _voice_engine() -> AudioEngine:
    """Return the audio engine, skipping when the optional voice stack is absent."""
    engine = get_audio_engine()
    try:
        engine.list_voices()
    except AudioUnavailableError as error:
        pytest.skip(f"voice stack unavailable: {error}")
    return engine


def test_audio_engine_singleton() -> None:
    engine1 = get_audio_engine()
    engine2 = get_audio_engine()
    assert engine1 is engine2


def test_kokoro_voices_listing() -> None:
    engine = _voice_engine()
    voices = engine.list_voices()
    assert isinstance(voices, list)
    assert len(voices) > 0
    assert "af_bella" in voices or "af_heart" in voices or len(voices) > 5


def test_speech_synthesis_and_transcription_roundtrip(tmp_path: Path) -> None:
    engine = _voice_engine()
    pytest.importorskip("soundfile", reason="synthesize requires soundfile")
    pytest.importorskip("faster_whisper", reason="transcribe requires faster-whisper")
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


def test_transcription_language_is_optional() -> None:
    """The language is a hint: the request decides it, never a Spanish default."""
    assert resolve_transcription_language(None) is None
    assert resolve_transcription_language("") is None
    assert resolve_transcription_language("auto") is None
    assert resolve_transcription_language("ES") == "es"
    assert resolve_transcription_language("en") == "en"
    assert resolve_transcription_language("pt-br") is None


def test_voice_resolution_prefers_the_request_then_the_default() -> None:
    available = ["af_heart", "em_alex", "es_female"]
    assert resolve_voice("es_female", available, default="em_alex") == "es_female"
    assert resolve_voice("missing", available, default="em_alex") == "em_alex"
    assert resolve_voice(None, available, default="missing") == "af_heart"
    assert resolve_voice(None, [], default="em_alex") == "em_alex"


def test_speech_chunks_prefer_sentence_boundaries() -> None:
    text = "Primera oración corta. Segunda oración un poco más larga, con coma. Tercera."
    chunks = split_speech_chunks(text, max_chars=40)
    assert all(len(chunk) <= 40 for chunk in chunks)
    assert chunks[0] == "Primera oración corta."
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_speech_chunks_never_loop_on_long_words() -> None:
    assert split_speech_chunks("x" * 100, max_chars=10) == ["x" * 10] * 10


def test_synthesize_falls_back_when_the_language_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host whose espeak backend lacks the requested language still speaks."""
    import numpy as np

    from sensory.audio_engine import AudioEngine

    engine = AudioEngine()
    calls: list[str] = []

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return ["em_alex", "af_sky"]

        def create(
            self, text: str, voice: str, speed: float, lang: str
        ) -> tuple[Any, int]:
            calls.append(lang)
            if lang != "es":
                raise RuntimeError(f"language {lang!r} is not supported by the espeak backend")
            return np.zeros(2400, dtype=np.float32), 24000

    monkeypatch.setattr(engine, "_kokoro", _FakeKokoro())

    audio = engine.synthesize("Hola", voice="af_sky", lang="en")

    assert audio[:4] == b"RIFF"
    assert calls == ["en", "es"]
