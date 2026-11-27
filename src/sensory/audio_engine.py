"""Audio sensory engine for Synap (Hearing STT via Faster-Whisper, Voice TTS via Kokoro-ONNX).

Operates strictly on the CPU pool using AVX-512, preserving 100% of GPU VRAM for the 14B Master LLM.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger("synap.sensory.audio")

DEFAULT_KOKORO_MODEL: Final[str] = "./data/models/audio/kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES: Final[str] = "./data/models/audio/voices-v1.0.bin"
DEFAULT_WHISPER_MODEL: Final[str] = "tiny"
DEFAULT_SPANISH_VOICE: Final[str] = "em_alex"


class AudioEngine:
    """Manages local acoustic perception (STT) and vocal articulation (TTS)."""

    def __init__(
        self,
        kokoro_model_path: str = DEFAULT_KOKORO_MODEL,
        kokoro_voices_path: str = DEFAULT_KOKORO_VOICES,
        whisper_model_size: str = DEFAULT_WHISPER_MODEL,
    ) -> None:
        self.kokoro_model_path = Path(kokoro_model_path).resolve()
        self.kokoro_voices_path = Path(kokoro_voices_path).resolve()
        self.whisper_model_size = whisper_model_size

        self._kokoro: Any | None = None
        self._whisper: Any | None = None

    def _ensure_kokoro(self) -> Any:
        if self._kokoro is None:
            if not self.kokoro_model_path.exists() or not self.kokoro_voices_path.exists():
                raise FileNotFoundError(
                    f"Kokoro model or voices missing: {self.kokoro_model_path}, {self.kokoro_voices_path}"
                )
            try:
                from kokoro_onnx import Kokoro  # type: ignore[import-untyped]
                logger.info("loading Kokoro TTS engine from %s", self.kokoro_model_path)
                self._kokoro = Kokoro(
                    model_path=str(self.kokoro_model_path),
                    voices_path=str(self.kokoro_voices_path),
                )
            except Exception as exc:
                logger.error("failed to initialize Kokoro ONNX: %s", exc)
                raise
        return self._kokoro

    def _ensure_whisper(self) -> Any:
        if self._whisper is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-untyped]
                logger.info("loading Faster-Whisper (%s) on CPU", self.whisper_model_size)
                self._whisper = WhisperModel(
                    self.whisper_model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                )
            except Exception as exc:
                logger.error("failed to initialize Faster-Whisper: %s", exc)
                raise
        return self._whisper

    def transcribe(
        self,
        audio_data: str | bytes | io.BytesIO,
        language: str = "es",
    ) -> dict[str, Any]:
        """Transcribe an audio clip into text using Faster-Whisper on CPU."""
        whisper = self._ensure_whisper()

        temp_path: str | None = None
        if isinstance(audio_data, str):
            input_source = audio_data
        elif isinstance(audio_data, (bytes, io.BytesIO)):
            raw_bytes = audio_data.getvalue() if isinstance(audio_data, io.BytesIO) else audio_data
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(raw_bytes)
                temp_path = tf.name
            input_source = temp_path
        else:
            raise ValueError(f"Unsupported audio source type: {type(audio_data)}")

        try:
            segments, info = whisper.transcribe(input_source, language=language)
            text_chunks = [s.text.strip() for s in segments if s.text.strip()]
            full_text = " ".join(text_chunks)
            return {
                "text": full_text,
                "language": info.language,
                "language_probability": float(getattr(info, "language_probability", 1.0)),
                "duration": float(getattr(info, "duration", 0.0)),
            }
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    @staticmethod
    def normalize_for_speech(text: str) -> str:
        """Normalize technical, markdown, URL, and symbolic text into natural human spoken phonetics."""
        import re

        # 1. Code blocks & backticks
        clean = re.sub(r"```[\s\S]*?```", "El detalle de código podés verlo en la tarjeta en pantalla.", text)
        clean = re.sub(r"`([^`]+)`", r"\1", clean)

        # 2. Markdown links: [Texto](http...) -> Texto
        clean = re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", clean)

        # 3. Bare URLs -> natural spoken references
        def _clean_url(m: re.Match[str]) -> str:
            url = m.group(0).lower()
            if "smn.gob.ar" in url:
                return "el sitio del Servicio Meteorológico"
            if "open-meteo" in url:
                return "el reporte meteorológico"
            if "github.com" in url:
                return "GitHub"
            if "wikipedia.org" in url:
                return "Wikipedia"
            m_dom = re.search(r"https?://(?:www\.)?([^/]+)", url)
            if m_dom:
                dom = m_dom.group(1).split(".")[0].capitalize()
                return f"la web de {dom}"
            return "la web"

        clean = re.sub(r"(?:en\s+(?:el\s+enlace\s+)?)?https?://\S+", lambda m: f"en {_clean_url(m)}", clean)
        clean = re.sub(r"\ben\s+en\b", "en", clean)

        # 4. Units & abbreviations
        clean = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 grados", clean)
        clean = re.sub(r"(\d+)\s*%", r"\1 por ciento", clean)
        clean = re.sub(r"\bCABA\b", "Caba", clean)
        clean = re.sub(r"\bSMN\b", "Servicio Meteorológico", clean)
        clean = re.sub(r"\bprob\.\s*", "probabilidad de ", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bm[ií]n(?:\.|\b)\s*", "mínima de ", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bm[aá]x(?:\.|\b)\s*", "máxima de ", clean, flags=re.IGNORECASE)

        # 5. Clean symbols, bullets, slashes
        clean = re.sub(r"[•\*\-]\s*", "", clean)
        clean = re.sub(r"\s*/\s*", ", ", clean)
        clean = re.sub(r"\(([^)]+)\)", r", \1, ", clean)
        clean = re.sub(r"[\*_#~│─╭╰\[\]\<\>|]", "", clean)

        # 6. Natural speech punctuation
        clean = re.sub(r",\s*,+", ",", clean)
        clean = re.sub(r"\s+([,\.!?:;])", r"\1", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_SPANISH_VOICE,
        speed: float = 1.0,
        lang: str = "es",
    ) -> bytes:
        """Synthesize natural voice audio from text into WAV bytes."""
        clean_text = self.normalize_for_speech(text)
        if not clean_text:
            raise ValueError("Text to synthesize cannot be empty")

        kokoro = self._ensure_kokoro()
        import soundfile as sf  # type: ignore[import-untyped]

        # Verify voice availability or fallback to first available
        available = kokoro.get_voices()
        selected_voice = voice if voice in available else (available[0] if available else voice)

        samples, sample_rate = kokoro.create(
            clean_text,
            voice=selected_voice,
            speed=speed,
            lang=lang,
        )

        buffer = io.BytesIO()
        sf.write(buffer, samples, sample_rate, format="WAV")
        return buffer.getvalue()

    def list_voices(self) -> list[str]:
        """Return the list of installed Kokoro voice profiles."""
        kokoro = self._ensure_kokoro()
        return list(kokoro.get_voices())


_GLOBAL_AUDIO_ENGINE: AudioEngine | None = None


def get_audio_engine() -> AudioEngine:
    """Return the singleton instance of AudioEngine."""
    global _GLOBAL_AUDIO_ENGINE
    if _GLOBAL_AUDIO_ENGINE is None:
        _GLOBAL_AUDIO_ENGINE = AudioEngine()
    return _GLOBAL_AUDIO_ENGINE
