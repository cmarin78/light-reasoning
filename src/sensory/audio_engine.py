"""Audio sensory engine for Synap (Hearing STT via Faster-Whisper, Voice TTS via Kokoro-ONNX).

Operates strictly on the CPU pool using AVX-512, preserving 100% of GPU VRAM for the 14B Master LLM.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Final, Sequence

logger = logging.getLogger("synap.sensory.audio")

DEFAULT_KOKORO_MODEL: Final[str] = "./data/models/audio/kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES: Final[str] = "./data/models/audio/voices-v1.0.bin"
DEFAULT_WHISPER_MODEL: Final[str] = "tiny"
DEFAULT_SPANISH_VOICE: Final[str] = "em_alex"

#: Language of the configured default voice.
DEFAULT_SPEECH_LANGUAGE: Final[str] = "es"

#: Voice used when the request does not name an installed one.
DEFAULT_TTS_VOICE: Final[str] = os.getenv("SYNAP_TTS_VOICE", DEFAULT_SPANISH_VOICE)

#: Default size of one streamed speech chunk.
DEFAULT_SPEECH_CHUNK_CHARS: Final[int] = 220

#: Actionable hint returned when the optional voice stack is not installed.
VOICE_EXTRAS_HINT: Final[str] = (
    "Voice support requires the optional 'voice' dependencies: "
    "run `pip install 'synap[voice]'`."
)


class AudioUnavailableError(RuntimeError):
    """The local voice stack is not usable: a dependency or model file is missing.

    The gateway maps this to HTTP 503 because the request is valid and retrying
    after installing the extras or downloading the models can succeed. Genuine
    inference failures keep propagating as ordinary errors (HTTP 500).
    """


def resolve_transcription_language(requested: str | None) -> str | None:
    """Return the Whisper language hint, or ``None`` to auto-detect.

    The request owns the hint: an explicit ISO code is honored, anything else
    (missing, empty, ``auto``) lets Whisper detect the language instead of
    forcing Spanish on every clip.
    """
    if requested is None:
        return None
    code = str(requested).strip().lower()
    if not code or code == "auto":
        return None
    return code if re.fullmatch(r"[a-z]{2,3}", code) else None


def resolve_voice(
    requested: str | None,
    available: Sequence[str],
    default: str = DEFAULT_TTS_VOICE,
) -> str:
    """Return the voice to speak with: the requested one if installed."""
    if requested and requested in available:
        return requested
    if default in available:
        return default
    if available:
        return available[0]
    return requested or default


def split_speech_chunks(
    text: str, max_chars: int = DEFAULT_SPEECH_CHUNK_CHARS
) -> list[str]:
    """Split text into speakable chunks of at most ``max_chars`` characters.

    The split prefers sentence boundaries, then clause punctuation, then the
    last whitespace. The voice UI synthesizes and plays the chunks in order,
    so a long answer starts speaking before it is fully generated instead of
    being truncated to a single request.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    remaining = " ".join(str(text).split())
    chunks: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        cut = -1
        for pattern in (r"[.!?…]\s", r"[,;:]\s", r"\s"):
            matches = list(re.finditer(pattern, window))
            if matches:
                cut = matches[-1].end()
                break
        if cut <= 0:
            cut = max_chars
        chunk = remaining[:cut].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks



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
            missing = [
                path
                for path in (self.kokoro_model_path, self.kokoro_voices_path)
                if not path.exists()
            ]
            if missing:
                raise AudioUnavailableError(
                    "Kokoro voice models are missing: "
                    + ", ".join(str(path) for path in missing)
                    + ". Download kokoro-v1.0.onnx and voices-v1.0.bin into "
                    "./data/models/audio/ (see the 'voice' extras note in pyproject.toml)."
                )
            try:
                from kokoro_onnx import Kokoro  # type: ignore[import-untyped]
            except ImportError as exc:
                raise AudioUnavailableError(VOICE_EXTRAS_HINT) from exc
            try:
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
            except ImportError as exc:
                raise AudioUnavailableError(VOICE_EXTRAS_HINT) from exc
            try:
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
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe an audio clip into text using Faster-Whisper on CPU.

        ``language`` is a hint: ``None`` lets Whisper detect it.

        Faster-Whisper decodes lazily: ``whisper.transcribe`` returns a
        ``(segments_generator, info)`` pair, so the loop below already receives
        segments incrementally. They cannot be surfaced to the browser today:
        ``/api/audio/transcribe`` returns one JSON body (``text`` plus the
        ``info`` metadata) and both voice clients (``voice.js`` and ``app.js``)
        ``await resp.json()``, so partial text would need a new streaming
        response contract (SSE or chunked JSON) and a client that renders it
        while the microphone clip is still decoding. Until that protocol
        change is authorized, the endpoint keeps returning the full text.
        """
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
        """Synthesize natural voice audio from text into WAV bytes.

        Kokoro returns the full sample array for one call and a WAV header
        must declare the total frame count, so the response stays one whole
        body. Incremental audio would need a different container (raw PCM or a
        codec playable through Media Source Extensions) plus a chunked
        response, which is a protocol change; latency is instead reduced on
        the caller side by synthesizing short chunks as the reply streams in
        (see ``split_speech_chunks`` and the voice UI).
        """
        clean_text = self.normalize_for_speech(text)
        if not clean_text:
            raise ValueError("Text to synthesize cannot be empty")

        kokoro = self._ensure_kokoro()
        try:
            import soundfile as sf  # type: ignore[import-untyped]
        except ImportError as exc:
            raise AudioUnavailableError(VOICE_EXTRAS_HINT) from exc

        # Verify voice availability or fall back to the configured default
        available = kokoro.get_voices()
        selected_voice = resolve_voice(voice, available)

        try:
            samples, sample_rate = kokoro.create(
                clean_text,
                voice=selected_voice,
                speed=speed,
                lang=lang,
            )
        except Exception as exc:  # noqa: BLE001 - the backend rejects unsupported languages this way
            # espeak-ng may not ship every language on every host: degrade to
            # the configured default language instead of failing the request.
            if lang == DEFAULT_SPEECH_LANGUAGE:
                raise
            logger.warning(
                "voice language %r unavailable (%s); retrying in %r",
                lang,
                exc,
                DEFAULT_SPEECH_LANGUAGE,
            )
            samples, sample_rate = kokoro.create(
                clean_text,
                voice=resolve_voice(DEFAULT_SPANISH_VOICE, available),
                speed=speed,
                lang=DEFAULT_SPEECH_LANGUAGE,
            )

        buffer = io.BytesIO()
        sf.write(buffer, samples, sample_rate, format="WAV")
        return buffer.getvalue()

    def list_voices(self) -> list[str]:
        """Return the list of installed Kokoro voice profiles."""
        kokoro = self._ensure_kokoro()
        return list(kokoro.get_voices())

    @property
    def default_voice(self) -> str:
        """Return the configured default voice."""
        return DEFAULT_TTS_VOICE


_GLOBAL_AUDIO_ENGINE: AudioEngine | None = None


def get_audio_engine() -> AudioEngine:
    """Return the singleton instance of AudioEngine."""
    global _GLOBAL_AUDIO_ENGINE
    if _GLOBAL_AUDIO_ENGINE is None:
        _GLOBAL_AUDIO_ENGINE = AudioEngine()
    return _GLOBAL_AUDIO_ENGINE
