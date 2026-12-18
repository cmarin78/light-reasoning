"""Sensory route group: audio, vision and presence."""

from __future__ import annotations

import base64
import logging
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import UploadFile as FastAPIUploadFile
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from gateway.session_manager import SessionManager
from inference import config as inference_config

logger = logging.getLogger("synap.gateway")


def register_sensory_routes(app: FastAPI, session_manager: SessionManager) -> None:
    """Register the sensory endpoints on ``app``.

    The routes are the verbatim handlers that used to live in
    ``gateway/server.py``: audio, vision and presence.
    """

    @app.post("/api/audio/transcribe")
    async def transcribe_audio_endpoint(request: Request) -> dict[str, Any]:
        """Transcribe uploaded audio (WAV/WebM/MP3/OGG) via Faster-Whisper on CPU.

        One JSON body by contract: partial segments would require a streaming
        response and a client that renders them (see ``AudioEngine.transcribe``).
        """
        from sensory.audio_engine import (
            AudioUnavailableError,
            get_audio_engine,
            resolve_transcription_language,
        )

        content_type = request.headers.get("content-type", "")
        # The request owns the language hint: no Spanish default.
        language = resolve_transcription_language(request.query_params.get("language"))
        raw_bytes = b""

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            raw_bytes = await file_item.read()
        else:
            raw_bytes = await request.body()

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Audio payload is empty")

        engine = get_audio_engine()
        try:
            # Inference is synchronous and CPU-heavy: keep it off the event loop.
            result = await run_in_threadpool(engine.transcribe, raw_bytes, language=language)
            return {
                "status": "ok",
                "text": result.get("text", ""),
                "language": result.get("language", language or "auto"),
                "duration": result.get("duration", 0.0),
                "language_probability": result.get("language_probability", 1.0),
            }
        except AudioUnavailableError as exc:
            logger.warning("audio transcription unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("audio transcription failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/audio/synthesize")
    async def synthesize_audio_endpoint(request: Request) -> Response:
        """Synthesize text into natural WAV audio via Kokoro-ONNX on CPU.

        The WAV response is one whole body (the header needs the total frame
        count); the voice UI shortens perceived latency by requesting one
        chunk per sentence as the reply streams in.
        """
        from sensory.audio_engine import AudioUnavailableError, get_audio_engine

        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from None

        text = str(payload.get("text", "")).strip()
        speed = float(payload.get("speed", 1.0))
        lang = str(payload.get("lang", "es")).strip()

        if not text:
            raise HTTPException(status_code=400, detail="text is required")

        engine = get_audio_engine()
        voice = str(payload.get("voice") or engine.default_voice).strip()
        try:
            # Inference is synchronous and CPU-heavy: keep it off the event loop.
            wav_bytes = await run_in_threadpool(
                engine.synthesize, text, voice=voice, speed=speed, lang=lang
            )
            return Response(content=wav_bytes, media_type="audio/wav")
        except AudioUnavailableError as exc:
            logger.warning("audio synthesis unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("audio synthesis failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/audio/voices")
    async def list_audio_voices() -> dict[str, Any]:
        """List installed voice profiles for speech synthesis."""
        from sensory.audio_engine import AudioUnavailableError, get_audio_engine

        engine = get_audio_engine()
        try:
            voices = await run_in_threadpool(engine.list_voices)
        except AudioUnavailableError as exc:
            logger.warning("audio voices unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "status": "ok",
            "voices": voices,
            "count": len(voices),
            "default": engine.default_voice,
        }

    # ------------------------------------------------------------------
    # Vision & Face Recognition Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/vision/identify")
    async def identify_face_endpoint(request: Request) -> dict[str, Any]:
        """Detect and identify faces from uploaded image or webcam frame."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        threshold = float(request.query_params.get("threshold", 0.40))
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        elif "application/json" in content_type:
            try:
                body = await request.json()
                image_data = body.get("image")
                if not image_data:
                    raise HTTPException(status_code=400, detail="Missing 'image' in JSON body")
                if "threshold" in body:
                    threshold = float(body["threshold"])
            except Exception as e:
                if isinstance(e, HTTPException):
                    raise
                raise HTTPException(status_code=400, detail="Invalid JSON body") from e
        else:
            image_data = await request.body()

        if not image_data:
            raise HTTPException(status_code=400, detail="Empty image payload")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            faces = engine.identify_faces(image_data, threshold=threshold)
            return {
                "status": "ok",
                "faces_count": len(faces),
                "faces": faces,
            }
        except Exception as exc:
            logger.error("vision identification failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/vision/register")
    async def register_face_endpoint(request: Request) -> dict[str, Any]:
        """Register a user face embedding and link to KùzuDB UserIdentity."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        name = ""
        user_id = None
        metadata = {}
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            name = str(form.get("name", "")).strip()
            user_id = str(form.get("user_id", "")).strip() or None
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        else:
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON payload") from None
            name = str(body.get("name", "")).strip()
            user_id = body.get("user_id")
            image_data = body.get("image")
            metadata = body.get("metadata", {})

        if not name:
            raise HTTPException(status_code=400, detail="'name' is required")
        if not image_data:
            raise HTTPException(status_code=400, detail="'image' is required")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            res = engine.register_user(
                name=name,
                image_input=image_data,
                user_id=user_id,
                metadata=metadata,
            )
            return res
        except Exception as exc:
            logger.error("face registration failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/vision/status")
    async def vision_status_endpoint() -> dict[str, Any]:
        """Return vision sensory engine status and registered face counts."""
        from sensory.vision_engine import get_vision_engine

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        users = engine.list_users()
        return {
            "status": "ok",
            "registered_users_count": len(users),
            "scrfd_model_exists": engine.scrfd_model_path.exists(),
            "arcface_model_exists": engine.arcface_model_path.exists(),
            "usearch_index_exists": engine.faces_index_path.exists(),
        }

    @app.get("/api/vision/users")
    async def list_vision_users_endpoint() -> dict[str, Any]:
        """List registered users from vision index and KùzuDB."""
        from sensory.vision_engine import get_vision_engine

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        users = engine.list_users()
        return {"status": "ok", "users": users, "count": len(users)}

    @app.post("/api/vision/scene")
    async def analyze_scene_endpoint(request: Request) -> dict[str, Any]:
        """Multimodal scene perception endpoint: analyzes faces, OCR text, and visual context."""
        from sensory.vision_engine import get_vision_engine

        content_type = request.headers.get("content-type", "")
        image_data: Any = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            image_data = await file_item.read()
        elif "application/json" in content_type:
            try:
                body = await request.json()
                image_data = body.get("image")
                if not image_data:
                    raise HTTPException(status_code=400, detail="Missing 'image' in JSON body")
            except Exception as e:
                if isinstance(e, HTTPException):
                    raise
                raise HTTPException(status_code=400, detail="Invalid JSON body") from e
        else:
            image_data = await request.body()

        if not image_data:
            raise HTTPException(status_code=400, detail="Empty image payload")

        session = session_manager.session()
        engine = get_vision_engine(kuzu_engine=session.graph)
        try:
            return engine.analyze_scene(image_data)
        except Exception as exc:
            logger.error("scene analysis failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.api_route("/api/presence/briefing", methods=["GET", "POST"])
    async def presence_briefing_endpoint(request: Request) -> Any:
        """Generate a contextual proactive briefing upon recognizing user presence."""
        from sensory.audio_engine import AudioUnavailableError, get_audio_engine

        audio = request.query_params.get("audio", "false").lower() in {"true", "1"}
        user_name = request.query_params.get("user", inference_config.DEFAULT_USER_NAME).strip()
        anonymous = not user_name
        user_id = "" if anonymous else user_name.lower().replace(" ", "_")

        now = datetime.now()
        greeting_intro = "Buenos días" if now.hour < 13 else ("Buenas tardes" if now.hour < 20 else "Buenas noches")

        # 1. Nocturnal meditation telemetry. Only claim cycles when the loop
        #    exists: an absent loop is unknown, not zero.
        loop = getattr(app.state, "dream_loop", None)
        cycles = getattr(loop, "cycles_completed", 0) if loop is not None else 0

        # 2. Ambient telemetry. Neither weather nor cluster health is measured
        #    here, so both are reported as unavailable instead of invented.
        weather: dict[str, Any] = {
            "status": "unavailable",
            "reason": "no weather source is configured",
        }
        cluster: dict[str, Any] = {
            "status": "unavailable",
            "reason": "cluster health is not measured by this endpoint",
        }

        # 3. User directives from KùzuDB. An anonymous request has no identity
        #    to look up and must not load anyone else's directives.
        session = session_manager.session()
        identity = None
        if not anonymous and hasattr(session, "graph"):
            identity = session.graph.get_user_identity(user_id)
        directives = identity.get("metadata", {}).get("directives", []) if identity else []

        address = f" {user_name}." if not anonymous else "."
        recognition = " Te reconozco presente." if not anonymous else ""
        night_line = (
            f" Durante la noche completé {cycles} ciclos de meditación en KùzuDB."
            if loop is not None
            else ""
        )
        briefing_text = (
            f"{greeting_intro}{address}{recognition}{night_line} "
            f"No tengo una fuente de clima disponible. "
            f"No tengo una medición del estado del clúster. "
            f"¿Por dónde arrancamos hoy?"
        )

        if audio:
            try:
                engine = get_audio_engine()
                # Inference is synchronous and CPU-heavy: keep it off the event loop.
                wav_bytes = await run_in_threadpool(
                    engine.synthesize,
                    briefing_text,
                    voice=engine.default_voice,
                    speed=1.05,
                    lang="es",
                )
                encoded_text = base64.b64encode(briefing_text.encode("utf-8")).decode("ascii")
                return Response(
                    content=wav_bytes,
                    media_type="audio/wav",
                    headers={"X-Synap-Briefing-Text": encoded_text},
                )
            except AudioUnavailableError as exc:
                logger.warning("Briefing audio unavailable: %s", exc)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                logger.warning("Briefing audio synthesis failed: %s", exc)

        return {
            "status": "ok",
            "user": user_name,
            "anonymous": anonymous,
            "briefing": briefing_text,
            "cycles_completed": cycles,
            "weather": weather,
            "cluster": cluster,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "directives_count": len(directives),
        }
