"""Workspace route group: universes, threads and uploads."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from pathlib import Path
from typing import Any, Mapping

from fastapi import FastAPI, HTTPException, Request
from fastapi import UploadFile as FastAPIUploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile as StarletteUploadFile

from gateway.session_manager import SessionManager
from gateway.thread_store import ThreadStore
from gateway.uploads import classify_upload, safe_upload_name
from mcp.guardrails import OutputConstraints

logger = logging.getLogger("synap.gateway")


class OutputConstraintsRequest(BaseModel):
    """Declarative output rules enforced on the generated answer."""

    forbidden_patterns: list[str] = Field(
        default_factory=list,
        description="Regular expressions the answer must not contain.",
    )
    forbidden_characters: list[str] = Field(
        default_factory=list,
        description="Characters the answer must not contain.",
    )
    schema_enforcement: str = Field(
        default="",
        description="Output format the answer must respect: 'json' or 'csv'.",
    )


def register_workspace_routes(
    app: FastAPI,
    session_manager: SessionManager,
    thread_store: ThreadStore,
    upload_path: Path,
) -> None:
    """Register the workspace endpoints on ``app``.

    The routes are the verbatim handlers that used to live in
    ``gateway/server.py``: universes, threads and uploads.
    """

    @app.get("/api/universes")
    async def universes() -> dict[str, Any]:
        """List the universes the gateway can serve."""
        session = session_manager.session()
        known = session.known_universes()
        details: list[dict[str, Any]] = []
        if known:
            events = session.graph.fetch_query(
                "MATCH (u:Universe)-[:CONTAINS]->(e:EpisodicEvent) "
                "RETURN u.id, count(e)"
            )
            decisions = session.graph.fetch_query(
                "MATCH (u:Universe)-[:CONTAINS]->(d:Decision) "
                "RETURN u.id, count(d)"
            )
            event_counts = {str(row[0]): int(row[1]) for row in events}
            decision_counts = {str(row[0]): int(row[1]) for row in decisions}
            for universe_id in known:
                metadata = session.graph.fetch_universe_metadata(universe_id) or {}
                details.append(
                    {
                        "id": universe_id,
                        "name": str(metadata.get("name", universe_id)),
                        "parent_universe_id": metadata.get("parent_universe_id"),
                        "events": event_counts.get(universe_id, 0),
                        "decisions": decision_counts.get(universe_id, 0),
                    }
                )
        return {
            "universes": known,
            "active": session.universe_id,
            "details": details,
        }

    @app.post("/api/universes")
    async def create_universe(request: Request) -> dict[str, Any]:
        """Create a universe and return the refreshed list."""
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        raw = payload.get("universe_id") if isinstance(payload, dict) else None
        universe_id = str(raw or "").strip()
        if not universe_id:
            raise HTTPException(status_code=400, detail="universe_id is required")
        if not universe_id.startswith("univ-"):
            universe_id = f"univ-{universe_id}"
        session = session_manager.session()
        session.use_universe(universe_id)
        return {
            "universes": session.known_universes(),
            "active": session.universe_id,
            "created": universe_id,
        }

    @app.post("/api/universes/{universe_id}/reset")
    async def reset_universe(universe_id: str) -> dict[str, Any]:
        """Clear the rolling buffer of a universe (a new conversation)."""
        session = session_manager.session()
        session.reset_universe(universe_id)
        return {"status": "ok", "universe_id": universe_id}

    @app.post("/api/universes/{universe_id}/context")
    async def record_universe_context(universe_id: str, request: Request) -> dict[str, Any]:
        """Record contextual information (e.g. completed goal results, active workspace) into a universe."""
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        text = str(payload.get("text", "") if isinstance(payload, dict) else "").strip()
        role = str(payload.get("role", "SYSTEM") if isinstance(payload, dict) else "SYSTEM").strip().upper()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        session = session_manager.session()
        session.record_turn(role, text, universe_id)
        return {"status": "ok", "universe_id": universe_id}

    @app.get("/api/universes/{universe_id}/timeline")
    async def universe_timeline(
        universe_id: str,
        level: int | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return hierarchical epoch summaries (macro timeline) for a universe."""
        session = session_manager.session()
        epochs = session.wal.fetch_epoch_summaries(universe_id, level=level, limit=limit)
        return {
            "universe_id": universe_id,
            "count": len(epochs),
            "epochs": epochs,
        }

    @app.get("/api/threads")
    async def list_threads(q: str | None = None) -> dict[str, Any]:
        """List or search the persisted conversation threads."""
        if q:
            return {"threads": thread_store.search(q)}
        return {"threads": thread_store.list()}

    @app.get("/api/threads/search")
    async def search_threads(q: str = "") -> dict[str, Any]:
        """Search stored conversation threads by query string."""
        return {"threads": thread_store.search(q)}

    @app.post("/api/threads")
    async def upsert_thread(request: Request) -> dict[str, Any]:
        """Create or update a conversation thread."""
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="invalid JSON body") from None
        if not isinstance(payload, Mapping):
            raise HTTPException(status_code=400, detail="the thread must be a JSON object")
        try:
            record = thread_store.upsert(payload)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"status": "ok", "thread": record}

    @app.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str) -> dict[str, Any]:
        """Return a full conversation thread."""
        try:
            record = thread_store.get(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if record is None:
            raise HTTPException(status_code=404, detail="unknown thread")
        return record

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        """Delete a conversation thread."""
        try:
            deleted = thread_store.delete(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not deleted:
            raise HTTPException(status_code=404, detail="unknown thread")
        return {"status": "ok", "thread_id": thread_id}

    @app.post("/api/upload")
    async def upload_file(request: Request) -> dict[str, Any]:
        """Accept an uploaded image or text file, save to storage, and return metadata."""
        content_type = request.headers.get("content-type", "")
        filename = ""
        raw_bytes = b""

        if "multipart/form-data" in content_type:
            form = await request.form()
            file_item = form.get("file")
            if not isinstance(file_item, (FastAPIUploadFile, StarletteUploadFile)):
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form")
            filename = str(file_item.filename or "upload.bin")
            raw_bytes = await file_item.read()
        elif "application/json" in content_type:
            try:
                payload = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON body") from None
            filename = str(payload.get("filename", "upload.bin"))
            data_str = str(payload.get("data", ""))
            if "," in data_str and "base64" in data_str:
                data_str = data_str.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(data_str)
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid base64 payload") from None
        else:
            raise HTTPException(status_code=400, detail="Expected multipart/form-data or application/json")

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        clean_name = safe_upload_name(filename)

        saved_name = f"{int(time.time() * 1000)}_{clean_name}"
        dest_path = upload_path / saved_name
        dest_path.write_bytes(raw_bytes)

        file_type = classify_upload(clean_name)

        content_snippet: str | None = None
        if file_type == "text":
            try:
                content_snippet = raw_bytes[:16384].decode("utf-8", errors="replace")
            except Exception:
                pass
        elif file_type == "image":
            try:
                from mcp.tools.ocr import ocr

                # Tesseract is a subprocess with a 20 s budget: it must not
                # block the event loop.
                ocr_result = await asyncio.to_thread(
                    ocr, str(dest_path.resolve()), language="eng+spa"
                )
                if ocr_result.get("status") == "success" and ocr_result.get("text"):
                    content_snippet = str(ocr_result["text"]).strip()
            except Exception as exc:
                logger.warning(
                    "Automatic OCR extraction on upload failed for %s: %s",
                    dest_path,
                    exc,
                )

        return {
            "status": "ok",
            "filename": clean_name,
            "saved_name": saved_name,
            "file_path": str(dest_path.resolve()),
            "file_type": file_type,
            "size_bytes": len(raw_bytes),
            "url": f"/api/uploads/{saved_name}",
            "content_snippet": content_snippet,
            "ocr_available": file_type == "image",
        }

    @app.get("/api/uploads/{filename}")
    async def get_uploaded_file(filename: str) -> FileResponse:
        """Serve an uploaded file for browser display."""
        clean_name = Path(filename).name
        file_path = upload_path / clean_name
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(file_path)

    @app.post("/api/universes/{universe_id}/dead-ends")
    async def create_dead_end(
        universe_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Explicitly record a dead-end into the reasoning graph for a universe."""
        concept_name = str(payload.get("concept_name", payload.get("name", ""))).strip()
        rationale = str(payload.get("rationale", "")).strip()
        penalty_weight = float(payload.get("penalty_weight", 2.0))
        domain = str(payload.get("domain", "security")).strip()
        trigger_keywords = payload.get("trigger_keywords")

        if not concept_name:
            raise HTTPException(status_code=400, detail="concept_name is required")
        if not rationale:
            raise HTTPException(status_code=400, detail="rationale is required")

        session = session_manager.get_or_create(universe_id)
        from mcp.tools.record_dead_end import record_dead_end

        result = record_dead_end(
            concept_name=concept_name,
            rationale=rationale,
            penalty_weight=penalty_weight,
            domain=domain,
            session=session,
            universe_id=universe_id,
            trigger_keywords=trigger_keywords,
        )
        return result

    @app.post("/api/universes/{universe_id}/output-constraints")
    async def set_output_constraints(
        universe_id: str,
        payload: OutputConstraintsRequest,
    ) -> dict[str, Any]:
        """Declare the deterministic output rules enforced on a universe."""
        constraints = OutputConstraints.from_mapping(payload.model_dump())
        session_manager.set_output_constraints(universe_id, constraints)
        return {
            "status": "success",
            "universe_id": universe_id,
            "forbidden_patterns": list(constraints.forbidden_patterns),
            "forbidden_characters": list(constraints.forbidden_characters),
            "schema_enforcement": constraints.schema_enforcement,
        }

    @app.post("/api/universes/{universe_id}/rollback")
    async def rollback_universe(
        universe_id: str,
    ) -> dict[str, Any]:
        """Roll back the last user-assistant exchange from the active buffer."""
        session = session_manager.session()
        removed = session.rollback_last_exchange(universe_id)
        return {
            "universe_id": universe_id,
            "status": "ok",
            "removed_turns": len(removed),
        }

    @app.post("/api/universes/{universe_id}/reject")
    async def reject_turn(
        universe_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reject the last turn, mark a FAILED_DEAD_END penalty, and roll back."""
        reason = str((payload or {}).get("reason", "Respuesta rechazada")).strip() if payload else "Respuesta rechazada"
        session = session_manager.session()
        removed = session.rollback_last_exchange(universe_id)
        concept_id = session.record_dead_end(
            rationale=reason,
            universe_id=universe_id,
            penalty_weight=2.5,
        )
        return {
            "universe_id": universe_id,
            "status": "ok",
            "removed_turns": len(removed),
            "dead_end_id": concept_id,
            "reason": reason,
        }
