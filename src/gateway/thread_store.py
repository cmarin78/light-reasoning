"""File-backed conversation thread store for the gateway web UI."""

from __future__ import annotations

import builtins
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Final, Mapping

__all__ = ["DEFAULT_THREADS_DIR", "ThreadStore"]

DEFAULT_THREADS_DIR: Final[str] = "./data/threads"
_THREAD_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]{1,128}")


class ThreadStore:
    """File-backed store for the conversation threads.

    The browser keeps a copy in ``localStorage`` for an instant, optimistic UI;
    this store is the authoritative copy that survives a page reload and is
    shared between tabs and devices on the local network.
    """

    def __init__(self, directory: str = DEFAULT_THREADS_DIR) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, thread_id: str) -> Path:
        """Return the file of a thread, rejecting unsafe identifiers."""
        if not _THREAD_ID_PATTERN.fullmatch(thread_id):
            raise ValueError(f"invalid thread id: {thread_id!r}")
        return self.directory / f"{thread_id}.json"

    def list(self) -> list[dict[str, Any]]:
        """Return the summary of every stored thread, newest first."""
        threads: list[dict[str, Any]] = []
        with self._lock:
            files = sorted(self.directory.glob("*.json"))
            for path in files:
                payload = self._read(path)
                if payload is None:
                    continue
                messages = payload.get("messages")
                threads.append(
                    {
                        "id": str(payload.get("id", path.stem)),
                        "universe_id": str(payload.get("universe_id", "")),
                        "title": str(payload.get("title", "New chat")),
                        "message_count": len(messages) if isinstance(messages, list) else 0,
                        "created_at": int(payload.get("created_at", 0)),
                        "updated_at": int(payload.get("updated_at", 0)),
                    }
                )
        threads.sort(key=lambda item: int(item["updated_at"]), reverse=True)
        return threads

    def search(self, query: str, limit: int = 50) -> builtins.list[dict[str, Any]]:
        """Search stored threads by title, message content, or universe."""
        clean_q = query.strip().lower()
        if not clean_q:
            return self.list()[:limit]

        matches: builtins.list[dict[str, Any]] = []
        with self._lock:
            files = sorted(self.directory.glob("*.json"))
            for path in files:
                payload = self._read(path)
                if payload is None:
                    continue
                title = str(payload.get("title", ""))
                universe_id = str(payload.get("universe_id", ""))
                messages = payload.get("messages") or []

                matched_snippet = ""
                score = 0

                if clean_q in title.lower():
                    score += 10
                    matched_snippet = title
                elif clean_q in universe_id.lower():
                    score += 5
                    matched_snippet = f"Universe: {universe_id}"

                if isinstance(messages, list):
                    for msg in messages:
                        content = str(msg.get("display_content") or msg.get("content") or "")
                        idx = content.lower().find(clean_q)
                        if idx != -1:
                            score += 2
                            if not matched_snippet or score <= 2:
                                start = max(0, idx - 30)
                                end = min(len(content), idx + len(clean_q) + 40)
                                snippet = content[start:end].replace("\n", " ").strip()
                                if start > 0:
                                    snippet = "…" + snippet
                                if end < len(content):
                                    snippet = snippet + "…"
                                matched_snippet = snippet

                if score > 0:
                    matches.append(
                        {
                            "id": str(payload.get("id", path.stem)),
                            "universe_id": universe_id,
                            "title": title or "New chat",
                            "message_count": len(messages),
                            "created_at": int(payload.get("created_at", 0)),
                            "updated_at": int(payload.get("updated_at", 0)),
                            "snippet": matched_snippet,
                            "score": score,
                        }
                    )
        matches.sort(
            key=lambda item: (item["score"], int(item["updated_at"])),
            reverse=True,
        )
        return matches[:limit]

    def get(self, thread_id: str) -> dict[str, Any] | None:
        """Return a full thread, or ``None`` when it is unknown."""
        path = self._path(thread_id)
        with self._lock:
            return self._read(path)

    def upsert(self, thread: Mapping[str, Any]) -> dict[str, Any]:
        """Create or update a thread and return the stored record."""
        thread_id = str(thread.get("id", "")).strip()
        path = self._path(thread_id)
        messages = thread.get("messages")
        record: dict[str, Any] = {
            "id": thread_id,
            "universe_id": str(thread.get("universe_id", "")),
            "title": str(thread.get("title", "New chat")),
            "messages": list(messages) if isinstance(messages, list) else [],
            "created_at": int(thread.get("created_at", 0) or int(time.time() * 1000)),
            "updated_at": int(thread.get("updated_at", 0) or int(time.time() * 1000)),
        }
        with self._lock:
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            os.replace(temporary, path)
        return record

    def delete(self, thread_id: str) -> bool:
        """Delete a thread; returns ``False`` when it did not exist."""
        path = self._path(thread_id)
        with self._lock:
            if not path.exists():
                return False
            path.unlink()
            return True

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
