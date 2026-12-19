"""Session ownership for the Synap gateway.

One ChatSession serves every universe: one graph handle, one vector index and
one background extraction pipeline, so the gateway never opens the database
twice.
"""

from __future__ import annotations

from inference.config import GPU_MASTER_URL
import logging
import threading

from core.session import ChatSession
from mcp.guardrails import OutputConstraints

logger = logging.getLogger("synap.gateway")


class SessionManager:
    """Owns the single :class:`ChatSession` serving every universe.

    One session keeps one graph handle, one vector index and one background
    extraction pipeline; the universes are routed per turn, so the gateway
    never opens the database twice.
    """

    def __init__(
        self,
        db_path: str = "./data/kuzu_reasoning_graph",
        wal_path: str = "./data/episodic_wal.duckdb",
        server_url: str = GPU_MASTER_URL,
        offline_simulation: bool = False,
    ) -> None:
        self.db_path = db_path
        self.wal_path = wal_path
        self.server_url = server_url
        self.offline_simulation = offline_simulation
        self._session: ChatSession | None = None
        self._lock = threading.Lock()
        self._output_constraints: dict[str, OutputConstraints] = {}
        # In-flight /api/goal workers and their cancellation flags. They must
        # be joined before the shared session (and its KùzuDB handles) closes.
        self._goal_workers: list[tuple[threading.Thread, threading.Event]] = []

    def session(self) -> ChatSession:
        """Return the shared session, creating it on first use."""
        with self._lock:
            if self._session is None:
                self._session = ChatSession(
                    universe_id="univ-default",
                    db_path=self.db_path,
                    wal_path=self.wal_path,
                    server_url=self.server_url,
                    offline_simulation=self.offline_simulation,
                )
            return self._session

    def get_or_create(self, universe_id: str) -> ChatSession:
        """Ensure the universe exists and return the shared session."""
        session = self.session()
        clean_id = universe_id.strip() or "univ-default"
        if clean_id not in session.known_universes():
            session.use_universe(clean_id)
        return session

    def universes(self) -> list[str]:
        """Return the universes the gateway can serve."""
        return self.session().known_universes()

    def set_output_constraints(
        self, universe_id: str, constraints: OutputConstraints
    ) -> None:
        """Declare the output rules enforced on every turn of a universe."""
        with self._lock:
            if constraints.is_empty():
                self._output_constraints.pop(universe_id, None)
            else:
                self._output_constraints[universe_id] = constraints

    def get_output_constraints(self, universe_id: str) -> OutputConstraints:
        """Return the output rules declared for a universe."""
        with self._lock:
            return self._output_constraints.get(universe_id, OutputConstraints())

    def close_all(self) -> None:
        """Close all active sessions and flush background pipelines."""
        with self._lock:
            session = self._session
            self._session = None
            workers = self._goal_workers
            self._goal_workers = []
        # Goal workers share this session: stop them and wait before closing
        # the database they are still reading and writing.
        for _, cancel in workers:
            cancel.set()
        for thread, _ in workers:
            thread.join(timeout=60.0)
            if thread.is_alive():
                logger.warning(
                    "goal worker still running after 60s; keeping the session open "
                    "instead of closing KùzuDB under it"
                )
                return
        if session is not None:
            try:
                session.close()
            except Exception:
                logger.exception("Error closing session")

    def track_goal_worker(
        self, thread: threading.Thread, cancel: threading.Event
    ) -> None:
        """Register a /api/goal worker so shutdown can stop and join it."""
        with self._lock:
            self._goal_workers.append((thread, cancel))

    @property
    def active_count(self) -> int:
        """Number of universes currently served."""
        with self._lock:
            if self._session is None:
                return 0
            return len(self._session.known_universes())
