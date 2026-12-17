"""Low-level Kùzu primitives shared by the aggregate mixins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any, Mapping


class GraphPrimitives(ABC):
    """The Kùzu primitives every aggregate mixin may call.

    ``KuzuGraphEngine`` implements them; the mixins only consume them, so the
    facade keeps one connection, one write lock and one transaction policy.
    """

    @abstractmethod
    def _execute(self, query: str, params: Mapping[str, Any] | None = None) -> None:
        """Run a write statement."""

    @abstractmethod
    def _fetch(
        self, query: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """Run a read statement and return its rows."""

    @staticmethod
    @abstractmethod
    def _now_ms() -> int:
        """Return the current epoch time in milliseconds."""

    @abstractmethod
    def _transaction(self) -> AbstractContextManager[None]:
        """Open one write transaction."""
