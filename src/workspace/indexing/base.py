"""Shared interface for the workspace-indexer concern mixins.

The concern modules depend on this leaf, never on the facade: the facade
composes them, so importing it back would close a cycle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class IndexerCore(ABC):
    """Surface every workspace-indexer concern may rely on."""

    cache_dir: Path
    _indices: dict[str, dict[str, Any]]
    _active_root: Path | None

    @abstractmethod
    def _resolve_root(self, raw_path: str | Path = ".") -> Path:
        """Resolve a workspace directory across CWD, active root, HOME, and ancestors."""

    @abstractmethod
    def _load_cached(self, root: Path) -> dict[str, Any] | None:
        """Return the cached index for a workspace root, if any."""

    @abstractmethod
    def _save_cached(self, root: Path, index_data: dict[str, Any]) -> None:
        """Persist an index for a workspace root."""

    @abstractmethod
    def index_workspace(
        self,
        path: str | Path = ".",
        force: bool = False,
        max_files: int = 10_000,
    ) -> dict[str, Any]:
        """Index or incrementally update a workspace directory across all formats."""

    @abstractmethod
    def _profile_tabular_file(
        self, full_path: Path, rel_path: str, alias: str
    ) -> dict[str, Any]:
        """Profile a tabular file into a schema record."""
