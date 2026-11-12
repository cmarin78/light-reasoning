"""Universal Workspace Indexer & Multi-Format Project Explorer for Synap."""

from .indexer import (
    MAX_INSPECT_LINES,
    WorkspaceIndexer,
    default_workspace_indexer,
)

__all__ = [
    "MAX_INSPECT_LINES",
    "WorkspaceIndexer",
    "default_workspace_indexer",
]
