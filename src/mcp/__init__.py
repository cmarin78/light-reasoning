"""Synap Model Context Protocol (MCP) tool integration."""

from .registry import MCPRegistry, default_registry
from .tools.deep_reasoning import deep_reasoning
from .tools.docker_sandbox import docker_sandbox
from .tools.git_tool import git_clone, git_inspect
from .tools.host_cli import host_cli
from .tools.ocr import ocr
from .tools.spawn_subagent import spawn_subagent
from .tools.web_search import verify_source, verify_source_url, web_search
from .tools.workspace import (
    workspace_exec,
    workspace_index,
    workspace_inspect,
    workspace_map,
    workspace_query,
    workspace_write,
)

__all__ = [
    "MCPRegistry",
    "default_registry",
    "web_search",
    "verify_source",
    "verify_source_url",
    "host_cli",
    "docker_sandbox",
    "deep_reasoning",
    "ocr",
    "spawn_subagent",
    "git_clone",
    "git_inspect",
    "workspace_index",
    "workspace_map",
    "workspace_query",
    "workspace_inspect",
    "workspace_write",
    "workspace_exec",
]
