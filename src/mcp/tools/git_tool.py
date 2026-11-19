"""Git & GitHub repository ingestion tools for Synap.

Two MCP tools power repository audits:

- ``git_clone``: shallow-clone a GitHub repository into the workspace so the
  indexer can ingest it (``git clone --depth 1``).
- ``git_inspect``: summarize the recent history of a local checkout (commit
  messages, contributors, and per-file change statistics).

Both tools are hardened against command injection: the repository URL is
validated against an explicit allowlist of GitHub URL shapes and every
invocation uses an argument vector (``shell=False``), never a command string.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger("synap.mcp.git")

#: Timeout applied to a single ``git clone`` invocation.
GIT_CLONE_TIMEOUT_SEC: Final[float] = 60.0

#: Timeout applied to a single ``git log``/``git rev-parse`` invocation.
GIT_INSPECT_TIMEOUT_SEC: Final[float] = 30.0

#: Maximum number of stdout characters returned to the model.
MAX_OUTPUT_CHARS: Final[int] = 32_768

#: Maximum number of commits inspected by a single ``git_inspect`` call.
MAX_COMMITS: Final[int] = 50

#: Maximum clone depth accepted by ``git_clone``.
MAX_CLONE_DEPTH: Final[int] = 100

_OWNER_RE: Final[str] = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,38})"
_REPO_RE: Final[str] = r"[A-Za-z0-9._-]{1,100}"

#: HTTPS clone URLs, e.g. ``https://github.com/owner/repo.git``.
_GITHUB_HTTPS_RE: Final[re.Pattern[str]] = re.compile(
    rf"^https://(?:www\.)?github\.com/{_OWNER_RE}/{_REPO_RE}(?:\.git)?/?$"
)

#: SSH clone URLs, e.g. ``git@github.com:owner/repo.git`` or
#: ``ssh://git@github.com/owner/repo.git``.
_GITHUB_SSH_RE: Final[re.Pattern[str]] = re.compile(
    rf"^(?:ssh://)?git@github\.com[:/]{_OWNER_RE}/{_REPO_RE}(?:\.git)?/?$"
)

#: Anonymous git protocol URLs, e.g. ``git://github.com/owner/repo.git``.
_GITHUB_GIT_RE: Final[re.Pattern[str]] = re.compile(
    rf"^git://github\.com/{_OWNER_RE}/{_REPO_RE}(?:\.git)?/?$"
)

#: Characters that are never legitimate in a repository URL.
_FORBIDDEN_URL_CHARS: Final[frozenset[str]] = frozenset(
    " \t\r\n;|&$`<>(){}[]'\"\\*?!~^#% "
)

#: Record separator used to delimit commits in the ``git log`` output.
_RECORD_SEP: Final[str] = "\x1e"

#: Field separator used inside a commit header line.
_FIELD_SEP: Final[str] = "\x1f"


def _git_binary() -> str | None:
    """Locate the ``git`` executable on the host system."""
    return shutil.which("git")


def validate_repo_url(repo_url: str) -> tuple[bool, str]:
    """Validate a repository URL against the allowlisted GitHub URL shapes.

    Returns a ``(is_valid, reason)`` tuple; ``reason`` explains the rejection.
    """
    clean = repo_url.strip()
    if not clean:
        return False, "Repository URL cannot be empty."
    if clean != repo_url.strip():
        return False, "Repository URL contains leading or trailing whitespace."
    if any(ch in _FORBIDDEN_URL_CHARS for ch in clean):
        return False, (
            "Repository URL contains forbidden characters. Only plain GitHub "
            "HTTPS/SSH URLs are allowed."
        )
    if clean.startswith("-"):
        return False, "Repository URL must not start with '-'."
    if ".." in clean:
        return False, "Repository URL must not contain '..'."
    if _GITHUB_HTTPS_RE.match(clean):
        return True, ""
    if _GITHUB_SSH_RE.match(clean):
        return True, ""
    if _GITHUB_GIT_RE.match(clean):
        return True, ""
    return False, (
        "Unsupported repository URL. Allowed forms: "
        "https://github.com/<owner>/<repo>[.git], "
        "git@github.com:<owner>/<repo>[.git], "
        "ssh://git@github.com/<owner>/<repo>[.git], "
        "git://github.com/<owner>/<repo>[.git]."
    )


def _resolve_target(target_dir: str) -> Path:
    """Resolve the clone destination into an absolute path."""
    candidate = Path(target_dir.strip()).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path.cwd() / candidate).resolve()


def git_clone(
    repo_url: str,
    target_dir: str,
    depth: int = 1,
    timeout: float = GIT_CLONE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Shallow-clone a GitHub repository into ``target_dir`` for repository audits."""
    valid, reason = validate_repo_url(repo_url)
    if not valid:
        return {
            "repo_url": repo_url,
            "target_dir": target_dir,
            "error": reason,
            "status": "error",
        }

    if not target_dir.strip():
        return {
            "repo_url": repo_url,
            "target_dir": target_dir,
            "error": "Target directory cannot be empty.",
            "status": "error",
        }

    clone_depth = max(1, min(int(depth), MAX_CLONE_DEPTH))
    git_bin = _git_binary()
    if not git_bin:
        return {
            "repo_url": repo_url,
            "target_dir": target_dir,
            "error": "The 'git' binary is not installed on the host system.",
            "status": "error",
        }

    target = _resolve_target(target_dir)
    if target.exists():
        if not target.is_dir():
            return {
                "repo_url": repo_url,
                "target_dir": str(target),
                "error": f"Target path exists and is not a directory: {str(target)!r}",
                "status": "error",
            }
        if any(target.iterdir()):
            return {
                "repo_url": repo_url,
                "target_dir": str(target),
                "error": f"Target directory is not empty: {str(target)!r}",
                "status": "error",
            }

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {
            "repo_url": repo_url,
            "target_dir": str(target),
            "error": f"Cannot create parent directory for {str(target)!r}: {exc}",
            "status": "error",
        }

    cmd = [
        git_bin,
        "clone",
        "--depth",
        str(clone_depth),
        "--",
        repo_url.strip(),
        str(target),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "repo_url": repo_url,
            "target_dir": str(target),
            "depth": clone_depth,
            "error": f"git clone timed out after {timeout:.1f} seconds",
            "status": "error",
        }
    except OSError as exc:
        return {
            "repo_url": repo_url,
            "target_dir": str(target),
            "depth": clone_depth,
            "error": f"Failed to execute git clone: {exc}",
            "status": "error",
        }

    if proc.returncode != 0:
        return {
            "repo_url": repo_url,
            "target_dir": str(target),
            "depth": clone_depth,
            "exit_code": proc.returncode,
            "error": (proc.stderr or proc.stdout).strip()[:2_000]
            or f"git clone exited with code {proc.returncode}",
            "status": "error",
        }

    return {
        "status": "success",
        "repo_url": repo_url.strip(),
        "target_dir": str(target),
        "depth": clone_depth,
        "exit_code": 0,
        "stdout": proc.stdout.strip()[:MAX_OUTPUT_CHARS],
    }


def _run_git(args: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run a git subcommand inside ``cwd`` with an argument vector."""
    git_bin = _git_binary() or "git"
    return subprocess.run(
        [git_bin, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_log(output: str) -> list[dict[str, Any]]:
    """Parse ``git log --numstat`` output into structured commit records."""
    commits: list[dict[str, Any]] = []
    for record in output.split(_RECORD_SEP):
        block = record.strip("\n")
        if not block.strip():
            continue
        header, _, rest = block.partition("\n")
        fields = header.split(_FIELD_SEP)
        if len(fields) < 5:
            continue
        commit_hash, author, email, date, subject = fields[:5]
        files: list[dict[str, Any]] = []
        for line in rest.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            raw_add, raw_del, file_name = parts
            insertions = 0 if raw_add == "-" else int(raw_add or 0)
            deletions = 0 if raw_del == "-" else int(raw_del or 0)
            files.append({
                "file": file_name,
                "insertions": insertions,
                "deletions": deletions,
            })
        commits.append({
            "hash": commit_hash[:12],
            "author": author,
            "email": email,
            "date": date,
            "subject": subject,
            "files": files,
        })
    return commits


def git_inspect(
    repo_path: str = ".",
    max_commits: int = 10,
    timeout: float = GIT_INSPECT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Summarize recent history of a local git checkout (commits, contributors, file stats)."""
    if not repo_path.strip():
        return {"error": "Repository path cannot be empty.", "status": "error"}

    git_bin = _git_binary()
    if not git_bin:
        return {
            "repo_path": repo_path,
            "error": "The 'git' binary is not installed on the host system.",
            "status": "error",
        }

    root = Path(repo_path.strip()).expanduser()
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    if not root.exists() or not root.is_dir():
        return {
            "repo_path": str(root),
            "error": f"Repository directory does not exist: {repo_path!r}",
            "status": "error",
        }
    if not (root / ".git").exists():
        return {
            "repo_path": str(root),
            "error": f"Not a git repository (no .git directory found): {str(root)!r}",
            "status": "error",
        }

    commit_limit = max(1, min(int(max_commits), MAX_COMMITS))
    # The record separator prefixes each commit so the header and its
    # --numstat lines stay grouped together.
    log_format = (
        f"--pretty=format:{_RECORD_SEP}%H{_FIELD_SEP}%an{_FIELD_SEP}%ae"
        f"{_FIELD_SEP}%aI{_FIELD_SEP}%s"
    )
    try:
        log_proc = _run_git(
            ["log", f"-n{commit_limit}", "--numstat", log_format],
            root,
            timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "repo_path": str(root),
            "error": f"git log timed out after {timeout:.1f} seconds",
            "status": "error",
        }
    except OSError as exc:
        return {
            "repo_path": str(root),
            "error": f"Failed to execute git log: {exc}",
            "status": "error",
        }

    if log_proc.returncode != 0:
        return {
            "repo_path": str(root),
            "exit_code": log_proc.returncode,
            "error": (log_proc.stderr or log_proc.stdout).strip()[:2_000]
            or f"git log exited with code {log_proc.returncode}",
            "status": "error",
        }

    commits = _parse_log(log_proc.stdout)

    branch = ""
    try:
        branch_proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root, timeout)
        if branch_proc.returncode == 0:
            branch = branch_proc.stdout.strip()
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.debug("Could not resolve branch for %s: %s", root, exc)

    contributor_counts: dict[tuple[str, str], int] = {}
    file_stats: dict[str, dict[str, int]] = {}
    total_insertions = 0
    total_deletions = 0

    for commit in commits:
        key = (str(commit["author"]), str(commit["email"]))
        contributor_counts[key] = contributor_counts.get(key, 0) + 1
        for entry in commit["files"]:
            file_name = str(entry["file"])
            stats = file_stats.setdefault(
                file_name, {"insertions": 0, "deletions": 0, "commits": 0}
            )
            stats["insertions"] += int(entry["insertions"])
            stats["deletions"] += int(entry["deletions"])
            stats["commits"] += 1
            total_insertions += int(entry["insertions"])
            total_deletions += int(entry["deletions"])

    contributors = [
        {"author": author, "email": email, "commits": count}
        for (author, email), count in sorted(
            contributor_counts.items(), key=lambda item: (-item[1], item[0][0])
        )
    ]
    changed_files = [
        {"file": name, **stats}
        for name, stats in sorted(
            file_stats.items(), key=lambda item: (-item[1]["insertions"], item[0])
        )
    ]

    return {
        "status": "success",
        "repo_path": str(root),
        "branch": branch,
        "commits": commits,
        "commit_count": len(commits),
        "contributors": contributors,
        "file_change_stats": changed_files[:50],
        "totals": {
            "commits": len(commits),
            "files_touched": len(changed_files),
            "insertions": total_insertions,
            "deletions": total_deletions,
        },
    }


GIT_CLONE_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "git_clone",
        "description": (
            "Shallow-clone a GitHub repository into a local directory so it can be "
            "audited with workspace_index / workspace_map / workspace_query. "
            "Only https://github.com/<owner>/<repo>[.git] and GitHub SSH URLs are accepted. "
            "The target directory must be empty or non-existent."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "repo_url": {
                    "type": "string",
                    "description": (
                        "GitHub repository URL, e.g. "
                        "'https://github.com/pallets/flask' or 'git@github.com:pallets/flask.git'."
                    ),
                },
                "target_dir": {
                    "type": "string",
                    "description": "Local directory where the repository will be cloned.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Clone depth in commits (default: 1 shallow clone, max: 100).",
                    "default": 1,
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds for the clone (default: 60).",
                    "default": 60.0,
                },
            },
            "required": ["repo_url", "target_dir"],
        },
    },
}


GIT_INSPECT_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "git_inspect",
        "description": (
            "Summarize the recent history of a local git checkout: the last N commit "
            "messages, the contributors behind them, and per-file insertion/deletion "
            "statistics. Use it to understand how a repository evolved before auditing it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Path to the local git checkout (default: '.').",
                    "default": ".",
                },
                "max_commits": {
                    "type": "integer",
                    "description": "Maximum number of commits to inspect (default: 10, max: 50).",
                    "default": 10,
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds for the git commands (default: 30).",
                    "default": 30.0,
                },
            },
            "required": [],
        },
    },
}
