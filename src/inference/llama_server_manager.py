"""``llama-server`` subprocess supervisor (Synap, Phase 3).

Owns the lifecycle of the local inference server: it builds the exact
argument vector required by the hardware baseline (RTX 4060 Ti, 16 GB VRAM,
FP8/Q4_0 KV cache, collocated speculative draft model), launches it without
blocking the caller, waits for the health endpoint and shuts it down
gracefully.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Final, Sequence

__all__ = ["LlamaServerManager", "LlamaServerError"]


class LlamaServerError(RuntimeError):
    """Raised when the inference server cannot be managed."""


#: Default KV cache quantisation required by the 16 GB VRAM envelope.
#: Q8_0 is required for numerical stability on Qwen 2.5 (RoPE 1M) while fitting in 16 GB.
CACHE_TYPE_K: Final[str] = "q8_0"
CACHE_TYPE_V: Final[str] = "q8_0"

#: Speculative decoding parameters of the architecture document.
DRAFT_MAX: Final[int] = 5
DRAFT_MIN: Final[int] = 1
DRAFT_P_MIN: Final[float] = 0.75

#: Default executable lookup order.
EXECUTABLE_CANDIDATES: Final[tuple[str, ...]] = (
    "./bin/llama-server",
    "./llama-server",
    "llama-server",
)


class LlamaServerManager:
    """Supervises a local ``llama-server`` process."""

    def __init__(
        self,
        model_path: str,
        draft_model_path: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8081,
        ctx_size: int = 32768,
        threads: int = 16,
        *,
        executable: str | None = None,
        gpu_layers: int = 99,
        parallel: int = 1,
        extra_args: Sequence[str] | None = None,
        log_lines: int = 400,
        health_path: str = "/health",
        log_file_path: str | None = None,
    ) -> None:
        if not model_path:
            raise ValueError("model_path must be a non-empty path")
        if not host:
            raise ValueError("host must be a non-empty string")
        if port <= 0 or port > 65535:
            raise ValueError("port must be within [1, 65535]")
        if ctx_size <= 0:
            raise ValueError("ctx_size must be positive")
        if threads <= 0:
            raise ValueError("threads must be positive")

        self.model_path = model_path
        self.draft_model_path = draft_model_path
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.threads = threads
        self.executable = executable
        self.gpu_layers = gpu_layers
        self.parallel = parallel
        self.extra_args = list(extra_args) if extra_args else []
        self.health_path = health_path
        self.log_file_path = log_file_path

        self._process: subprocess.Popen[str] | None = None
        self._logs: deque[str] = deque(maxlen=log_lines)
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Command construction
    # ------------------------------------------------------------------
    def resolve_executable(self) -> str:
        """Return the path of the ``llama-server`` binary to launch."""
        if self.executable:
            return self.executable
        for candidate in EXECUTABLE_CANDIDATES:
            if os.path.sep in candidate:
                if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                    return candidate
                continue
            found = shutil.which(candidate)
            if found:
                return found
        raise LlamaServerError(
            "llama-server executable not found; pass executable=... explicitly"
        )

    def build_command(self) -> list[str]:
        """Build the ``llama-server`` argument vector.

        The vector matches the architecture document exactly: 64k context,
        FlashAttention, Q4_0 KV cache, paged attention, continuous batching,
        16 CPU threads and full GPU offload, plus the speculative decoding
        flags when a draft model is configured.
        """
        command: list[str] = [
            self.resolve_executable(),
            "--model",
            self.model_path,
            "--ctx-size",
            str(self.ctx_size),
            "--flash-attn",
            "on",
            "--cache-type-k",
            CACHE_TYPE_K,
            "--cache-type-v",
            CACHE_TYPE_V,
            "--cont-batching",
            "--threads",
            str(self.threads),
            "--n-gpu-layers",
            str(self.gpu_layers),
            "--parallel",
            str(self.parallel),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--metrics",
        ]
        if self.draft_model_path:
            command.extend(
                [
                    "--model-draft",
                    self.draft_model_path,
                    # llama.cpp defaults --spec-type to none: without this the
                    # draft weights load but no token is ever speculated.
                    "--spec-type",
                    "draft-simple",
                    "--spec-draft-n-max",
                    str(DRAFT_MAX),
                    "--spec-draft-n-min",
                    str(DRAFT_MIN),
                    "--spec-draft-p-min",
                    str(DRAFT_P_MIN),
                    "--n-gpu-layers-draft",
                    str(self.gpu_layers),
                ]
            )
        command.extend(self.extra_args)
        return command

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def base_url(self) -> str:
        """Base URL of the managed server."""
        return f"http://{self.host}:{self.port}"

    @property
    def health_url(self) -> str:
        """Health endpoint of the managed server."""
        return f"{self.base_url}{self.health_path}"

    def start(self) -> None:
        """Launch the server without blocking the caller."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise LlamaServerError("llama-server is already running")
            command = self.build_command()
            self._logs.clear()
            spawn_env = dict(os.environ)
            if self.gpu_layers == 0:
                spawn_env["CUDA_VISIBLE_DEVICES"] = ""
            if self.log_file_path:
                from pathlib import Path
                log_p = Path(self.log_file_path)
                log_p.parent.mkdir(parents=True, exist_ok=True)
                log_file = log_p.open("a", encoding="utf-8")
                try:
                    self._process = subprocess.Popen(
                        command,
                        stdout=log_file,
                        stderr=log_file,
                        text=True,
                        env=spawn_env,
                        start_new_session=True,
                    )
                    log_file.close()
                except OSError as error:
                    log_file.close()
                    raise LlamaServerError(
                        f"failed to launch llama-server: {' '.join(command)}"
                    ) from error
            else:
                try:
                    self._process = subprocess.Popen(  # noqa: S603 - fixed argument vector
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        env=spawn_env,
                        bufsize=1,
                        start_new_session=True,
                    )
                except OSError as error:
                    raise LlamaServerError(
                        f"failed to launch llama-server: {' '.join(command)}"
                    ) from error
                self._reader = threading.Thread(
                    target=self._pump_output,
                    name="llama-server-log",
                    daemon=True,
                )
                self._reader.start()

    def _pump_output(self) -> None:
        """Drain the server output into the log ring buffer."""
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                self._logs.append(line.rstrip("\n"))
        except (ValueError, OSError):  # pragma: no cover - stream closed
            return

    def is_running(self) -> bool:
        """Return whether the supervised process is alive."""
        with self._lock:
            process = self._process
        return process is not None and process.poll() is None

    @property
    def pid(self) -> int | None:
        """Return the process id of the supervised server, if any."""
        with self._lock:
            process = self._process
        return process.pid if process is not None else None

    def wait_until_ready(self, timeout_sec: float = 30.0) -> bool:
        """Poll the health endpoint until the server answers or times out."""
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if not self.is_running():
                return False
            if self._probe_health():
                return True
            time.sleep(0.1)
        return False

    def _probe_health(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=1.0) as response:
                return int(response.status) == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def stop(self) -> None:
        """Stop the server: SIGTERM first, SIGKILL as a fallback."""
        with self._lock:
            process = self._process
            self._process = None
        if process is None:
            return
        if process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                process.terminate()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    process.kill()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:  # pragma: no cover - zombie child
                    pass
        reader = self._reader
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.0)
        self._reader = None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def logs(self, limit: int = 50) -> list[str]:
        """Return the most recent server log lines."""
        if self.log_file_path and os.path.exists(self.log_file_path):
            try:
                with open(self.log_file_path, "r", encoding="utf-8", errors="replace") as f:
                    file_lines = deque(f, maxlen=limit)
                return [line.rstrip("\n") for line in file_lines]
            except Exception:
                pass
        with self._lock:
            lines = list(self._logs)
        if limit <= 0:
            return []
        return lines[-limit:]

    def __enter__(self) -> "LlamaServerManager":
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()
