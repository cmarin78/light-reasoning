#!/usr/bin/env python3
"""Benchmark speculative decoding (draft model) against a plain llama-server.

The script drives llama-server over HTTP and reads the per-request timings plus
the speculative counters exposed by /metrics:

    spec_decode_num_draft_tokens_total
    spec_decode_num_accepted_tokens_total
    spec_decode_num_drafts_total

It can either launch its own servers (one with the draft model + --spec-type,
one without) or attach to an already running server with --attach.

Examples
--------
Launch both configurations on a spare port and measure at 4k and 8k context:

    python scripts/bench_speculative.py --ctx 4096,8192

Measure the already running stack (no launch, no restart):

    python scripts/bench_speculative.py --attach 8081 --ctx 4096

Tune the draft length:

    python scripts/bench_speculative.py --ctx 4096 --spec-n-max 3,5,7

Notes
-----
* The production server is not touched; launched servers use --port.
* Prompts are synthetic (a repeated paragraph) sized with /tokenize, so the
  long-context rows exercise real prompt processing.
* cache_prompt is disabled so every row pays full prompt processing.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LLAMA_BIN = REPO_ROOT / "bin" / "llama-b12284"
SERVER_BIN = LLAMA_BIN / "llama-server"

DEFAULT_MODEL = "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
DEFAULT_DRAFT = "models/Qwen2.5-0.5B-Instruct-Q8_0.gguf"

FILLER = (
    "The quick brown fox jumps over the lazy dog while the river carries "
    "sediment downstream and the archive records every observation. "
)

PROMPT_SEEDS = [
    "Write a detailed essay about the history of the Roman Empire, covering at least 200 words.",
    "Explain how a draw call becomes pixels on screen, step by step.",
    "A farmer has 17 sheep and all but 9 run away. How many remain? Explain.",
]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _post(url: str, payload: dict, timeout: float = 3600) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _get_text(url: str, timeout: float = 5) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode()


def wait_health(base_url: str, timeout: float = 600) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if "ok" in _get_text(f"{base_url}/health", timeout=2):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server at {base_url} did not become healthy in {timeout}s")


def token_count(base_url: str, text: str) -> int:
    try:
        return len(_post(f"{base_url}/tokenize", {"content": text}, timeout=60)["tokens"])
    except (urllib.error.URLError, KeyError, json.JSONDecodeError):
        return max(1, len(text) // 4)


def make_prompt(base_url: str, target_tokens: int, seed: str) -> str:
    """Grow a synthetic prompt until it reaches roughly target_tokens."""
    if target_tokens <= 64:
        return seed
    text = seed + "\n\n" + FILLER
    while token_count(base_url, text) < target_tokens:
        text += FILLER
    return text


def spec_counters(base_url: str) -> dict[str, int]:
    out = {}
    try:
        text = _get_text(f"{base_url}/metrics", timeout=10)
    except (urllib.error.URLError, OSError):
        return out
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for key in (
            "spec_decode_num_draft_tokens_total",
            "spec_decode_num_accepted_tokens_total",
            "spec_decode_num_drafts_total",
        ):
            if line.startswith(f"llamacpp:{key} "):
                out[key] = int(float(line.split()[-1]))
    return out


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------
def build_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(LLAMA_BIN)]
    paths += [str(p) for p in sorted((REPO_ROOT / "bin").glob("cudart-*")) if p.is_dir()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths + [env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    return env


class Server:
    def __init__(self, args: argparse.Namespace, port: int, draft: bool, spec_n_max: int):
        self.args = args
        self.port = port
        self.draft = draft
        self.spec_n_max = spec_n_max
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        a = self.args
        cmd = [
            str(SERVER_BIN),
            "--model", a.model,
            "--ctx-size", str(a.ctx_size),
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--cont-batching",
            "--threads", str(a.threads),
            "--n-gpu-layers", str(a.ngl),
            "--parallel", "1",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--metrics",
        ]
        if a.no_kv_offload:
            cmd.append("--no-kv-offload")
        if a.ubatch:
            cmd += ["--ubatch-size", str(a.ubatch)]
        if self.draft:
            cmd += [
                "--model-draft", a.draft_model,
                "--spec-type", "draft-simple",
                "--spec-draft-n-max", str(self.spec_n_max),
                "--spec-draft-n-min", str(a.spec_n_min),
                "--spec-draft-p-min", str(a.spec_p_min),
                "--n-gpu-layers-draft", str(a.ngl_draft),
            ]
        return cmd

    def __enter__(self) -> "Server":
        self.log_path = Path(tempfile.mkstemp(prefix="bench_spec_", suffix=".log")[1])
        log = self.log_path.open("wb")
        print(f"  launching {'spec' if self.draft else 'baseline'} server on :{self.port} ...", flush=True)
        self.proc = subprocess.Popen(
            self.command(), cwd=REPO_ROOT, env=build_env(), stdout=log, stderr=subprocess.STDOUT
        )
        log.close()
        wait_health(self.base_url)
        return self

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log_path and self.log_path.exists():
            if exc[0] is not None:
                print(f"  server log kept for debugging: {self.log_path}", file=sys.stderr)
            else:
                self.log_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
@dataclass
class Row:
    ctx: int
    mode: str
    n_max: int
    prompt_n: int
    pp_tps: float
    tg_tps: float
    draft_n: int
    accepted: int
    drafts: int

    @property
    def accept_rate(self) -> float:
        return self.accepted / self.draft_n if self.draft_n else 0.0

    @property
    def draft_len(self) -> float:
        return self.draft_n / self.drafts if self.drafts else 0.0

    @property
    def accepted_per_step(self) -> float:
        return self.accepted / self.drafts if self.drafts else 0.0


def measure_once(base_url: str, ctx: int, mode: str, n_max: int, seed: str,
                 n_predict: int, temperature: float) -> Row:
    # Leave room for the generated tokens inside the 32768 training context.
    target = min(ctx, 32768 - n_predict - 32)
    prompt = make_prompt(base_url, target, seed)
    before = spec_counters(base_url)
    data = _post(
        f"{base_url}/completion",
        {"prompt": prompt, "n_predict": n_predict, "temperature": temperature,
         "cache_prompt": False},
    )
    after = spec_counters(base_url)
    t = data["timings"]
    draft_n = after.get("spec_decode_num_draft_tokens_total", 0) - before.get("spec_decode_num_draft_tokens_total", 0)
    accepted = after.get("spec_decode_num_accepted_tokens_total", 0) - before.get("spec_decode_num_accepted_tokens_total", 0)
    drafts = after.get("spec_decode_num_drafts_total", 0) - before.get("spec_decode_num_drafts_total", 0)
    return Row(
        ctx=ctx,
        mode=mode,
        n_max=n_max,
        prompt_n=t["prompt_n"],
        pp_tps=t["prompt_per_second"],
        tg_tps=t["predicted_per_second"],
        draft_n=draft_n,
        accepted=accepted,
        drafts=drafts,
    )


def print_table(rows: list[Row]) -> None:
    header = ("ctx", "mode", "n_max", "prompt_n", "pp tok/s", "tg tok/s",
              "accept", "draft len", "acc/step")
    print("\n| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        print(
            f"| {r.ctx} | {r.mode} | {r.n_max} | {r.prompt_n} | {r.pp_tps:.1f} | "
            f"{r.tg_tps:.1f} | {r.accept_rate:.1%} | {r.draft_len:.2f} | "
            f"{r.accepted_per_step:.2f} |"
        )


def aggregate(rows: list[Row]) -> list[Row]:
    """Average repeated runs for the same (ctx, mode, n_max)."""
    groups: dict[tuple[int, str, int], list[Row]] = {}
    for r in rows:
        groups.setdefault((r.ctx, r.mode, r.n_max), []).append(r)
    out = []
    for key, items in groups.items():
        first = items[0]
        out.append(Row(
            ctx=first.ctx, mode=first.mode, n_max=first.n_max,
            prompt_n=round(statistics.mean(i.prompt_n for i in items)),
            pp_tps=statistics.mean(i.pp_tps for i in items),
            tg_tps=statistics.mean(i.tg_tps for i in items),
            draft_n=round(statistics.mean(i.draft_n for i in items)),
            accepted=round(statistics.mean(i.accepted for i in items)),
            drafts=round(statistics.mean(i.drafts for i in items)),
        ))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--draft-model", default=DEFAULT_DRAFT)
    p.add_argument("--attach", type=int, default=None,
                   help="Port of an already running server; no server is launched.")
    p.add_argument("--port", type=int, default=8091, help="Base port for launched servers.")
    p.add_argument("--ctx", default="4096",
                   help="Comma separated prompt token targets (also used as server ctx-size).")
    p.add_argument("--n-predict", type=int, default=64)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--modes", default="spec,baseline",
                   help="Comma separated subset of spec,baseline to run.")
    p.add_argument("--spec-n-max", default="5")
    p.add_argument("--spec-n-min", type=int, default=1)
    p.add_argument("--spec-p-min", type=float, default=0.75)
    p.add_argument("--ngl", type=int, default=-1)
    p.add_argument("--ngl-draft", type=int, default=-1)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--ubatch", type=int, default=128)
    p.add_argument("--no-kv-offload", action="store_true")
    p.add_argument("--json", action="store_true", help="Print the raw rows as JSON too.")
    a = p.parse_args(argv)
    a.ctx_size = max(int(c) for c in a.ctx.split(",")) + 512
    return a


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    ctxs = [int(c) for c in args.ctx.split(",")]
    n_maxes = [int(n) for n in args.spec_n_max.split(",")]

    if not SERVER_BIN.exists() and args.attach is None:
        print(f"error: {SERVER_BIN} not found", file=sys.stderr)
        return 2

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    rows: list[Row] = []
    jobs: list[tuple[str, int, int]] = []  # (mode, n_max, ctx)
    for ctx in ctxs:
        if "spec" in modes:
            for n_max in n_maxes:
                jobs.append(("spec", n_max, ctx))
        if "baseline" in modes:
            jobs.append(("baseline", 0, ctx))

    if args.attach is not None:
        base_url = f"http://127.0.0.1:{args.attach}"
        wait_health(base_url)
        if len(n_maxes) > 1:
            print("warning: --attach cannot change n_max per request; using "
                  f"{n_maxes[0]}", file=sys.stderr)
            n_maxes = n_maxes[:1]
        counters = spec_counters(base_url)
        print(f"attached to :{args.attach}; spec counters now: {counters}")
        # Attached servers keep one configuration: n_max cannot be tuned there.
        for ctx in ctxs:
            for mode, n_max in (("spec", n_maxes[0]), ("baseline", 0)):
                if mode not in modes:
                    continue
                for run in range(args.runs):
                    print(f"  {mode} n_max={n_max} ctx~{ctx} run {run + 1}/{args.runs}", flush=True)
                    rows.append(measure_once(base_url, ctx, mode, n_max,
                                             PROMPT_SEEDS[ctx % len(PROMPT_SEEDS)],
                                             args.n_predict, args.temperature))
    else:
        port = args.port
        for mode, n_max, ctx in jobs:
            with Server(args, port, draft=(mode == "spec"), spec_n_max=n_max) as srv:
                for run in range(args.runs):
                    print(f"  {mode} n_max={n_max} ctx~{ctx} run {run + 1}/{args.runs}", flush=True)
                    rows.append(measure_once(srv.base_url, ctx, mode, n_max,
                                             PROMPT_SEEDS[ctx % len(PROMPT_SEEDS)],
                                             args.n_predict, args.temperature))
            port += 1

    summary = aggregate(rows)
    print_table(summary)
    if args.json:
        print(json.dumps([r.__dict__ for r in rows], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
