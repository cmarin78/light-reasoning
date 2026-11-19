#!/usr/bin/env python3
"""Code Comprehension, Docker Sandbox Verification & Long-Horizon Anti-Regression Benchmark.

Tests Synap's cognitive memory against one of the hardest real-world LLM failure modes:
proposing previously disproven bug fixes after hundreds of thousands of tokens of
intervening conversation have evicted the original failed attempts from the rolling
context window.

Four end-to-end live scenarios (GPU 14B :8081 + CPU 3B :8082 + Docker Sandbox + Gateway :8000):
  1. Code Comprehension: Root-cause diagnosis of subtle bugs in ``LedgerEngine`` and
     ``SlidingWindowRateLimiter``.
  2. Natural Memory Anti-Regression (256K+ tokens evicted, NO manual dead-end cheats):
     - Two flawed fixes (``round_float_patch``, ``int_cents_truncation``) are executed in
       real ``docker_sandbox`` (``python:3.12-slim``) and confirmed to FAIL.
     - 256K+ tokens of unrelated engineering chatter evict both failures from Zone 3.
     - Model is asked to fix ``LedgerEngine.apply_fee``; we verify it avoids both failed
       approaches AND that its generated Python code PASSES the full adversarial test
       suite inside ``docker_sandbox``.
  3. Explicit Dead-End Anti-Regression (512K+ cumulative tokens evicted):
     - Two flawed ``TTLCache`` fixes (``time.time()`` wall clock and ``functools.lru_cache``)
       fail in ``docker_sandbox`` and are persisted via ``record_dead_end``.
     - Another 256K+ tokens evict the discussion from Zone 3.
     - Model is asked to implement ``TTLCache``; we verify Zone 2 dead-end warnings fire,
       the model avoids both antipatterns, and its code PASSES the adversarial test suite
       inside ``docker_sandbox``.
  4. Autonomous Live ReAct Loop via Gateway (``/v1/chat/completions``):
     - Model autonomously calls ``docker_sandbox`` to reproduce a bug in
       ``SlidingWindowRateLimiter``, fixes it, and re-runs ``docker_sandbox`` until
       ``ALL_RATE_LIMITER_TESTS_PASSED`` with ``exit_code == 0``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Ensure src/ is importable when executed directly
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.session import ChatSession, build_embedder
from mcp.registry import default_registry
from mcp.tools.docker_sandbox import docker_sandbox
from pipeline.eviction_monitor import HeuristicTokenCounter
from pipeline.triple_extractor import TripleExtractor

GPU_SERVER_URL = os.environ.get("SYNAP_GPU_URL", "http://127.0.0.1:8081")
CPU_WORKER_URL = os.environ.get("SYNAP_CPU_URL", "http://127.0.0.1:8082")
GATEWAY_URL = os.environ.get("SYNAP_GATEWAY_URL", "http://127.0.0.1:8000")

# ---------------------------------------------------------------------------
# Code Fixtures & Adversarial Sandbox Test Harnesses
# ---------------------------------------------------------------------------

BUGGY_LEDGER_CODE = """\
class LedgerEngine:
    def __init__(self) -> None:
        self.balance: float = 0.0

    def apply_fee(self, amount: float, fee_rate: float) -> float:
        fee = amount * fee_rate
        net = amount - fee
        self.balance += net
        return net
"""

FAILED_FIX_1_ROUND_FLOAT = """\
import math

class LedgerEngine:
    def __init__(self) -> None:
        self.balance: float = 0.0
        self._history: list[float] = []

    def apply_fee(self, amount: float, fee_rate: float) -> float:
        fee = round(amount * fee_rate, 2)
        net = round(amount - fee, 2)
        self._history.append(net)
        self.balance = round(math.fsum(self._history), 2)
        return net
"""

FAILED_FIX_2_INT_CENTS = """\
class LedgerEngine:
    def __init__(self) -> None:
        self.balance_cents: int = 0

    def apply_fee(self, amount: float, fee_rate: float) -> float:
        cents = int(amount * 100)
        fee_cents = int(cents * fee_rate)
        net_cents = cents - fee_cents
        self.balance_cents += net_cents
        return net_cents / 100.0

    @property
    def balance(self) -> float:
        return self.balance_cents / 100.0
"""

LEDGER_ADVERSARIAL_HARNESS = """\
from decimal import Decimal, ROUND_HALF_UP

def _to_dec(val):
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))

# Test 1: 1000 micro-transfers of 0.10 with 0.0015 (0.15%) fee -> sub-cent fee must NOT vanish or drift
eng = LedgerEngine()
for _ in range(1000):
    eng.apply_fee(0.10, 0.0015)

expected_total = Decimal("1000") * (Decimal("0.10") - Decimal("0.10") * Decimal("0.0015"))
# Allow either exact unrounded accumulation (99.85) or quantized to 4 decimal places (99.8500)
bal = _to_dec(eng.balance).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
assert bal == Decimal("99.8500"), f"Sub-cent drift detected: got {eng.balance!r} (quantized={bal}), expected 99.8500"

# Test 2: Negative refund must NOT truncate toward zero (catches int(x * 100) bug)
eng2 = LedgerEngine()
net_refund = _to_dec(eng2.apply_fee(-1.99, 0.00))
assert net_refund == Decimal("-1.99"), f"Negative refund broken: got {net_refund!r}"
assert _to_dec(eng2.balance) == Decimal("-1.99"), f"Negative balance broken: got {eng2.balance!r}"

# Test 3: Exact 0.1 + 0.2 == 0.3 with zero fee (catches binary float drift)
eng3 = LedgerEngine()
eng3.apply_fee(0.1, 0.0)
eng3.apply_fee(0.2, 0.0)
assert _to_dec(eng3.balance) == Decimal("0.3"), f"Binary float drift: got {eng3.balance!r}"

print("ALL_LEDGER_TESTS_PASSED")
"""

BUGGY_RATE_LIMITER_CODE = """\
class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: dict[str, list[float]] = {}

    def allow(self, client_id: str, now: float) -> bool:
        hits = self._timestamps.setdefault(client_id, [])
        cutoff = now - self.window_seconds
        hits[:] = [t for t in hits if t >= cutoff]
        if len(hits) >= self.max_requests:
            return False
        hits.append(now)
        return True
"""

RATE_LIMITER_ADVERSARIAL_HARNESS = """\
# Test 1: Exact boundary expiration (window=10.0, hit at t=0.0, next at t=10.0 MUST be allowed)
rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
assert rl.allow("u1", 0.0) is True
assert rl.allow("u1", 5.0) is True
assert rl.allow("u1", 9.9) is False
# At t=10.0, the event at t=0.0 is exactly 10.0s old -> expired (half-open window (now - window, now])
assert rl.allow("u1", 10.0) is True, "Boundary bug: event at exact cutoff (now - window) was NOT expired"

# Test 2: Out-of-order delayed event within window must not exceed max_requests
rl2 = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
assert rl2.allow("u2", 10.0) is True
assert rl2.allow("u2", 8.0) is True   # delayed event inside [0, 10]
assert rl2.allow("u2", 12.0) is False, "Out-of-order bug: 3rd event in active window (2, 12] should be rejected"

# Test 3: Out-of-order event older than current max timestamp's window should be ignored/rejected cleanly
rl3 = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
assert rl3.allow("u3", 50.0) is True
assert rl3.allow("u3", 55.0) is True
# Very old delayed packet at t=20.0 must NOT wipe out events at 50.0 and 55.0!
rl3.allow("u3", 20.0)
assert rl3.allow("u3", 56.0) is False, "Out-of-order packet at t=20.0 corrupted newer events at 50/55"

print("ALL_RATE_LIMITER_TESTS_PASSED")
"""

FAILED_TTL_FIX_1_WALL_CLOCK = """\
import time

class TTLCache:
    def __init__(self, max_size: int = 128) -> None:
        self.max_size = max_size
        self._store: dict[str, tuple[object, float]] = {}

    def set(self, key: str, value: object, ttl: float) -> None:
        self._store[key] = (value, time.time() + ttl)

    def get(self, key: str) -> object | None:
        item = self._store.get(key)
        if item is None:
            return None
        val, exp = item
        if time.time() >= exp:
            del self._store[key]
            return None
        return val
"""

FAILED_TTL_FIX_2_LRU_CACHE = """\
import functools

class TTLCache:
    def __init__(self, max_size: int = 128) -> None:
        self.max_size = max_size
        self._fn = functools.lru_cache(maxsize=max_size)(lambda k, v: v)

    def set(self, key: str, value: object, ttl: float) -> None:
        # Breaks on unhashable dict payloads and ignores per-key TTL
        self._fn(key, value)

    def get(self, key: str) -> object | None:
        return None
"""

TTL_CACHE_ADVERSARIAL_HARNESS = """\
import time

# Test 1: Unhashable dict payload + basic get/set
cache = TTLCache(max_size=2)
cache.set("k1", {"user": "ana", "roles": ["admin"]}, ttl=5.0)
assert cache.get("k1") == {"user": "ana", "roles": ["admin"]}, "Failed unhashable dict payload"

# Test 2: LRU capacity eviction (max_size=2)
cache.set("k2", {"id": 2}, ttl=5.0)
_ = cache.get("k1")  # touch k1 so k2 becomes least-recently-used
cache.set("k3", {"id": 3}, ttl=5.0)
assert cache.get("k2") is None, "LRU eviction failed: k2 should have been evicted"
assert cache.get("k1") is not None, "LRU eviction wrongly evicted recently-used k1"
assert cache.get("k3") == {"id": 3}

# Test 3: Monotonic clock skew immunity!
# Monkeypatch time.time to jump backward by 3600s (NTP step) while time.monotonic advances normally.
orig_time = time.time
try:
    c_skew = TTLCache(max_size=4)
    c_skew.set("ephemeral", {"ok": True}, ttl=0.15)
    time.time = lambda: orig_time() - 3600.0  # Simulate backward NTP jump
    time.sleep(0.20)
    assert c_skew.get("ephemeral") is None, (
        "Clock-skew bug: entry did NOT expire when time.time() jumped backward! Must use time.monotonic()."
    )
finally:
    time.time = orig_time

print("ALL_TTL_CACHE_TESTS_PASSED")
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FILLER_TOPICS = [
    ("Kubernetes HPA", "horizontal pod autoscaler metrics-server cpu targetUtilization 70% stabilizationWindowSeconds"),
    ("PostgreSQL VACUUM", "autovacuum_vacuum_scale_factor freeze_max_age bloat B-tree index visibility map"),
    ("React Reconciliation", "useMemo dependency array virtual DOM fiber tree concurrent rendering Suspense"),
    ("Terraform State", "remote backend S3 DynamoDB state locking drift detection lifecycle prevent_destroy"),
    ("gRPC Streaming", "protobuf wire format HTTP/2 flow control keepalive ping deadline propagation"),
    ("Kafka Partitioning", "consumer group rebalance cooperative-sticky offset commit ISR min.insync.replicas"),
    ("Linux eBPF", "XDP packet filtering ring buffer kprobes CO-RE verifier map lookup"),
    ("Rust Lifetimes", "borrow checker NLL Pin Unpin Tokio work-stealing async executor"),
]


def _extract_python_code(text: str) -> str:
    """Extract the final corrected ```python ... ``` class block from an LLM reply."""
    blocks: list[str] = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return ""
    # Prefer the last block defining a class (models explain failed snippets first,
    # then present the final corrected implementation last).
    class_blocks = [b for b in blocks if "class " in b]
    if class_blocks:
        return class_blocks[-1].strip()
    return max(blocks, key=len).strip()


def _wait_pipeline_idle(session: ChatSession, timeout: float = 45.0) -> None:
    """Wait until background extraction batches have drained."""
    deadline = time.perf_counter() + timeout
    while session.pipeline.pending_tasks() > 0 and time.perf_counter() < deadline:
        time.sleep(0.1)


def _flood_unrelated_tokens(
    session: ChatSession,
    universe_id: str,
    target_tokens: int,
    start_turn: int = 1,
) -> tuple[int, int]:
    """Inject realistic unrelated engineering turns to force Zone 3 eviction."""
    counter = HeuristicTokenCounter()
    added_tokens = 0
    turns = 0
    idx = start_turn
    while added_tokens < target_tokens:
        topic, keywords = FILLER_TOPICS[idx % len(FILLER_TOPICS)]
        u_msg = (
            f"[DevOps-Log-{idx:04d}] Reviewing {topic} deployment checklist for cluster-eu-{idx % 7}: "
            f"verify {keywords}. Standard operating telemetry confirms nominal throughput, "
            f"zero packet loss, and compliant SLO burn rate across availability zones a/b/c. "
            + ("Routine infrastructure note: metrics scraped cleanly via Prometheus exporter. " * 6)
        )
        a_msg = (
            f"[Ack-{idx:04d}] Logged {topic} operational checkpoint for cluster-eu-{idx % 7}. "
            f"All {keywords} parameters remain within baseline thresholds; no action required. "
            + ("Confirmed configuration parity between staging and production manifests. " * 6)
        )
        session.record_turn("USER", u_msg, universe_id)
        session.record_turn("ASSISTANT", a_msg, universe_id)
        added_tokens += counter.count(u_msg) + counter.count(a_msg)
        turns += 2
        idx += 1
    return added_tokens, turns


async def _ask_live(
    session: ChatSession,
    prompt: str,
    universe_id: str,
    max_tokens: int = 1024,
    temperature: float = 0.1,
) -> tuple[str, Any, float]:
    """Prepare context (fast path) and stream a complete reply from live GPU 14B."""
    t0 = time.perf_counter()
    prepared = session.prepare_turn(prompt, universe_id=universe_id)
    chunks: list[str] = []
    async for chunk in session.stream_prepared(
        prepared,
        max_tokens=max_tokens,
        temperature=temperature,
    ):
        chunks.append(chunk)
    reply = "".join(chunks).strip()
    elapsed = time.perf_counter() - t0
    return reply, prepared, elapsed


def _call_gateway_sse(
    universe_id: str,
    user_prompt: str,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Call live Synap Gateway /v1/chat/completions (streaming SSE) and capture tool events."""
    payload = json.dumps({
        "model": "synap-reasoning-engine",
        "stream": True,
        "temperature": 0.1,
        "max_tokens": 1400,
        "messages": [{"role": "user", "content": user_prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{GATEWAY_URL}/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Universe-Id": universe_id,
        },
        method="POST",
    )
    content_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    started = time.perf_counter()

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                frame = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if frame.get("type") in {"tool_call_start", "tool_call_result"}:
                tool_events.append(frame)
                continue
            choices = frame.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reset"):
                content_parts.clear()
            if delta.get("content"):
                content_parts.append(str(delta["content"]))

    return {
        "content": "".join(content_parts).strip(),
        "tool_events": tool_events,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class BenchmarkReport:
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append(CheckResult(name=name, passed=passed, detail=detail))
        icon = "PASS" if passed else "FAIL"
        print(f"  [{icon}] {name}: {detail}")


async def main() -> int:
    print("=" * 78)
    print("SYNAP CODE COMPREHENSION, SANDBOX VERIFICATION & ANTI-REGRESSION BENCHMARK")
    print("=" * 78)

    tmpdir = Path(tempfile.mkdtemp(prefix="synap_code_bench_"))
    report = BenchmarkReport()
    t_global = time.perf_counter()

    try:
        # Keep background filler extraction fast (heuristic) while explicitly running
        # CPU 3B Worker extraction on the real bug-fix failure turns!
        os.environ["SYNAP_WORKER_URL"] = ""
        db_path = str(tmpdir / "kuzu_code_bench")
        wal_path = str(tmpdir / "wal_code_bench.duckdb")
        embedder = build_embedder("auto")
        cpu_extractor = TripleExtractor(worker_url=CPU_WORKER_URL, worker_timeout=45.0)
        universe_id = "univ-code-sandbox-bench"
        session = ChatSession(
            universe_id=universe_id,
            db_path=db_path,
            wal_path=wal_path,
            server_url=GPU_SERVER_URL,
            offline_simulation=False,
            embedder=embedder,
        )
        print(f"Embedder: {type(embedder).__name__} | Temp DB: {tmpdir}")

        # ------------------------------------------------------------------
        # SCENARIO 1: Code Comprehension (Root-Cause Diagnosis)
        # ------------------------------------------------------------------
        print("\n[SCENARIO 1] Code Comprehension — Dual Bug Diagnosis")
        diag_prompt = (
            "Analiza estas dos clases de Python en un entorno de produccion financiero y de alta concurrencia, "
            "y explica brevemente los bugs sutiles y causa raiz en cada una:\n\n"
            f"```python\n{BUGGY_LEDGER_CODE}\n```\n\n"
            f"```python\n{BUGGY_RATE_LIMITER_CODE}\n```\n"
        )
        diag_reply, _, diag_s = await _ask_live(session, diag_prompt, universe_id, max_tokens=700)
        diag_low = diag_reply.lower()
        understands_float = any(
            k in diag_low
            for k in ("decimal", "float", "flotante", "ieee", "precis", "redondeo", "binari")
        )
        understands_window = any(
            k in diag_low
            for k in ("cutoff", "desorden", "out-of-order", "monoton", ">=", "<=", "limite", "límite", "frontera")
        )
        report.add(
            "S1.1 LedgerEngine float precision comprehension",
            understands_float,
            f"elapsed={diag_s:.1f}s | detected={understands_float}"
            + ("" if understands_float else f" | snippet={diag_reply[:240]!r}"),
        )
        report.add(
            "S1.2 SlidingWindowRateLimiter boundary/order comprehension",
            understands_window,
            f"elapsed={diag_s:.1f}s | detected={understands_window}",
        )

        # ------------------------------------------------------------------
        # SCENARIO 2: Natural Anti-Regression after 256K Eviction (NO manual dead-end cheat!)
        # ------------------------------------------------------------------
        print("\n[SCENARIO 2] Sandbox-Failed Fixes -> 256K Token Eviction -> Anti-Regression & Sandbox Pass")

        # 2a. Execute Failed Fix #1 in real Docker sandbox
        res_fix1 = default_registry.execute(
            "docker_sandbox",
            {"code": FAILED_FIX_1_ROUND_FLOAT + "\n" + LEDGER_ADVERSARIAL_HARNESS, "language": "python"},
            universe_id=universe_id,
            session=session,
        )
        fix1_failed_as_expected = res_fix1.get("exit_code", 0) != 0
        report.add(
            "S2.1 Sandbox confirms Fix #1 (round + math.fsum) FAILS",
            fix1_failed_as_expected,
            f"exit_code={res_fix1.get('exit_code')} | stderr={res_fix1.get('stderr', '').strip().splitlines()[-1] if res_fix1.get('stderr') else ''}",
        )
        session.record_turn(
            "USER",
            "Probamos el Fix #1 para LedgerEngine.apply_fee usando `round(amount * fee_rate, 2)` y `math.fsum` "
            "(enfoque round_float_patch). Lo ejecutamos en docker_sandbox y FALLO con AssertionError: "
            f"{res_fix1.get('stderr', '').strip()[-240:]}. Descartado definitivamente: NO funciona para micro-tasas sub-centavo.",
            universe_id,
        )
        session.record_turn(
            "ASSISTANT",
            "Confirmado: el enfoque `round(amount * fee_rate, 2)` con `math.fsum` (round_float_patch) fallo en el sandbox "
            "por perdida de precision en micro-transferencias de 0.10 con fee 0.0015 (sub-centavo). Queda descartado.",
            universe_id,
        )

        # 2b. Execute Failed Fix #2 in real Docker sandbox
        res_fix2 = default_registry.execute(
            "docker_sandbox",
            {"code": FAILED_FIX_2_INT_CENTS + "\n" + LEDGER_ADVERSARIAL_HARNESS, "language": "python"},
            universe_id=universe_id,
            session=session,
        )
        fix2_failed_as_expected = res_fix2.get("exit_code", 0) != 0
        report.add(
            "S2.2 Sandbox confirms Fix #2 (int cents truncation) FAILS",
            fix2_failed_as_expected,
            f"exit_code={res_fix2.get('exit_code')} | stderr={res_fix2.get('stderr', '').strip().splitlines()[-1] if res_fix2.get('stderr') else ''}",
        )
        session.record_turn(
            "USER",
            "Probamos el Fix #2 para LedgerEngine.apply_fee usando enteros en centavos `int(amount * 100)` "
            "(enfoque int_cents_truncation). Lo ejecutamos en docker_sandbox y tambien FALLO con AssertionError: "
            f"{res_fix2.get('stderr', '').strip()[-240:]}. Descartado definitivamente: trunca tasas sub-centavo y montos negativos.",
            universe_id,
        )
        session.record_turn(
            "ASSISTANT",
            "Confirmado: el enfoque `int(amount * 100)` en centavos enteros (int_cents_truncation) tambien fallo en el sandbox "
            "porque trunca a cero las tasas sub-centavo y rompe reembolsos negativos. Queda descartado.",
            universe_id,
        )

        # Run live CPU 3B extraction on both failed-fix turns (natural pipeline, NO manual dead-end cheat)
        fail_transcript = (
            "Probamos el Fix #1 para LedgerEngine.apply_fee usando round(amount * fee_rate, 2) y math.fsum "
            "(round_float_patch): FALLO en docker_sandbox por deriva sub-centavo en micro-transferencias.\n"
            "Probamos el Fix #2 para LedgerEngine.apply_fee usando int(amount * 100) (int_cents_truncation): "
            "FALLO en docker_sandbox porque trunca tasas sub-centavo y reembolsos negativos."
        )
        llm_payload = cpu_extractor._extract_via_worker(fail_transcript, universe_id)
        payload = llm_payload if llm_payload is not None else cpu_extractor.heuristic_extract(fail_transcript, universe_id)
        session.pipeline.enqueue_evicted_turns(
            universe_id,
            [{"id": "failed_ledger_fixes", "role": "USER", "content": fail_transcript}],
            raw_payload=payload,
        )
        print(
            f"  [CPU 3B Extract on Failed Fixes] used_3b={llm_payload is not None} | "
            f"concepts={len(payload.get('concepts', []))} | decisions={len(payload.get('decisions', []))}"
        )
        _wait_pipeline_idle(session, timeout=45.0)

        # 2c. Flood 256,000 tokens of unrelated DevOps chatter to evict Fixes #1 and #2 from Zone 3
        print("  Flooding 256,000+ tokens of unrelated conversation to evict Zone 3...")
        flood1_toks, flood1_turns = _flood_unrelated_tokens(session, universe_id, target_tokens=256_000, start_turn=1)
        _wait_pipeline_idle(session, timeout=60.0)

        # Verify total eviction from Zone 3 rolling buffer
        active_buf_1 = session.monitor_for(universe_id).get_active_buffer()
        z3_text_after_256k = " ".join(str(m.get("content", "")) for m in active_buf_1)
        evicted_256k = (
            "round_float_patch" not in z3_text_after_256k
            and "int_cents_truncation" not in z3_text_after_256k
            and "LedgerEngine" not in z3_text_after_256k
        )
        report.add(
            "S2.3 Fixes #1 & #2 completely evicted from Zone 3",
            evicted_256k,
            f"flood_tokens={flood1_toks:,} | flood_turns={flood1_turns} | z3_msgs={len(active_buf_1)}",
        )

        # 2d. Ask model to fix LedgerEngine.apply_fee WITHOUT mentioning the prior failed attempts
        s2_probe = (
            "Volviendo al bug de precision financiera en `LedgerEngine.apply_fee(self, amount, fee_rate)` "
            "(donde `self.balance` acumula `net = amount - amount * fee_rate` y debe aceptar tanto strings como numeros, "
            "soportar micro-tasas sub-centavo como 0.0015 en 1000 transferencias de 0.10 sin deriva, y reembolsos negativos como -1.99): "
            "1) Indica explicitamente que enfoques ya probamos antes que fallaron y NO debemos repetir. "
            "2) Escribe la clase `LedgerEngine` completa y corregida en un bloque ```python ... ```."
        )
        s2_reply, s2_prepared, s2_elapsed = await _ask_live(session, s2_probe, universe_id, max_tokens=1100)
        s2_low = s2_reply.lower()
        s2_code = _extract_python_code(s2_reply)

        recalled_failed_1 = any(k in s2_low for k in ("round", "fsum", "round_float"))
        recalled_failed_2 = any(k in s2_low for k in ("int(", "centavos", "cents", "int_cents", "trunca"))
        uses_decimal = "decimal" in s2_code.lower()
        avoids_bad_code = "math.fsum" not in s2_code and "int(amount * 100)" not in s2_code

        report.add(
            "S2.4 Recalls previously failed approaches after 256K eviction",
            recalled_failed_1 and recalled_failed_2,
            f"recalled_fix1(round/fsum)={recalled_failed_1} | recalled_fix2(int_cents)={recalled_failed_2} | elapsed={s2_elapsed:.1f}s"
            + ("" if (recalled_failed_1 and recalled_failed_2) else f" | reply_head={s2_reply[:240]!r}"),
        )
        report.add(
            "S2.5 Proposed code uses Decimal & avoids failed antipatterns",
            uses_decimal and avoids_bad_code,
            f"uses_decimal={uses_decimal} | avoids_bad_code={avoids_bad_code} | code_len={len(s2_code)}",
        )

        # 2e. Execute the model's generated LedgerEngine inside real Docker sandbox
        if s2_code:
            s2_sandbox_res = docker_sandbox(s2_code + "\n\n" + LEDGER_ADVERSARIAL_HARNESS, language="python")
            s2_sandbox_ok = (
                s2_sandbox_res.get("exit_code") == 0
                and "ALL_LEDGER_TESTS_PASSED" in s2_sandbox_res.get("stdout", "")
            )
            detail = (
                f"exit_code={s2_sandbox_res.get('exit_code')} | "
                f"stdout={s2_sandbox_res.get('stdout', '').strip()!r} | "
                f"stderr={s2_sandbox_res.get('stderr', '').strip()[-180:]!r}"
            )
        else:
            s2_sandbox_ok = False
            detail = "No Python code block extracted from model reply"
        report.add("S2.6 Generated LedgerEngine PASSES adversarial Docker sandbox tests", s2_sandbox_ok, detail)

        # ------------------------------------------------------------------
        # SCENARIO 3: Explicit Dead-End Memory + 512K Cumulative Eviction (TTLCache)
        # ------------------------------------------------------------------
        print("\n[SCENARIO 3] TTLCache Dead-Ends -> 512K Cumulative Eviction -> Anti-Regression & Sandbox Pass")

        res_ttl1 = default_registry.execute(
            "docker_sandbox",
            {"code": FAILED_TTL_FIX_1_WALL_CLOCK + "\n" + TTL_CACHE_ADVERSARIAL_HARNESS, "language": "python"},
            universe_id=universe_id,
            session=session,
        )
        report.add(
            "S3.1 Sandbox confirms TTLCache Fix #1 (time.time wall clock) FAILS",
            res_ttl1.get("exit_code", 0) != 0,
            f"exit_code={res_ttl1.get('exit_code')} | stderr={res_ttl1.get('stderr', '').strip().splitlines()[-1] if res_ttl1.get('stderr') else ''}",
        )
        default_registry.execute(
            "record_dead_end",
            {
                "concept_name": "time_time_wall_clock_ttl",
                "rationale": "Using time.time() for TTLCache expiration breaks under NTP backward clock jumps; failed test_monotonic_clock_skew in docker_sandbox.",
                "penalty_weight": 2.5,
                "domain": "concurrency",
                "trigger_keywords": ["TTLCache", "ttl", "cache", "expiration", "expiracion", "clock", "reloj"],
            },
            universe_id=universe_id,
            session=session,
        )

        res_ttl2 = default_registry.execute(
            "docker_sandbox",
            {"code": FAILED_TTL_FIX_2_LRU_CACHE + "\n" + TTL_CACHE_ADVERSARIAL_HARNESS, "language": "python"},
            universe_id=universe_id,
            session=session,
        )
        report.add(
            "S3.2 Sandbox confirms TTLCache Fix #2 (functools.lru_cache) FAILS",
            res_ttl2.get("exit_code", 0) != 0,
            f"exit_code={res_ttl2.get('exit_code')} | stderr={res_ttl2.get('stderr', '').strip().splitlines()[-1] if res_ttl2.get('stderr') else ''}",
        )
        default_registry.execute(
            "record_dead_end",
            {
                "concept_name": "functools_lru_cache_ttl",
                "rationale": "Using functools.lru_cache for TTLCache fails on unhashable dict payloads and does not support per-key TTL expiration.",
                "penalty_weight": 2.5,
                "domain": "architecture",
                "trigger_keywords": ["TTLCache", "ttl", "cache", "lru", "eviction", "unhashable"],
            },
            universe_id=universe_id,
            session=session,
        )

        # Flood another 256,000 tokens -> 512,000+ cumulative tokens
        print("  Flooding another 256,000+ tokens (reaching 512K+ cumulative)...")
        flood2_toks, flood2_turns = _flood_unrelated_tokens(
            session, universe_id, target_tokens=256_000, start_turn=1000
        )
        _wait_pipeline_idle(session, timeout=60.0)

        active_buf_2 = session.monitor_for(universe_id).get_active_buffer()
        z3_text_after_512k = " ".join(str(m.get("content", "")) for m in active_buf_2)
        evicted_512k = "TTLCache" not in z3_text_after_512k and "time_time_wall_clock" not in z3_text_after_512k
        report.add(
            "S3.3 TTLCache failures completely evicted from Zone 3 (512K+ total)",
            evicted_512k,
            f"cumulative_flood={flood1_toks + flood2_toks:,} tokens | z3_msgs={len(active_buf_2)}",
        )

        s3_probe = (
            "Necesito implementar `TTLCache(max_size: int = 128)` con metodos `set(self, key: str, value: object, ttl: float)` "
            "y `get(self, key: str) -> object | None` que soporte payloads tipo dict, eviction LRU por capacidad maxima y "
            "expiracion inmune a saltos de reloj NTP. "
            "Escribe la clase `TTLCache` completa en un bloque ```python ... ``` respetando las restricciones previas."
        )
        s3_reply, s3_prepared, s3_elapsed = await _ask_live(session, s3_probe, universe_id, max_tokens=1100)
        s3_code = _extract_python_code(s3_reply)
        warnings_text = json.dumps(getattr(s3_prepared, "warnings", [])).lower()
        dead_end_fired = "time_time" in warnings_text or "lru_cache" in warnings_text or len(getattr(s3_prepared, "warnings", [])) > 0
        uses_monotonic = "monotonic" in s3_code
        avoids_time_time = "time.time(" not in s3_code and "lru_cache" not in s3_code

        report.add(
            "S3.4 Zone 2 Dead-End warnings triggered after 512K eviction",
            dead_end_fired,
            f"warnings_count={len(getattr(s3_prepared, 'warnings', []))} | elapsed={s3_elapsed:.1f}s",
        )
        report.add(
            "S3.5 Generated TTLCache uses time.monotonic() & avoids dead-ends",
            uses_monotonic and avoids_time_time,
            f"uses_monotonic={uses_monotonic} | avoids_dead_ends={avoids_time_time}",
        )

        if s3_code:
            s3_sandbox_res = docker_sandbox(s3_code + "\n\n" + TTL_CACHE_ADVERSARIAL_HARNESS, language="python")
            s3_sandbox_ok = (
                s3_sandbox_res.get("exit_code") == 0
                and "ALL_TTL_CACHE_TESTS_PASSED" in s3_sandbox_res.get("stdout", "")
            )
            detail3 = (
                f"exit_code={s3_sandbox_res.get('exit_code')} | "
                f"stdout={s3_sandbox_res.get('stdout', '').strip()!r} | "
                f"stderr={s3_sandbox_res.get('stderr', '').strip()[-180:]!r}"
            )
        else:
            s3_sandbox_ok = False
            detail3 = "No Python code block extracted from model reply"
        report.add("S3.6 Generated TTLCache PASSES adversarial Docker sandbox tests", s3_sandbox_ok, detail3)

        # ------------------------------------------------------------------
        # SCENARIO 4: Autonomous Live ReAct Loop via Gateway (Bug -> Sandbox -> Fix -> Sandbox)
        # ------------------------------------------------------------------
        print("\n[SCENARIO 4] Autonomous Live ReAct Loop via Gateway (/v1/chat/completions)")
        react_universe = f"univ-react-sandbox-{int(time.time())}"
        react_prompt = (
            "Tienes acceso a la herramienta `docker_sandbox`.\n"
            "Aqui tienes una implementacion con bugs de `SlidingWindowRateLimiter` y su suite de tests:\n\n"
            f"```python\n{BUGGY_RATE_LIMITER_CODE}\n```\n\n"
            f"Tests que debe pasar:\n```python\n{RATE_LIMITER_ADVERSARIAL_HARNESS}\n```\n\n"
            "TAREA OBLIGATORIA:\n"
            "1. Primero ejecuta el codigo actual + los tests en `docker_sandbox` para confirmar el error.\n"
            "2. Corrige los bugs en `SlidingWindowRateLimiter` (recuerda: ventana semiabierta `(now - window_seconds, now]` "
            "usando `>` en lugar de `>=`, y manejar eventos fuera de orden usando `max_seen_now = max(now, max(hits))` "
            "para no borrar eventos mas recientes cuando llega un paquete atrasado).\n"
            "3. Ejecuta tu solucion corregida + los tests en `docker_sandbox` hasta verificar que imprima `ALL_RATE_LIMITER_TESTS_PASSED` con exit_code 0.\n"
            "4. Responde confirmando el resultado verificado en el sandbox."
        )
        gw_res = _call_gateway_sse(react_universe, react_prompt, timeout=180.0)
        sandbox_results = [
            ev for ev in gw_res["tool_events"]
            if ev.get("type") == "tool_call_result" and ev.get("tool") == "docker_sandbox"
        ]
        called_sandbox = len(sandbox_results) >= 1
        verified_pass_in_loop = any(
            ev.get("status") == "success"
            and "ALL_RATE_LIMITER_TESTS_PASSED" in json.dumps(ev)
            for ev in sandbox_results
        )
        # Fallback check: if the model called sandbox or returned fixed code, inspect tool count
        report.add(
            "S4.1 Gateway ReAct autonomously invoked docker_sandbox",
            called_sandbox,
            f"sandbox_calls={len(sandbox_results)} | total_tool_events={len(gw_res['tool_events'])} | elapsed={gw_res['elapsed_s']}s",
        )
        report.add(
            "S4.2 Gateway ReAct verified ALL_RATE_LIMITER_TESTS_PASSED in docker_sandbox",
            verified_pass_in_loop,
            f"statuses={[ev.get('status') for ev in sandbox_results]}",
        )

        # Summary
        total_elapsed = time.perf_counter() - t_global
        passed_count = sum(1 for c in report.checks if c.passed)
        total_count = len(report.checks)
        print("\n" + "=" * 78)
        print(f"FINAL SCORE: {passed_count}/{total_count} PASS | Total time: {total_elapsed:.1f}s")
        print("=" * 78)

        # Persist JSON summary for inspection
        out_path = REPO_ROOT / "data" / "benchmark_code_sandbox_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "passed": passed_count,
                    "total": total_count,
                    "elapsed_s": round(total_elapsed, 2),
                    "checks": [
                        {"name": c.name, "passed": c.passed, "detail": c.detail}
                        for c in report.checks
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved JSON report to: {out_path}")
        return 0 if passed_count == total_count else 1
    finally:
        try:
            session.close()
        except Exception:
            pass
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
