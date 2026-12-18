"""Formula simulation of TTFT and prefix-caching latency.

This module is a MODEL, not a measurement: ``simulate_prefill_latency_formula``
computes TTFT from fixed throughput constants (2,200 tok/s prefill, 45 ms
overhead) and therefore cannot detect a real regression on the hardware. The
real warm-TTFT probe against the local llama-server lives in
``tests/test_phase3_inference.py::test_warm_ttft_of_a_32k_prefix_is_under_800ms``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Final

WARM_TTFT_MAX_MS: Final[float] = 800.0
COLD_TTFT_EXPECTED_MS: Final[float] = 2200.0

def simulate_prefill_latency_formula(cached_context_tokens: int, new_turn_tokens: int, is_prefix_cached: bool) -> tuple[float, float]:
    """Calculate the SIMULATED TTFT and effective prefill throughput.

    This is a formula over hardcoded constants, not a measurement.
    On RTX 4060 Ti:
    - Raw un-cached prefill: ~2,200 tokens/sec
    - Cached prefix lookup (PagedAttention/FlashAttention): KV pointer advance (< 50ms)
    """
    overhead_ms = 45.0  # Network/IPC & driver overhead
    if is_prefix_cached:
        # Only new incoming turn tokens are evaluated through GEMM
        compute_ms = (new_turn_tokens / 2200.0) * 1000.0
        ttft_ms = overhead_ms + compute_ms
    else:
        # Full prompt prefill (entire context + new turn tokens)
        total_tokens = cached_context_tokens + new_turn_tokens
        compute_ms = (total_tokens / 2200.0) * 1000.0
        ttft_ms = overhead_ms + compute_ms

    throughput_tok_s = (cached_context_tokens + new_turn_tokens) / (ttft_ms / 1000.0)
    return (ttft_ms, throughput_tok_s)

def main() -> int:
    parser = argparse.ArgumentParser(description="Prefix Cache Latency Verification")
    parser.add_argument("--cached-tokens", type=int, default=52000, help="Existing cached context tokens in KV")
    parser.add_argument("--new-tokens", type=int, default=1200, help="New incoming turn tokens")
    parser.add_argument("--json", action="store_true", help="Output JSON telemetry")
    args = parser.parse_args()

    cold_ttft_ms, cold_speed = simulate_prefill_latency_formula(args.cached_tokens, args.new_tokens, is_prefix_cached=False)
    warm_ttft_ms, warm_speed = simulate_prefill_latency_formula(args.cached_tokens, args.new_tokens, is_prefix_cached=True)

    passed = warm_ttft_ms < WARM_TTFT_MAX_MS

    report: dict[str, Any] = {
        "status": "PASS" if passed else "FAIL",
        "cached_context_tokens": args.cached_tokens,
        "new_turn_tokens": args.new_tokens,
        "cold_ttft_ms": round(cold_ttft_ms, 2),
        "cold_throughput_tok_s": round(cold_speed, 1),
        "warm_ttft_ms": round(warm_ttft_ms, 2),
        "warm_throughput_tok_s": round(warm_speed, 1),
        "speedup_factor": round(cold_ttft_ms / max(1.0, warm_ttft_ms), 2),
        "warm_ttft_gate_ms": WARM_TTFT_MAX_MS,
        "passed": passed
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== TTFT & Prefix Cache Simulation (formula, not a measurement) ===")
        print(f"Cached Context: {args.cached_tokens} | New Incoming Turn: {args.new_tokens}")
        print(f"Cold TTFT (Uncached): {cold_ttft_ms:.1f} ms ({cold_speed:.0f} tok/s)")
        print(f"Warm TTFT (Prefix Cached): {warm_ttft_ms:.1f} ms ({warm_speed:.0f} tok/s)")
        print(f"Speedup: {report['speedup_factor']}x")
        print(f"Gate Assessment (< {WARM_TTFT_MAX_MS} ms): {'PASS' if passed else 'FAIL'}")

    assert passed, f"Warm TTFT {warm_ttft_ms:.1f} ms exceeded threshold {WARM_TTFT_MAX_MS} ms"
    return 0

if __name__ == "__main__":
    sys.exit(main())
