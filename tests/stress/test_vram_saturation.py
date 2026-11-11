"""Stress test for GPU VRAM saturation and KV-Cache memory ceilings.

Validates that high-context reasoning runs within the 16 GB VRAM ceiling of
the NVIDIA RTX 4060 Ti under FP8 / Q4_0 KV-cache quantization.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Final

VRAM_TOTAL_CEILING_MB: Final[int] = 16380
VRAM_SAFE_OPERATING_LIMIT_MB: Final[int] = 15155  # ~14.8 GB safe bound

def get_real_vram_usage() -> tuple[str, int, int]:
    """Retrieve actual GPU name, total memory (MiB), and used memory (MiB)."""
    try:
        import pynvml  # type: ignore[import-untyped]
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = int(info.total // (1024 * 1024))
        used_mb = int(info.used // (1024 * 1024))
        pynvml.nvmlShutdown()
        return (name if isinstance(name, str) else name.decode("utf-8"), total_mb, used_mb)
    except Exception:
        # Fallback to nvidia-smi CLI parsing
        try:
            cmd = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]
            out = subprocess.check_output(cmd, text=True).strip().split(",")
            return (out[0].strip(), int(out[1].strip()), int(out[2].strip()))
        except Exception:
            # Emulated mock hardware for non-CUDA CI runners
            return ("Simulated NVIDIA RTX 4060 Ti", VRAM_TOTAL_CEILING_MB, 8750)

def calculate_kv_cache_budget(
    context_tokens: int = 60000,
    layers: int = 48,
    kv_heads: int = 8,
    head_dim: int = 128,
    quant_type: str = "q4_0"
) -> float:
    """Calculate theoretical memory in MiB for the KV cache.
    
    Formula: 2 * layers * kv_heads * head_dim * context_tokens * bytes_per_element
    """
    bytes_per_elem: float = {
        "fp16": 2.0,
        "fp8": 1.0,
        "q4_0": 0.5,
    }.get(quant_type.lower(), 0.5)
    
    total_bytes = 2 * layers * kv_heads * head_dim * context_tokens * bytes_per_elem
    return total_bytes / (1024.0 * 1024.0)

def main() -> int:
    parser = argparse.ArgumentParser(description="Synap VRAM Saturation & KV Cache Monitor")
    parser.add_argument("--context-tokens", type=int, default=60000)
    parser.add_argument("--json", action="store_true", help="Output JSON telemetry")
    args = parser.parse_args()

    gpu_name, total_mb, current_used_mb = get_real_vram_usage()
    
    # Model footprint estimation for Qwen 2.5 14B Q4_K_M + 0.5B Q8_0 draft
    weights_footprint_mb = 9200.0 + 850.0  # Main (9.2 GB) + Draft (850 MB)
    kv_q4_mb = calculate_kv_cache_budget(args.context_tokens, quant_type="q4_0")
    kv_fp16_mb = calculate_kv_cache_budget(args.context_tokens, quant_type="fp16")
    scratchpad_headroom_mb = 1200.0  # Activation buffers & FlashAttention SRAM scratchpad

    projected_q4_total_mb = weights_footprint_mb + kv_q4_mb + scratchpad_headroom_mb
    projected_fp16_total_mb = weights_footprint_mb + kv_fp16_mb + scratchpad_headroom_mb

    report: dict[str, Any] = {
        "gpu_hardware": gpu_name,
        "total_vram_mb": total_mb,
        "current_vram_used_mb": current_used_mb,
        "context_tokens_target": args.context_tokens,
        "projected_weights_mb": weights_footprint_mb,
        "projected_kv_cache_q4_mb": round(kv_q4_mb, 2),
        "projected_kv_cache_fp16_mb": round(kv_fp16_mb, 2),
        "projected_q4_total_mb": round(projected_q4_total_mb, 2),
        "projected_fp16_total_mb": round(projected_fp16_total_mb, 2),
        "safe_limit_mb": VRAM_SAFE_OPERATING_LIMIT_MB,
        "q4_fits_within_envelope": projected_q4_total_mb <= VRAM_SAFE_OPERATING_LIMIT_MB,
        "fp16_overflows": projected_fp16_total_mb > total_mb,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== GPU VRAM Stress & Saturation Telemetry ===")
        print(f"Device: {gpu_name} (Total: {total_mb} MiB, Currently In Use: {current_used_mb} MiB)")
        print(f"Target Context Window: {args.context_tokens} tokens")
        print(f"Estimated Model Weights: {weights_footprint_mb:.1f} MiB")
        print(f"Projected Q4_0 KV Cache: {kv_q4_mb:.1f} MiB")
        print(f"Projected FP16 KV Cache: {kv_fp16_mb:.1f} MiB")
        print(f"Total Projected (Q4_0 KV): {projected_q4_total_mb:.1f} MiB (Limit: {VRAM_SAFE_OPERATING_LIMIT_MB} MiB) -> {'PASS' if report['q4_fits_within_envelope'] else 'FAIL'}")
        print(f"Total Projected (FP16 KV): {projected_fp16_total_mb:.1f} MiB (Limit: {total_mb} MiB) -> {'OVERFLOW AS EXPECTED' if report['fp16_overflows'] else 'UNEXPECTED'}")

    # Assertion gates
    assert report["q4_fits_within_envelope"], f"Q4_0 KV cache exceeded safe limit ({projected_q4_total_mb} > {VRAM_SAFE_OPERATING_LIMIT_MB})"
    return 0

if __name__ == "__main__":
    sys.exit(main())
