"""Automated benchmark battery for Inkling-2-Mini (GGUF) on isolated port 8083.

Evaluates:
1. Architecture & Memory footprint (VRAM, slots, context).
2. Latency & Throughput across context tiers (1K, 4K, 16K, 30K).
3. Looped Transformer Stability (repetition / degradation check in CoT).
4. Tool Calling compatibility (OpenAI function calling schema and <tool_call> tags).
5. Complex Reasoning & Code generation benchmarks.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from typing import Any, cast


SERVER_URL = "http://127.0.0.1:8083"


def get_vram_usage_mb() -> float:
    """Read current VRAM used by GPU 0 via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().split("\n")[0])
    except Exception:
        return 0.0


def query_server(
    messages: list[dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = 0.2,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Execute chat completion against isolated Inkling server."""
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
    wall_time = time.perf_counter() - t0
    body["wall_time_s"] = wall_time
    return body


def run_test_1_architecture_and_memory() -> dict[str, Any]:
    """Verify props, model metadata, and baseline VRAM footprint."""
    print("\n--- Test 1: Architecture & Memory Allocation ---")
    req = urllib.request.Request(f"{SERVER_URL}/props")
    with urllib.request.urlopen(req, timeout=10) as resp:
        props = json.loads(resp.read().decode("utf-8"))

    vram_mb = get_vram_usage_mb()
    model_ftype = props.get("model_ftype", "unknown")
    total_slots = props.get("total_slots", 0)
    n_ctx = props.get("default_generation_settings", {}).get("n_ctx", 0)

    print(f"Model ftype: {model_ftype}")
    print(f"Total slots: {total_slots}")
    print(f"Context size: {n_ctx}")
    print(f"Total VRAM used: {vram_mb:.1f} MB (~{vram_mb / 1024:.2f} GB)")

    return {
        "name": "architecture_and_memory",
        "model_ftype": model_ftype,
        "total_slots": total_slots,
        "n_ctx": n_ctx,
        "vram_mb": vram_mb,
        "success": total_slots >= 1 and n_ctx >= 32768,
    }


def run_test_2_looped_layer_latency_tiers() -> list[dict[str, Any]]:
    """Test throughput and latency at different prompt context lengths."""
    print("\n--- Test 2: Latency & Throughput Scaling ---")
    tiers = [
        ("1K context", 300),
        ("4K context", 1500),
        ("16K context", 6500),
        ("28K context", 12000),
    ]

    results: list[dict[str, Any]] = []

    # Generate synthetic filler text to test KV-cache scaling
    filler_unit = "The quick brown fox jumps over the lazy dog in a recursive looped network architecture. "

    for label, word_count in tiers:
        prompt_text = (
            f"Here is some background context:\n"
            + (filler_unit * (word_count // len(filler_unit.split()) + 1))[:word_count * 7]
            + "\n\nQuestion: Summarize what this context is about in exactly two sentences."
        )

        messages = [{"role": "user", "content": prompt_text}]
        print(f"Running {label} (~{word_count} words)...")

        t_start = time.perf_counter()
        res = query_server(messages, max_tokens=100, temperature=0.1, timeout=300)
        t_elapsed = time.perf_counter() - t_start

        timings = res.get("timings", {})
        prompt_tps = timings.get("prompt_per_second", 0.0)
        predict_tps = timings.get("predicted_per_second", 0.0)
        prompt_tokens = res.get("usage", {}).get("prompt_tokens", 0)
        completion_tokens = res.get("usage", {}).get("completion_tokens", 0)
        choice = res.get("choices", [{}])[0].get("message", {})
        content = choice.get("content", "")

        print(f"  Prompt tokens: {prompt_tokens} | Prompt TPS: {prompt_tps:.2f} tok/s")
        print(f"  Completion tokens: {completion_tokens} | Gen TPS: {predict_tps:.2f} tok/s")
        print(f"  Wall time: {t_elapsed:.2f}s | Reply: {content[:80]}...")

        results.append({
            "tier": label,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tps": prompt_tps,
            "predict_tps": predict_tps,
            "wall_time_s": t_elapsed,
            "reply_sample": content[:120],
        })

    return results


def run_test_3_reasoning_and_repetition() -> dict[str, Any]:
    """Evaluate multi-step mathematical/logical reasoning and test for looped layer repetition traps."""
    print("\n--- Test 3: Complex Reasoning & Repetition Check ---")
    prompt = (
        "Solve this step-by-step:\n"
        "Three friends (Alice, Bob, Charlie) have a total of 150 marbles.\n"
        "Alice has 10 more marbles than Bob.\n"
        "Charlie has twice as many marbles as Alice and Bob combined.\n"
        "How many marbles does each person have? Show your full chain of thought."
    )
    res = query_server([{"role": "user", "content": prompt}], max_tokens=1024, temperature=0.2)
    choice = res.get("choices", [{}])[0].get("message", {})
    reasoning = choice.get("reasoning_content", "")
    content = choice.get("content", "")
    timings = res.get("timings", {})

    print(f"Reasoning length: {len(reasoning)} chars")
    print(f"Content length: {len(content)} chars")
    print(f"Gen speed: {timings.get('predicted_per_second', 0):.2f} tok/s")

    # Correct math check:
    # A + B + C = 150
    # A = B + 10
    # C = 2 * (A + B)
    # A + B + 2*(A+B) = 3*(A+B) = 150  =>  A + B = 50
    # B + 10 + B = 50 => 2B = 40 => B = 20
    # A = 30
    # C = 2 * 50 = 100
    # Total: 30 + 20 + 100 = 150. Correct!
    is_correct = ("30" in content and "20" in content and "100" in content) or (
        "Alice: 30" in reasoning or "Bob: 20" in reasoning
    )

    # Check for repetitive loops (ngram repetition)
    words = (reasoning + " " + content).split()
    tri_grams = [" ".join(words[i : i + 3]) for i in range(len(words) - 3)]
    repeated_trigrams = len(tri_grams) - len(set(tri_grams))
    repetition_ratio = repeated_trigrams / max(len(tri_grams), 1)

    print(f"Is math correct (A=30, B=20, C=100)? {is_correct}")
    print(f"Repetition ratio: {repetition_ratio:.3f}")
    print(f"Answer snippet:\n{content[:300]}\n")

    return {
        "name": "reasoning_and_repetition",
        "math_correct": is_correct,
        "repetition_ratio": repetition_ratio,
        "has_reasoning_content": len(reasoning) > 0,
        "gen_tps": timings.get("predicted_per_second", 0),
        "content_preview": content[:300],
    }


def run_test_4_tool_calling() -> dict[str, Any]:
    """Evaluate native function calling capabilities with structured tools."""
    print("\n--- Test 4: Structured Tool Calling ---")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate_compound_interest",
                "description": "Calculates compound interest for an investment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number", "description": "The initial amount"},
                        "annual_rate": {"type": "number", "description": "Annual interest rate in percent"},
                        "years": {"type": "integer", "description": "Number of years"},
                    },
                    "required": ["principal", "annual_rate", "years"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_stock_quote",
                "description": "Fetches the current market quote for a stock ticker.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Ticker symbol, e.g. NVDA, AAPL"},
                    },
                    "required": ["ticker"],
                },
            },
        },
    ]

    prompt = "I want to calculate how much $10,000 will grow to in 5 years with an annual interest rate of 7.5%. Please use the appropriate tool."

    res = query_server(
        [{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.1,
        tools=tools,
    )

    choice = res.get("choices", [{}])[0].get("message", {})
    tool_calls = choice.get("tool_calls", [])
    raw_content = choice.get("content", "")

    print(f"Tool calls returned: {len(tool_calls)}")
    tool_name = ""
    tool_args: dict[str, Any] = {}
    valid_call = False

    if tool_calls:
        tc = tool_calls[0]
        tool_name = tc.get("function", {}).get("name", "")
        args_raw = tc.get("function", {}).get("arguments", "{}")
        try:
            tool_args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            valid_call = (
                tool_name == "calculate_compound_interest"
                and tool_args.get("principal") == 10000
                and tool_args.get("years") == 5
            )
        except Exception as e:
            print(f"Failed parsing tool call args: {e}")

        print(f"  Called: {tool_name} with args: {tool_args}")
    else:
        print(f"  No structured tool_call. Raw content: {raw_content[:200]}")

    return {
        "name": "tool_calling",
        "has_tool_calls": len(tool_calls) > 0,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "valid_call": valid_call,
        "raw_content": raw_content,
    }


def run_test_5_code_generation_and_refactoring() -> dict[str, Any]:
    """Evaluate algorithmic code synthesis with tuned reasoning effort."""
    print("\n--- Test 5: Algorithmic Code Synthesis ---")
    prompt = (
        "Write a Python function find_longest_palindromic_substring(s: str) -> str using the center-expansion "
        "approach with O(n^2) time and O(1) extra space. Include type hints, a docstring with edge cases, and clean logic."
    )
    res = query_server(
        [{"role": "user", "content": prompt}],
        max_tokens=800,
        temperature=0.1,
        reasoning_effort="low",
    )
    choice = res.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "")
    reasoning = choice.get("reasoning_content", "")
    timings = res.get("timings", {})

    has_fn_def = "def find_longest_palindromic_substring" in content
    has_type_hints = "str) -> str" in content
    has_center_expansion = "expand" in content or ("left" in content and "right" in content)
    gen_tps = timings.get("predicted_per_second", 0)

    print(f"Has function definition: {has_fn_def}")
    print(f"Has type hints: {has_type_hints}")
    print(f"Has expansion logic: {has_center_expansion}")
    print(f"Gen speed: {gen_tps:.2f} tok/s")

    return {
        "name": "code_generation",
        "has_fn_def": has_fn_def,
        "has_type_hints": has_type_hints,
        "has_center_expansion": has_center_expansion,
        "gen_tps": gen_tps,
        "code_snippet": content[:300],
    }


def run_test_6_multimodal_vision() -> dict[str, Any]:
    """Evaluate multimodal vision perception with mmproj-F16."""
    import base64
    import struct
    import zlib

    print("\n--- Test 6: Multimodal Vision Perception (mmproj) ---")

    # Generate a pure stdlib PNG (1x1 red pixel)
    raw_data = bytes([0, 255, 0, 0])
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw_data))
    png += chunk(b"IEND", b"")

    b64 = base64.b64encode(png).decode("utf-8")
    data_uri = f"data:image/png;base64,{b64}"

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What color is this single pixel image? Answer in one word."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }
    ]

    res = query_server(messages, max_tokens=200, temperature=0.1)
    choice = res.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "").strip().lower()
    reasoning = choice.get("reasoning_content", "")
    timings = res.get("timings", {})
    gen_tps = timings.get("predicted_per_second", 0)

    is_red = "red" in content
    print(f"Vision response: '{content}' (is_red: {is_red})")
    print(f"Vision gen speed: {gen_tps:.2f} tok/s")

    return {
        "name": "multimodal_vision",
        "detected_color": content,
        "is_correct": is_red,
        "gen_tps": gen_tps,
        "reasoning_sample": reasoning[:200],
    }


def main() -> None:
    print("=================================================================")
    print(" INKLING-2-MINI (IQ3_XXS) BATTERY BENCHMARK (ISOLATED PORT 8083)")
    print("=================================================================")

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "unsloth/Inkling-2-Mini-GGUF (Inkling-2-Mini-UD-IQ3_XXS.gguf)",
        "quantization": "UD-IQ3_XXS (3.06 bpw)",
        "server_url": SERVER_URL,
    }

    t0 = time.perf_counter()
    report["test_1_memory"] = run_test_1_architecture_and_memory()
    report["test_2_scaling"] = run_test_2_looped_layer_latency_tiers()
    report["test_3_reasoning"] = run_test_3_reasoning_and_repetition()
    report["test_4_tools"] = run_test_4_tool_calling()
    report["test_5_code"] = run_test_5_code_generation_and_refactoring()
    report["test_6_vision"] = run_test_6_multimodal_vision()
    report["total_benchmark_time_s"] = time.perf_counter() - t0

    out_file = "benchmark_inkling_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=================================================================")
    print(f" BENCHMARK COMPLETE in {report['total_benchmark_time_s']:.1f}s")
    print(f" Results saved to {out_file}")
    print("=================================================================")


if __name__ == "__main__":
    main()
