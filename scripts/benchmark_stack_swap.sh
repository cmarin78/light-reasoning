#!/usr/bin/env bash
# Swap the GPU inference engine of the Synap stack and wait until it is ready.
#
# Usage:
#   bash scripts/benchmark_stack_swap.sh <model.gguf> [ctx_size]
#
# Steps: stop the llama-server, start it with the requested model and context
# size, restart the Synap gateway against it and block until /health answers.

set -euo pipefail

MODEL="${1:?usage: benchmark_stack_swap.sh <model.gguf> [ctx_size]}"
CTX="${2:-32768}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== Swapping the GPU engine ==="
echo "model : ${MODEL}"
echo "ctx   : ${CTX}"

# 1. Stop the current llama-server.
.venv/bin/synap stop server || true
sleep 3

# 2. Start the new one.
.venv/bin/synap start server --model "${MODEL}" --ctx-size "${CTX}"

# 3. Restart the gateway so it binds to the new engine.
.venv/bin/synap restart gateway || true

# 4. Block until both the engine and the gateway answer.
for _ in $(seq 1 120); do
    if curl -sf -m 3 http://127.0.0.1:8081/health >/dev/null 2>&1 \
       && curl -sf -m 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "engine and gateway are healthy"
        curl -s -m 5 http://127.0.0.1:8081/v1/models | head -c 200 || true
        echo
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
        exit 0
    fi
    sleep 2
done

echo "ERROR: the stack did not become healthy in time" >&2
tail -40 data/synap_server.log 2>/dev/null || true
exit 1
