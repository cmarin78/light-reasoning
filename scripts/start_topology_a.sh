#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== Topology A: Dual GPU Coexistence (Qwen 14B + DeepSeek-R1 7B) ==="

# 1. Stop current GPU server on :8081 if running
echo "[1/4] Restarting :8081 server with 16K context..."
.venv/bin/synap stop server || true
sleep 2

# 2. Start GPU server on :8081 with 16K context
.venv/bin/synap start server --ctx-size 16384

# 3. Launch DeepSeek-R1 on :8084
echo "[2/4] Launching DeepSeek-R1-Distill-Qwen-7B on port 8084..."
mkdir -p data/logs
if lsof -ti:8084 >/dev/null 2>&1; then
    echo "Port 8084 already occupied, killing old process..."
    kill -9 $(lsof -ti:8084) || true
    sleep 1
fi

setsid ./bin/llama-server \
    --model models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf \
    --port 8084 \
    --host 127.0.0.1 \
    --ctx-size 8192 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --n-gpu-layers 99 \
    --jinja > data/logs/deepseek_r1_8084.log 2>&1 &

R1_PID=$!
echo "${R1_PID}" > data/deepseek_r1.pid
echo "DeepSeek-R1 launched with PID ${R1_PID}."

echo "[3/4] Waiting for DeepSeek-R1 (:8084/health) to become ready..."
READY=0
for i in {1..30}; do
    if curl -s http://127.0.0.1:8084/health | grep -q '{"status":' 2>/dev/null; then
        READY=1
        break
    fi
    sleep 1
done

if [ ${READY} -ne 1 ]; then
    echo "ERROR: DeepSeek-R1 failed to start within 30s. Checking logs:"
    cat data/logs/deepseek_r1_8084.log | tail -n 20
    exit 1
fi
echo "DeepSeek-R1 is healthy on port 8084!"

# 4. Restart gateway to pick up any state / tools
echo "[4/4] Restarting Synap Gateway..."
.venv/bin/synap restart gateway

echo ""
echo "=== Topology A Active! VRAM Status ==="
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
echo "======================================"
