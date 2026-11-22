#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== Rolling back to Baseline Stack (Qwen 14B 32K + Qwen 3B CPU) ==="

# 1. Kill DeepSeek-R1 on :8084
echo "[1/3] Terminating DeepSeek-R1 on port 8084..."
if [ -f data/deepseek_r1.pid ]; then
    PID=$(cat data/deepseek_r1.pid)
    kill -9 "${PID}" 2>/dev/null || true
    rm -f data/deepseek_r1.pid
fi
if lsof -ti:8084 >/dev/null 2>&1; then
    kill -9 $(lsof -ti:8084) || true
fi
sleep 1

# 2. Stop and restart :8081 with 32K context
echo "[2/3] Restoring Qwen 14B on :8081 with 32K context..."
.venv/bin/synap stop server || true
sleep 2
.venv/bin/synap start server --ctx-size 32768

# 3. Restart Synap Gateway
echo "[3/3] Restarting Synap Gateway..."
.venv/bin/synap restart gateway

echo ""
echo "=== Rollback Complete! VRAM Status ==="
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
echo "======================================"
