#!/usr/bin/env bash
# Telemetry daemon for Synap: Logs GPU and CPU resource utilization in background.

set -euo pipefail

LOG_DIR="${1:-./data/telemetry}"
INTERVAL_SEC="${2:-2}"
mkdir -p "$LOG_DIR"

GPU_LOG="$LOG_DIR/gpu_telemetry.csv"
CPU_LOG="$LOG_DIR/cpu_telemetry.csv"

echo "timestamp,gpu_util_pct,mem_used_mib,mem_total_mib,temp_c,power_w" > "$GPU_LOG"
echo "timestamp,cpu_usr_pct,cpu_sys_pct,cpu_idle_pct,mem_used_kb" > "$CPU_LOG"

echo "Starting hardware telemetry logger (Interval: ${INTERVAL_SEC}s)..."
echo "Logging to: $LOG_DIR"
echo "Press [CTRL+C] to stop."

while true; do
    TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    # Sample GPU metrics via nvidia-smi
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
            --format=csv,noheader,nounits | while IFS=',' read -r util mem_used mem_tot temp pwr; do
            echo "$TIMESTAMP,${util// /},${mem_used// /},${mem_tot// /},${temp// /},${pwr// /}" >> "$GPU_LOG"
        done
    fi

    # Sample CPU metrics via vmstat / top fallback
    if command -v vmstat &> /dev/null; then
        VMSTAT_OUT=$(vmstat 1 2 | tail -1)
        CPU_USR=$(echo "$VMSTAT_OUT" | awk '{print $13}')
        CPU_SYS=$(echo "$VMSTAT_OUT" | awk '{print $14}')
        CPU_IDLE=$(echo "$VMSTAT_OUT" | awk '{print $15}')
        MEM_USED_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
        echo "$TIMESTAMP,$CPU_USR,$CPU_SYS,$CPU_IDLE,$MEM_USED_KB" >> "$CPU_LOG"
    fi

    sleep "$INTERVAL_SEC"
done
