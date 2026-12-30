#!/usr/bin/env bash
# V13 Section 6 Part 2: Persistent Server Acceptance Runner on VENTUNO Q
set -euo pipefail

V13="${V13:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v10-exp/v13-probe}"
M="${M:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v13-server}"
PORT="${PORT:-8080}"

mkdir -p "$OUT"
pkill -f "[d]s41_ventuno.*--serve" 2>/dev/null || true
sleep 1

read_temps() {
  local nvme soc
  nvme=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | head -n1 | awk '{printf "%.2f",$1/1000}' || echo 0)
  soc=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{printf "%.2f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo 0)
  echo "nvme=${nvme}C soc=${soc}C"
}

echo "ENV_BEFORE: $(read_temps)" | tee "$OUT/env.log"
LD_LIBRARY_PATH="$V13" \
ADSP_LIBRARY_PATH="$V13;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp" \
  "$V13/ds41_ventuno" --dir "$M" --dense "$M/ds41_dense_t32.bin" --cache-mb 8580 \
  --mode fast --serve "$PORT" > "$OUT/server.log" 2>&1 &
SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server ready in ${i}s (PID=$SPID)"
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "SERVER FAILED TO START:"
  tail -n 40 "$OUT/server.log"
  exit 1
fi

python3 "$V13/run_v13_server_test.py" "http://127.0.0.1:${PORT}" 2>&1 | tee "$OUT/server_test.log"
echo "ENV_AFTER: $(read_temps)" | tee -a "$OUT/env.log"
echo "=== SERVER DIAG ==="
grep -E "NPU-DIAG|DS41-SRV|A55-PartGU|REUSE|PREFILL" "$OUT/server.log" | tail -n 40 || true
