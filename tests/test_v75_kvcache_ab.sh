#!/usr/bin/env bash
# End-to-end physical board verification:
#   1. Decode speed & 2K Direct FP16 HMX Prefill check (verifying 0% regression)
#   2. Live --serve OpenAI persistent .q4pc disk prefix cache across FULL COLD RESTART
#      (measures TTFT drop, idle CPU %, and 100% bit-exact parity vs Q4_KVCACHE=0!)
set -euo pipefail

BIN="${1:-/home/arduino/ventuno-q-qwen4/hexagon-qwen4-sam}"
PACKED="${2:-/home/arduino/ventuno-q-qwen4/models/qwen4-packed}"
PORT="${3:-18088}"
PCDIR="/tmp/q4pc_verify_dir"
export ADSP_LIBRARY_PATH="$BIN;/usr/lib/rfsa/adsp;/dsp/cdsp"

echo "=== 1. DECODE SPEED CHECK (json + code_edit) ==="
for m in 0 1; do
    Q4_SAM="$m" "$BIN/qwen4_ventuno" --dir "$PACKED" --dense qwen4_dense_q4.bin \
        --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
        --npu --threads 4 --cache-mb 2100 --t2-mb 4096 --top-k 4 --eq4 --router-bias 0 \
        --prewarm --mtp 2 --spec-p 2 --chat --gen 128 \
        --prompt 'Output only a valid JSON tool call to book_flight with arguments origin SFO, destination NRT, date 2026-12-20, passengers 2 and cabin business.' \
        >/tmp/v_json_$m.out 2>/tmp/v_json_$m.err
    echo -n "[json Q4_SAM=$m] "
    grep -E 'Decode speed|MTP stats|\[SAM\]' /tmp/v_json_$m.err | tr '\n' ' '; echo ""
done
cmp -s /tmp/v_json_0.out /tmp/v_json_1.out && echo "  -> json BIT-EXACT: PASS" || echo "  -> json BIT-EXACT: DIFF"

CODE_PROMPT='Refactor the following C function by adding bounds checking and keeping the exact function name, struct names, comments, and return values unchanged:
typedef struct { uint32_t head; uint32_t tail; uint32_t mask; int32_t *buf; } spsc_ring_t;
/* Push one element into spsc_ring_t, returning 0 on success or -1 if full. */
static inline int spsc_ring_push(spsc_ring_t *r, int32_t val) {
    uint32_t next = (r->head + 1u) & r->mask;
    if (next == r->tail) return -1;
    r->buf[r->head] = val;
    r->head = next;
    return 0;
}
/* Pop one element from spsc_ring_t, returning 0 on success or -1 if empty. */
static inline int spsc_ring_pop(spsc_ring_t *r, int32_t *out) {
    if (r->tail == r->head) return -1;
    *out = r->buf[r->tail];
    r->tail = (r->tail + 1u) & r->mask;
    return 0;
}'
for m in 0 1; do
    Q4_SAM="$m" "$BIN/qwen4_ventuno" --dir "$PACKED" --dense qwen4_dense_q4.bin \
        --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
        --npu --threads 4 --cache-mb 2100 --t2-mb 4096 --top-k 4 --eq4 --router-bias 0 \
        --prewarm --mtp 2 --spec-p 2 --chat --gen 128 \
        --prompt "$CODE_PROMPT" \
        >/tmp/v_code_$m.out 2>/tmp/v_code_$m.err
    echo -n "[code_edit Q4_SAM=$m] "
    grep -E 'Decode speed|MTP stats|\[SAM\]' /tmp/v_code_$m.err | tr '\n' ' '; echo ""
done
cmp -s /tmp/v_code_0.out /tmp/v_code_1.out && echo "  -> code_edit BIT-EXACT: PASS" || echo "  -> code_edit BIT-EXACT: DIFF"

echo "=== 2. 2K DIRECT FP16 HMX PREFILL REGRESSION CHECK ==="
Q4_PREFILL_HMX=fp16 "$BIN/qwen4_ventuno" --dir "$PACKED" --dense qwen4_dense_q4.bin \
    --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
    --npu --threads 4 --cache-mb 1792 --t2-mb 4096 --top-k 4 --eq4 --router-bias 0 \
    --mtp 0 --temp 0 --gen 4 --prefill-bench 2048 2>&1 | grep -E 'Prefill|HMX|Decode' | tail -n 6

echo "=== 3. LIVE --serve PERSISTENT .q4pc COLD-RESTART TEST ==="
rm -rf "$PCDIR"
mkdir -p "$PCDIR"

start_srv() {
    local kv_en="$1"
    local logf="$2"
    Q4_KVCACHE="$kv_en" Q4_KVCACHE_DIR="$PCDIR" Q4_KVCACHE_MIN_TOKENS=256 \
    "$BIN/qwen4_ventuno" --dir "$PACKED" --dense qwen4_dense_q4.bin \
        --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
        --npu --threads 4 --cache-mb 2100 --t2-mb 4096 --top-k 4 --eq4 --router-bias 0 \
        --prewarm --mtp 2 --spec-p 2 --serve "$PORT" --preload >"$logf" 2>&1 &
    SRV_PID=$!
    for _ in $(seq 1 90); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "ERROR: server failed to start ($logf)"
    tail -n 30 "$logf"
    kill "$SRV_PID" 2>/dev/null || true
    exit 1
}

stop_srv() {
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    sleep 1
}

# Build a ~1,200-token realistic system prompt payload
python3 - <<'PYEOF'
import json
sys_blocks = []
for i in range(1, 35):
    sys_blocks.append(
        f"Rule {i:02d} (Service-Mesh Policy): Microservice cluster prod-eu-{i:02d} runs QCS8275 edge nodes "
        f"with latency SLO p99 < {100 + i} ms, circuit breaker threshold {40 + i}%, retry budget {i % 5 + 1}, "
        f"and strict JSON schema compliance for operational telemetry and incident triage."
    )
sys_prompt = "You are an edge infrastructure assistant. Follow all rules strictly.\n" + "\n".join(sys_blocks)

req1 = {
    "model": "qwen4-35b-a3b",
    "temperature": 0.0,
    "max_tokens": 48,
    "stream": False,
    "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "What is the p99 latency SLO for prod-eu-05? Answer in one short sentence."}
    ]
}
req2 = {
    "model": "qwen4-35b-a3b",
    "temperature": 0.0,
    "max_tokens": 48,
    "stream": False,
    "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "What is the circuit breaker threshold and retry budget for prod-eu-12? Answer concisely."}
    ]
}
open("/tmp/q4pc_req1.json", "w").write(json.dumps(req1))
open("/tmp/q4pc_req2.json", "w").write(json.dumps(req2))
PYEOF

# Phase A: Cold Server #1 -> Request 1 saves system prefix .q4pc
start_srv 1 /tmp/q4pc_srv1.log
sleep 2
IDLE_CPU=$(ps -p "$SRV_PID" -o %cpu= | tr -d ' ')
echo "[SRV1] Ready (PID=$SRV_PID) | Idle CPU after preload: ${IDLE_CPU}%"
curl -sS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary @/tmp/q4pc_req1.json >/tmp/q4pc_resp1.json
echo "[SRV1] Req1 (cold prefill + save):"
python3 -c 'import json; d=json.load(open("/tmp/q4pc_resp1.json")); print("  usage:", d.get("usage"), "timings:", d.get("timings")); print("  reply:", repr(d["choices"][0]["message"]["content"]))'
ls -lh "$PCDIR"
grep -E 'KVCACHE|OPENAI' /tmp/q4pc_srv1.log || true
stop_srv

# Phase B: FULL COLD RESTART Server #2 -> Request 2 restores system prefix from NVMe!
start_srv 1 /tmp/q4pc_srv2.log
curl -sS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary @/tmp/q4pc_req2.json >/tmp/q4pc_resp2_cached.json
echo "[SRV2] Req2 (AFTER COLD RESTART, .q4pc restored):"
python3 -c 'import json; d=json.load(open("/tmp/q4pc_resp2_cached.json")); print("  usage:", d.get("usage"), "timings:", d.get("timings")); print("  reply:", repr(d["choices"][0]["message"]["content"]))'
grep -E 'KVCACHE|OPENAI' /tmp/q4pc_srv2.log || true
stop_srv

# Phase C: Cold Server #3 with Q4_KVCACHE=0 -> Request 2 fresh baseline for exact parity & speedup comparison!
start_srv 0 /tmp/q4pc_srv3.log
curl -sS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary @/tmp/q4pc_req2.json >/tmp/q4pc_resp2_nocache.json
echo "[SRV3] Req2 (NO-CACHE Q4_KVCACHE=0 baseline):"
python3 -c 'import json; d=json.load(open("/tmp/q4pc_resp2_nocache.json")); print("  usage:", d.get("usage"), "timings:", d.get("timings")); print("  reply:", repr(d["choices"][0]["message"]["content"]))'
stop_srv

python3 - <<'PYEOF'
import json
c = json.load(open("/tmp/q4pc_resp2_cached.json"))
n = json.load(open("/tmp/q4pc_resp2_nocache.json"))
rc = c["choices"][0]["message"]["content"]
rn = n["choices"][0]["message"]["content"]
pc = c["timings"]["prefill_ms"]
pn = n["timings"]["prefill_ms"]
print(f"=== .q4pc COLD-RESTART SUMMARY ===")
print(f"  Prefill/TTFT : {pn:.1f} ms (fresh) -> {pc:.1f} ms (.q4pc restore + delta) = {pn/max(pc,1e-3):.2f}x faster!")
print(f"  Cached tokens: {c['usage']['prompt_tokens_details']['cached_tokens']} / {c['usage']['prompt_tokens']}")
print(f"  Exact reply  : {'PASS (100% identical)' if rc == rn else 'DIFF'}")
PYEOF
