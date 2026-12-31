#!/usr/bin/env bash
# V14 Sec 3: 30-Minute Sustained Thermal Steady-State Persistent Server Endurance & Cross-Restart Tier Test
set -euo pipefail

V14="${V14:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v14-exp}"
M="${M:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v14-server-endurance}"
PORT="${PORT:-8080}"
DURATION_S="${DURATION_S:-1800}"
SUFFIX_LRFU_MODE="${SUFFIX_LRFU_MODE:-2}"

mkdir -p "$OUT"
pkill -f "[d]s41_ventuno.*--serve" 2>/dev/null || true
sleep 1

read_temps() {
  local nvme soc
  nvme=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | head -n1 | awk '{printf "%.2f",$1/1000}' || echo 0)
  soc=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{printf "%.2f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo 0)
  echo "nvme=${nvme}C soc=${soc}C"
}

echo "ENV_BEFORE: $(date -Is) $(read_temps)" | tee "$OUT/env.log"
LD_LIBRARY_PATH="$V14" \
ADSP_LIBRARY_PATH="$V14;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp" \
DS41_V14_OB_MHC="${DS41_V14_OB_MHC:-0}" \
DS41_V14_EARLY_IO="${DS41_V14_EARLY_IO:-0}" \
DS41_V14_FFN_MHC="${DS41_V14_FFN_MHC:-0}" \
DS41_V14_ENG_OVERLAP="${DS41_V14_ENG_OVERLAP:-0}" \
DS41_V14_INTERLEAVE="${DS41_V14_INTERLEAVE:-0}" \
  "$V14/ds41_ventuno" --dir "$M" --dense "$M/ds41_dense_t32.bin" --cache-mb 8580 \
  --mode fast --suffix-lrfu-mode "$SUFFIX_LRFU_MODE" --serve "$PORT" > "$OUT/server.log" 2>&1 &
SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server ready in ${i}s (PID=$SPID)" | tee -a "$OUT/env.log"
    READY=1
    break
  fi
  sleep 1
done
[ "$READY" -eq 1 ] || { tail -n 40 "$OUT/server.log"; exit 1; }

python3 - "http://127.0.0.1:${PORT}" "$DURATION_S" "$OUT/endurance.csv" <<'PY'
import csv, json, sys, time, urllib.request

base, dur_s, csv_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
def get_json(path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode())
def post_json(path, obj):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())
def temps():
    import glob
    nvme = 0.0
    for p in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp1_input")):
        try: nvme = int(open(p).read().strip()) / 1000.0; break
        except Exception: pass
    soc = 0.0
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try: soc = max(soc, int(open(p).read().strip()) / 1000.0)
        except Exception: pass
    return nvme, soc

st = get_json("/v1/status")
print("INIT STATUS:", json.dumps({k: st.get(k) for k in ("mode", "startup_tier", "startup_head_dsp_med", "skel_build_id", "suffix_lrfu_mode", "a55_part_gu")}))

SESSIONS = [
    ("en_multi", [
        ("Provide a thorough technical comparison of sliding-window attention with compressed KV versus paged KV caches for single-stream edge decoding.", 256),
        ("Summarize the key trade-off in two sentences.", 64),
        ("Now analyze how NVMe O_DIRECT random-read latency, LRFU eviction scores, and heterogeneous A78C+A55 work-stealing interact when continuing a multi-turn conversation after suffix macro-prefill across 128-token window boundaries.", 256),
    ]),
    ("zh_multi", [
        ("请系统分析在 16GB 边缘 SoC 上部署超大规模 MoE 模型时，如何协同优化 NVMe 异步直读、异构分块调度和 LRFU 缓存淘汰策略。", 256),
        ("请用一句话概括核心瓶颈。", 64),
        ("请进一步对比后缀宏预填充后保持现状、按槽位重建和按后缀词元因果递推衰减三种 LRFU 衔接策略对后续 64 步解码命中率与延迟的影响。", 256),
    ]),
    ("code_single", [
        ("Write clean, self-contained Python 3 implementations of merge_intervals, eval_rpn, and Dijkstra shortest_path in one ```python code block, then state time complexities.", 256),
    ]),
]

t0 = time.monotonic()
req_idx = 0
with open(csv_path, "w", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(["req", "elapsed_s", "session", "turn", "prompt_toks", "cached_toks", "reuse_reason",
                "comp_toks", "ttft_ms", "prefill_ms", "decode_ms", "tok_s", "hit_rate", "hit32", "hit64",
                "ssd_gb_tok", "nvme_c", "soc_c", "rss_mb", "startup_tier"])
    while time.monotonic() - t0 < dur_s:
        for sname, turns in SESSIONS:
            if time.monotonic() - t0 >= dur_s: break
            post_json("/v1/reset", {})
            msgs = []
            for ti, (u_msg, max_t) in enumerate(turns, 1):
                if time.monotonic() - t0 >= dur_s: break
                msgs.append({"role": "user", "content": u_msg})
                resp = post_json("/v1/chat/completions", {
                    "model": "deepseek-v4.1-flash-fast",
                    "messages": msgs,
                    "max_tokens": max_t,
                    "temperature": 0.0,
                    "stream": False,
                })
                a_txt = resp["choices"][0]["message"]["content"]
                msgs.append({"role": "assistant", "content": a_txt})
                u = resp["usage"]
                tm = resp["timings"]
                nv, sc = temps()
                st2 = get_json("/v1/status")
                req_idx += 1
                el = time.monotonic() - t0
                row = [req_idx, round(el, 1), sname, ti, u["prompt_tokens"],
                       u["prompt_tokens_details"]["cached_tokens"], tm["reuse_reason"],
                       u["completion_tokens"], tm["ttft_ms"], tm["prefill_ms"], tm["decode_ms"],
                       tm["tok_s"], tm["hit_rate"], tm.get("hit32", -1), tm.get("hit64", -1),
                       tm["ssd_gb_tok"], round(nv, 2), round(sc, 2), st2.get("peak_rss_mb", 0),
                       tm.get("startup_tier", "?")]
                w.writerow(row); fp.flush()
                print(f"[#{req_idx:02d} {el:6.1f}s {sname}:T{ti}] cached={row[5]}({row[6]}) tok/s={tm['tok_s']:.2f} hit={tm['hit_rate']:.1f}% h32={tm.get('hit32',-1):.1f}% nvme={nv:.1f}C soc={sc:.1f}C rss={row[18]:.0f}MB")
print(f"[ENDURANCE DONE] {req_idx} requests in {time.monotonic()-t0:.1f}s")
PY
echo "ENV_AFTER: $(date -Is) $(read_temps)" | tee -a "$OUT/env.log"
grep -E "NPU-DIAG|DS41-SRV" "$OUT/server.log" | tail -n 50 || true
