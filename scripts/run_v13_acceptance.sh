#!/usr/bin/env bash
# V13 Section 6: Order-Balanced 3-Rep Thermal Steady-State Core Acceptance on VENTUNO Q
# Compares:
#   1. v12_fast   (old V12 skel + fast-v12 + no-head-spin)  [True V12 baseline]
#   2. v13_pwr    (V13 SDK power skel + fast-v12 + head-spin) [Power/head fix only]
#   3. v13_partgu (old V12 skel + fast + no-head-spin)       [A55 PartGU 9/9 m2 only]
#   4. v13_fast   (V13 SDK power skel + fast + head-spin)    [Combined V13 Fast]
# Plus 1-rep Standard k=6 reference on V13 skel.
# All 4 core tasks x 3 reps x 255 decode steps, with thermal warmup and env_telemetry.csv.
set -euo pipefail

V13_DIR="${V13_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v10-exp/v13-probe}"
V12_SKEL_DIR="${V12_SKEL_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v10-exp}"
MODEL="${MODEL:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
DENSE="$MODEL/ds41_dense_t32.bin"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v13-accept}"
BIN="$V13_DIR/ds41_ventuno"

mkdir -p "$OUT/core" "$OUT/std_k6"
CSV="$OUT/env_telemetry.csv"
echo "part,case,mode,rep,pos_in_rep,n_gen,nvme_c_before,soc_c_before,cpu0_khz_before,cpu3_khz_before,nvme_c_after,soc_c_after,cpu0_khz_after,cpu3_khz_after,wall_s,rc" > "$CSV"

read_env() {
  local nvme soc c0 c3
  nvme=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | head -n1 | awk '{printf "%.2f",$1/1000}' || echo 0)
  soc=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{printf "%.2f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo 0)
  c0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)
  c3=$(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)
  echo "$nvme,$soc,$c0,$c3"
}

PROMPT_en_qa='Provide a thorough technical comparison of sliding-window attention with compressed long-range KV memory versus standard full-context paged KV caches for single-stream autoregressive decoding on memory-constrained edge SoCs. Structure your answer into four clear sections: (1) memory footprint scaling from 512 to 32768 tokens, (2) arithmetic intensity and LPDDR5 bandwidth utilization, (3) impact on speculative verification rollback, and (4) practical failure modes when compression ratios exceed 2x.'

PROMPT_zh_qa='请系统分析在 16GB 内存的嵌入式边缘 SoC 上部署超大规模稀疏混合专家（MoE）语言模型时，如何协同优化 NVMe PCIe Gen4 异步直读（io_uring O_DIRECT）、大核/小核异构调度以及专家 RAM 缓存淘汰策略。请分四个小节展开：1）冷专家流式读取与计算重叠的关键瓶颈；2）大核与小核同时执行专家时的内存带宽竞争与负载均衡；3）为什么纯 LRU 缓存容易被长尾专家污染以及频次感知淘汰的优势；4）在保证数值精度前提下降低尾延迟（P95）的工程方法。'

PROMPT_num_summary='Summarize the following hardware validation report in five concise numbered sections, preserving EVERY exact number, unit, and component name, and include a final verification checklist repeating the key measurements:
Project Helios-7 Edge Node uses a 12-core heterogeneous SoC with 4 Cortex-X4 cores at 2850 MHz, 4 Cortex-A720 cores at 2150 MHz, and 4 Cortex-A520 cores at 1650 MHz paired with a 48 TOPS INT8 NPU containing 12 MiB of on-chip SRAM. System memory consists of 24 GB LPDDR5X-8533 delivering 58.4 GB/s measured stream bandwidth, coupled to a 2 TB PCIe Gen4 x4 NVMe drive sustaining 3120 MB/s sequential reads and 2480 MB/s QD16 random 128 KiB O_DIRECT reads. Under a 15-minute steady-state inference stress test running a 48-layer MoE model with 256 experts (Top-8 active, hidden size 4096, intermediate size 1536), average board power was 18.7 W, peak junction temperature reached 64.5 C, expert cache hit rate was 68.4% across 1440 cached slots (11.25 GiB), prefill throughput hit 31.8 tok/s at 2048 tokens, and single-stream decode achieved 4.62 tok/s with P50 latency 214.0 ms and P95 latency 268.5 ms.'

PROMPT_code_gen='Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) of the following three functions inside a single ```python code block:
1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: merges overlapping or endpoint-touching closed intervals where `next_start <= prev_end` (e.g., [(1,3),(3,5),(6,8)] -> [(1,5),(6,8)], whereas [(1,4),(5,7)] do NOT merge), returning sorted disjoint tuples.
2. `eval_rpn(tokens: list[str]) -> int`: evaluates a Reverse Polish Notation expression supporting +, -, *, / (integer division truncating toward zero like Python int(a/b)).
3. `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int`: Dijkstra'\''s shortest path on a directed graph with non-negative weights (nodes 0..n-1); returns minimum distance or -1 if unreachable.
After the code block, briefly state the time complexity of each function.'

run_one() {
  local part="$1" cname="$2" mode="$3" rep="$4" pos="$5" ngen="$6"
  local prompt_var="PROMPT_${cname}"
  local prompt="${!prompt_var}"
  local skel_dir="$V13_DIR"
  local flags=()
  case "$mode" in
    v12_fast)
      skel_dir="$V12_SKEL_DIR"
      flags=(--mode fast-v12 --no-npu-head-spin)
      ;;
    v13_pwr)
      skel_dir="$V13_DIR"
      flags=(--mode fast-v12 --npu-head-spin)
      ;;
    v13_partgu)
      skel_dir="$V12_SKEL_DIR"
      flags=(--mode fast --no-npu-head-spin)
      ;;
    v13_fast)
      skel_dir="$V13_DIR"
      flags=(--mode fast --npu-head-spin)
      ;;
    std_k6)
      skel_dir="$V13_DIR"
      flags=(--mode standard --npu-head-spin)
      ;;
  esac

  local log="$OUT/$part/${cname}__${mode}-${rep}.log"
  local env0 env1 t0 t1 wall rc
  env0=$(read_env)
  t0=$(date +%s.%N)
  set +e
  LD_LIBRARY_PATH="$skel_dir" \
  ADSP_LIBRARY_PATH="$skel_dir;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp" \
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 "${flags[@]}" \
    --prompt "$prompt" -n "$ngen" > "$log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s.%N)
  env1=$(read_env)
  wall=$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}")
  echo "$part,$cname,$mode,$rep,$pos,$ngen,$env0,$env1,$wall,$rc" >> "$CSV"
  local dec
  dec=$(grep "Decode  (" "$log" | tail -n1 || echo "NO_DECODE")
  echo "[$part $cname $mode r$rep p$pos] wall=${wall}s rc=$rc | $dec"
}

echo "=== [0] Thermal Steady-State Warmup (64 steps) ==="
LD_LIBRARY_PATH="$V13_DIR" \
ADSP_LIBRARY_PATH="$V13_DIR;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp" \
"$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast --prompt "$PROMPT_en_qa" -n 64 > "$OUT/warmup.log" 2>&1

echo "=== [1] Core Order-Balanced 3-Rep Acceptance (4 tasks x 4 modes x 3 reps x 256 tok = 255 steps) ==="
for cname in en_qa zh_qa num_summary code_gen; do
  # Rep 1: v12_fast, v13_pwr, v13_partgu, v13_fast
  p=0
  for m in v12_fast v13_pwr v13_partgu v13_fast; do p=$((p+1)); run_one core "$cname" "$m" 1 "$p" 256; done
  # Rep 2: v13_partgu, v13_fast, v12_fast, v13_pwr
  p=0
  for m in v13_partgu v13_fast v12_fast v13_pwr; do p=$((p+1)); run_one core "$cname" "$m" 2 "$p" 256; done
  # Rep 3: v13_fast, v13_partgu, v13_pwr, v12_fast
  p=0
  for m in v13_fast v13_partgu v13_pwr v12_fast; do p=$((p+1)); run_one core "$cname" "$m" 3 "$p" 256; done
done

echo "=== [2] Standard k=6 Quality Reference (1 rep x 4 tasks x 256 tok) ==="
for cname in en_qa zh_qa num_summary code_gen; do
  run_one std_k6 "$cname" std_k6 1 1 256
done

echo "[DONE] V13 acceptance complete!"
