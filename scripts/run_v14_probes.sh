#!/usr/bin/env bash
# V14 Controlled Engineering Probes on VENTUNO Q:
#   Probe 1 (Sec 2A): lm_head 3-mat vs 3x1-mat vs warm-3-mat + next dense batch
#   Probe 2 (Sec 2B/2C): Single-binary ablation A/B/C/D + E(ffn_mhc)/F(eng_ov)/G1(il=1)/G2(il=2)/H(ALL) w/ --profile-layers
#   Probe 3 (Sec 2D): Real multi-turn Suffix crossover (delta=8..78, alternating orders, QD 4/6/8) + 3-way LRFU continuity (0/1/2)
#   Probe 4 (Sec 4): Fast dynamic-k B=2 ideal verifier on real Fast trace (union/dedup/cache events & 400/340 ms gate)
set -euo pipefail

V14_DIR="${V14_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v14-exp}"
MODEL="${MODEL:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
DENSE="$MODEL/ds41_dense_t32.bin"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v14-probes}"
BIN="$V14_DIR/ds41_ventuno"

mkdir -p "$OUT"/{head,sched,suffix,b2,prompts}
export LD_LIBRARY_PATH="$V14_DIR"
export ADSP_LIBRARY_PATH="$V14_DIR;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp"

read_temps() {
  local soc nvme
  soc=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{printf "%.1f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo 0)
  nvme=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | head -n1 | awk '{printf "%.1f",$1/1000}' || echo 0)
  echo "soc=${soc}C nvme=${nvme}C"
}

echo "==================================================================="
echo " [PROBE 1 - Sec 2A] lm_head 3-mat vs 3x1-mat vs warm-3-mat (5 runs)"
echo "==================================================================="
for r in 1 2 3 4 5; do
  echo "--- head probe run $r ($(read_temps)) ---" | tee -a "$OUT/head/head_modes.log"
  "$BIN" --dir "$MODEL" --dense "$DENSE" --mode fast --probe-head-modes 2>&1 \
    | grep -E "NPU-DIAG|V14-HEAD-PROBE|full_3mat|split_3x1mat|warm_3mat" | tee -a "$OUT/head/head_modes.log"
done

echo "==================================================================="
echo " [PROBE 2 - Sec 2B/2C] Decode Scheduling Ablation (en_qa + code_gen)"
echo "==================================================================="
EN_QA='Provide a thorough technical comparison of sliding-window attention with compressed long-range KV memory versus standard full-context paged KV caches for single-stream autoregressive decoding on memory-constrained edge SoCs. Structure your answer into four clear sections: (1) memory footprint scaling from 512 to 32768 tokens, (2) arithmetic intensity and LPDDR5 bandwidth utilization, (3) impact on speculative verification rollback, and (4) practical failure modes when compression ratios exceed 2x.'
CODE_GEN='Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) of the following three functions inside a single ```python code block:
1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: merges overlapping or endpoint-touching closed intervals where `next_start <= prev_end` (e.g., [(1,3),(3,5),(6,8)] -> [(1,5),(6,8)], whereas [(1,4),(5,7)] do NOT merge), returning sorted disjoint tuples.
2. `eval_rpn(tokens: list[str]) -> int`: evaluates a Reverse Polish Notation expression supporting +, -, *, / (integer division truncating toward zero like Python int(a/b)).
3. `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int`: Dijkstra'\''s shortest path on a directed graph with non-negative weights (nodes 0..n-1); returns minimum distance or -1 if unreachable.
After the code block, briefly state the time complexity of each function.'

for cfg in \
  "A_base|0|0|0|0|0" \
  "B_ob_mhc|1|0|0|0|0" \
  "C_early_io|0|1|0|0|0" \
  "D_ob_early|1|1|0|0|0" \
  "E_ffn_mhc|0|0|1|0|0" \
  "F_eng_ov|0|0|0|1|0" \
  "G1_il1|0|0|0|0|1" \
  "G2_il2|0|0|0|0|2" \
  "H_all_il1|1|1|1|1|1" \
  "I_all_il2|1|1|1|1|2"; do
  IFS='|' read -r tag ob io fm eg il <<< "$cfg"
  for task in en_qa code_gen; do
    pr="$EN_QA"; [ "$task" = "code_gen" ] && pr="$CODE_GEN"
    echo "[SCHED $tag $task] $(read_temps)"
    DS41_V14_OB_MHC="$ob" DS41_V14_EARLY_IO="$io" DS41_V14_FFN_MHC="$fm" \
    DS41_V14_ENG_OVERLAP="$eg" DS41_V14_INTERLEAVE="$il" \
      "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
      --profile-layers --prompt "$pr" -n 128 > "$OUT/sched/${task}__${tag}.log" 2>&1
    grep -E "NPU-DIAG:TIER|Decode  \(|Breakdown|V14-STATS|V14-RM-WAIT" "$OUT/sched/${task}__${tag}.log" | sed "s/^/  /"
  done
done

echo "==================================================================="
echo " [PROBE 3 - Sec 2D] Real Dialogue Suffix Crossover, QD Sweep & 3-Way LRFU"
echo "==================================================================="
cat > "$OUT/prompts/dialog_en.txt" <<'EOF'
System architecture review for an autonomous mobile robot running on a 16 GB edge SoC with an 8-core heterogeneous CPU (4 Cortex-A78C + 4 Cortex-A55), Hexagon v75 NPU, and PCIe Gen4 NVMe SSD.
Turn 1 User: Detail the memory budget breakdown across dense weights, KV cache, MoE expert slots, and OS headroom, including how SWA-128 interacts with 2x compressed CSA2 banks during 4096-token navigation logs.
Turn 1 Assistant: On a 16 GB board (~14 GiB usable), reserve ~3.1 GiB for NPU-mapped dense layers and lm_head, ~8.4 GiB for 1040 MoE expert slots (26 slots/layer), ~0.6 GiB for SWA-128 + CSA2 KV caches and activations, leaving ~1.9 GiB for Linux page cache and runtime buffers.
Turn 2 User: Now compare incremental B=4 prefill against suffix macro-prefill when the planner appends a compact telemetry diff, and explain why LRFU eviction scores must stay aligned with newly promoted suffix experts so continuation decode hit rates do not drop on turn 3.
EOF

cat > "$OUT/prompts/dialog_zh.txt" <<'EOF'
边缘端 16GB 内存多轮对话推理系统架构评审记录。
第一轮用户：请详细说明在混合专家模型中，前缀 KV 缓存复用与后缀宏预填充（Suffix Macro-Prefill）在跨越滑动窗口 128 边界与 2 倍压缩边界时，如何保持注意力掩码与旋转位置编码的精确一致。
第一轮助手：后缀宏预填充从已缓存位置 start_pos 开始，禁用前缀阶段的 CED 裁剪并将历史压缩 KV 与当前窗口拼接，确保新词元既能关注历史压缩键，又能精确更新奇偶压缩状态槽，从而跨越 128 窗口边界与偶奇压缩边界时输出一致。
第二轮用户：如果在后缀宏预填充阶段根据后缀词元命中次数将冷专家晋升到常驻槽位，但未同步递推更新 LRFU 频次和最近访问步数，会对后续第 1 到 64 步解码的命中率、NVMe 读量和尾延迟产生什么影响？请给出工程消融方案。
EOF

# (3a) Small-delta optimality scan: delta in {8, 12, 16, 20, 24, 32, 54, 78} with alternating orders on real dialogs + synthetic 512
ord=0
for pf_file in "$OUT/prompts/dialog_en.txt" "$OUT/prompts/dialog_zh.txt"; do
  bname=$(basename "$pf_file" .txt)
  for delta in 8 12 16 20 24 32 54 78; do
    # Estimate prompt length by running quick dry-check or pass split relative to total via python
    split=$(python3 -c '
import subprocess, re, sys
out = subprocess.check_output([sys.argv[1], "--dir", sys.argv[2], "--dense", sys.argv[3], "--mode", "fast", "--prompt-file", sys.argv[4], "-n", "1"], stderr=subprocess.STDOUT, text=True)
m = re.search(r"\[PROMPT\] (\d+) tokens", out)
tot = int(m.group(1)) if m else 160
print(max(16, tot - int(sys.argv[5])))
' "$BIN" "$MODEL" "$DENSE" "$pf_file" "$delta" 2>/dev/null || echo 120)
    echo "[SUFFIX-REAL $bname delta=$delta split=$split ord=$ord] $(read_temps)"
    "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
      --prompt-file "$pf_file" --verify-suffix-macro "$split" --suffix-order "$ord" \
      --suffix-verify-steps 32 --profile-prefill-layers -n 1 \
      > "$OUT/suffix/real_${bname}_d${delta}_o${ord}.log" 2>&1
    grep -E "SUFFIX-MACRO-RES|SUFFIX-MACRO-PARITY|SUFFIX-CONT" "$OUT/suffix/real_${bname}_d${delta}_o${ord}.log" | sed "s/^/  /"
    ord=$(( (ord + 1) % 6 ))
  done
done

# (3b) QD sweep (4 / 6 / 8) on the V13 spike point (prefix=105, delta=78) with per-layer profile & temp logging
for qd in 4 6 8; do
  echo "[SUFFIX-QD qd=$qd 105+78] before=$(read_temps)"
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
    --prefill-bench 183 --verify-suffix-macro 105 --suffix-order 1 --suffix-verify-steps 8 \
    --prefill-qd "$qd" --profile-prefill-layers -n 1 \
    > "$OUT/suffix/qd${qd}_105_78.log" 2>&1
  echo "  after=$(read_temps)"
  grep -E "PREFILL-MACRO|PREFILL-DETAIL|SUFFIX-MACRO-RES" "$OUT/suffix/qd${qd}_105_78.log" | sed "s/^/  /"
done

# (3c) 3-Way Suffix LRFU Continuity Ablation (0=keep, 1=rebuild, 2=causal replay) over 64 continuation steps
for slm in 0 1 2; do
  for pf_file in "$OUT/prompts/dialog_en.txt" "$OUT/prompts/dialog_zh.txt"; do
    bname=$(basename "$pf_file" .txt)
    echo "[SUFFIX-LRFU slm=$slm $bname] $(read_temps)"
    "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
      --prompt-file "$pf_file" --verify-suffix-macro 96 --suffix-order 1 \
      --suffix-lrfu-mode "$slm" --suffix-verify-steps 64 -n 1 \
      > "$OUT/suffix/lrfu_m${slm}_${bname}.log" 2>&1
    grep -E "SUFFIX-CONT:suffix|SUFFIX-CONT:incr|SUFFIX-MACRO-PARITY" "$OUT/suffix/lrfu_m${slm}_${bname}.log" | sed "s/^/  /"
  done
done

echo "==================================================================="
echo " [PROBE 4 - Sec 4] Fast Dynamic-k B=2 Ideal Verifier Gate"
echo "==================================================================="
for task in en_qa code_gen; do
  pr="$EN_QA"; [ "$task" = "code_gen" ] && pr="$CODE_GEN"
  tdir="$OUT/b2/trace_${task}"
  mkdir -p "$tdir"
  echo "[B2-TRACE $task] Capturing real Fast B=1 trace (-n 128)..."
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
    --trace-dir "$tdir" --prompt "$pr" -n 128 > "$OUT/b2/${task}_b1_trace.log" 2>&1
  echo "[B2-REPLAY $task] Running Fast dynamic-k B=2 ideal verifier..."
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
    --dyn-k-batch --replay-tokens "$tdir/tokens.bin" --verify-batch 2 --profile-layers \
    > "$OUT/b2/${task}_b2_replay.log" 2>&1
  grep -E "REPLAY-VERIFY|Decode  \(|B2-IDEAL-VERIFIER|Breakdown|NPU-DIAG:TIER" "$OUT/b2/${task}_b2_replay.log" | sed "s/^/  /"
done

echo "[DONE] All V14 controlled probes complete!"
