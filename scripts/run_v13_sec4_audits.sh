#!/usr/bin/env bash
# V13 Section 4 Full Engineering & Scientific Audit Suite on VENTUNO Q
# Covers:
#   4A. Exact GGUF BPE Tokenizer verification + num_summary/code_gen/code_sys quality re-test
#   4B. Frozen-KV / det-merge bit-exact parity for A55 partial GU (prefill-macro=0, prefill-batch=1)
#   4C. Cold4 2x2 factorial ablation ({L5-9=0.66, 0.68} x {cold4_relax=0.0, 0.08})
#   4D. Suffix Macro-Prefill (start_pos>0) boundary parity (SWA 128, even/odd CSA2) + 3x4 crossover matrix
#   4E. 12-Document Independent Multi-Domain Holdout NLL Suite (k6, V11, V13 Fast) + Doc-Bootstrap CI
set -euo pipefail

V13_DIR="${V13_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v10-exp/v13-probe}"
MODEL="${MODEL:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
DENSE="$MODEL/ds41_dense_t32.bin"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v13-sec4}"
BIN="$V13_DIR/ds41_ventuno"

mkdir -p "$OUT"/{tok,parity,cold4,suffix,holdout_docs,holdout/k6,holdout/v11,holdout/v13_fast}
export LD_LIBRARY_PATH="$V13_DIR"
export ADSP_LIBRARY_PATH="$V13_DIR;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp"

read_temps() {
  local soc nvme
  soc=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{printf "%.1f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo 0)
  nvme=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | head -n1 | awk '{printf "%.1f",$1/1000}' || echo 0)
  echo "soc=${soc}C nvme=${nvme}C"
}

echo "==================================================================="
echo " [V13 SEC 4A] BPE Tokenizer Verification & Quality Rescue"
echo "==================================================================="
for phrase in "def lru_evict(" "48 TOPS INT8 NPU" "LPDDR5X-8533" "merge_intervals"; do
  echo "--- Phrase: $phrase ---" | tee -a "$OUT/tok/bpe_vs_legacy.log"
  $BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast --prefill-macro 0 --prefill-batch 1 \
    --prompt "$phrase" -n 1 2>&1 | grep -E "Meta loaded|PROMPT_IDS" | sed 's/^/  BPE   : /' | tee -a "$OUT/tok/bpe_vs_legacy.log"
  $BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast --prefill-macro 0 --prefill-batch 1 --tok-legacy \
    --prompt "$phrase" -n 1 2>&1 | grep -E "Meta loaded|PROMPT_IDS" | sed 's/^/  LEGACY: /' | tee -a "$OUT/tok/bpe_vs_legacy.log"
done

NUM_PROMPT='Summarize the following hardware validation report in five concise numbered sections, preserving EVERY exact number, unit, and component name, and include a final verification checklist repeating the key measurements:
Project Helios-7 Edge Node uses a 12-core heterogeneous SoC with 4 Cortex-X4 cores at 2850 MHz, 4 Cortex-A720 cores at 2150 MHz, and 4 Cortex-A520 cores at 1650 MHz paired with a 48 TOPS INT8 NPU containing 12 MiB of on-chip SRAM. System memory consists of 24 GB LPDDR5X-8533 delivering 58.4 GB/s measured stream bandwidth, coupled to a 2 TB PCIe Gen4 x4 NVMe drive sustaining 3120 MB/s sequential reads and 2480 MB/s QD16 random 128 KiB O_DIRECT reads. Under a 15-minute steady-state inference stress test running a 48-layer MoE model with 256 experts (Top-8 active, hidden size 4096, intermediate size 1536), average board power was 18.7 W, peak junction temperature reached 64.5 C, expert cache hit rate was 68.4% across 1440 cached slots (11.25 GiB), prefill throughput hit 31.8 tok/s at 2048 tokens, and single-stream decode achieved 4.62 tok/s with P50 latency 214.0 ms and P95 latency 268.5 ms.'

CODE_PROMPT='Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) of the following three functions inside a single ```python code block:
1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: merges overlapping or endpoint-touching closed intervals where `next_start <= prev_end` (e.g., [(1,3),(3,5),(6,8)] -> [(1,5),(6,8)], whereas [(1,4),(5,7)] do NOT merge), returning sorted disjoint tuples.
2. `eval_rpn(tokens: list[str]) -> int`: evaluates a Reverse Polish Notation expression supporting +, -, *, / (integer division truncating toward zero like Python int(a/b)).
3. `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int`: Dijkstra'\''s shortest path on a directed graph with non-negative weights (nodes 0..n-1); returns minimum distance or -1 if unreachable.
After the code block, briefly state the time complexity of each function.'

CODE_SYS_PROMPT='Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) of the following three functions inside a single ```python code block:
1. `lru_evict(capacity: int, ops: list[tuple[str, int, int]]) -> list[int]`: simulates an LRU cache of given capacity. Each op is ('\''get'\'', key, 0) returning the value or -1 (marking key most-recently used if hit) or ('\''put'\'', key, val) inserting/updating key and evicting the least-recently used key if over capacity. Return the list of all '\''get'\'' results.
2. `sort_semver(versions: list[str]) -> list[str]`: sorts semantic version strings of the form '\''MAJOR.MINOR.PATCH'\'' numerically ascending (e.g. ['\''1.10.0'\'', '\''1.2.9'\'', '\''1.2.10'\''] -> ['\''1.2.9'\'', '\''1.2.10'\'', '\''1.10.0'\'']).
3. `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]`: returns the lexicographically smallest topological ordering of nodes 0..n-1 for directed edges (u, v) meaning u before v, or [] if a cycle exists.
After the code block, briefly state the time complexity of each function.'

echo "--- Re-testing num_summary (-n 512) with Exact GGUF BPE (Fast & Standard k6) ---"
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
  --prompt "$NUM_PROMPT" -n 512 > "$OUT/tok/num_summary_bpe_fast.log" 2>&1
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode standard \
  --prompt "$NUM_PROMPT" -n 512 > "$OUT/tok/num_summary_bpe_k6.log" 2>&1
echo "--- Re-testing code_gen (-n 512) with Exact GGUF BPE ---"
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
  --prompt "$CODE_PROMPT" -n 512 > "$OUT/tok/code_gen_bpe_fast.log" 2>&1
echo "--- Re-testing code_sys (-n 512) with Exact GGUF BPE (Fast & Standard k6) ---"
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
  --prompt "$CODE_SYS_PROMPT" -n 512 > "$OUT/tok/code_sys_bpe_fast.log" 2>&1
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode standard \
  --prompt "$CODE_SYS_PROMPT" -n 512 > "$OUT/tok/code_sys_bpe_k6.log" 2>&1
grep -E "48 TOP|LPDDR|LPDPR|lru_e|interval|Decode" "$OUT/tok/"*_bpe_*.log || true

echo "==================================================================="
echo " [V13 SEC 4B] Bit-Exact Frozen-KV Parity (PartGU 0 vs 9/9 m2)"
echo "==================================================================="
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast-v12 \
  --prefill-macro 0 --prefill-batch 1 --deterministic-merge --a55-part-gu 0 \
  --prompt "Write a concise Python binary search function." -n 20 --dump-logits-pos 18 \
  > "$OUT/parity/b1_det_ref.log" 2>&1
$BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
  --prefill-macro 0 --prefill-batch 1 --deterministic-merge --a55-part-gu 9 --a55-part-gu-mode 2 \
  --prompt "Write a concise Python binary search function." -n 20 --dump-logits-pos 18 \
  > "$OUT/parity/b1_det_partgu9.log" 2>&1
grep "LOGITS-DUMP" "$OUT/parity/b1_det_ref.log" "$OUT/parity/b1_det_partgu9.log" | tee "$OUT/parity/summary.txt"

echo "==================================================================="
echo " [V13 SEC 4C] Cold4 2x2 Factorial Ablation ({0.66,0.68} x {0.0,0.08})"
echo "==================================================================="
EN_PROMPT="Explain how modern SSD controllers combine wear leveling, garbage collection, over-provisioning, and DRAM caching to sustain low tail latency under mixed random read/write workloads."
for cell in \
  "t066_r00|default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4|0.0|" \
  "t068_r00|default=0.68,0-4=k3,15-19=k3,25-34=k3,35-39=k4|0.0|" \
  "t066_r08|default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4|0.08|5-14,20-24" \
  "t068_r08|default=0.68,0-4=k3,15-19=k3,25-34=k3,35-39=k4|0.08|5-14,20-24"; do
  IFS='|' read -r tag ldk rel cl <<< "$cell"
  for task in en num; do
    pr="$EN_PROMPT"; [ "$task" = "num" ] && pr="$NUM_PROMPT"
    echo "[COLD4 $tag $task] $(read_temps)" | tee -a "$OUT/cold4/summary.log"
    extra=()
    [ -n "$cl" ] && extra+=(--cold4-layers "$cl")
    $BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 \
      --cache-policy lrfu --pipe-hmx-mqa --prefill-macro 2048 --prefill-hmx-qfix \
      --top-k 6 --decode-top-k 6 --dyn-k-min 3 --layer-dyn-k "$ldk" --cold4-relax "$rel" \
      --a55-moe --a55-min-k 3 --a55-smart 2 --a55-part-gu 9 --a55-part-gu-mode 2 "${extra[@]}" \
      --prompt "$pr" -n 128 > "$OUT/cold4/${tag}_${task}.log" 2>&1
    grep -E "Decode|Breakdown|DynK stats|Extra" "$OUT/cold4/${tag}_${task}.log" | tee -a "$OUT/cold4/summary.log"
  done
done

echo "==================================================================="
echo " [V13 SEC 4D] Suffix Macro-Prefill Parity & 3x4 Crossover Matrix"
echo "==================================================================="
: > "$OUT/suffix/crossover.log"
# Boundary parity checks: odd=105 (crosses 128 SWA & odd CSA2), even=104 (even CSA2), odd=513
for pair in "104 32" "105 32" "105 54" "105 78" "105 162" "512 32" "512 54" "512 78" "512 162" "2048 32" "2048 54" "2048 78" "2048 162"; do
  set -- $pair
  PF=$1; DL=$2; TOT=$((PF + DL))
  echo "--- prefix=$PF delta=$DL total=$TOT ---" | tee -a "$OUT/suffix/crossover.log"
  $BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast \
    --prefill-bench "$TOT" --verify-suffix-macro "$PF" -n 1 2>&1 \
    | grep -E "V13-SUFFIX-MACRO|PREFILL-MACRO|SUFFIX-MACRO-RES|SUFFIX-MACRO-PARITY" | tee -a "$OUT/suffix/crossover.log"
done

echo "==================================================================="
echo " [V13 SEC 4E] 12-Document Independent Holdout NLL Suite"
echo "==================================================================="
python3 "$V13_DIR/make_v13_holdout.py" "$OUT/holdout_docs"
for doc in "$OUT/holdout_docs"/*.txt; do
  name=$(basename "$doc" .txt)
  for m in k6 v11 v13_fast; do
    mode_arg="standard"
    [ "$m" = "v11" ] && mode_arg="fast-v11"
    [ "$m" = "v13_fast" ] && mode_arg="fast"
    echo "[NLL $m $name] $(read_temps)"
    $BIN --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode "$mode_arg" \
      --eval-nll "$doc" --nll-prefix 64 --eval-nll-out "$OUT/holdout/$m/${name}.csv" \
      > "$OUT/holdout/$m/${name}.log" 2>&1
    grep "EVAL-NLL-RESULT" "$OUT/holdout/$m/${name}.log" || true
  done
done
python3 "$V13_DIR/analyze_nll_v13.py" --ref-dir "$OUT/holdout/k6" --cand-dir "$OUT/holdout/v11" --label "V11 dyn070" | tee "$OUT/holdout/nll_summary_v13.txt"
python3 "$V13_DIR/analyze_nll_v13.py" --ref-dir "$OUT/holdout/k6" --cand-dir "$OUT/holdout/v13_fast" --label "V13 Fast" | tee -a "$OUT/holdout/nll_summary_v13.txt"
echo "[DONE] V13 Sec 4 audit suite complete!"
