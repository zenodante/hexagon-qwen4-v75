#!/usr/bin/env bash
# V14 Sec 3: Expanded 24-Document Holdout NLL Suite + Same-Mode Repeat Noise Estimation
# Runs:
#   - k6_r1, k6_r2 (same-mode repeat to measure HMX prefill / non-det noise floor!)
#   - v14_fast_r1, v14_fast_r2 (same-mode repeat + paired comparison vs k6 and V11)
set -euo pipefail

V14_DIR="${V14_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v14-exp}"
MODEL="${MODEL:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
DENSE="$MODEL/ds41_dense_t32.bin"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v14-nll}"
BIN="$V14_DIR/ds41_ventuno"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT"/{docs,k6_r1,k6_r2,fast_r1,fast_r2}
export LD_LIBRARY_PATH="$V14_DIR"
export ADSP_LIBRARY_PATH="$V14_DIR;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp"

python3 "$SCRIPT_DIR/make_v14_holdout.py" "$OUT/docs"

for doc in "$OUT/docs"/*.txt; do
  name=$(basename "$doc" .txt)
  pref_toks=64
  [[ "$name" == long_* ]] && pref_toks=128
  for run in k6_r1 k6_r2 fast_r1 fast_r2; do
    mode_arg="standard"
    v14_env=(env DS41_V14_OB_MHC=0 DS41_V14_EARLY_IO=0 DS41_V14_FFN_MHC=0 DS41_V14_ENG_OVERLAP=0 DS41_V14_INTERLEAVE=0)
    if [[ "$run" == fast_* ]]; then
      mode_arg="fast"
      v14_env=(env DS41_V14_OB_MHC=1 DS41_V14_EARLY_IO=1 DS41_V14_FFN_MHC=1 DS41_V14_ENG_OVERLAP=1 DS41_V14_INTERLEAVE=2)
    fi
    echo "[NLL $run $name pref=$pref_toks]"
    "${v14_env[@]}" "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode "$mode_arg" \
      --eval-nll "$doc" --nll-prefix-toks "$pref_toks" --eval-nll-out "$OUT/$run/${name}.csv" \
      > "$OUT/$run/${name}.log" 2>&1
    grep "EVAL-NLL-RESULT" "$OUT/$run/${name}.log" || true
  done
done

echo "=== [1] Same-Mode Repeat Noise Floor (k6_r2 vs k6_r1, fast_r2 vs fast_r1) ===" | tee "$OUT/nll_summary_v14.txt"
python3 "$SCRIPT_DIR/analyze_nll_v14.py" --ref-dir "$OUT/k6_r1" --cand-dir "$OUT/k6_r2" --label "k6_repeat_noise" | tee -a "$OUT/nll_summary_v14.txt"
python3 "$SCRIPT_DIR/analyze_nll_v14.py" --ref-dir "$OUT/fast_r1" --cand-dir "$OUT/fast_r2" --label "fast_repeat_noise" | tee -a "$OUT/nll_summary_v14.txt"
echo "=== [2] V14 Fast vs Standard k=6 (All 24 Docs + V13 12-Doc Subset) ===" | tee -a "$OUT/nll_summary_v14.txt"
python3 "$SCRIPT_DIR/analyze_nll_v14.py" --ref-dir "$OUT/k6_r1" --cand-dir "$OUT/fast_r1" --label "V14_Fast_24doc" | tee -a "$OUT/nll_summary_v14.txt"
echo "[DONE] V14 expanded NLL audit complete!"
