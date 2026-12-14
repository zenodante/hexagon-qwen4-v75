#!/usr/bin/env bash
# Same executable and DSP for both arms. Each invocation starts a new process.
set -euo pipefail
bin=$(realpath "${1:?binary directory}")
packed=$(realpath "${2:?packed model directory}")
out=${3:?new log directory}
tokens=${4:-2048}
k=${5:-4}
case "${6:-sdot}" in
    sdot) modes=(0 1); cache_mb=${7:-2100} ;;
    hmx) modes=(off on check); cache_mb=${7:-1792} ;;
    *) exit 2 ;;
esac
[[ $tokens =~ ^[1-9][0-9]{1,4}$ && $tokens -ge 128 ]] || exit 2
case "$k" in
    4) route=(--top-k 4 --eq4) ;;
    8) route=(--top-k 8) ;;
    *) exit 2 ;;
esac
mkdir "$out"
export ADSP_LIBRARY_PATH="$bin;/usr/lib/rfsa/adsp;/dsp/cdsp"
export Q4_PREFILL_CHECK=1
sha256sum "$bin/qwen4_ventuno" "$bin/libqwen4_skel.so" > "$out/build.sha256"
for mode in "${modes[@]}"; do
    case "$mode" in
        0|1) export Q4_PREFILL_SDOT=$mode Q4_PREFILL_HMX=off ;;
        *) export Q4_PREFILL_SDOT=1 Q4_PREFILL_HMX=$mode ;;
    esac
    log="$out/$mode.err"
    timeout 600 "$bin/qwen4_ventuno" \
        --dir "$packed" --dense qwen4_dense_q4.bin --embed qwen4_embed_bf16.bin \
        --engram qwen4_engram_bf16.bin --npu --threads 4 --cache-mb "$cache_mb" --t2-mb 4096 \
        "${route[@]}" --router-bias 0 --mtp 0 --gen 4 --prefill-bench "$tokens" \
        > "$out/$mode.out" 2> "$log"
    grep -F "[V75] prefill SDOT=$Q4_PREFILL_SDOT" "$log"
    if [[ $mode != 0 && $mode != 1 ]]; then
        grep -F '[HMX]' "$log"
        # Require successful execution of every eligible matrix on every macro batch.
        awk -v mode="$mode" '
            /^\[HMX\]/ {
                if ($2 != "mode=" mode || $3 !~ /^calls=[1-9][0-9]*$/ || $5 != "fallback=0") exit 1
                if (mode == "check" && $NF != "mismatches=0") exit 1
                seen++
            }
            END { if (!seen) exit 1 }
        ' "$log"
    fi
    grep -F "Prefill $tokens tok in" "$log"
    grep -F 'BF16) + engram=qwen4_engram_bf16.bin (BF16' "$log" >/dev/null
    {
        grep -oE 'Tier-1 rpcmem [0-9]+ slots' "$log"
        grep -oE 'Attached [0-9]+ Host-RAM slots' "$log"
        if [[ $mode != 0 && $mode != 1 ]]; then
            grep -oE 'calls=[0-9]+ values=[0-9]+' "$log"
        fi
        grep -F '[PREFILL CHECK]' "$log"
        grep -oE 'first_tok=.*' "$log"
        grep -F 'Gen IDs' "$log"
    } > "$out/$mode.check"
done
if [[ ${6:-sdot} == hmx ]]; then
    # Verify bit-exact parity between HMX=on and HMX=check (same HMX-tuned splits & pipelines).
    diff -u "$out/on.check" "$out/check.check"
    cmp "$out/on.out" "$out/check.out"
    cat "$out/on.check"
else
    for mode in "${modes[@]:1}"; do
        diff -u "$out/${modes[0]}.check" "$out/$mode.check"
        cmp "$out/${modes[0]}.out" "$out/$mode.out"
    done
    cat "$out/${modes[0]}.check"
fi
