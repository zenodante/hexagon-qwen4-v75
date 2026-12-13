#!/usr/bin/env bash
# Run on the board with a fresh engine process per sample.
set -euo pipefail
bin=$(realpath "${1:?pass the installed binary directory}")
packed=$(realpath "${2:?pass the packed model directory}")
out=${3:?pass a new directory for logs}
mkdir "$out"
export ADSP_LIBRARY_PATH="$bin;/usr/lib/rfsa/adsp;/dsp/cdsp"
sha256sum "$bin/qwen4_ventuno" "$bin/libqwen4_skel.so" > "$out/build.sha256"
if [[ -f $packed/qwen4_shortlist.bin ]]; then
    sha256sum "$packed/qwen4_shortlist.bin" >> "$out/build.sha256"
fi
for round in 1 2; do
    for task in json c en zh; do
        case $task in
            c) prompt='Write a concise C11 lock-free ring buffer (SPSC) using stdatomic.h.' ;;
            en) prompt='Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication.' ;;
            zh) prompt='请用中文详细解释为什么天空是蓝色，日落时却呈现橙红色。请举一个生活中的例子。' ;;
            json) prompt='Output only a valid JSON tool call to book_flight with arguments origin SFO, destination NRT, date 2026-12-20, passengers 2 and cabin business.' ;;
        esac
        prefix="$out/$round-$task"
        timeout 160 "$bin/qwen4_ventuno" --dir "$packed" --dense qwen4_dense_q4.bin \
            --npu --threads 4 --cache-mb 2100 --t2-mb 4096 --top-k 4 --eq4 \
            --mtp 2 --spec-p 2 --chat --gen 120 --prompt "$prompt" >"$prefix.out" 2>"$prefix.err"
        grep -HE 'compute=|Tier-1 rpcmem|Decode speed|MTP stats' "$prefix.err"
    done
done
