#!/usr/bin/env bash
# Single-variable board A/B benchmark for Q4_SAM=0 vs Q4_SAM=1 (bit-exact check + speed).
# Usage: ./bench_v75_sam.sh <bin_dir> <packed_dir> <out_dir>
set -euo pipefail

bin=$(realpath "${1:?pass the binary directory containing qwen4_ventuno_sam (or qwen4_ventuno) and libqwen4_skel.so}")
packed=$(realpath "${2:?pass the packed model directory}")
out=${3:?pass a new output directory for logs}
mkdir -p "$out"

exe="$bin/qwen4_ventuno_sam"
[[ -x "$exe" ]] || exe="$bin/qwen4_ventuno"
export ADSP_LIBRARY_PATH="$bin;/usr/lib/rfsa/adsp;/dsp/cdsp"

dual_args=()
[[ -f "$packed/qwen4_embed_bf16.bin" ]]  && dual_args+=(--embed qwen4_embed_bf16.bin)
[[ -f "$packed/qwen4_engram_bf16.bin" ]] && dual_args+=(--engram qwen4_engram_bf16.bin)

sha256sum "$exe" "$bin/libqwen4_skel.so" > "$out/build.sha256"

for task in json c en zh code_edit rag_extract; do
    case "$task" in
        json)
            prompt='Output only a valid JSON tool call to book_flight with arguments origin SFO, destination NRT, date 2026-12-20, passengers 2 and cabin business.'
            ;;
        c)
            prompt='Write a concise C11 lock-free ring buffer (SPSC) using stdatomic.h.'
            ;;
        en)
            prompt='Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication.'
            ;;
        zh)
            prompt='请用中文详细解释为什么天空是蓝色，日落时却呈现橙红色。请举一个生活中的例子。'
            ;;
        code_edit)
            prompt='Refactor the following C function by adding bounds checking and keeping the exact function name, struct names, comments, and return values unchanged:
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
            ;;
        rag_extract)
            prompt='Extract all fields verbatim into a single valid JSON object with keys service, region, cluster_id, incident_code, p99_latency_ms, error_rate_pct, root_cause, and mitigations (array of strings):
Incident Report INC-2026-8841: On 2026-12-14 at 14:22 UTC, service checkout-payment-gateway in region eu-west-1 on cluster prod-k8s-eu-04 experienced a p99_latency_ms spike to 842.5 ms and error_rate_pct of 4.18% (HTTP 503). The root_cause was Redis Sentinel failover exhausting the connection pool (max_conns=256). On-call operators applied three mitigations: raised max_conns to 512, enabled adaptive circuit breaking on checkout-payment-gateway, and pinned Redis Sentinel quorum to prod-k8s-eu-04.'
            ;;
    esac

    for mode in 0 1; do
        prefix="$out/${task}_sam${mode}"
        Q4_SAM="$mode" timeout 180 "$exe" --dir "$packed" --dense qwen4_dense_q4.bin \
            "${dual_args[@]}" --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
            --top-k 4 --eq4 --router-bias 0 --prewarm --mtp 2 --spec-p 2 --chat --gen 128 \
            --prompt "$prompt" >"$prefix.out" 2>"$prefix.err"
        spd=$(grep -oE 'Decode speed : [0-9.]+ tok/s' "$prefix.err" || echo "N/A")
        mtp=$(grep -E 'MTP stats|\[SAM\] stats' "$prefix.err" | tr '\n' ' ' || true)
        echo "[$task | Q4_SAM=$mode] $spd | $mtp"
    done

    if cmp -s "$out/${task}_sam0.out" "$out/${task}_sam1.out"; then
        echo "  -> [$task] BIT-EXACT PARITY: PASS (0 byte diff)"
    else
        echo "  -> [$task] BIT-EXACT PARITY: MISMATCH (inspect $out/${task}_sam{0,1}.out)"
    fi
done
