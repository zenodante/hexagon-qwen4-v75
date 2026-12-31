#!/usr/bin/env bash
# V14 Sec 3: Strict Frozen-State Bit-Exact Parity & Edge-Case Verification Suite on VENTUNO Q
# Verifies under B=1 prefill + --deterministic-merge + --parity-digest:
#   1. Intermediate H FNV-1a (L0,L1,L6,L14,L20,L39), ALL 129,280 logits FNV-1a, routed expert IDs FNV-1a, ssd_bytes
#      across A(base), B(ob_mhc), C(early_io), D(ob+early), E(ffn_mhc), F(eng_ov), G1(il=1), G2(il=2), ALL(1/1/1/1/2)
#   2. Edge cases: short-read recovery, permanent short-read clean abort, zero-hit tiny cache (64 MiB),
#      CPU tail L37-39 layer profile, lookahead fallback, and Fast dynamic-k B=2 rollback verification!
set -euo pipefail

V14_DIR="${V14_DIR:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/v14-exp}"
MODEL="${MODEL:-$HOME/ventuno-q-qwen4/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS}"
DENSE="$MODEL/ds41_dense_t32.bin"
OUT="${OUT:-$HOME/ventuno-q-qwen4/experiments/ds41-flash-2bit/runs/v14-parity}"
BIN="$V14_DIR/ds41_ventuno"

mkdir -p "$OUT"
export LD_LIBRARY_PATH="$V14_DIR"
export ADSP_LIBRARY_PATH="$V14_DIR;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp"

PROMPT="Explain how out-of-order memory scheduling and NVMe queue depth interact on an embedded SoC."
COMMON=(--dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast
        --prefill-macro 0 --prefill-batch 1 --deterministic-merge --parity-digest
        --prompt "$PROMPT" -n 16 --dump-logits-pos 24)

run_case() {
  local name="$1" ob="$2" io="$3" fm="$4" eg="$5" il="$6"
  shift 6
  local log="$OUT/${name}.log"
  echo "[PARITY] $name (ob=$ob io=$io fm=$fm eg=$eg il=$il) $*"
  DS41_V14_OB_MHC="$ob" DS41_V14_EARLY_IO="$io" DS41_V14_FFN_MHC="$fm" \
  DS41_V14_ENG_OVERLAP="$eg" DS41_V14_INTERLEAVE="$il" \
    "$BIN" "${COMMON[@]}" "$@" > "$log" 2>&1
  grep -E "PARITY-DIGEST|LOGITS-DUMP|V14-STATS|Extra stats" "$log" || true
}

echo "=== [1] Core V14 Feature Bit-Exact Parity Matrix ==="
run_case "A_base"        0 0 0 0 0 --profile-layers
run_case "B_ob_mhc"      1 0 0 0 0
run_case "C_early_io"    0 1 0 0 0 --profile-layers
run_case "D_ob_early"    1 1 0 0 0
run_case "E_ffn_mhc"     0 0 1 0 0
run_case "F_eng_overlap" 0 0 0 1 0
run_case "G1_il1"        0 0 0 0 1
run_case "G2_il2"        0 0 0 0 2
run_case "H_all"         1 1 1 1 2 --profile-layers

echo "=== [2] Edge Case: Short-Read Injection & Bit-Exact Recovery ==="
run_case "edge_short_read_recover" 1 1 1 1 2 --inject-short-read 3

echo "=== [3] Edge Case: Permanent Short-Read Clean Abort (expect rc=2, io_fatal=1) ==="
set +e
DS41_V14_OB_MHC=1 DS41_V14_EARLY_IO=1 DS41_V14_FFN_MHC=1 DS41_V14_ENG_OVERLAP=1 DS41_V14_INTERLEAVE=2 \
  "$BIN" "${COMMON[@]}" --inject-short-read 1 --inject-short-read-perm > "$OUT/edge_short_read_perm.log" 2>&1
PERM_RC=$?
set -e
echo "  perm_abort_rc=$PERM_RC (expect 2)"
grep -E "IO-FATAL|io_fatal" "$OUT/edge_short_read_perm.log" | tail -n 5 || true

echo "=== [4] Edge Case: True Zero-Hit (0% hit, 100% cold misses) A vs ALL ==="
DS41_V14_OB_MHC=0 DS41_V14_EARLY_IO=0 DS41_V14_FFN_MHC=0 DS41_V14_ENG_OVERLAP=0 DS41_V14_INTERLEAVE=0 \
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 2600 --force-zero-hit --mode fast \
  --prefill-macro 0 --prefill-batch 1 --deterministic-merge --parity-digest \
  --prompt "$PROMPT" -n 8 > "$OUT/edge_zerohit_A.log" 2>&1
DS41_V14_OB_MHC=1 DS41_V14_EARLY_IO=1 DS41_V14_FFN_MHC=1 DS41_V14_ENG_OVERLAP=1 DS41_V14_INTERLEAVE=2 \
  "$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 2600 --force-zero-hit --mode fast \
  --prefill-macro 0 --prefill-batch 1 --deterministic-merge --parity-digest \
  --prompt "$PROMPT" -n 8 > "$OUT/edge_zerohit_ALL.log" 2>&1

echo "=== [5] Edge Case: Lookahead Fallback A vs ALL ==="
DS41_V14_OB_MHC=0 DS41_V14_EARLY_IO=0 DS41_V14_FFN_MHC=0 DS41_V14_ENG_OVERLAP=0 DS41_V14_INTERLEAVE=0 \
  "$BIN" "${COMMON[@]}" --lookahead 1 > "$OUT/edge_lookahead_A.log" 2>&1
DS41_V14_OB_MHC=1 DS41_V14_EARLY_IO=1 DS41_V14_FFN_MHC=1 DS41_V14_ENG_OVERLAP=1 DS41_V14_INTERLEAVE=2 \
  "$BIN" "${COMMON[@]}" --lookahead 1 > "$OUT/edge_lookahead_ALL.log" 2>&1

echo "=== [6] Fast Dynamic-k B=2 Rollback & Per-Position Routing Parity ==="
"$BIN" --dir "$MODEL" --dense "$DENSE" --cache-mb 8580 --mode fast --dyn-k-batch \
  --prefill-macro 0 --prefill-batch 1 --deterministic-merge --verify-rollback-test \
  --prompt "$PROMPT" -n 8 > "$OUT/edge_b2_rollback.log" 2>&1
grep "ROLLBACK-TEST" "$OUT/edge_b2_rollback.log" || true

echo "=== [SUMMARY] Checking Exact Digest Equality Against A_base ==="
python3 - "$OUT" "$PERM_RC" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])
perm_rc = int(sys.argv[2])

def get_digest(name):
    txt = (out / f"{name}.log").read_text()
    m = re.search(r"\[PARITY-DIGEST\] (.+)", txt)
    assert m, f"Missing PARITY-DIGEST in {name}"
    return m.group(1).strip()

ref = get_digest("A_base")
print(f"REF A_base : {ref}")
ok = True
for name in ["B_ob_mhc", "C_early_io", "D_ob_early", "E_ffn_mhc", "F_eng_overlap", "G1_il1", "G2_il2", "H_all", "edge_short_read_recover"]:
    d = get_digest(name)
    same = (d == ref)
    print(f"  {name:<24} : {'EXACT PASS' if same else 'MISMATCH!'}")
    if not same:
        print(f"    got: {d}")
        ok = False

for a, b in [("edge_zerohit_A", "edge_zerohit_ALL"), ("edge_lookahead_A", "edge_lookahead_ALL")]:
    da, db = get_digest(a), get_digest(b)
    same = (da == db)
    print(f"  {a} vs {b} : {'EXACT PASS' if same else 'MISMATCH!'}")
    if not same:
        print(f"    A: {da}\n    B: {db}")
        ok = False

rb = (out / "edge_b2_rollback.log").read_text()
rb_ok = ("CaseA" in rb and "CaseD" in rb and "FAIL" not in rb)
print(f"  edge_b2_rollback         : {'PASS' if rb_ok else 'FAIL'}")
print(f"  edge_short_read_perm rc  : {perm_rc} ({'PASS' if perm_rc == 2 else 'FAIL'})")
if not (ok and rb_ok and perm_rc == 2):
    sys.exit(1)
print("[ALL PARITY & EDGE-CASE CHECKS PASSED 100%]")
PY
