#!/usr/bin/env bash
set -euo pipefail

# Build hexagon-qwen4 for Arduino VENTUNO Q (QCS8275, Ubuntu 24.04 aarch64, Hexagon v75 4xHVX-128B)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_OUT="$REPO_DIR/build-ventuno-v75"
if [[ ${Q4_BUILD_HMX:-0} == 1 ]]; then DEFAULT_OUT="$DEFAULT_OUT/hmx-dense"; fi
OUT_DIR="${1:-$DEFAULT_OUT}"
DOCKER_IMAGE="${HEXAGON_DOCKER_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-linux:v0.7}"

mkdir -p "$OUT_DIR"

echo "[build-ventuno-v75] Repo:  $REPO_DIR"
echo "[build-ventuno-v75] Out:   $OUT_DIR"
echo "[build-ventuno-v75] Image: $DOCKER_IMAGE"

docker run --rm --platform linux/amd64 -e Q4_BUILD_HMX="${Q4_BUILD_HMX:-0}" \
  -v "$REPO_DIR:/src:ro" \
  -v "$OUT_DIR:/out" \
  "$DOCKER_IMAGE" bash -c '
set -euo pipefail
HEX_BIN=/opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin

dsp_extra=()
host_extra=()
if [[ $Q4_BUILD_HMX == 1 ]]; then
  dsp_extra=(-mhmx -DQ4_EXPERIMENTAL_HMX -I/opt/hexagon/6.6.0.0/incs -I/opt/hexagon/6.6.0.0/incs/stddef)
  host_extra=(-DQ4_EXPERIMENTAL_HMX)
fi

echo "=== 1. Hexagon v75 DSP skeleton (4xHVX-128B, IEEE FP32) ==="
"$HEX_BIN/hexagon-clang" \
  -mv75 -mhvx -mhvx-length=128b -mhvx-ieee-fp -DN_HVX_THREADS=4 "${dsp_extra[@]}" \
  -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
  -c /src/src/qwen4_skel.c -o /tmp/qwen4_skel_v75.o

"$HEX_BIN/hexagon-clang" -shared -mv75 \
  -Wl,-T,/src/src/hexagon_skel.lds -Wl,-soname,libqwen4_skel.so -nostdlib \
  -o /out/libqwen4_skel.so /tmp/qwen4_skel_v75.o

echo "=== 2. Linux aarch64 Engine (Cortex-A78C/A55 ARMv8.2-A + FP16 + DOTPROD + Hexagon v75 NPU) ==="
aarch64-linux-gnu-gcc -O3 -DQ4_LINUX_NPU "${host_extra[@]}" -march=armv8.2-a+fp16+dotprod \
  -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-format-truncation \
  /src/src/qwen4_engine.c -lm -ldl -lpthread -o /out/qwen4_ventuno

echo "=== 3. Auxiliary tools & v75 verification harness ==="
aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+fp16+dotprod \
  /src/src/requant_dense_q4.c -lm -o /out/requant_dense_q4

if [ -f /src/src/pack_engram_fast.c ]; then
  aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+fp16+dotprod \
    /src/src/pack_engram_fast.c -o /out/pack_engram_fast
fi

if [ -f /src/src/pack_vision_fast.c ]; then
  aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+fp16+dotprod \
    /src/src/pack_vision_fast.c -lm -o /out/pack_vision_fast
fi

if [ -f /src/src/test_v75_verify.c ]; then
  aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+fp16+dotprod \
    "${host_extra[@]}" /src/src/test_v75_verify.c -lm -ldl -lpthread -o /out/test_v75_verify
fi

'
# Copy launchers and the paired benchmark on the host for repeat builds.
cp "$REPO_DIR/tests/bench_v75_prefill.sh" "$OUT_DIR/bench_v75_prefill.sh"
cp "$SCRIPT_DIR/qwen4_launcher.py" "$OUT_DIR/qwen4-serve"
chmod +x "$OUT_DIR/qwen4-serve"
cp "$SCRIPT_DIR/ventuno_zh_shortlist.py" "$OUT_DIR/ventuno_zh_shortlist.py"
cp "$SCRIPT_DIR/download_engram_bf16.py" "$OUT_DIR/download_engram_bf16.py"
cp "$SCRIPT_DIR/download_embed_bf16.py" "$OUT_DIR/download_embed_bf16.py"
chmod +x "$OUT_DIR/download_engram_bf16.py" "$OUT_DIR/download_embed_bf16.py"
ls -lh "$OUT_DIR/"
echo "[build-ventuno-v75] Done! Deploy $OUT_DIR/* to VENTUNO Q and run: ./qwen4-serve"
