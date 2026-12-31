#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${1:-$REPO_DIR/build-ds41-v75}"
DOCKER_IMAGE="${HEXAGON_DOCKER_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-linux:v0.7}"
BUILD_HEX="$(git -C "$REPO_DIR" rev-parse --short=8 HEAD 2>/dev/null || echo 56313400)"
case "$BUILD_HEX" in
  *[!0-9a-fA-F]*|"") BUILD_HEX="56313400" ;;
esac

mkdir -p "$OUT_DIR"

echo "[build-ds41-v75] Repo:  $REPO_DIR"
echo "[build-ds41-v75] Out:   $OUT_DIR"
echo "[build-ds41-v75] Build: 0x$BUILD_HEX"

docker run --rm --platform linux/amd64 \
  -e "DS41_BUILD_HEX=$BUILD_HEX" \
  -v "$REPO_DIR:/src:ro" \
  -v "$OUT_DIR:/out" \
  "$DOCKER_IMAGE" bash -c '
set -euo pipefail
HEX_BIN=/opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin

echo "=== 1. Hexagon v75 DSP skeleton (generalized Q6_TILE32_DMA K<=8192 + Q4_TILE32_DMA + HMX) ==="
"$HEX_BIN/hexagon-clang" \
  -mv75 -mhvx -mhvx-length=128b -mhvx-ieee-fp -DN_HVX_THREADS=4 \
  -mhmx -DQ4_EXPERIMENTAL_HMX -DQ4_SKEL_BUILD_ID="0x${DS41_BUILD_HEX}u" \
  -I/opt/hexagon/6.6.0.0/incs -I/opt/hexagon/6.6.0.0/incs/stddef \
  -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
  -c /src/src/qwen4_skel.c -o /tmp/qwen4_skel_v75.o

"$HEX_BIN/hexagon-clang" -shared -mv75 \
  -Wl,-T,/src/src/hexagon_skel.lds -Wl,-soname,libqwen4_skel.so -nostdlib \
  -o /out/libqwen4_skel.so /tmp/qwen4_skel_v75.o

echo "=== 2. Linux aarch64 Bare-Metal ds41_microbench (ARMv8.2-A + FP16 + DOTPROD + io_uring + FastRPC) ==="
aarch64-linux-gnu-gcc -O3 -DQ4_EXPERIMENTAL_HMX -DDS41_HOST_BUILD_ID="0x${DS41_BUILD_HEX}u" \
  -march=armv8.2-a+fp16+dotprod \
  -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  /src/src/ds41_microbench.c -lm -ldl -lpthread -o /out/ds41_microbench

echo "=== 3. Linux aarch64 Bare-Metal ds41_pack_dense (GGUF -> Q4/Q6 Tile32 dense trunk packer) ==="
aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+fp16+dotprod \
  -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  /src/src/ds41_pack_dense.c -lm -lpthread -o /out/ds41_pack_dense

echo "=== 4. Linux aarch64 Bare-Metal ds41_ventuno (End-to-End DeepSeek-V4.1-Flash-1214 Engine) ==="
aarch64-linux-gnu-gcc -O3 -DQ4_EXPERIMENTAL_HMX -DDS41_HOST_BUILD_ID="0x${DS41_BUILD_HEX}u" \
  -march=armv8.2-a+fp16+dotprod \
  -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  /src/src/ds41_ventuno.c -lm -ldl -lpthread -o /out/ds41_ventuno
'

ls -lh "$OUT_DIR"
