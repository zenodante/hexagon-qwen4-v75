#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-"$root/build-ventuno-v75/hmx-probe"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
docker run --rm --platform linux/amd64 -v "$root:/src:ro" -v "$out:/out" \
    "${HEXAGON_DOCKER_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-linux:v0.7}" bash -ec '
sdk=/opt/hexagon/6.6.0.0
cc=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang
src=/src/tests/v75_hmx_probe.c
"$cc" -mv75 -mhmx -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -Wall -fPIC -ffreestanding -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -c "$src" -o /tmp/probe.o
"$cc" -mv75 -shared -nostdlib -Wl,-T,/src/src/hexagon_skel.lds -Wl,-soname,libq4_hmx_probe.so \
    /tmp/probe.o -o /out/libq4_hmx_probe.so
aarch64-linux-gnu-gcc -O3 -Wall "$src" -ldl -o /out/v75_hmx_probe
'
