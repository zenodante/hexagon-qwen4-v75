# Hexagon v75 & Arduino VENTUNO Q (QCS8275 Linux aarch64) Port

> **Upstream Credit**: This port builds directly on [**afsozer/hexagon-qwen4**](https://github.com/afsozer/hexagon-qwen4) by [@afsozer](https://github.com/afsozer), originally engineered for Snapdragon 8 Elite (Hexagon v79, 6×HVX-128B, Android). All core bare-metal DSP kernels, Dual-Chip prefill, Asymmetric `g64` 128K KV, native 4-bit MTP, and zero-LoRA `Q4LP` recurrent depth originate from upstream.

## Target Hardware

| Spec | Arduino VENTUNO Q (`QCS8275`) | Upstream Reference (`SM8750`) |
| --- | --- | --- |
| **OS / libc** | Ubuntu 24.04.4 LTS aarch64 (`glibc`, `qcom-fastrpc1`) | Android 15/16 (`bionic`) |
| **CPU** | 4× Cortex-A78C (`2.11–2.36 GHz`) + 4× Cortex-A55 (`1.96 GHz`) | 8× Oryon (`2× Prime + 6× Perf`, up to `4.32 GHz`) |
| **ARM ISA** | `armv8.2-a+fp16+dotprod` (**no `i8mm`, no `bf16`**) | `armv8.4-a+fp16+i8mm+dotprod+bf16` |
| **Hexagon CDSP** | **Hexagon v75**, **4× HVX-128B**, 8 MiB VTCM, `pwr=0x0` Turbo+ | Hexagon v79, 6× HVX-128B, 8 MiB VTCM |
| **FastRPC IOVA** | **3.31 GiB** verified contiguous (`13 × 256 MiB + 64 MiB + 4.5 MiB`) | ~3.5+ GiB |
| **Host RAM / Storage** | 14 GiB usable LPDDR5 / NVMe SSD (`ext4`, `O_DIRECT`) | 12 GB LPDDR5X / UFS 4.0 |

---

## 1. Engineering Changes (v79 Android → v75 Linux aarch64)

### 1.1 Hexagon v75 4×HVX Adaptation & Stack-Overflow Bug Fix (`src/qwen4_skel.c`)
- Every `Q6_*` HVX / IEEE FP32 intrinsic in `src/qwen4_skel.c` compiles cleanly for `-mv75 -mhvx -mhvx-length=128b -mhvx-ieee-fp`.
- Auto-adapts `N_HVX_THREADS` to **`4`** whenever `__HEXAGON_ARCH__ < 79` (overridable via `-DN_HVX_THREADS=4`).
- **Critical 4-thread stack overflow fix**: Upstream hardcoded `float y_acc[352]` in `exec_moe_down` and `float y_acc[4][352]` in `exec_moe_b_down`, assuming `ceil(2048 / 6) = 342` rows per worker. On a 4-HVX v75 DSP, each thread handles `2048 / 4 = 512 > 352` rows, corrupting the stack (`MOE_Q4` relative error `118.6%`). Replaced both with `Q4_MOE_DOWN_MAX_ROWS` (`512` at 4 threads) and grew `g_hvx_stacks` from `24 KiB` to `32 KiB`, dropping `MOE_Q4` relative error to **`1.63%`**.

### 1.2 Linux FastRPC Runtime & Elastic 6 GiB Tier-2 Cache (`src/qwen4_engine.c`, `qwen4_batch.h`, `qwen4_mtp.h`, `qwen4_serve.h`)
- Decoupled NPU runtime, `SYS_futex`, and `/proc/meminfo` from `#ifdef __ANDROID__` via `Q4_HAS_HEXAGON_NPU` (`defined(__ANDROID__) || defined(Q4_LINUX_NPU)`).
- Linux `npu_init()` resolves `libcdsprpc.so.1` first, respects existing `ADSP_LIBRARY_PATH`, adds `--skel-dir <path>`, and defaults `.kvswap` to `/tmp`.
- Expanded elastic Host-RAM Tier-2 expert cache (`Q4_MAX_T2_CHUNKS`: `32 → 96`, up to `6 GiB`) and added `--t2-mb <N>` (default `4096` on Linux). Together with `--cache-mb 2100` (`1,208` Tier-1 NPU slots), `3,576` experts reside in RAM while keeping `~9.4–9.9 GiB` free for 128K KV and OS headroom.

### 1.3 ARMv8.2-A `DOTPROD` (`vdotq_s32`) Vectorization (`src/qwen4_engine.c`, `qwen4_batch.h`, `qwen4_vision.h`)
- Upstream CPU GEMV/GEMM and the 50% CPU half of the 248K `lm_head` (`Q6S`) required `__ARM_FEATURE_MATMUL_INT8` (`vusdotq_s32`), causing Cortex-A78C (which lacks `i8mm`) to fall back to scalar FP32.
- Added `Q4_HAS_ARM_DOT` (`defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)`):
  - **4-bit & 6-bit unsigned weights** (`[0..63] <= 127`): zero-overhead direct `vdotq_s32` via `q4_usdot_u4_6`.
  - **8-bit unsigned weights**: bit-exact `veorq_u8(wu, 0x80)` + `128 * xq->sq[g]` via `q4_usdot_u8` / `q4_u8_bias`.
- Single-thread Cortex-A78C speedup verified in `src/test_v75_verify.c`:
  - `Q4_g64` (256×2048): `834.4 us → 65.4 us` (**`12.76×`**, `cos=0.999994`)
  - `Q8_g64` (256×2048): `521.3 us → 50.1 us` (**`10.41×`**, `cos=0.999993`)

### 1.4 Zero-`numpy` Packing & Runtime `k=4 + Eq. 4` MoE Routing
- Added **`src/pack_engram_fast.c`** (zero-dependency C interleaver for the `12.80 GB` 20B Engram table; packs 128 shards on VENTUNO Q NVMe in `41.0 s`) and a pure-Python fallback in `scripts/pack_mtp_draft_head.py`.
- Added **`--top-k <1..8>`** and **`--eq4`** (EMNLP 2026 *"Watch Your Norms"* Eq. 4 per-token rescaling: `w_routed = top_r(p) / top_8(p).sum()`, shared expert untouched) across all three main-model routing paths in `src/qwen4_batch.h`.
- Added experimental `--t2-npu <0|1|2|3>` Wave-2 Tier-2 staging via `ec->miss_buf` (default `0`; see Section 2.3 for physical measurements showing why in-place CPU Tier-2 wins on VENTUNO Q).

---

## 2. Physical VENTUNO Q Hardware Verification & Benchmarks

### 2.1 DSP Kernel & Hardware Microbenchmarks (`test_v75_verify`, `failures=0`)
- **DSP Init**: `threads=4`, `vtcm=8.0MB`, `pwr_rc=0x0` (Turbo+), `dq_rc=0x0`, `dspqueue` spin-poll **`5.5–5.9 us/call`**.
- **FastRPC Multi-Chunk IOVA**: `13 × 256 MiB + 64 MiB + 4.5 MiB = 3.31 GiB` mapped contiguously (`0x07000000..0xc7000000`).

| Kernel / Microbenchmark | Hardware Path | Rel Err | Cosine | Measured Performance | Status |
| --- | --- | ---: | ---: | --- | :---: |
| `Q4_OP_Q8_GEMV` (25.2 MB) | Hexagon v75 4×HVX | `0.38–0.62%` | — | `1.12 ms` (**`22.4 GB/s`**) | PASS |
| `Q4_OP_Q6_GEMV` (65K `lm_head`) | Hexagon v75 4×HVX | `0.576%` | — | `7.49 ms` (`6.12 ms` DSP) | PASS |
| `Q4_OP_Q4_GEMM_LARGE` (`B=16`) | Hexagon v75 4×HVX VTCM | `0.368%` | `0.999993` | `0.99 ms` (**`68.0 GMAC/s`**) | PASS |
| `Q4_OP_MOE_Q4` (8-exp, 14.2 MB) | Hexagon v75 4×HVX | `1.627%` | — | **`0.80 ms`** (`31.8 ms` / 40L) | PASS |
| `Q4_OP_MOE_Q4_BATCH` (`B=3`, 12-exp) | Hexagon v75 4×HVX | `2.256%` | `0.999627` | `2.75 ms` (`2.17 ms` DSP) | PASS |
| `Q4_OP_MOE_Q4_MACRO` (`B=16`, 1-exp) | Hexagon v75 4×HVX VTCM | `1.695%` | `0.999767` | `1.39 ms` (`0.76 ms` DSP) | PASS |

### 2.2 End-to-End `Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp` Benchmarks (Full 20B Engram + 128K KV)

All NPU runs use `--dense qwen4_dense_q4.bin --npu --cache-mb 2100 --t2-mb 4096` (`1,208` Tier-1 NPU slots + `2,368` Tier-2 RAM slots = `3,576` cached experts, `cpu_fallback=0`).

| Workload / Config | CPU Affinity | Prefill | Decode | Key Telemetry |
| --- | --- | ---: | ---: | --- |
| CPU-only baseline (`k=8`, no NPU/MTP) | `taskset -c 0-3`, `4T` | `6.20 tok/s` | **`3.16 tok/s`** | `sh_exp=73.3ms`, `lm_head=75.0ms` |
| NPU + 8T (`k=8`, `MTP=0`) | all 8 cores (`4×A78C+4×A55`) | `6.51 tok/s` | `3.81 tok/s` | A55 straggling on static row barriers |
| NPU + 8T (`k=8`, `MTP K=2`) | all 8 cores | `7.13 tok/s` | `4.69 tok/s` | MTP accept `69.3%` (`1.78 tok/r`) |
| **NPU + 4×A78C (`k=8`, `MTP K=2`)** | **`taskset -c 0-3`, `4T`** | `10.40 tok/s` | **`6.47 tok/s`** | **`2.05×` vs CPU**, cache hit `92.0%`, MTP `69.7%` |
| **NPU + 4×A78C (`k=4 + Eq. 4`, `MTP K=2`, Prose)** | **`taskset -c 0-3`, `4T`** | `13.98 tok/s` | **`7.11 tok/s`** | **`2.25×` vs CPU**, MTP `70.7%`, `141 ms/tok` |
| **NPU + 4×A78C (`k=4 + Eq. 4`, `MTP K=2`, Tool JSON)** | **`taskset -c 0-3`, `4T`** | `19.38 tok/s` | **`7.93 tok/s`** | **100% valid strict JSON**, MTP `81.8%` (`2.50 tok/r`) |
| **2K Dual-Chip Prefill** (`k=8` / `k=4 + Eq. 4`) | `taskset -c 0-3`, `4T` | **`25.48` / `29.21 tok/s`** | `4.77 tok/s` (`MTP=0`) | `3,840` NPU GEMMs (`0.78–0.80s` sync wait) |
| **4K Needle Retrieval** (`k=8` / `k=4 + Eq. 4`, `MTP K=2`) | `taskset -c 0-3`, `4T` | **`24.58` / `28.10 tok/s`** | `5.27` / `5.25 tok/s` | **100% exact recall (`849271`)**, 0 throttling, `9.5 GB` RAM free |

### 2.3 Adaptive Recurrent Depth (`qwen4_loop.bin`, `22.81 MiB`, `40 → 72` Layers in `1.00×` KV RAM)

Measured on C11 SPSC lock-free ring buffer generation (`120 tok`, `taskset -c 0-3 --threads 4 --cache-mb 2100 --t2-mb 4096 --mtp 2 --spec-p 2`) with `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX`:

| Config | `T_avg` / Effective Layers | Prefill | Decode | MTP Accept (`tok/r`) | Cache Hit | Sidecar |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `k=8`, `Loop=Off` | `1.00×` (40L) | `14.29 tok/s` | **`6.42 tok/s`** | `70.2%` (`1.95`) | `86.8%` | — |
| `k=8`, `Loop=Auto` | `2.08×` (~57L) | `13.42 tok/s` | **`4.84 tok/s`** | `78.1%` (`1.90`) | `88.3%` | `3.18 ms/tok` |
| `k=8`, `Loop=3x` | `3.00×` (72L) | `13.34 tok/s` | **`4.13 tok/s`** | `83.1%` (`1.70`) | `92.1%` | `5.66 ms/tok` |
| **`k=4 + Eq. 4`, `Loop=Auto`** | `2.44×` (~63L) | **`18.62 tok/s`** | **`5.82 tok/s`** | **`88.9%`** (`2.14`) | **`93.9%`** | `4.48 ms/tok` |
| **`k=4 + Eq. 4`, `Loop=3x`** | `3.00×` (72L) | **`17.82 tok/s`** | **`4.97 tok/s`** | **`85.5%`** (`1.80`) | **`94.1%`** | `5.79 ms/tok` |

### 2.4 On-Demand Qwen4-VL Vision Encoder (`qwen4_vision.bin`, `481.4 MB`)

Packed directly on VENTUNO Q NVMe in **`4.70 s`** via zero-`numpy` [`src/pack_vision_fast.c`](../src/pack_vision_fast.c) (`333` BF16 tensors → Q8 `g64` `Q4VS` v1). Tested end-to-end on a `448×256` (`112` visual tokens, `448` ViT patches, `184.6 GMACs` across 27 blocks) architecture diagram (`docs/assets/arch-overview.png`):

- **ViT Encoding (`448×256` → 112 tokens)**:
  - Before 4-token `SDOT` unroll: `15.07 s` (`4×A78C`)
  - After 4-token `SDOT` unroll ([`src/qwen4_vision.h`](../src/qwen4_vision.h)): **`13.12 s`** (`4×A78C`, `14.07 GMAC/s` sustained) / `12.93 s` (`8T`), immediately releasing `mmap` (`0 MB` idle RAM).
- **Multimodal Prefill & Decode (`taskset -c 0-3 --threads 4`, `k=4 + Eq. 4 + MTP K=2`)**:
  - Prefill (`145` multimodal tokens): **`24.46–24.79 tok/s`** (`5.44–5.93 s`)
  - Decode (`99` tokens): **`7.05–7.40 tok/s`** (`135 ms/tok`, `92.3%` cache hit rate)
  - Output accurately read diagram text & structure (*"Dual-Chip Snapdragon 8 Elite ... hexagon-qwen4 ... four main vertical columns: 1. Storage Layer..."*).
- *Note*: If `< 3 s` ViT encoding is desired on VENTUNO Q, offloading ViT's 27-layer `Q8_g64` GEMMs to **Hexagon v75 `4×HVX`** (`68 GMAC/s`) is the right path (~5× faster than 4×Cortex-A78C `SDOT`).

### 2.5 Adreno 623 Vulkan 1.3 Microbenchmark (`src/test_vulkan_adreno623.c`)

Measured directly on VENTUNO Q via Mesa Turnip Vulkan 1.3.318 (`/dev/dri/renderD128`, `Adreno623`, `479–877 MHz`, `subgroupSize=128`, `fp16=1`, `int8=1`, `idot=1`, `11.2 GiB` UMA heap):

| Metric | Adreno 623 (Vulkan 1.3 Turnip) | 4× Cortex-A78C (`SDOT`) | Hexagon v75 (`4×HVX-128B`) |
| --- | ---: | ---: | ---: |
| Zero-Copy Large Allocation | **`4.00 GiB`** (`16×256 MiB` UMA) | `14 GiB` Host RAM | `3.31 GiB` FastRPC IOVA |
| Dispatch / Submit Latency | `46.1 us` (warm) / `229.6 us` (cold) | `0 us` (in-process) | **`5.5 us`** (`dspqueue` spin-poll) |
| Peak Pure Read Bandwidth | `10.20–10.85 GB/s` (`64 MiB uvec4`) | ~`15–20 GB/s` | **`22.4 GB/s`** (`Q8 GEMV`) |
| `Q4_g64` `1.77 MB` Expert (`B=1` / `B=3`) | `3.45–5.81 ms` / `7.37–13.76 ms` | `~0.35–0.45 ms` / `~1.0 ms` | **`0.10 ms`** (`0.80 ms` / 8-exp) |
| `Q4_g64` `2048×2048` (`B=16` prefill) | `46.4–108.2 ms` (`0.6–1.5 GMAC/s` FP32) | `~14 GMAC/s` (ViT Q8) | **`0.99 ms` (`68.0 GMAC/s`)** |

**Conclusion**: Adreno 623 on QCS8275 is an entry/display-class embedded GPU (`10.85 GB/s` read ceiling, `~1.5 GMAC/s` FP32; even theoretical FP16 at 877 MHz is ~`5–6 GMAC/s`) sharing the same LPDDR5 bus. It is **10–45× slower than Hexagon v75** and **3–10× slower than 4×Cortex-A78C `SDOT`**, so keeping all inference compute on **Hexagon v75 + 4×Cortex-A78C** is the hardware optimum.

### 2.6 Key Hardware Takeaways on VENTUNO Q
1. **Always pin to the 4 Cortex-A78C big cores (`taskset -c 0-3 --threads 4`)**: Static equal-row partitioning across all 8 cores stalls the 4 A78C big cores behind the 4 in-order A55 little cores. Pinning to `0-3` alone boosted decode from `4.69 → 6.13–6.47 tok/s` (`+31%`) and cut dense compute by `40%`.
2. **In-place Tier-2 CPU (`--t2-npu 0`) beats Wave-2 NPU `memcpy` staging (`--t2-npu 1..3`)**: Staging 1.77 MB experts from Host RAM into `rpcmem` (`ec->miss_buf`) plus DMA cache flush + DSP read triples LPDDR5 traffic and slowed decode from `6.47` down to `5.46–5.97 tok/s`. Keep `--t2-npu 0` and maximize Tier-1 NPU zero-copy slots (`--cache-mb 2100`).
3. **Adreno 623 OpenCL note**: VENTUNO Q ships with the open-source `msm` DRM kernel driver + Mesa Turnip Vulkan 1.3 and no `libOpenCL_adreno` installed (`/dev/kgsl-3d0` conflicts with `msm`). Given the measured hardware ceiling above, switching kernel drivers for OpenCL is unnecessary.

---

## 3. Build, Pack & Run on VENTUNO Q

### 3.1 Cross-Compile (Docker)
```bash
./scripts/build_ventuno_v75.sh
# Outputs build-ventuno-v75/:
#   libqwen4_skel.so   (Hexagon v75 4xHVX DSP skeleton)
#   qwen4_ventuno      (Linux aarch64 ARMv8.2+FP16+DOTPROD + Hexagon v75 engine)
#   requant_dense_q4   (Offline 8-bit -> 4-bit g64 dense requantizer)
#   pack_engram_fast   (Zero-numpy C 20B Engram packer)
#   test_v75_verify    (DSP kernel accuracy, bandwidth & 3.31 GiB IOVA test suite)
```

Copy `build-ventuno-v75/*` and `scripts/` to your VENTUNO Q board (e.g., `~/hexagon-qwen4/`).

### 3.2 Verify Hexagon v75 DSP on Board
```bash
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
  "$HOME/hexagon-qwen4/test_v75_verify"
```

### 3.3 Pack Model Weights on Board (Zero `numpy` Required)
Download `bulletshimeji/Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp` (or `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) to `QWEN4_MODEL_DIR`, then pack directly on the NVMe (~2 minutes):

```bash
export QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp
export QWEN4_PACKED_DIR=/path/to/qwen4-packed
export PACK_ENGRAM_BIN=$HOME/hexagon-qwen4/pack_engram_fast

python3 scripts/pack_tok.py
python3 scripts/pack_qwen4.py
python3 scripts/pack_mtp.py
"$HOME/hexagon-qwen4/requant_dense_q4" "$QWEN4_PACKED_DIR/qwen4_dense.bin"     "$QWEN4_PACKED_DIR/qwen4_dense_q4.bin"
"$HOME/hexagon-qwen4/requant_dense_q4" "$QWEN4_PACKED_DIR/qwen4_mtp_dense.bin" "$QWEN4_PACKED_DIR/qwen4_mtp_dense_q4.bin"
python3 scripts/pack_mtp_draft_head.py
```

Optional: pack the `22.8 MiB` `qwen4_loop.bin` sidecar from `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX`:
```bash
python3 scripts/pack_loop_sidecar.py /path/to/loop_adapter_dir -o "$QWEN4_PACKED_DIR/qwen4_loop.bin"
```

### 3.4 Run Inference
```bash
# Fast everyday mode (k=4 + Eq. 4, ~7.1–7.9 tok/s decode, ~29.2 tok/s 2K prefill)
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
taskset -c 0-3 "$HOME/hexagon-qwen4/qwen4_ventuno" \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
  --top-k 4 --eq4 --mtp 2 --spec-p 2 --chat --gen 256 \
  --prompt "Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication."

# Full k=8 stock routing (~6.47 tok/s decode, ~25.5 tok/s 2K prefill)
# -> simply omit `--top-k 4 --eq4`

# Adaptive recurrent depth (40 -> 72 effective layers in 1.00x KV RAM, ~5.4–5.8 tok/s)
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
taskset -c 0-3 "$HOME/hexagon-qwen4/qwen4_ventuno" \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
  --top-k 4 --eq4 --loop "$QWEN4_PACKED_DIR/qwen4_loop.bin" --loop-mode auto \
  --mtp 2 --spec-p 2 --chat --gen 256 \
  --prompt "Write a concise C11 lock-free ring buffer (SPSC) using stdatomic.h."
```
