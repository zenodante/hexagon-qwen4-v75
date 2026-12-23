# Hexagon v75 & Arduino VENTUNO Q (QCS8275 Linux aarch64) Port

See the [optimization roadmap in Chinese](VENTUNO_Q_OPTIMIZATION_ZH.md) for the latency analysis, hardware limits, and validation plan for future changes.

The [decode optimization review](VENTUNO_Q_DECODE.md) traces the small-batch path through the draft head, HVX kernels, expert reads and attention. It separates results in this guide from proposed L2 and DMA experiments.

> **Upstream Credit**: This port builds directly on [**afsozer/hexagon-qwen4**](https://github.com/afsozer/hexagon-qwen4) by [@afsozer](https://github.com/afsozer), originally engineered for Snapdragon 8 Elite (Hexagon v79, 6×HVX-128B, Android). All core bare-metal DSP kernels, Dual-Chip prefill, Asymmetric `g64` 128K KV, native 4-bit MTP, and zero-LoRA `Q4LP` recurrent depth originate from upstream.

[Prefill-only update and HMX probe (中文)](VENTUNO_Q_PREFILL_ZH.md) documents the opt-out switch, matched comparisons and both the standalone FastRPC probe and the opt-in HMX model build.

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
- Added **`src/pack_engram_fast.c`** (zero-dependency C interleaver for the `12.80 GB` 20B Engram table; packs 128 shards on VENTUNO Q NVMe in `41.0 s`), **`src/pack_vision_fast.c`** (packs 333 Qwen4-VL ViT tensors in `4.70 s` Q8 / `2.47 s` Q4), and a pure-Python fallback in `scripts/pack_mtp_draft_head.py`.
- Added **`--top-k <1..8>`** and **`--eq4`** (EMNLP 2026 *"Watch Your Norms"* Eq. 4 per-token rescaling: `w_routed = top_r(p) / top_8(p).sum()`, shared expert untouched) across all three main-model routing paths in `src/qwen4_batch.h`.
- Added experimental `--t2-npu <0|1|2|3>` Wave-2 Tier-2 staging via `ec->miss_buf` (default `0`; see Section 2.6 for physical measurements showing why in-place CPU Tier-2 wins on VENTUNO Q).

### 1.5 Dual-Chip Hexagon v75 Vision Encoder (`Q4_OP_Q8_GEMM_LARGE` + Optional `Q4VS` v2)
- **Plan 1B (Default — 100% Lossless Q8 `g64` on Hexagon v75 + 4×A78C)**:
  - Added `Q4_OP_Q8_GEMM_LARGE = 16` ([`src/q4_npu_cmd.h`](../src/q4_npu_cmd.h), [`src/qwen4_skel.c`](../src/qwen4_skel.c)) reusing the existing 8 MiB VTCM scratch via C unions (`0` extra VTCM bytes) with branchless HVX tail reductions (`K=1152`, `4352`, `4608`).
  - Reuses the idle 15 MiB `ec->miss_buf` rpcmem staging buffer during pre-prefill ViT encoding (`0` extra permanent FastRPC IOVA; weights `mmap`-ed on demand and released immediately after encoding).
  - Splits ViT patch tokens concurrently between **Hexagon v75 `4×HVX` (`72%`)** and **4×Cortex-A78C 4-token `SDOT` (`28%`)** via `pthread` (`--vit-split <pct>`, default `72`; `--cpu-vision` forces CPU-only).
- **Plan 1A (Optional — 4-bit `Q4_g64` ViT `Q4VS` v2)**:
  - Added `pack_vision_fast -q4` / `scripts/pack_vision.py --q4` (`Q4VS` v2, `K=1152 → 1280` 256-aligned for HVX) and generalized `Q4_OP_Q4_GEMM_LARGE` in `src/qwen4_skel.c` to any `(K % 256) == 0 && K <= 8192`, plus 4-token CPU Q4 `SDOT` and `--vision <filename>` in `src/qwen4_engine.c`.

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

### 2.2 Earlier End-to-End `Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp` Benchmarks (Full 20B Engram + 128K KV)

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

### 2.4 Dual-Chip Hexagon v75 Qwen4-VL Vision Encoder (`15.07 s → 3.83 s`, `3.93×`)

Packed directly on VENTUNO Q NVMe via zero-`numpy` [`src/pack_vision_fast.c`](../src/pack_vision_fast.c): `qwen4_vision.bin` (`481.4 MB`, Q8 `g64`, packed in `4.70 s`) and optional `qwen4_vision_q4.bin` (`277.1 MB`, Q4 `g64`, packed in `2.47 s`). Tested end-to-end on a `448×256` (`112` visual tokens, `448` ViT patches, `184.6 GMACs` across 27 blocks) architecture diagram (`docs/assets/arch-overview.png`) with `taskset -c 0-3 --threads 4 --dense qwen4_dense_q4.bin --npu --cache-mb 2100 --t2-mb 4096 --top-k 4 --eq4 --mtp 2 --spec-p 2`:

| Vision Mode | File Size | ViT Time | Speedup | Effective MAC/s | OCR Quality (`arch-overview.png` title) |
| --- | ---: | ---: | ---: | ---: | --- |
| Original CPU 1-tok `SDOT` (Q8) | `481.4 MB` | `15.07 s` | `1.00×` | `12.2 GMAC/s` | Lossless Q8 |
| CPU 4-tok `SDOT` Q8 (`--cpu-vision`) | `481.4 MB` | `13.12 s` | `1.15×` | `14.1 GMAC/s` | Lossless Q8 |
| CPU 4-tok `SDOT` Q4 (`--cpu-vision`) | `277.1 MB` | `12.92 s` | `1.17×` | `14.3 GMAC/s` | Q4 |
| **1B: Q8 NPU-only (`--vit-split 100`)** | `481.4 MB` | `4.69 s` | `3.21×` | `39.3 GMAC/s` | Verbatim (`"hexagon-qwen4: Dual-Chip..."`) |
| **1A: Q4 NPU-only (`--vit-split 100`)** | `277.1 MB` | `4.64 s` | `3.25×` | `39.8 GMAC/s` | Minor small-text typo (`"Hexagon-qnerr4"`) |
| **1B: Q8 Dual-Chip (`--vit-split 72`, Default)** | `481.4 MB` | **`3.83 s`** | **`3.93×`** | **`48.2 GMAC/s`** | **100% lossless Q8**, verbatim title, `7.80 tok/s` decode |
| **1A: Q4 Dual-Chip HVX (`--vit-split 75`, HMX=off)** | `277.1 MB` | `3.71–4.50 s` | `3.35–4.06×` | `41.0–49.7 GMAC/s` | Slight OCR drift (`"hexagon-qven4"`) |
| **1A+: Q4 Dual-Chip HMX (`--vit-split 90` auto / `92`)** | **`277.1 MB`** | **`2.37–2.40 s`** | **`6.36×`** | **`77.9 GMAC/s`** | **Generalized HMX across all 110 Q4 ViT matrices (`0` bit mismatches vs HVX)**, `3.80 s` 145-tok prefill |

- **Multimodal Prefill & Decode (1B default)**: `145` multimodal tokens prefill in **`5.77 s` (`25.14 tok/s`)**, decode at **`7.80 tok/s`** (`128 ms/tok`, `92.0%` cache hit), immediately releasing `mmap` (`0 MB` idle RAM, `0` extra permanent FastRPC IOVA).
- **Why Q4 ViT (1A) is only `0.12 s` (`3.1%`) faster than Q8 ViT (1B)**: At `B=64` patches/tile inside 8 MiB VTCM, ViT is **HVX compute-bound** (`~49 GMAC/s`), not LPDDR5 bandwidth-bound. On Hexagon v75, `Q4_g64` unpacks 1 vector into 2 and executes `2 vrmpy / 256 elems` — the exact same `1 vrmpy / 128 elems` throughput as `Q8_g64` — while `K=1152 → 1280` 256-byte alignment padding adds `+11.1%` wasted MACs on `qkv`/`proj`/`fc1`. **Recommendation**: use **Plan 1B (`qwen4_vision.bin`, default `--vit-split 72`)** for lossless OCR accuracy at `3.83 s`, and reserve **Plan 1A (`--vision qwen4_vision_q4.bin`)** for storage-constrained setups (`-42.4%` disk size).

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
1. **Leave cores 0–7 available.** Four Cortex-A78C cores run matrix operations. Four A55 cores handle I/O. Restricting the whole process to 0–3 disables this split. Earlier benchmarks that explicitly mention `taskset` used the previous scheduling policy.
2. **In-place Tier-2 CPU (`--t2-npu 0`) beats Wave-2 NPU `memcpy` staging (`--t2-npu 1..3`)**: Staging 1.77 MB experts from Host RAM into `rpcmem` (`ec->miss_buf`) plus DMA cache flush + DSP read triples LPDDR5 traffic and slowed decode from `6.47` down to `5.46–5.97 tok/s`. Keep `--t2-npu 0` and maximize Tier-1 NPU zero-copy slots (`--cache-mb 2100`).
3. **Adreno 623 OpenCL.** On Ubuntu 24.04.4, an isolated test with Qualcomm's `qcom-adreno-cl1` package and `libOpenCL_adreno.so.1` reported OpenCL 3.0 build 0855.6. A 256×2048 test with FP16 multiplication and FP32 subgroup reduction matched all 256 reference rows. The decode benchmarks use CPU and Hexagon only and require no GPU driver changes.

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
#   pack_vision_fast   (Zero-numpy C Qwen4-VL Q8/Q4 vision packer)
#   test_v75_verify    (DSP kernel accuracy, bandwidth & 3.31 GiB IOVA test suite)
#   ventuno_zh_shortlist.py  (Chinese/English MTP token map)
#   qwen4-serve        (Interactive CLI/TUI server launcher copied from scripts/qwen4_launcher.py)
#   download_engram_bf16.py (Resumable HTTP Range streamer for official 40.96 GB BF16 Engram)
```

Copy `build-ventuno-v75/*` (and `scripts/` for packing) to your VENTUNO Q board (e.g., `~/hexagon-qwen4/`).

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
python3 "$HOME/hexagon-qwen4/ventuno_zh_shortlist.py" "$QWEN4_PACKED_DIR"
```

For an existing model, run only the last command after deploying the new build. It writes a 65,536-entry `qwen4_shortlist.bin` in place. This replaces any custom shortlist at that path. The engine prefers this ID map over the one embedded in `qwen4_mtp_head.bin`. The map contains up to 32,768 Chinese and CJK punctuation tokens, special tokens, ASCII punctuation and common English tokens. The full model verifies all proposals. Other languages may see different acceptance rates.

Optional: pack the Qwen4-VL Vision Encoder (default lossless Q8 `481 MB`, or `--q4` `277 MB`):
```bash
PACK_VISION_BIN=$HOME/hexagon-qwen4/pack_vision_fast \
  python3 scripts/pack_vision.py "$QWEN4_MODEL_DIR" "$QWEN4_PACKED_DIR/qwen4_vision.bin"
# Optional 4-bit compact vision file (277 MB):
PACK_VISION_BIN=$HOME/hexagon-qwen4/pack_vision_fast \
  python3 scripts/pack_vision.py --q4 "$QWEN4_MODEL_DIR" "$QWEN4_PACKED_DIR/qwen4_vision_q4.bin"
```

Optional: stream the **lossless 40.96 GB BF16 Engram table** directly from `Qwen/Qwen4-35B-A3B` onto NVMe (resumable, zero temporary disk space; eliminates `8.13%` Q4 `g32` lookup noise with `0.0 ms` decode I/O overhead):
```bash
python3 "$HOME/hexagon-qwen4/download_engram_bf16.py" "$QWEN4_PACKED_DIR/qwen4_engram_bf16.bin" --workers 8
# Once complete, `./qwen4-serve` auto-detects and enables it (toggle with `[n]`),
# or pass `--engram qwen4_engram_bf16.bin` directly to `qwen4_ventuno`.
```

Optional: pack the `22.8 MiB` `qwen4_loop.bin` sidecar from `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX`:
```bash
python3 scripts/pack_loop_sidecar.py /path/to/loop_adapter_dir -o "$QWEN4_PACKED_DIR/qwen4_loop.bin"
```

### 3.4 Launch HTTP/SSE Server with Interactive TUI Launcher (`./qwen4-serve`)

`build_ventuno_v75.sh` bundles the [launcher](../scripts/qwen4_launcher.py) and its download helpers into `build-ventuno-v75/`. Run `./qwen4-serve` for Fast text with Stock weights on `127.0.0.1:8765`. Use `./qwen4-serve --menu` for the [six server modes](../README.md#choose-a-server-mode). Select a number or use the arrow keys. Press **Enter** to launch, **c** to inspect the command or **q** to quit.

Press **0** for downloads, **d** for the packed weights folder or **w** to switch models. The launcher remembers the directory and refreshes available modes after downloads. **e** sets the engine folder, **p** the port and **b** the bind address. Missing files appear next to disabled modes. The base install uses about 72 GB during packing and releases the source shards once the pack is installed. The Loop download requires NumPy.

All six modes request a 128K context, four compute threads, MTP K=2, SAM K=3, prewarming, adaptive prefetch capped at four and demand-first expert reads. They prefer BF16 tables when installed. Modes 1–5 request 2048 MiB Tier-1 and up to 6144 MiB Tier-2 with the output head on the NPU. Mode 6 keeps the smaller Q8 cache budget of 1024 and 4096 MiB. The 17.05 tok/s four-task result applies to mode 1 with Stock weights. The other combinations need separate board measurements.

| Key | `--preset` | Dense | Routing | Vision | Loop |
| --- | --- | --- | --- | --- | --- |
| 1 | `v75-demand` | Q4 | 4 + Eq. 4 | Off | Off |
| 2 | `v75-vision` | Q4 | 4 + Eq. 4 | Q4 at 90% NPU, Q8 at 72% if needed | Off |
| 3 | `v75-stock` | Q4 | 8 | Off | Off |
| 4 | `v75-loop-auto` | Q4 | 4 + Eq. 4 | Off | `auto` |
| 5 | `v75-loop-3x` | Q4 | 4 + Eq. 4 | Off | `t3` |
| 6 | `v75-precision` | Q8 | 8 | Q8 at 72% NPU | Off |

Use `--list` for additional command-line profiles. For example, `--preset v75` runs the adaptive-prefetch comparison and `--preset step2b` prefers the Obliterated pack with Q8 embedding, Q4 Engram and two 2048 MiB caches. The original `fast`, `stock`, `loop-auto`, `loop-3x` and `precision` names still select their older settings. Set `--vision`, `--vit-split`, `--mtp`, `--max-seq`, `--embed`, `--engram` or `--router-bias` on the command line for manual tuning.

```bash
# Start the default Stock text server.
./qwen4-serve

# Open the menu with the Stock pack selected.
./qwen4-serve --menu --model stock

# Start everyday multimodal on a different port.
./qwen4-serve --preset v75-vision --port 8766

# Preview a reasoning mode or run a comparison with MTP disabled.
./qwen4-serve --list
./qwen4-serve --preset v75-loop-auto --dry-run
./qwen4-serve --preset v75-demand --model stock --mtp 0

# Verify live server & stream chat via SSE:
curl -s http://127.0.0.1:8765/v1/status
curl -N http://127.0.0.1:8765/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Explain Hexagon HVX in 2 sentences.","max_tokens":64}'
```

*Server CLI flags added in [`src/qwen4_serve.h`](../src/qwen4_serve.h) & [`src/qwen4_engine.c`](../src/qwen4_engine.c)*: `--bind <ip>` (default `127.0.0.1`, set `0.0.0.0` for LAN), `--preload` (load NPU/RAM immediately on startup), `--idle-unload <sec>` (`0` = keep resident, default `300`), plus full propagation of `--t2-mb`, `--vision`, `--vit-split`, `--loop-mode`, `--mtp`, `--top-k`, and `--eq4` into `--serve` mode with graceful `SIGINT`/`SIGTERM` shutdown.

#### VENTUNO Q default scheduling and decode results

For scripted text launches, use `./qwen4-serve`. The engine selects the split automatically for Linux NPU runs with four compute threads, including when `--threads` is omitted. The menu's **a** key toggles affinity. To let the OS schedule workers from the command line, pass `--no-pin`. The engine also respects a restricted CPU set or an explicit alternate thread count.

The following results use the production build with the Chinese/English shortlist on 2026-12-13. Each sample starts a fresh process with the same packed oQ4e weights, `--top-k 4 --eq4 --mtp 2 --spec-p 2`, and a 120-token generation limit. Decode excludes load and prefill. The mean gives each prompt equal weight. The comparison column uses two runs of commit `a2dd347` with its original draft vocabulary.

| Task | Earlier mean | Run 1 | Run 2 | New mean |
|---|---:|---:|---:|---:|
| English HVX explanation | 7.240 | 9.85 | 9.57 | 9.71 |
| C11 ring buffer | 7.375 | 10.99 | 10.30 | 10.65 |
| Chinese sky question | 7.145 | 10.90 | 9.25 | 10.08 |
| Flight booking JSON | 8.585 | 12.23 | 11.97 | 12.10 |
| **Equal-weight mean** | **7.59** | | | **10.63** |

All speeds are decode tokens per second. Each run received 1,208 Tier-1 slots and 2,368 Tier-2 slots. Both JSON completions matched the baseline byte for byte. The Chinese question elicited a mostly English response in run 1 and a Chinese response in run 2. The 40.2% overall increase includes both the scheduling and kernel changes and the new draft vocabulary.

To reproduce the new measurements, copy [the benchmark script](../tests/bench_ventuno.sh) to the board and run `bash bench_ventuno.sh "$HOME/hexagon-qwen4" "$QWEN4_PACKED_DIR" results-v75`. Use a new log directory each time. The prompts include a 52-token flight booking request, different from the 49-token prompt in the earlier benchmarks. Check the allocated Tier-1 slots in each log and inspect the completions. Answers can differ across runs, including their language. These short runs measure decode speed. Sustained throughput and answer quality require separate testing.

With the earlier shortlist held constant, a separate two-run comparison raised mean throughput from 7.59 to 9.78 tok/s (+28.9%). The flight JSON matched byte for byte across those four runs. The Chinese question elicited English responses on the earlier engine and Chinese responses on the optimized engine. To compare Chinese generation directly we also supplied an identical 50-token prefix ending with a Chinese title. In one run each, the earlier engine decoded 5.22 tok/s, the optimized engine with the earlier shortlist decoded 7.41 tok/s, and the optimized engine with the bilingual shortlist decoded 10.52 tok/s. The last two runs accepted 21.1% and 64.9% of draft tokens respectively.

The engine sets four compute threads on the A78C cluster and pins each I/O worker to an A55. For one or two outstanding experts it partitions aligned reads across all four workers. A consumer waits for every part of its expert. Deferred cache transfers use the same disjoint byte ranges. Short gaps between jobs use longer bounded spin waits, so expect more CPU activity under load. The pools park on futexes at idle.

The small-batch ARM kernel rearranges quantized activations once per column, computes four groups with SDOT and retains the FP32 group summation order. The router shares each BF16 weight load across two or three columns. For a single host expert, all four compute threads split the rows. The DSP skeleton, weights and model settings are unchanged. The GPU is idle for this path.

#### Chat Template Fix (Chinese/English Language Stability) & Deterministic Dual-Chip MoE

Two root causes behind the earlier run-to-run variance and English responses on Chinese CLI prompts were isolated and fixed:

1. **Qwen4 Chat Template Alignment (`src/qwen4_tok.h`, `src/qwen4_engine.c`, `src/qwen4_serve.h`)**: CLI `--chat` previously omitted Qwen4's `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n` turn and inserted extra newlines (`<think>\n\n</think>\n\n`), causing Qwen4 to leak English internal chain-of-thought after `</think>` even at `k=8`. Both CLI and `--serve` now share `q4_chat_effort()` and tight `q4_chat_generation()` (`<think></think>`).
2. **Deterministic Parallel MoE Reduction & Fixed CPU/NPU Split (`src/qwen4_batch.h`)**: In `g_ventuno_fast` mode, timing-dependent `npu_adapt_update` and dynamic work stealing across CPU `SDOT` and Hexagon `HVX` are replaced by a fixed CPU/NPU split (`ctx.fixed_split`), per-rank expert accumulation (`rank_stride` / `ordered`), and a 4-thread NEON parallel reduction (`macro_ordered_reduce_worker` with reusable scratch buffers so 2K prefill incurs `<0.6%` overhead).

Verified on physical VENTUNO Q (`--dense qwen4_dense_q4.bin --npu --threads 4 --t2-mb 4096 --mtp 2 --spec-p 2`):
- **Chinese Language Stability (8/8 PASS)**: The sky/sunset benchmark prompt (`k=4+Eq.4` at `2100 MB` and `1024 MB`, `k=8` at `2100 MB`), 4 natural Chinese prompts without explicit "请用中文", `--think` mode (`9.91 tok/s`), and HTTP `/v1/chat` SSE (`10.13 tok/s`) all respond cleanly in Chinese at **`9.40–11.18 tok/s`** (`0/8` English leaks).
- **Same-Config Determinism**: Repeated runs with identical `--cache-mb 2100` produce **80/80 bit-exact identical token IDs** (`first_tok=101850`, `logit=19.9990`, `10.17 / 10.05 tok/s`). Changing `--cache-mb` (`2100 → 1024 MB`) still shifts experts between Tier-1 Hexagon HVX and Tier-2 ARM SDOT, altering phrasing while remaining 100% Chinese (`11.18 tok/s`).
- **2K Dual-Chip Prefill Overhead**: `2,048` tokens in `72.03 s` (**`28.43 tok/s`**, `moe=17.21 s` vs `17.10 s` prior).

#### Lossless 40.96 GB BF16 Engram Offload (`--engram qwen4_engram_bf16.bin`)

Because Qwen4's 20B Engram table (`128` shards × `1,250,028` rows × `128` dims) only performs 16 random row lookups per token (`16 × 256 B = 4 KB` in BF16 vs `16 × 80 B = 1.28 KB` in Q4 — identical 16×4KB NVMe page count!) asynchronously on the 4×A55 `io_pool`, swapping the 4-bit `g32` Engram (`12.80 GB`, **`8.13%` relative error**, `cos=0.9961–0.9973` verified across all 128 shards) for official `Qwen/Qwen4-35B-A3B` **BF16 (`40.961 GB`, `0.00%` error)** adds **zero extra RAM** and virtually **zero latency**:

| Metric (`--dense qwen4_dense_q4.bin --npu --cache-mb 2100 --t2-mb 4096`) | Q4 Engram (`12.80 GB`) | BF16 Engram (`40.96 GB`) | Delta |
| --- | ---: | ---: | ---: |
| Engram Lookup Relative Error (all 128 shards) | `8.13%` | **`0.00%`** | **Lossless** |
| 120-tok Chinese Decode (`k=4 + Eq. 4 + MTP`) | `10.39 tok/s` (`ple_io=0.0 ms`) | **`10.87 tok/s`** (`ple_io=0.0 ms`) | `+4.6%` (`0.0 ms` I/O) |
| 8-Question Factual Mean Decode (`k=8 + MTP`) | `9.47 tok/s` | **`9.69 tok/s`** | `+2.3%` |
| 2K Dual-Chip Prefill (`k=4 + Eq. 4`, `MTP=0`) | `28.46 tok/s` (`ple=0.99 s`) | **`28.37 tok/s`** (`ple=1.04 s`) | `-0.3%` (`+0.05 s`) |

*Factuality notes*: BF16 Engram removes surface-form/character corruption (`高鹛` → `高鹗` on *Dream of the Red Chamber*) and improves historical detail (complete two-stage chief editors of *Yongle Encyclopedia*: `解缙` + `姚广孝`). Multi-hop facts encoded primarily in the 35B MoE/attention body (e.g., 1969 Nobel Physics laureate under 4-bit `OBLITERATED` weights) remain bounded by the main model weights.

#### Dual-BF16 Offload (`--embed qwen4_embed_bf16.bin`), Leviathan Rejection Sampling (`temp > 0`), `MTP K=3`, Tier-1 Pre-Warm & Cache-Aware Router Bias

Three additional NVMe/MoE/speculative optimizations were implemented and measured end-to-end on physical VENTUNO Q hardware (`--dense qwen4_dense_q4.bin --npu --threads 4 --cache-mb 2100 --t2-mb 4096`):

1. **Lossless 1.02 GB BF16 Input Embedding (`--embed qwen4_embed_bf16.bin`, `scripts/download_embed_bf16.py`)**:
   - Streams `model.language_model.embed_tokens.weight` (`248,320 × 2,048` BF16 = `1,017,118,720 B`) from `Qwen/Qwen4-35B-A3B` via HTTP Range (`59.2 s` on board), verified against `qwen4_embed.bin` (`cos = 0.999973`, Q8 `g64` relative error `0.740% → 0.000%`).
   - Adds `0 MB` RAM (`pread` 1×4 KB row/token + NEON `vshll_n_u16`). Paired with `qwen4_engram_bf16.bin` on the 120-tok Chinese prompt (`k=4+Eq.4`, `--mtp 2`), decode rises **`10.61 → 11.14 tok/s`** (`MTP accept 72.1% → 75.9%`, `first_tok` logit `19.46 → 21.25`, `ple_io = 0.0 ms`).

2. **Exact Leviathan Speculative Rejection Sampling (`temp > 0` in `--serve`) & Optional `MTP K=3` (`--mtp 3`, `--k3-margin`)**:
   - Previously `--serve` disabled MTP whenever `temp > 0.01`. Exact Leviathan et al. rejection sampling over the top-48 drafter/verifier distributions now preserves the exact target distribution while keeping MTP active at `temp=0.6`:

| Workload (`--serve`, `temp=0.6`, `top_p=0.9`, `k=4+Eq.4`, Dual-BF16) | `--mtp 0` (prior) | `--mtp 2` (Leviathan) | `--mtp 3` (Leviathan) |
| --- | ---: | ---: | ---: |
| JSON Tool Call (`80 tok`) | `9.55 tok/s` (`10.28 s`) | **`12.99 tok/s`** (`8.08 s`, **`+36.0%`**) | `11.88 tok/s` (`8.56 s`, `+24.4%`) |
| Chinese Explanation (`115–117 tok`) | `8.93 tok/s` (`14.69 s`) | **`9.55 tok/s`** (`13.55 s`, **`+6.9%`**) | `8.68 tok/s` (`14.29 s`) |

   - On greedy 4-task CLI (`json / c / en / zh`, Dual-BF16, `k=4+Eq.4`), `K=2` (`B=3`) beats `K=3` (`B=4`) on Hexagon v75 (`4×HVX`) — **`11.77 tok/s`** mean (`13.00 / 11.15 / 11.32 / 11.60`) vs **`11.14 tok/s`** (`12.13 / 11.14 / 10.15 / 11.13`) — because `B=4` dense verification latency jumps `+25%` (`93.3 → 116.9 ms/r` on JSON) while `avg tok/r` grows `+14.9%` (`2.55 → 2.93`). `json` verified **100% bit-exact** across `K=0`, `K=2`, and `K=3`. Therefore `--mtp 2` remains the default in `./qwen4-serve` while `--mtp 3` is available via CLI or `[t]` hotkey.

3. **Persistent Hot-Expert Tier-1 Pre-Warm (`--prewarm`, `--save-hot`) & Cache-Aware Router Bias (`--router-bias <float>`)**:
   - `--save-hot` atomically merges per-expert hit counts across sessions into `qwen4_hot_experts.bin` (`40 KB`, `Q4HOT001`). `--prewarm` loads the top `n_tier1` (`1,208` slots = `2,038 MB`) sorted by LBA across 4 threads into Tier-1 NPU `rpcmem` in **`1.36 s` cold NVMe (`1.57 GB/s`) / `0.20–0.34 s` warm page cache (`6–10 GB/s`)**, seeding `key_freq = 2` so unused pre-warmed experts demote cleanly to Tier-2 while current-turn hot experts promote smoothly into Tier-1 NPU.
   - `--router-bias <val>` adds `+val` to Tier-1 and `+0.5*val` to Tier-2 logits **for expert selection only**, keeping the final routing weights and Eq. 4 renormalization denominator strictly computed from unbiased raw router logits:

| Test Case (`Dual-BF16`, `--mtp 2`, fresh process) | Config | Prefill | Decode | `moe_io` / tok | Cache Hit (Misses) |
| --- | --- | ---: | ---: | ---: | ---: |
| Unseen Short zh (`28 tok` prompt, `k=4+Eq.4`) | Cold start | `15.24 tok/s` | `9.96 tok/s` | `11.8 ms` | `90.0%` (`1,944`) |
| Unseen Short zh (`28 tok` prompt, `k=4+Eq.4`) | **`--prewarm`** | **`20.02 tok/s` (`+31.4%`)** | **`11.13 tok/s` (`+11.7%`)** | `11.6 ms` | **`91.7%`** (`1,550`, `-20%`) |
| Unseen Long zh (`45 tok` prompt, `k=4+Eq.4`) | Cold start | `20.63 tok/s` | `10.80 tok/s` | `11.3 ms` | `91.6%` (`1,973`) |
| Unseen Long zh (`45 tok` prompt, `k=4+Eq.4`) | **`--prewarm`** | **`22.20 tok/s` (`+7.6%`)** | **`11.81 tok/s` (`+9.4%`)** | **`8.3 ms` (`-26.5%`)** | **`92.4%`** (`1,612`, `-18%`) |
| Sky/Sunset zh (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.00` | `21.48 tok/s` | `10.56 tok/s` | `9.4 ms` | `93.1%` (`1,653`) |
| Sky/Sunset zh (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.15` | `21.50 tok/s` | **`11.48 tok/s` (`+8.7%`)** | **`5.1 ms` (`-45.7%`)** | **`94.9%`** (`1,133`) |
| Sky/Sunset zh (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.30` | `21.58 tok/s` | **`11.56 tok/s` (`+9.5%`)** | **`3.6 ms` (`-61.7%`)** | **`95.7%`** (`977`, `-41%`) |
| JSON Tool Call (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.00` | `22.31 tok/s` | `13.00 tok/s` | `11.8 ms` | `90.7%` (`1,286`) |
| JSON Tool Call (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.15` | `22.28 tok/s` | **`13.39 tok/s` (`+3.0%`)** | **`6.0 ms` (`-49.2%`)** | **`94.6%`** (`745`) |
| JSON Tool Call (`k=4+Eq.4`, `--prewarm`) | `--router-bias 0.30` | `22.15 tok/s` | `13.22 tok/s` (`+1.7%`) | **`3.5 ms` (`-70.3%`)** | **`96.3%`** (`528`, `-59%`) |
| Unseen Long zh (`k=8`, `--prewarm`) | `--router-bias 0.00` | `15.43 tok/s` | `8.73 tok/s` | `23.6 ms` | `90.3%` (`4,984`) |
| Unseen Long zh (`k=8`, `--prewarm`) | `--router-bias 0.30` | `15.71 tok/s` | **`9.39 tok/s` (`+7.6%`)** | **`7.6 ms` (`-67.8%`)** | **`95.7%`** (`2,112`, `-58%`) |

   - All three JSON runs (`0.00 / 0.15 / 0.30`) produced **100% identical valid JSON**, and all Chinese runs remained fluent. `./qwen4-serve` enables `--prewarm --save-hot` automatically when `qwen4_hot_experts.bin` is present and defaults to `--router-bias 0.0` (strictly lossless) with `[r]` hotkey cycling `0.00 / 0.15 / 0.30`.

#### Hexagon v75 P1+P2+P3 DSP Kernel Optimization (`S/B` `l2fetch`, Stack-Bounce Elimination, Dedicated `B=4` Kernels & `--lm-split 40`)

Guided by [VENTUNO_Q_OPTIMIZATION_ZH.md](VENTUNO_Q_OPTIMIZATION_ZH.md) and `hexagon-llvm-objdump` analysis of `libqwen4_skel.so`:
1. **P1 (`--lm-split 40` default on Linux v75)**: Sweeping `--lm-split 35..70` showed 50/50 overloaded 4×HVX vs 4×A78C `Q6S` and borderline consumed FastRPC IOVA (`1,057` vs `1,208` Tier-1 slots). Setting `g_lm_split_pct = 40` on `Q4_LINUX_NPU` balances both chips and reliably preserves `1,208` Tier-1 slots.
2. **P2 (`B=1/2/3` Dense, MoE, LM Head & Prefill/ViT `l2fetch` + Macro Extract)**: Added amortized `hex_l2fetch` for the separate BF16 `S` (scale) and `B` (bias) DDR streams plus deeper `W` lookahead across `exec_q4_gemm_b2/b3`, `exec_hc_down_batch_b2/b3`, `exec_hc_up_batch_b2/b3`, `exec_q6p_top48_b1/b2/b3`, `exec_moe_b_gu`, `exec_moe_b_down`, `exec_q4_g64`, `exec_hc_down`/`up`, `exec_q4_gemm_large_*`, and `exec_q8_gemm_large`, and replaced `out4`/`out8` stack store-to-load bounces with pure `#define` `hvx_extract_f32` macros (`0` calls, `0` spills in `exec_moe_b_down` and `exec_q6p_top48_b1..b4`).
3. **P3 (Dedicated Weight-Sharing `B=4` Kernels)**: Implemented `exec_q4_gemm_b4`, `exec_hc_down_batch_b4`, `exec_hc_up_batch_b4` (`0` spills), and `exec_q6p_top48_b4` (`0` spills) so `--mtp 3` unpacks weights once per row instead of falling back to `*_gen` (4× unpack).

Interleaved on-board A/B results (`Dual-BF16`, `T1=1208`, `T2=2368`, `--spec-p 2`, `test_v75_verify` `failures=0`, **4/4 `K=2` tasks 100% BIT-EXACT**):

| Task / Mode | Baseline (`84a37f3`) | **New (`K=2`)** | **New (`K=3`)** | Speedup (`K=2`) | `dense` / `moe_npu` / `lm_head` |
| --- | ---: | ---: | ---: | ---: | --- |
| Fast `json` (`k=4+Eq.4, rb=0`) | `12.72 tok/s` | **`14.13 tok/s`** | `13.72 tok/s` | **`+11.1%`** | `37.7→32.8` / `6.8→4.4` (`-35%`) / `7.1→6.4 ms` |
| Fast `c` (`k=4+Eq.4, rb=0`) | `10.33 tok/s` | **`11.57 tok/s`** | **`12.35 tok/s`** | **`+12.0%`** *(K=3: +19.6%)* | `47.9→41.6` / `9.8→6.3` (`-36%`) / `9.4→8.3 ms` |
| Fast `en` (`k=4+Eq.4, rb=0`) | `11.41 tok/s` | **`12.69 tok/s`** | `11.65 tok/s` | **`+11.2%`** | `43.9→38.3` / `8.9→5.6` (`-37%`) / `8.7→7.7 ms` |
| Fast `zh` (`k=4+Eq.4, rb=0`) | `11.33 tok/s` | **`12.82 tok/s`** | `12.72 tok/s` | **`+13.2%`** | `43.5→37.2` / `9.8→6.4` (`-35%`) / `8.5→7.5 ms` |
| **Fast 4-Task Mean** | **`11.45 tok/s`** | **`12.80 tok/s`** | `12.61 tok/s` | **`+11.8%`** | **4/4 `BIT-EXACT MATCH`** |
| Turbo `json` / `zh` (`--prewarm --router-bias 0.15`) | `13.39 / 11.48 tok/s` | **`15.14 / 12.94 tok/s`** | `14.60 tok/s` (json) | **`+13.1% / +12.7%`** | Breaks **15 tok/s** on VENTUNO Q |
| Stock `zh` / `en` (`k=8, --prewarm`) | `9.38–9.69 tok/s` | **`10.29 / 10.22 tok/s`** | — | **`+6% to +10%`** | Stock `k=8` breaks **10 tok/s** |
| 2K Prefill (`k=4+Eq.4`, SDOT + DSP `l2fetch`) | `28.15 tok/s` | **`36.25 tok/s`** (`56.50 s`) | — | **`+28.8%`** | `Gen IDs = [11751,13,561,6511]` bit-exact |

#### Zero-Copy `spec_hit -> Tier-2` Swap, Tier-1 Admission Hysteresis & Cancellable Speculative Prefetch (`xp_wait` `-85% to -95%`)

Profiling the `+3.3 ms/tok` `hc` overhead observed when `--spec-p > 0` revealed that `x_proxy_prefetch_start()` was stalling **`4.6–11.3 ms/tok`** inside `io_pool_wait_copy()`, waiting for the previous layer's Phase-2 Tier-1/Tier-2 `memcpy` on the 4 Cortex-A55 cores (`3.9–8.7 GB` copied in a single 96-token decode!). Single-variable A/B testing on the physical board ruled out four tempting dead-ends before isolating the root cause:
- **Ruled out (measured net slower on v75)**:
  - **P4 (`Q4_OP_OUT_RES_HC_BATCH`)**: Transfers 38% more FastRPC DMA bytes (`264 KB` vs `192 KB`, including `H_in` + `H_out` writeback), slowing decode (`11.90 → 11.63 tok/s` zh, `10.29 → 10.00 tok/s` json) and introducing 1-ULP DSP RMSNorm token drift.
  - **Parallel `hc_rmsnorm` on `m->pool`**: 4-core barrier overhead (`0.80 ms/tok`) exceeded single-threaded NEON `rmsnorm_0centered` (`0.41 ms/tok`).
  - **Separate `g_copy_pool` running concurrently with `g_io_pool` on A55**: Saturated the 4 little cores and LPDDR5 bus, raising `moe_io` (`+5.6 to +7.2 ms`) more than `hc` saved (`-4.8 ms`).
  - **Direct `O_DIRECT` into Tier-1 `rpcmem`**: Linux 6.8 `fastrpc` dma-buf rejected `O_DIRECT` and fell back to buffered `fd_normal`.
- **Shipped (100% lossless, zero math approximation, 12/12 A/B wins)**:
  1. **O(1) zero-copy `spec_hit -> Tier-2` pointer swap**: Allocates each Tier-2 slot individually (`posix_memalign(4096, Q4_EXPERT_STRIDE)`) and swaps `ec->slots[victim].host <-> g_spec_buf[s]` right after `io_pool_wait()`, eliminating `100%` of `spec_hit -> Tier-2` `1.77 MB` copies (`500–2,500` copies/run).
  2. **Tier-1 admission hysteresis (`Q4_T1_ADMIT_HYST = 3`) & demotion threshold (`Q4_T1_DEMOTE_MIN = 3`)**: Requires `cf >= vf1 + 3` before evicting an occupied Tier-1 slot (empty slots still fill immediately) and skips the `1.77 MB` T1→T2 demotion copy for cold/untouched (`old_f < 3`) victims, eliminating ~74% of A55 `memcpy` thrashing while **improving** overall cache hit rate.
  3. **Cancellable `spec_io` on 0-miss warm layers**: Sets `g_spec_io.cancel = 1` immediately when a layer has 0 misses so `spec_pure_io_worker` aborts remaining unused NVMe chunks.

Physical VENTUNO Q A/B results (`Dual-BF16`, `T1=1169` at `--cache-mb 2040 --t2-mb 2560`, `--mtp 2`, 128 tok, `test_v75_verify` `failures=0`):

| Workload / Mode | Before (P1–P3 Base) | **After (Zero-Copy + `HYST=3`)** | Speedup | `xp_wait` / Cache Hit |
| --- | ---: | ---: | ---: | --- |
| Fast Cold-Start 4-Task Mean (`json/c/en/zh`) | `12.68 tok/s` (`13.03/13.24/12.42/12.02`) | **`13.54 tok/s`** (`13.51/14.41/13.43/12.81`) | **`+6.8%`** | `3.10 → 0.48 ms/tok` (`-84.5%`) |
| Fast `--prewarm` 4-Task Mean (`json/c/en/zh`) | `12.16 tok/s` (`12.32/13.49/11.70/11.11`) | **`13.42 tok/s`** (`13.90/14.74/12.55/12.49`) | **`+10.4%`** | `5.54 → 0.50 ms/tok` (`-91.0%`) |
| Turbo `json` / `zh` (`--prewarm --router-bias 0.15`) | `12.49 / 11.51 tok/s` | **`14.79 / 13.58 tok/s`** | **`+17.5% / +16.6%`** | `6.13→0.54` / `4.58→0.36 ms`, `92.6%` hit |
| Stock `k=8` `en` / `zh` (`--prewarm`) | `8.97 / 9.31 tok/s` | **`10.07 / 10.59 tok/s`** | **`+12.0% / +13.7%`** | `10.3→2.1` / `8.9→1.6 ms`, `verify -13.8%` |
| 2K Prefill (`k=4+Eq.4`, SDOT + DSP `l2fetch`) | `36.25 tok/s` (`56.50 s`) | **`36.40 tok/s`** (`56.26 s`) | **`+0.4%`** | `Gen IDs = [11751,13,561,6511]` bit-exact |

#### Decode Breakthrough: HVX Vector Stores, Shared-Expert Overlap, Single-Read `v75_dot4`, Dual-Chip Attention Row-Split & Shortlist Split (`13.39 → 15.39 tok/s`, up to `17.17` JSON / `18.27` Turbo)

Guided by [VENTUNO_Q_DECODE.md](VENTUNO_Q_DECODE.md), six single-variable A/B-verified decode optimizations were shipped on physical VENTUNO Q (`test_v75_verify` `failures=0`, `Q4_PREFILL_HMX=check` `mismatches=0`, zero extra RAM/IOVA, zero router bias):
1. **Draft Head Metadata Prefetch (`src/qwen4_skel.c`)**: Added bounded `S`/`B` `hex_l2fetch` (16 rows ahead) + `W` lookahead `8→12` in `exec_q6p_argmax`, cutting draft latency `17–18%` (`13.39 → 13.62 tok/s`, 4/4 bit-exact).
2. **32-Row Full-HVX Output Reductions & 128B Vector Stores (`src/qwen4_skel.c`)**: Replaced scalar `hvx_store8_sf` / `hvx_add4_sf` extractions with 32-row HVX pair-sum trees, `hvx_load_64_bf16_as_2sf` dual loads, and aligned 128B stores in `exec_hc_up_batch_b2/b3/b4`, `exec_moe_b_down`, and `exec_q4_g64` (`13.62 → 13.78 tok/s`, 4/4 bit-exact).
3. **Shared-Expert Overlap Behind CPU Routing (`src/q4_npu_cmd.h`, `src/qwen4_skel.c`, `src/qwen4_batch.h`)**: On `Q4_OP_HC_COLLAPSE_BATCH` for `mlp_hc`, retains `x_in` in VTCM, replies immediately to unblock CPU routing, and asynchronously computes `JOB_QUANT_Q4_B` + unweighted `shared_expert` `gate/up` on DSP (`moe_npu -0.9 to -1.2 ms/tok`, `+2.9%` decode, 0 extra IPC, 100% bit-exact).
4. **4-Core Long-Context QSA Selection & Balanced `B=3` Full Attention (`src/qwen4_batch.h`)**: Partitions QSA block scoring across all 4 Cortex-A78C cores for `B<=4` and splits `B=3` Full Attention into 12 balanced `g4` jobs instead of 6 `g8` jobs (100% bit-exact; 16K Needle decode **`8.03 → 9.77 tok/s` (`+21.7%`)** with exact `849271.`, `logit=23.5103`).
5. **Single-Read `v75_dot4` (`B=2..4`) + Dual-Chip Attention Row-Split (`src/qwen4_batch.h`)**: Replaced the outer-`b` loop in `ventuno_g64_rows` and single-token `gemm_q8_slice` tail (which previously read/unpacked weights `3×` on `B=3`) with shared-weight `v75_small_batch_rows` (`+0.34 tok/s`, 100% bit-exact), then row-split `la_out`/`fa_o` (`70%` NPU), `fa_q` (`75%` NPU), and `la_qkv` (`85%` NPU) concurrently across NPU and 4×A78C (`la_proj + fa_proj -25%`, lifting 4-task mean to **`15.03 tok/s`**).
6. **Zero-Overhead Dual-Chip MTP Draft Shortlist (`src/qwen4_engine.c`, `src/qwen4_mtp.h`)**: Places `55%` (`36,096` rows) of the 65,536-token shortlist at the start of NPU `lm_head_lo` (Q6P) and `45%` (`29,440` rows) at the start of CPU `lm_head_cpu` (Q6S), running both chips concurrently in `mtp_draft_argmax` and `mtp_draft_top48` (`draft -19%`, 0 extra RAM/IOVA, 4/4 bit-exact vs `100% NPU`).
- **Hexagon v75 User DMA Probe (`Q4_OP_DMA_PROBE` in `test_v75_verify`)**: Verified `.bss` 64B-aligned descriptors achieve **`47.06 GB/s`** DDR→VTCM (`93.4 µs` for 4.5 MiB, `dm_st=0x0, mis=0`, zero first-access corruption), while confirming streaming DMA in decode kernels is net slower (`-0.7%`) because `l2fetch` already saturates HVX ALU and `srcbypass=1` contends with concurrent CPU GEMMs (reverted per A/B discipline).

| Workload (Physical VENTUNO Q, Dual-BF16, `T1=1225–1226`, `T2=4096`, `--prewarm`, `--mtp 2`) | Baseline (`dac4d85`) | **Current Production** | Gain |
| --- | ---: | ---: | ---: |
| Fast `json` / `c` / `en` / `zh` (`k=4+Eq.4`, `rb=0`, 2-rep mean) | `14.84 / 13.88 / 13.04 / 11.79` | **`17.08 / 16.24 / 13.95 / 14.28 tok/s`** *(peaks 17.17 / 16.54)* | **`+15.1% / +17.0% / +7.0% / +21.1%`** |
| **Fast 4-Task Mean (`rb=0`)** | **`13.39 tok/s`** | **`15.39 tok/s`** | **`+2.00 tok/s (+14.9%)`** |
| **Turbo Low-IO (`--router-bias 0.15`) JSON / ZH** | `14.79–15.14 / 13.58` | **`18.27 / 15.57 tok/s`** (`55 / 64 ms/tok`) | **`+20.7% / +14.7%`** |
| **Stock Full `k=8` (`rb=0`) EN / ZH** | `10.07 / 10.59` | **`12.17 / 11.20 tok/s`** | **`+20.9% / +5.8%`** |
| **16K Needle (`pos=8192`, QSA active)** | `51.72` pref / `8.03` dec | **`53.75` pref / `9.77 tok/s` dec** (`849271.`, `logit 23.51`) | **`+21.7%` decode** |

#### Prefill Breakthrough: Split Rebalancing, 4-Head `FA_SDOT` & Generalized Pure-HVX-Packed HMX (`36.25 → 51.75 tok/s`)

Building on the SDOT baseline (`36.25 tok/s` 2K `k=4+Eq.4`, `30.45 tok/s` 2K `k=8`), three progressive prefill stages were implemented and verified on physical VENTUNO Q (`test_v75_verify` `failures=0`, `Q4_PREFILL_HMX=check` `0` bit mismatches across `1,635,674,112` FP32 outputs):
1. **VENTUNO Q Split Rebalancing & Warm-Chunk Tier-1 Shedding (`src/qwen4_batch.h`)**: Replaced frozen Oryon/v79 ratios (`hc_inj=50`, `faq_c1=32`, `sh=55`, legacy 20% expert-count MoE split that sent `78.4%` of tokens to NPU) with calibrated v75 defaults (`hc_inj=42`, `faq_c1=0`, `sh=46`, deterministic token-balanced `moe_npu_pct=53`, plus warm-chunk `t1_jobs` shedding to CPU so Chunk 2+ / `--prewarm` never starve CPU), and removed dead `x_sub` `memcpy` under `Q4_HAS_ARM_DOT`.
2. **Cortex-A78C 4-Head × 2-Key `DOTPROD` FlashAttention (`fa_g64_accum_pair_tile_sdot`)**: Packs 8 heads into 2 interleaved 4-head quads via `vtrn1/2q_u32+u64` and evaluates key pairs `(t0, t1)` with 8 independent `vdotq_laneq_s32` accumulators (`0` `vaddvq_s32` reductions, `2×` fewer Q loads & `acc[32KB]` passes, wired into both dense and sparse QSA paths). Cut `fa_attn` **`6.50 → 4.38 s` (`1.48×`)**.
3. **Pure-HVX `hmx_pack_x` + Generalized HMX (`src/qwen4_hmx.h`, `src/qwen4_skel.c`) + Pipelined Scheduling**:
   - Profiling revealed the original scalar table-lookup `hmx_pack_x` consumed **`4.82 ms`** per `K=2048 B=64` call (`>55%` of total HMX time!). Replacing it with lookup-free HVX-128B balanced-base-7 arithmetic (`q = round(x * 4681 / 32768)`, exact across all 256 `int8` values) + 5-stage `vshuff(-4/-64)` transpose slashed `2048×8192 B=64` from `8.73 ms` → **`4.29 ms` (`3.27×` vs HVX `14.01 ms`, ~250 GMAC/s)**, `2048×4096 B=64` to **`2.29 ms` (`2.87×`)**, `4096×2048 B=64` to **`3.27 ms` (`1.64×`)**, and `Q4_OP_MOE_Q4_MACRO B=64` (`gate+up` sharing one `X`-pack + `down`) to **`~1.30 ms` (`~2.0×`)**, widening the winning HMX threshold to **`B >= 20`**.
   - Added HMX-mode 3-wave LA (`la_qkv[0..63] + la_qkv[64..127] + la_z[0..31]`, exact `c=4.75s / d=4.75s` equilibrium), 2-wave FA (`fa_q[0..63] + fa_q[64..127]` fully hidden behind CPU `fa_k + fa_v + qsa_qk`), and halving tail Tier-1 `rpcmem` recovery (`256→128→64→32 MiB`) so default-on HMX allocates **`1,226` Tier-1 slots (`2,069 MB`)**.

| Stage (Physical VENTUNO Q, Dual-BF16, `T2=4096`) | 2K `k=4+Eq.4` | 2K `k=8` | 4K Needle (`849271.`) | Key Stage Timings (2K `k=4`) |
| --- | ---: | ---: | ---: | --- |
| Baseline (`bdbb049`, SDOT + HVX) | `56.49 s` (`36.25 tok/s`) | `67.26 s` (`30.45 tok/s`) | `~125 s` (`~32.8 tok/s`) | `hc 7.58 / la_p 14.62 / fa_a 6.50 / moe 15.36` |
| + Dir 1 (Split Rebalance + Dead-Copy Removal) | `52.02 s` (`39.37 tok/s`) | `59.97 s` (`34.15 tok/s`) | — | `hc 6.33 / fa_p 5.97 / moe 12.69` |
| + Dir 2 (4-Head × 2-Key `FA_SDOT`) | `49.78 s` (`41.14 tok/s`) | `57.87 s` (`35.39 tok/s`) | `108.45 s` (`37.77 tok/s`) | `fa_a 6.50 → 4.45 s` (`-2.05 s`) |
| **+ Dir 3 (Generalized Pure-HVX HMX + 3W/2W + Warm Shed, Default ON)** | **`39.58 s` (`51.75 tok/s`, `+42.8%`)** | **`45.22 s` (`45.29 tok/s`, `+48.7%`)** | **`83.25 s` (`49.20 tok/s`)** | **`la_p 7.94 / fa_p 4.80 / fa_a 4.38 / moe 10.26`** (`0` mismatches / `1.636B` values) |

To check the ARM kernels and I/O with the same toolchain as the engine, compile the following from the repository root inside the build container and run the resulting binary on the board with cores 0–7 available.

```bash
aarch64-linux-gnu-gcc -O3 -DQ4_LINUX_NPU -march=armv8.2-a+fp16+dotprod \
  tests/ventuno_kernels.c -lm -ldl -lpthread -o /out/ventuno_kernels
```

### 3.5 Direct One-Shot CLI Inference
```bash
# Fast everyday mode (k=4 + Eq. 4, default CPU affinity)
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
"$HOME/hexagon-qwen4/qwen4_ventuno" \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
  --top-k 4 --eq4 --mtp 2 --spec-p 2 --chat --gen 256 \
  --prompt "Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication."

# Full k=8 stock routing (~6.47 tok/s decode, ~25.5 tok/s 2K prefill)
# -> simply omit `--top-k 4 --eq4`

# Adaptive recurrent depth (40 -> 72 effective layers in 1.00x KV RAM, ~5.4–5.8 tok/s)
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
"$HOME/hexagon-qwen4/qwen4_ventuno" \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
  --top-k 4 --eq4 --loop "$QWEN4_PACKED_DIR/qwen4_loop.bin" --loop-mode auto \
  --mtp 2 --spec-p 2 --chat --gen 256 \
  --prompt "Write a concise C11 lock-free ring buffer (SPSC) using stdatomic.h."

# Multimodal Vision (Dual-Chip lossless Q8 ViT: 3.83 s on 448x256, ~7.8 tok/s decode;
# add `--vision qwen4_vision_q4.bin` for 277 MB Q4 HMX mode at 2.37-2.46 s, auto --vit-split 90)
ADSP_LIBRARY_PATH="$HOME/hexagon-qwen4;/usr/lib/rfsa/adsp;/dsp/cdsp" \
"$HOME/hexagon-qwen4/qwen4_ventuno" \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --npu --threads 4 --cache-mb 2100 --t2-mb 4096 \
  --top-k 4 --eq4 --mtp 2 --spec-p 2 --image-rgb /tmp/image_448x256.rgb --chat --gen 256 \
  --prompt "Describe this image in detail."
```

---

## 4. Long-Context Stability, `.kvswap` Stress & 17-Minute HMX Thermal Soak

Measured back-to-back on physical VENTUNO Q (`af2c3f8`, Dual-BF16, `--npu --threads 4 --cache-mb 2100 --t2-mb 4096 --prewarm --top-k 4 --eq4 --mtp 2`, default `--lm-split 55`):

| Workload | Context / Needle Pos | Prefill Speed | Decode Speed | Exact Recall | HMX Fallbacks |
| --- | --- | ---: | ---: | :---: | ---: |
| **4K Needle** | `4,096` tok (`pos=2,048`) | **`56.71 tok/s`** (`72.23 s`) | **`10.30 tok/s`** (`mtp=0`) | **`849271.`** (logit `20.94`) | `0` |
| **16K Needle (QSA active)** | `16,384` tok (`pos=8,192`) | **`53.75 tok/s`** (`304.83 s`) | **`9.77 tok/s`** *(was 8.03)* | **`849271.`** (logit `23.51`) | `0` (`68,992` calls) |
| **32K Needle + `.kvswap` stress** | `32,768` tok (`pos=16,384`, `--kvswap-test 128`) | **`48.44 tok/s`** (`676.49 s`) | **`6.28 tok/s`** | **`849271.`** (logit `23.16`) | `0` (`~138K` calls) |

- **17-Minute Continuous Thermal & Clock Telemetry (`1,024 s` uninterrupted HMX + A78C + NVMe load)**:
  - **Hexagon CDSP / HMX (`nsp-0-0-1/0-1-1-thermal`)**: `35.1°C` idle → stabilized at **`40.3–42.5°C`** (peak `42.5°C`).
  - **Cortex-A78C (`cpu-0-3-1-thermal`)**: `36.0°C` idle → stabilized at **`43.5–45.7°C`** (peak `45.7°C`).
  - **LPDDR5 (`ddrss-1-thermal`)**: `35.4°C` idle → stabilized at **`40.3–42.1°C`**.
  - **Zero Throttling**: A78C held **`2,112 MHz`** across all 34 samples; Chunk 1 (`16.51 s`) vs Chunk 16 at minute 16 (`16.53 s`) showed **`0.1%`** HMX time variance.
  - **RAM Headroom**: `MemAvailable` stayed at **`5,356–5,573 MB`** throughout the entire 32K + `.kvswap` run.

---

## 5. Standard OpenAI-Compatible API (`GET /v1/models`, `POST /v1/chat/completions`)

Implemented in [`src/qwen4_openai.h`](../src/qwen4_openai.h) and routed in [`src/qwen4_serve.h`](../src/qwen4_serve.h) alongside the legacy `/v1/chat` endpoint:

- **`GET /v1/models`**: Returns OpenAI model list (`id: "qwen4-35b-a3b"`).
- **`POST /v1/chat/completions`**:
  - Supports `stream: true|false`, `messages[]` (`system`/`developer`/`user`/`assistant`/`tool`, including `content` string or text-part array), `temperature`, `max_tokens` / `max_completion_tokens`, `enable_thinking` / `think`, and `Authorization` CORS headers.
  - **Automatic Prefix KV Cache Reuse**: Tracks exact committed token IDs in the live KV state (`g_srv.oai_ids[]`), skipping re-prefill on matching multi-turn prefixes and reporting `usage.prompt_tokens_details.cached_tokens`.
  - **Tool Calling (`tools[]` → `tool_calls`)**: Formats OpenAI function schemas into Qwen4's `<tools>` system block using true `Q4_TOK_TOOL_CALL_S/E` control tokens, parses both JSON and Qwen4 native XML `<function=...><parameter=...>` tool calls, emits OpenAI `tool_calls` (streaming `delta.tool_calls` and non-streaming `message.tool_calls`) with `finish_reason: "tool_calls"`, separates thinking into `reasoning_content`, and supports multi-turn `role: "tool"` responses.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain Hexagon HVX in 2 sentences."}],
    temperature=0.6,
)
print(resp.choices[0].message.content)
```
