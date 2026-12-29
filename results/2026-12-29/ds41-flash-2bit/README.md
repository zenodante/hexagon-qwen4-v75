# DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS + 110.6 GB Engram) on Arduino VENTUNO Q

- **Hardware**: Arduino VENTUNO Q (`Qualcomm QCS8275`: 2× Cortex-A78C @ 2.11 GHz + 2× Cortex-A78C @ 2.36 GHz + 4× Cortex-A55 @ 1.96 GHz, Hexagon v75 HVX/HMX NPU w/ 8 MiB VTCM, 16 GB LPDDR5 [~14 GiB usable], PCIe Gen4 NVMe SSD)
- **Model**: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`IQ2_XXS` 5 shards + shared `Engram-IQ4_NL.gguf`, 7 files = **249.40 GB**, 100% SHA-256 verified)
- **Runtime**: Bare-metal C99 engine [`ds41_ventuno.c`](../../../experiments/ds41-flash-2bit/src/ds41_ventuno.c) + Hexagon v75 skeleton [`qwen4_skel.c`](../../../experiments/ds41-flash-2bit/src/qwen4_skel.c) + dense packer [`ds41_pack_dense.c`](../../../experiments/ds41-flash-2bit/src/ds41_pack_dense.c) (zero `llama.cpp`, zero `liburing`, zero Python runtime deps; 100% unmodified GGUF shards on NVMe)
- **Branch**: `exp/v75-ds41-flash-2bit`

## 1. End-to-End Physical Board Benchmark (V4b Final — 37/40L Hexagon v75 NPU, 3.84 GiB IOVA, 1,000-slot / 8.05 GiB Expert Cache, Direct `io_uring`)

| Experiment | Mode / Prompt | Tokens | Prefill | Decode | Cache Hit | SSD Traffic | `io_wait` | `engram` | Log |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **V4b-1 (Exact)** | `k=6`, Engram ON, English Chat | 18 → 128 | `1.33 tok/s` | **`1.70 tok/s`** (`588.1 ms/tok`) | `59.2%` | `0.84 GB/tok` | `12.2 ms` | `4.0 ms` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V4b-4 (Exact)** | `k=6`, Engram ON, Chinese Chat | 19 → 96 | `1.38 tok/s` | **`1.76 tok/s`** (`568.8 ms/tok`) | `68.4%` | `0.65 GB/tok` | `3.8 ms` | `4.4 ms` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V4b-2 (LUMI)** | `k=5`, Engram ON, English Chat | 18 → 128 | `1.45 tok/s` | **`1.87 tok/s`** (`534.1 ms/tok`) | `61.2%` | `0.67 GB/tok` | `34.6 ms` | `4.0 ms` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V4b-3 (Eq.4)** | `k=4`, Engram ON, English Chat | 18 → 128 | `1.65 tok/s` | **`2.19 tok/s`** (`456.6 ms/tok`) | `62.4%` | `0.52 GB/tok` | `28.7 ms` | `4.0 ms` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V4b-5 (CED L20)** | `k=6`, Engram ON, 372-tok Summary | 372 → 48 | **`2.23 tok/s`** | `1.42 tok/s` (`704.7 ms/tok`) | `58.0%` | `0.87 GB/tok` | `46.6 ms` | `4.4 ms` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V4a-4 (No Engram)** | `k=6`, Engram OFF, English Chat | 18 → 96 | `1.26 tok/s` | `1.62 tok/s` (`617.1 ms/tok`) | `59.5%` | `0.83 GB/tok` | `3.3 ms` | `0.0 ms` | [ds41_v4a_ablations.log](ds41_v4a_ablations.log) |
| **V4a-6 (Thinking)** | `k=6`, Engram ON, `--think` Logic | 56 → 96 | `1.49 tok/s` | `1.58 tok/s` (`634.7 ms/tok`) | `66.5%` | `0.69 GB/tok` | `4.1 ms` | `4.4 ms` | [ds41_v4a_ablations.log](ds41_v4a_ablations.log) |

### Per-Stage Breakdown (V4b-1 Exact `k=6` English, `588.1 ms/tok`)
- `dense` (37L Hexagon v75 Q4_Tile32 + 3L CPU + async shared expert): **`75.2 ms/tok`**
- `attn` (4-core NEON 64-head CSA2 + SWA 128 + Lightning Indexer + De-RoPE): **`29.4 ms/tok`**
- `mhc` (Single-Pass 4-stream Sinkhorn 20 iters, NEON 4-row matvec): **`10.1 ms/tok`**
- `engram` (110.6 GB NVMe `IQ4_NL` 48×4 KiB async `io_uring` overlapped w/ L0 + 2× NPU `engram_kv`): **`4.0 ms/tok`**
- `router` (40L NEON BF16 `sqrtsoftplus` + `exp_probs_b`): **`6.9 ms/tok`**
- `moe_hit` + `miss_comp` (4×A78C fused 64-row load-balanced `gate+up+SiLU+NEON Q8_K` + `down`, 240 experts): **`391.7 ms/tok`** (`233.1 + 158.6`, **`1.63 ms/expert`**)
- `io_wait` (unhidden NVMe stall after direct `io_uring` overlap): **`12.2 ms/tok`** (**2.1%** of total time!)
- `head` (Hexagon v75 3-chunk `Q6_TILE32_DMA` `129,280 × 5,120`): **`12.8 ms/tok`** (`47.2 GB/s` peak in microbench)

## 2. Optimization Progression (`k=6`, Engram ON, FlashAttention Prompt)

| Version | Key Changes | Decode (`ms/tok`) | Speed (`tok/s`) | Speedup | Log |
|---|---|---:|---:|---:|---|
| **V1** | Initial end-to-end (32L NPU, 720 slots, 4T A55 `pread`, scalar attn/mhc/router) | `1318.4 ms` | `0.76 tok/s` | `1.00×` | [ds41_e2e_v2.log](ds41_e2e_v2.log) |
| **V2** | Main pinned CPU3 (2.36 GHz) + 4-core NEON attn/mhc/router + async Engram/shexp + 33L NPU | `704.9 ms` | `1.42 tok/s` | `1.87×` | [ds41_e2e_v2_opt.log](ds41_e2e_v2_opt.log) |
| **V3** | Exact per-layer stride cache (`1,000` slots / `8.05 GiB`) + 4T A55 | `687.2 ms` | `1.46 tok/s` | `1.92×` | [ds41_v3_profile.log](ds41_v3_profile.log) |
| **V3+uring** | Direct `io_uring` SQE submit (slashed `io_wait` `167.9 -> 14.2 ms/tok`) + Lookahead probe (`84.5%` 1st-miss precision) | `600.7 ms` | `1.66 tok/s` | `2.19×` | [ds41_v3_uring_probe.log](ds41_v3_uring_probe.log) |
| **V4a** | Best-Fit NPU packing (`37/40L` on Hexagon v75, `3.84 GiB IOVA`) + dedicated `ring_moe` + 9-block fused kernel | `628.9 ms` | `1.59 tok/s` | `2.10×` | [ds41_v4a_ablations.log](ds41_v4a_ablations.log) |
| **V4b** | 36-chunk (64-row) load-balanced fused `gate+up+SiLU+NEON Q8_K` (eliminated 33% 9-block tail stall) | **`588.1 ms`** | **`1.70 tok/s`** | **`2.24×`** | [ds41_v4b_final.log](ds41_v4b_final.log) |

## 3. Standalone Hardware Microbenchmark Highlights ([microbench_full.log](microbench_full.log))
- **Hexagon v75 `Q6_TILE32_DMA` `lm_head [129280×5120]`** (537.8 MB, 3 chunks): `11.41 ms` `B=1` / `11.46 ms` `B=3` (**`47.15 GB/s`** = 92.1% LPDDR5 peak, `max_rel=0.0000%`)
- **Hexagon v75 `Q4_TILE32_DMA` full DS4.1 dense layer** (91.13 MB): `2.14 ms` `B=1` (`42.66 GB/s`) / `2.49 ms` `B=3`
- **4×A78C ARMv8.2 `DOTPROD` on unmodified GGUF experts**: `IQ1_M` `1.920 ms`, `IQ2_XXS` `1.466 ms`, `IQ2_XS` `1.449 ms` (`B=1`, `cos=0.999995–6`); weighted DS4.1 avg `1.70 ms/exp` (`B=3` = `3.15 ms/exp`, 1.62× cheaper per token)
- **Hexagon v75 native `VGATHER+VRMPY` (`Q4_OP_DS41_IQ_GEMV`)**: `4.10–4.48 ms/exp` `B=1`, `4.69–5.07 ms/exp` `B=3` (`cos=0.999995–6`)
- **NVMe `O_DIRECT` (1.036 GB real expert slices)**: `4T A55 pread` `2.773 GB/s`, `io_uring QD=4` `2.343 GB/s`; `110.6 GB Engram IQ4_NL` 48×4 KiB random `io_uring QD=16`: `5.46 ms/tok` (hidden behind L0 in V2–V4b -> `4.0 ms/tok` net including 2× NPU `engram_kv` projections).
