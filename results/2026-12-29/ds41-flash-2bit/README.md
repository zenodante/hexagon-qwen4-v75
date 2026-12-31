# DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS + 110.6 GB Engram) on Arduino VENTUNO Q

- **Hardware**: Arduino VENTUNO Q (`Qualcomm QCS8275`: 2× Cortex-A78C @ 2.11 GHz + 2× Cortex-A78C @ 2.36 GHz + 4× Cortex-A55 @ 1.96 GHz w/ `asimddp`, Hexagon v75 HVX/HMX NPU w/ 8 MiB VTCM, 16 GB LPDDR5 [~14 GiB usable], PCIe Gen4 NVMe SSD)
- **Model**: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`IQ2_XXS` 5 shards + shared `Engram-IQ4_NL.gguf`, 7 files = **249.40 GB**, 100% SHA-256 verified)
- **Runtime**: Bare-metal C99 engine [`ds41_ventuno.c`](../../../src/ds41_ventuno.c) + Macro-Batch Prefill [`ds41_prefill_macro.h`](../../../src/ds41_prefill_macro.h) + Embedded OpenAI/SSE Server & English Web UI [`ds41_serve.h`](../../../src/ds41_serve.h) + English TUI Launcher [`ds41_launcher.py`](../../../scripts/ds41_launcher.py) (`./ds41-serve`) + NEON `DOTPROD` quant kernels [`ds41_quants.h`](../../../src/ds41_quants.h) + `io_uring` wrapper [`ds41_iouring.h`](../../../src/ds41_iouring.h) + Hexagon v75 skeleton [`qwen4_skel.c`](../../../src/qwen4_skel.c) / [`qwen4_hmx_fp16.h`](../../../src/qwen4_hmx_fp16.h) / [`qwen4_hmx_dn_fa.h`](../../../src/qwen4_hmx_dn_fa.h) + dense packer [`ds41_pack_dense.c`](../../../src/ds41_pack_dense.c) (zero `llama.cpp`, zero `liburing`, zero Python runtime deps for inference; 100% unmodified GGUF shards on NVMe)
- **Branch**: `exp/v75-ds41-flash-2bit`
- **Reports**: [**V14 实测验收报告 (`V14_EXECUTION_REPORT_ZH.md`)**](V14_EXECUTION_REPORT_ZH.md) · [V14 优化方案 (`V14_OPTIMIZATION_PLAN_ZH.md`)](V14_OPTIMIZATION_PLAN_ZH.md) · [V13 复盘建议 (`V13_REVIEW_V14_ZH.md`)](V13_REVIEW_V14_ZH.md) · [V13 阶段报告 (`V13_EXECUTION_REPORT_ZH.md`)](V13_EXECUTION_REPORT_ZH.md) · [V12 阶段报告 (`V12_EXECUTION_REPORT_ZH.md`)](V12_EXECUTION_REPORT_ZH.md)

---

## 0. V14 Latest Results & Quick Start (`./ds41-serve`)

### Quick Start on VENTUNO Q
```bash
# Interactive English TUI mode menu (0 CJK: Fast V14 / Standard / Turbo V14)
./ds41-serve --menu

# Direct CLI presets
./ds41-serve --preset fast          # Fast V14 (Recommended): V14 bit-exact overlap stack (1|1|1|1|2) + A55 PartGU + GGUF BPE + Suffix Macro (3.11 tok/s, FAST 3.16)
./ds41-serve --preset standard      # Standard (k=6 lossless): full 6-expert routing (~2.00-2.12 tok/s)
./ds41-serve --preset turbo-k3      # Turbo V14 (Fixed k=3): V14 overlap stack + fixed k=3 (~3.3+ tok/s)
```
- **V14 Exact 4×4 Latin-Square Thermal Steady-State Core Acceptance (64 Core + 4 Std Runs, 255 Steps/Run, NVMe `77.5–77.8 °C`, `PosAvg=2.500`)**:
  Reproducible via `python3 scripts/audit_v14_decode.py` ([v14_board_data/env_telemetry.csv](v14_board_data/env_telemetry.csv), [V14_EXECUTION_REPORT_ZH.md](V14_EXECUTION_REPORT_ZH.md)):
  - **Baseline `A` (`0|0|0|0|0`, V13 same-binary)**: `330.16 ms/tok (3.029 tok/s)`, `FAST 3.044 / SLOW 2.985`, `P95=379.2 ms`, `9/16 >= 3.0`
  - **Mode `B` (`1|1|0|0|0`, `ob_mhc + early_io`)**: `327.76 ms/tok (3.051 tok/s)`, `FAST 3.096 / SLOW 3.007`, `P95=373.3 ms`, `14/16 >= 3.0`
  - **Mode `C` (`1|1|1|1|0`, `+ffn_mhc +eng_ov`)**: `326.59 ms/tok (3.062 tok/s)` (clean ex-preemption `322.27 ms = 3.103 tok/s`), `engram=0.41 ms (-3.69 ms)`
  - **Mode `D` (`1|1|1|1|2`, V14 Full Stack)**: **`321.68 ms/tok (3.109 tok/s)`** (**`15/16` paired win vs A, `-8.48 ms` raw; `-11.94 ms` FAST `3.157 tok/s` / `-8.34 ms` SLOW `3.062 tok/s`**), **4/4 tasks ≥ 3.0 tok/s** (`zh_qa 3.225`, `code_gen 3.130`, `en_qa 3.075`, `num_summary 3.013`), `P95=366.3 ms (-12.9 ms)`, `io_wait=31.29 ms (-6.75 ms)`.
- **V14 Verification & Gate Summary**:
  - **100% Bit-Exact Parity**: All 9 feature combinations + `--inject-short-read 3` + `--force-zero-hit` + `--lookahead 1` match `A_base` 64-bit FNV-1a (`H`, 129,280 logits, routes, `ssd_bytes`); permanent short-read cleanly aborts `rc=2`; B=2 rollback Cases A–D PASS.
  - **Startup Tier Predictor (`[NPU-DIAG:TIER]`)**: **`64/64 (100.0%)`** accuracy vs measured `head_dsp >= 11.8 ms`; `skel_id=0xd4d51a33`, `abi=0x56313401`.
  - **24-Doc Expanded Holdout NLL ([v14_board_data/nll_summary_v14.txt](v14_board_data/nll_summary_v14.txt))**: V14 `D` vs `k=6` = **`+0.95%` (DocBoot 95% CI `[-1.02%, +2.97%]`, Top-1 `60.5% → 60.8%`)**, V13 12-doc subset `+0.83%`, within `fast` repeat noise (`-1.00%`).
  - **31.4-Min Persistent Server Endurance ([v14_board_data/endurance.csv](v14_board_data/endurance.csv))**: 25 continuous multi-turn requests (`SLOW` tier, NVMe `76–80 °C`), **`3.041 tok/s` mean**, 0 errors, PeakRSS flat `9475 → 9514 MiB`.
  - **Hardware Gate Verdicts**: `split_3x1mat` head rejected (`+0.42–0.48 ms` slower); Suffix LRFU `slm=0 (keep)` + `qd=4` optimal; Fast dynamic-`k` `B=2` ideal verifier `644–651 ms/round` (`14.2%` overlap) fails `400/340 ms` gate → external drafter NO-GO.

---

## 0a. V13 Historical Results (Reference)
- **Embedded HTTP/SSE Server (`http://127.0.0.1:8765`, V13 verified in [runs/v13-server/server_test.log](runs/v13-server/server_test.log))**:
  - 100% English Web Chat UI (`GET /`, `CJK_chars=0`) & English TUI (`ds41_launcher.py`, `CJK_chars=0`).
  - Honest `/v1/status` separation: `routing_deterministic: true` vs `full_output_reproducible: false`, `tokenizer: "gguf_bpe"`, `a55_part_gu: 9`, `a55_part_gu_mode: 2`, `suffix_macro_prefill: true`, `incr_prefill_max: 16`.
  - **Persistent Server V13 Fast Decode**: **`3.08 tok/s` mean** across 256-tok turns (`T1=3.11`, `T3=3.00`, `T5=3.14 tok/s`; `T2` short delta `3.03 tok/s`; **4/4 Fast turns >= 3.00 tok/s**).
  - **Multi-Turn Suffix Macro-Prefill (`start_pos > 0`)**: 13/13 exact parity across 128-SWA & even/odd CSA2 boundaries, speeding up multi-turn `delta >= 32` by **1.28–3.13×** vs `incr_B4` and **1.11–12.16×** vs `full_macro` (live server Turn 3 `delta=133`: `TTFT = 19.99 s` vs `45.11 s` full recompute; Turn 2 `delta=9`: `exact_prefix_incr`, `TTFT = 4.00 s`; Turn 4 `Fast → Standard`: `mode_mismatch` safe invalidation).
- **GGUF Official 127,741-Merge BPE Rescue ([runs/v13-sec4/tok/](runs/v13-sec4/tok/))**: Completely cured V12's shared greedy-tokenizer typos (`lru_eict`, `48 TOP SDRAM`, `LPDPR5X`, `intervalIs`), raising raw Python execution to **`6/6 = 100% PASS`** and `num_summary` specs/units to **`19/19 = 100% exact`** on both Fast and Standard `k=6` (`--tok-legacy` rollback preserved).

### V13 Order-Balanced 3-Rep Thermal Steady-State Core Acceptance (CLI, 48 Core + 4 Std Runs, 255 Steps/Run)
Reproducible via `python3 scripts/audit_v13_results.py --sec4-dir results/2026-12-29/ds41-flash-2bit/runs/v13-sec4 --accept-dir results/2026-12-29/ds41-flash-2bit/runs/v13-accept` ([runs/v13-accept/](runs/v13-accept/), SoC `42.2–44.4 °C`, NVMe `73.8–78.8 °C`):

| Mode | Runs | Decode (tok/s) | ms/tok | `Dense+Head` | `MoeHit` | `IO_W` | `HetW` | `P50 / P95` med | Per-Task (tok/s: `en / zh / num / code`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v12_fast` (V12 baseline) | 12 | `2.930` | `341.27` | `80.81` | `135.59` | `30.99` | `0.18` | `336.9 / 381.4` | `2.942 / 3.008 / 2.858 / 2.916` |
| `v13_pwr` (SDK DCVS_v3 + head-spin only) | 12 | `2.912` | `343.38` | `81.43` | `135.12` | `31.82` | `0.15` | `338.6 / 383.3` | `2.901 / 3.000 / 2.836 / 2.915` |
| **`v13_partgu` (A55 PartGU 9/9 m2 only)** | **12** | **`3.054`** | **`327.42`** | `81.33` | **`115.87`** | `33.63` | `1.30` | **`323.7 / 374.2`** | **`3.059 / 3.137 / 3.015 / 3.008` (4/4 >= 3.0)** |
| `v13_fast` (raw 12 runs incl. `apt-daily`*) | 12 | `2.962` | `337.65` | `82.33` | `117.22` | `34.72` | `4.88` | `324.1 / 368.2` | `2.693* / 3.116 / 3.050 / 3.026` |
| **`v13_fast` (clean 11 runs, ex `apt-daily`)** | **11** | **`3.045`** | **`328.35`** | `81.06` | **`115.54`** | `34.48` | `1.66` | **`323.5 / 368.2`** | `2.968 / 3.116 / 3.050 / 3.026` (**FAST `3.068` / SLOW `3.019`**) |
| `std_k6` (V13 exact `k=6` ref) | 4 | **`2.049`** | `488.05` | `78.55` | `207.0` | `66.1` | `0.6` | `485.0 / 561.2` | `2.08 / 2.11 / 2.00 / 2.01` |

- `*` Forensic `journalctl` proof: `apt-daily.service` fired during `en_qa__v13_fast-1` (`17:56:00–17:56:39`, `31.841 s` CPU time), causing its single `439.9 ms/tok` spike. Matched by NPU bus tier, **`v13_fast` exceeds 3.0 tok/s in BOTH FAST (`3.068 tok/s`, `P95=368.2 ms`) and SLOW (`3.019 tok/s`) tiers**, whereas `v12_fast` misses 3.0 tok/s in BOTH (`2.962 / 2.868 tok/s`).
- **12-Doc Multi-Domain Holdout NLL (372 decode tokens, [nll_summary_v13.txt](runs/v13-sec4/holdout/nll_summary_v13.txt))**: `V13 Fast vs k=6` = **`+1.78%` (DocBoot 95% CI `[-2.35%, +5.81%]`)**, `V11 vs k=6` = `+0.22% [-3.58%, +3.99%]` (statistically overlapping CIs; code Top-1 `91.4% → 91.4%`).
- **Hardware Gate Verdicts**:
  - `IQ1_M` 12-bit 32 KiB Folded LUT: **REJECTED** (`-1.63%` 4T L0 cold ring; `+0.00% / +0.44%` mixed-qtype < 4% gate, [p1_iq1m_v13.log](runs/v13-probe/p1_iq1m_v13.log)).
  - `5 tok/s` RAM-Resident Single-Token Gate: **NO-GO PROVED** (`4×A78C+A55 PartGU 9/9` @ 0 SSD I/O = `268.3 ms = 3.73 tok/s`; `+HVX` = `302.7–336.7 ms` slower than CPU alone, [p2b_ram_5tps_v2.log](runs/v13-probe/p2b_ram_5tps_v2.log)).

---

## 0b. V12 Historical Acceptance Reference (CLI, 40 Runs = 2,040 Steps/Mode, Unified Accounting)
Reproducible via `python3 scripts/audit_v12_decode.py --runs results/2026-12-29/ds41-flash-2bit/runs/v12-accept` ([v12_core_audit.csv](runs/v12-accept/v12_core_audit.csv)). Every mode has exact mean order position `3.0` across `en_qa`, `zh_qa`, `num_summary`, `code_gen` (cyclic shift + reverse):

| Category | Mode | Prefill s (Δ vs V8d) | Decode tok/s | Total ms/tok | P95 med ms | Experts ms | I/O Wait ms | Het Wait ms | Rest ms | SSD GB/tok | Avg k | Request s (Δ vs V8d) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact `k=6` Frozen Baseline | `base_k6` (V8d) | 24.07 (ref) | 1.888 | 529.60 | — | 294.23 | 106.40 | 0.39 | 128.59 | 0.778 | 6.00 | 159.11 (ref) |
| Exact `k=6` Standard Lossless | `v10_k6` (V12 Std) | 23.54 (**-0.53 s**) | **2.045** | 489.08 | 580.5 | 291.44 | 69.15 | 0.69 | 127.80 | 0.692 | 6.00 | 148.25 (**-10.86 s**, 7/8) |
| V11 Global Dynamic | `v11_dyn070` | 21.62 (**-2.45 s**) | 2.689 | 371.88 | 414.4 | 185.69 | 46.94 | 12.59 | 126.66 | 0.381 | 3.84 | 116.44 (-42.67 s, 8/8) |
| **V12 Strictly Deterministic** | **`v12_det`** | **19.67 (-4.39 s)** | **2.889** | **346.09** | **383.1** | **184.89** | **32.55** | **0.04** | **128.61** | **0.327** | **3.42** | **107.93 (-51.19 s, 8/8)** |
| **V12 Cache-Aware (Non-Det)** | **`v12_cold4`** | 22.29 (-1.77 s) | **2.914** | **343.15** | **383.8** | **182.39** | **31.53** | **0.03** | **129.21** | **0.305** | **3.37** | 109.80 (-49.32 s, 8/8) |

- **Independent 4-Domain Holdout (600 decode tokens, zero tuning overlap, [runs/v12-holdout/](runs/v12-holdout/))**:
  - `v12_det` (strictly deterministic): **`2.958 tok/s`**, `0.290 GB/tok`, **ΔNLL `+0.90% [-2.59%, +4.18%]`**, Top-1 **`56.5%`** (beats V11 `dyn070`: `2.775 tok/s`, ΔNLL `+2.06%`, Top-1 `55.7%`, and beats `k=6` Top-1 `56.0%`).
  - `v12_cold4` (cache-aware, non-deterministic): **`3.073 tok/s`**, `0.270 GB/tok`, **ΔNLL `+1.28% [-2.25%, +4.54%]`**, Top-1 **`56.3%`**.
  - `v12_det30` (aggressive deterministic): **`3.067 tok/s`**, `0.278 GB/tok`, ΔNLL `+2.78% [-0.13%, +5.59%]`.
- **Persistent Server Steady-State Benchmark (54-tok prompt, 128-tok output, balanced 2-rep, [runs/v12-server/](runs/v12-server/))**:
  - `standard`: **`2.077 tok/s`** (`0.693 GB/tok`) · `fast-v11`: `2.687 tok/s` (`0.395 GB/tok`) · **`fast` (V12-det)**: **`2.853 tok/s`** (`0.359 GB/tok`) · **`fast-cold4`**: **`2.918 tok/s`** (`0.333 GB/tok`).
- **Real Short-Output Crossover (`en_qa`, `n = 32 / 48 / 64`, [v12_short_audit.csv](runs/v12-accept/v12_short_audit.csv))**: `v12_det` already beats V8d at `n = 32` (`27.71 s` vs `34.16 s`, **`-6.45 s`**), `n = 48` (`-12.87 s`), and `n = 64` (`-14.96 s`); 2K synthetic prefill has zero regression (`84.34 s → 84.07 s`).
- **5 tok/s Physical Bottleneck Probe ([microbench_bw_clean.log](runs/v12-quick-verify/microbench_bw_clean.log))**: Pure 4×A78C LPDDR5 streaming read = **`25.73 GB/s`** (`0.335 ms` floor per 8.62 MB expert), whereas cold 16-expert ring `IQ2_XXS` / `IQ1_M` runs at `6.62 / 5.25 GB/s` (**20–26% DRAM utilization**, `3.71–3.74×` 4-core scaling) — decisively **IQ bit-unpack / LUT compute-bound**, not LPDDR5 bandwidth-bound.

---

## 1. V8d Physical Board Benchmark — Qwen4-Inspired Layer-by-Layer Macro-Batch Prefill + Direct FP16 HMX (`Q4_TILE32` Dense + `IQ1_M/IQ2_XXS/IQ2_XS` Macro-MoE + `Q4_OP_DS41_HMX_MQA` 64-Head FlashAttention)

| Benchmark | Mode / Prompt | Tokens | Prefill (V8d) | vs V7c / V8-P1 | Prefill SSD | Prefill `attn` | Prefill `cold` (`NPU_exp`) | Decode (V8d) | Decode `attn` | Log |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Short EN (`k=6`)** | Exact `k=6`, Engram ON | 18 → 32 | **`5.74 s`** (`3.13 tok/s`) | **1.92×** vs V7c `11.03 s` | `18.82 GB` | `37.1 ms` | `3.55 s` (`108`) | **`2.11–2.20 tok/s`** | `15.5 ms` | [ds41_v8d_bench.log](ds41_v8d_bench.log) |
| **439-tok Summary (`k=6`)** | Exact `k=6`, CED L20, Engram ON | 439 → 96 | **`28.50 s` (`15.40 tok/s`)** | **4.81×** vs V7c `3.20` / **2.37×** vs V8-P1 `6.49` | **`60.56 GB`** (V7c: `229.7 GB`) | **`0.98 s`** (was `6.57 s`) | **`16.18 s`** (`1,548`, was `46.88 s`) | **`1.89 tok/s`** (V7c: `1.79`) | **`22.9 ms`** (was `54.4 ms`) | [ds41_v8d_bench.log](ds41_v8d_bench.log) |
| **1,024-tok Bench (`k=6`)** | Exact `k=6`, CED L20, Engram ON | 1024 → 32 | **`47.13 s` (`21.73 tok/s`)** | **2.88×** vs V8-P1 `7.55` | **`60.13 GB`** | **`2.93 s`** (was `19.59 s`) | **`26.36 s`** (`1,566`, was `94.90 s`) | **`2.14 tok/s`** | **`29.1 ms`** (was `95.1 ms`) | [ds41_v8d_bench.log](ds41_v8d_bench.log) |
| **2,048-tok Bench (`k=6`)** | Exact `k=6`, CED L20, Engram ON | 2048 → 32 | **`84.28 s` (`24.30 tok/s`)** | **3.12×** vs V8-P1 `7.78` (~**7.6×** vs V7c) | **`63.61 GB`** | **`8.63 s`** (was `48.04 s`) | **`45.48 s`** (`1,641`, was `181.93 s`) | **`2.04–2.07 tok/s`** | **`34.1 ms`** (was `74.1 ms`) | [ds41_v8d_bench.log](ds41_v8d_bench.log) |
| **439-tok Fast (`k=4`)** | Eq.4 `k=4`, CED L20, Engram ON | 439 → 48 | **`23.32 s` (`18.83 tok/s`)** | **5.88×** vs V7c `k=6` | **`46.97 GB`** | **`0.98 s`** | **`11.50 s`** (`1,167`) | **`2.52 tok/s`** (`396.2 ms`) | **`23.2 ms`** | [ds41_v8d_bench.log](ds41_v8d_bench.log) |
| **2,048-tok Fast (`k=4`)** | Eq.4 `k=4`, CED L20, Engram ON | 2048 → 32 | **`68.91 s` (`29.72 tok/s`)** | **3.82×** vs V8-P1 `k=6` | **`51.42 GB`** | **`8.57 s`** | **`31.17 s`** (`1,268`) | **`2.56 tok/s`** (`390.1 ms`) | **`34.3 ms`** | [ds41_v8d_bench.log](ds41_v8d_bench.log) |

### V8 Prefill Progression (Exact `k=6`, Engram ON, CED L20)

| Version | Key Prefill Innovations | 439-tok | 1,024-tok | 2,048-tok | 2K Breakdown (`dense` / `attn` / `cold` / `io_wait` / `npu_cp`) | Log |
|---|---|---:|---:|---:|---|---|
| **V7c** | Batched `B=4` Prefill + CED L20 + HVX Dense + FP32 8-Head MQA | `137.2 s` (`3.20 tok/s`, `229.7 GB` SSD) | — | — | SSD-bound (~`523 MB/tok`) | [ds41_v7c_bench.log](ds41_v7c_bench.log) |
| **V8 Phase 1** | Layer-by-Layer Macro-Batch (`M<=2048`) + Direct FP16 HMX Dense (`w_tile32=1`, `B=64/128`) + Offset-Sorted `O_DIRECT` `QD=4` + `B=8` NEON `DOTPROD` + Zero-Copy Top-26 LRU Prewarm | `67.63 s` (`6.49 tok/s`, `58.1 GB` SSD) | `135.64 s` (`7.55 tok/s`) | `263.35 s` (`7.78 tok/s`) | `10.39 s` / `48.04 s` / `181.93 s` / `0.56 s` / `—` | [ds41_v8_p1_bench.log](ds41_v8_p1_bench.log) |
| **V8c** | Native GGUF `IQ1_M/IQ2_XXS/IQ2_XS` Direct FP16 HMX MoE (`w_bits=1..3` + `Q4_DQ_BUF_INVAL_RECIP`) + Dedicated Async HMX Driver Thread (A55 Core 7, 3-deep queue, private `delta_npu_m`) + `QD=6` 12-slot Cold Pool + ARMv8.2 16-wide FP16 MQA + `[INIT]` Parallel 8.38 GiB Cache Pre-Fault + Exact Single-Pass mHC `pre_prev` | `32.81 s` (`13.38 tok/s`) | `57.43 s` (`17.83 tok/s`) | `105.24 s` (`19.46 tok/s`) | `10.26 s` / `26.80 s` / `47.69 s` / `0.66 s` / `6.28 s` | [ds41_v8c_bench.log](ds41_v8c_bench.log) |
| **V8d** | **`Q4_OP_DS41_HMX_MQA`** (Direct FP16 HMX 64-Head MQA FlashAttention, `T=1..16`, `HD=512`, `K==V`, exact `attn_sinks` + 1-bit KV mask for BOTH Prefill & Long-Ctx Decode) + **20 MiB Double-Buffered `exp_buf`** (hides 94% of `npu_cp` behind `GU` HMX!) | **`28.50 s` (`15.40 tok/s`)** (`k=4`: `18.83`) | **`47.13 s` (`21.73 tok/s`)** | **`84.28 s` (`24.30 tok/s`)** (`k=4`: **`29.72`**) | **`10.22 s` / `8.63 s` / `45.48 s` / `0.32 s` / `0.40 s`** (`npu_wait=0.46 s`, `a55_wait=0.00 s`) | [ds41_v8d_bench.log](ds41_v8d_bench.log) |

## 2. V7 / V7b / V7c Baseline Decode Benchmark (3-Way Heterogeneous `4×A78C + 4×A55 + Hexagon v75`, 1,040-Slot / 8.38 GiB Expert Cache, Batched `B=4` Prefill + 8-Head MQA FlashAttention)

| Benchmark | Mode / Prompt | Tokens | Prefill (`B=4`) | Best Decode (`V7/V7b/V7c`) | vs V4b | Cache Hit | SSD Traffic | `attn` | Log |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Exact `k=6` EN** | Pure `B=1`, Engram ON, English Chat | 18 → 128 | `1.66 tok/s` | **`2.11 tok/s`** (`473.9 ms/tok`, V7b) | **+24.1%** | `60.1%` | `0.82 GB/tok` | `22.6 ms` | [ds41_v7b_bench.log](ds41_v7b_bench.log) |
| **Exact `k=6` ZH** | Pure `B=1`, Engram ON, Chinese Chat | 21 → 96 | `1.81 tok/s` | **`2.21 tok/s`** (`452.6 ms/tok`, V7) | **+25.6%** | `68.1%` | `0.66 GB/tok` | `21.2–30.6 ms` | [ds41_v7_bench.log](ds41_v7_bench.log) |
| **LUMI `k=5` EN** | Pure `B=1`, Engram ON, English Chat | 18 → 128 | `1.80 tok/s` | **`2.33 tok/s`** (`428.8 ms/tok`, V7) | **+24.6%** | `62.2%` | `0.65 GB/tok` | `22.7–36.4 ms` | [ds41_v7_bench.log](ds41_v7_bench.log) |
| **Eq.4 `k=4` EN** | Pure `B=1`, Engram ON, English Chat | 18 → 128 | `2.04 tok/s` | **`2.56 tok/s`** (`390.1 ms/tok`, V7c) | **+16.9%** | `63.2%` | `0.51 GB/tok` | `23.0 ms` | [ds41_v7c_bench.log](ds41_v7c_bench.log) |
| **Long Context CED L20** | Exact `k=6`, Engram ON, 439-tok Summary (`--no-spec`) | 439 → 96 | **`3.20–3.30 tok/s`** | **`1.79 tok/s`** (`557.4 ms/tok`, V7c) | **+26.1% dec / +48% pf** | `57.8%` | `0.87 GB/tok` | **`54.4 ms`** (was `130.5`) | [ds41_v7c_bench.log](ds41_v7c_bench.log) |
| **Code Refactoring** | Exact `k=6`, Engram ON, 305-tok C Refactor (`--no-spec`) | 305 → 128 | `2.79–3.05 tok/s` | **`1.79 tok/s`** (`557.8 ms/tok`, V7c) | — | `58.4%` | `0.87 GB/tok` | **`45.3 ms`** (was `138.3`) | [ds41_v7c_bench.log](ds41_v7c_bench.log) |
| **Long Context `--spec`** | Exact `k=6`, Lossless Prompt-Lookup (`accepted=78.9%`, `1.90 tok/step`) | 439 → 96 | **`3.30 tok/s`** | `1.59 tok/s` (V7) / `1.47 tok/s` (V7c) | — | `55.9%` | `0.91 GB/tok` | `57.9 ms` (V7c) | [ds41_v7_bench.log](ds41_v7_bench.log) |
| **Code Refactor `--spec`** | Exact `k=6`, Lossless Prompt-Lookup (`accepted=65.5%`, `2.49 tok/step`) | 305 → 128 | `3.05 tok/s` | `1.51 tok/s` (V7) / `1.42 tok/s` (V7c) | — | `57.4%` | `1.01 GB/tok` | `56.8 ms` (V7c) | [ds41_v7c_bench.log](ds41_v7c_bench.log) |

### Per-Stage Breakdown Comparison (Exact `k=6`, Engram ON)
- **Short Context English (`18→128`, V7b-1, `473.9 ms/tok` = `2.11 tok/s`, vs V4b-1 `588.1 ms/tok`)**:
  - `dense` (37/40L Hexagon v75 Q4_Tile32 + 3L CPU + async `attn_q_b`/`wo_a`/`shexp`): **`65.5 ms/tok`** (V4b: `75.2 ms`)
  - `attn` (8-head L1D-tiled Online-Softmax MQA FlashAttention): **`22.6 ms/tok`** (V7: `36.1 ms`, `-37.4%`)
  - `mhc` (`10.0 ms`), `engram` (`4.0 ms`), `router` (`7.0 ms`), `head` (`12.0 ms`)
  - `io_sub` (overlapped on CPU 3 with `hit[0]` on CPUs `0..2`): **`3.4 ms/tok`** (V4b: `43.6 ms` hidden inside `misc/io_sub`, **`-40 ms/tok`!**)
  - `moe_hit` + `miss_comp` (`4×A78C` register-only `IQ1_M`/integer-reduced `IQ2_XXS` 2-row NEON + `4×A55` asymmetric `35.9 exp/tok` w/ `het_wait=0.7 ms`): **`295.5 ms/tok`** (`167.6 + 127.9`, vs V4b `391.7 ms`, **`-96.2 ms/tok`!**)
  - `io_wait`: `52.6 ms/tok`
- **Long Context 439-tok Summarization (`439→96`, V7c-5, `557.4 ms/tok` = `1.79 tok/s`, vs V7-6 `633.5 ms/tok`)**:
  - `dense + attn`: dropped from **`185.3 ms/tok`** (`54.8 + 130.5`) to **`110.5 ms/tok`** (`56.1 + 54.4`, **`-74.8 ms/tok`!**) via 8-head MQA FlashAttention (`2.40×` faster attention!) + 4-group async `wo_a[0..3]` overlap on Hexagon v75 driven by idle CPU 4!
  - `Prefill (439 tok, B=4 + CED L20)`: **`3.20–3.30 tok/s`** (`133–137 s`, **+43%–48%** over V4b's `2.23 tok/s`) with 100% bit-exact parity (`ds41_v7_parity.log`).

## 3. Full Decode Optimization Progression (`k=6`, Engram ON, FlashAttention Prompt)

| Version | Key Changes | Decode (`ms/tok`) | Speed (`tok/s`) | Speedup | Log |
|---|---|---:|---:|---:|---|
| **V1** | Initial end-to-end (32L NPU, 720 slots, 4T A55 `pread`, scalar attn/mhc/router) | `1318.4 ms` | `0.76 tok/s` | `1.00×` | [ds41_e2e_v2.log](ds41_e2e_v2.log) |
| **V2** | Main pinned CPU3 (2.36 GHz) + 4-core NEON attn/mhc/router + async Engram/shexp + 33L NPU | `704.9 ms` | `1.42 tok/s` | `1.87×` | [ds41_e2e_v2_opt.log](ds41_e2e_v2_opt.log) |
| **V3** | Exact per-layer stride cache (`1,000` slots / `8.05 GiB`) + 4T A55 | `687.2 ms` | `1.46 tok/s` | `1.92×` | [ds41_v3_profile.log](ds41_v3_profile.log) |
| **V3+uring** | Direct `io_uring` SQE submit (slashed `io_wait` `167.9 -> 14.2 ms/tok`) + Lookahead probe (`84.5%` 1st-miss precision) | `600.7 ms` | `1.66 tok/s` | `2.19×` | [ds41_v3_uring_probe.log](ds41_v3_uring_probe.log) |
| **V4a** | Best-Fit NPU packing (`37/40L` on Hexagon v75, `3.84 GiB IOVA`) + dedicated `ring_moe` + 9-block fused kernel | `628.9 ms` | `1.59 tok/s` | `2.10×` | [ds41_v4a_ablations.log](ds41_v4a_ablations.log) |
| **V4b** | 36-chunk (64-row) load-balanced fused `gate+up+SiLU+NEON Q8_K` (eliminated 33% 9-block tail stall) | `588.1 ms` | `1.70 tok/s` | `2.24×` | [ds41_v4b_final.log](ds41_v4b_final.log) |
| **V5** | Register-only `IQ1_M` (`-29.1%`), integer-reduced `IQ2_XXS` (`-13.8%`), 2-row `_b1_2r` kernels, overlapped `io_uring_submit` (`43.6 -> 3.2 ms`), `1,040`-slot cache (`8.38 GiB`), async `attn_q_b`/`wo_a` | `536.2 ms` | `1.86 tok/s` | `2.46×` | [ds41_v5_bench.log](ds41_v5_bench.log) |
| **V6** | Asymmetric 4-core Cortex-A55 MoE (`a55_moe_pool_t`, 36–39 exp/tok w/ `0.2–0.7 ms` wait) + Hexagon v75 `11 MiB` uncached staging (`Q4_OP_DS41_IQ_GEMV`) | `495.5 ms` | `2.02 tok/s` (ZH `2.20`) | `2.66×` | [ds41_v6_ablations.log](ds41_v6_ablations.log) / [ds41_v6_la0.log](ds41_v6_la0.log) |
| **V7** | Batched `B=1..4` engine (`ds41_forward_batch`), Batched `B=4` Prefill w/ CED L20 (`3.30 tok/s`, +48%), deduplicated MoE (`CJOB_IQ_BN` + `4×A55` + `Hexagon v75` `7.6–11.7 NPU_exp/tok`), 100% lossless `--spec` w/ exact SWA+CSA2 rollback | `481.0 ms` | `2.08 tok/s` (ZH `2.21`, `k=5` `2.33`, `k=4` `2.51`) | `2.74×` | [ds41_v7_bench.log](ds41_v7_bench.log) / [ds41_v7_parity.log](ds41_v7_parity.log) |
| **V7b / V7c** | Exact Online-Softmax 8-Head L1D-Tiled MQA FlashAttention (`attn_mqa_block`: long-ctx `attn` `130.5 -> 53.4 ms`, `2.44×`!) + 4-group async `wo_a[0..3]` overlap via idle CPU 4 | **`473.9 ms`** | **`2.11 tok/s`** (`k=4` **`2.56`**, 439-tok **`1.79`**) | **`2.78×`** | [ds41_v7b_bench.log](ds41_v7b_bench.log) / [ds41_v7c_bench.log](ds41_v7c_bench.log) |

## 4. Standalone Hardware Microbenchmark & Negative Ablation Findings
- **V5 NEON `DOTPROD` Quant Kernel Speedups ([ds41_v5_bench.log](ds41_v5_bench.log), `cos=0.999995–6`)**:
  - `IQ1_M` (`52.5%` of DS4.1 expert slices): **`1.920 ms → 1.362 ms/expert`** (**`-29.1%`**, faster than unpacked `T2_IQ1M` `1.420 ms`!)
  - `IQ2_XXS`: **`1.466 ms → 1.264 ms/expert`** (**`-13.8%`**)
  - `IQ2_XS`: **`1.449 ms → 1.355 ms/expert`** (**`-6.5%`**)
- **Hexagon v75 Dense & Head Microbenchmark ([microbench_full.log](microbench_full.log))**:
  - `Q6_TILE32_DMA` `lm_head [129280×5120]` (537.8 MB, 3 chunks): `11.41 ms` `B=1` / `11.46 ms` `B=3` (**`47.15 GB/s`** = 92.1% LPDDR5 peak)
  - `Q4_TILE32_DMA` full DS4.1 dense layer (91.13 MB): `2.14 ms` `B=1` (`42.66 GB/s`) / `2.49 ms` `B=3`
  - `Q4_OP_DS41_IQ_GEMV` (native HVX `VGATHER+VRMPY`): `4.10–4.48 ms/exp` `B=1`, `4.69–5.07 ms/exp` `B=3` -> ideal for `B=2..4` shared experts (`het_wait = 0.0–0.1 ms`), off by default for `B=1` (collides with `4×A78C` `5.0 ms` tail).
- **Verified Negative Ablations (Why Defaults Are `--no-sqpoll --lookahead 0 --no-spec --prefill-batch 4 --a55-moe`)**:
  - **`IORING_SETUP_SQPOLL` & Lookahead Prefetch on Cortex-A55** ([ds41_v5_bench.log](ds41_v5_bench.log), [ds41_v6_ablations.log](ds41_v6_ablations.log), [ds41_v6b_bench.log](ds41_v6b_bench.log)): NVMe `max_hw_sectors_kb=128` splits each ~3 MB O_DIRECT slice into 24 BIOs (~8,000 BIOs/tok); pinning BIO submission to in-order Cortex-A55 took `~130 ms` vs `43 ms` on A78C (`~1–3 ms` net once overlapped with `hit[0]` on CPUs `0..2`).
  - **Lossless Prompt-Lookup `--spec` on 384-Expert SSD-Streamed MoE** ([ds41_v7_bench.log](ds41_v7_bench.log), [ds41_v7c_bench.log](ds41_v7c_bench.log)): Even with `65.5–78.9%` acceptance (`1.90–2.49 tok/step`) and `0.0 ms` NPU/A55 wait, 384-expert routing diversity causes `B=4` batches with `21–34%` rejections to raise SSD reads (`0.87 → 0.92–1.01 GB/tok`) and trigger NVMe burst `io_wait` (`115 → 214–230 ms/tok`), whereas **Batched `B=4` Prefill + CED L20** has **0% rejection** and jumps prefill **+48% (`2.23 → 3.30 tok/s`)**.
