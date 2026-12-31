# hexagon-qwen4-v75 (Arduino VENTUNO Q / Hexagon v75 Linux Port)

> **Branch `exp/v75-ds41-flash-2bit` — DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS + 110.6 GB Engram, V14)**:  
> Bare-metal VENTUNO Q engine (`./ds41-serve --menu` 100% English TUI + Web UI + OpenAI/SSE API) with **V14 100% bit-exact zero-regression decode scheduling** (`ob_mhc` + `early_io` L37–39 + post-steal/io_wait `ffn_mhc` + 0-ULP in-place NEON `hc_post_expand` + L0/L13→L1/L14 `engram_kv` overlap + `interleave=2` single-block work-steal) on top of **A55 Partial `gate/up` Work-Stealing (`9/9, m2`)**, **official GGUF BPE**, and **Suffix Macro-Prefill (`qd=4, slm=0`)**, delivering **`3.109 tok/s` 4×4 Latin-square thermal steady-state Fast decode** (`3.157 tok/s` FAST / `3.062 tok/s` SLOW, **4/4 tasks ≥ 3.0 tok/s**, **15/16 paired win** vs V13 baseline, `P95=366.3 ms`, 24-doc NLL `+0.95% [-1.02%, +2.97%]`, 31.4-min sustained server `3.041 tok/s` even in SLOW tier), **`2.00–2.12 tok/s` exact `k=6`**, and **`24.36 tok/s` 2K prefill**.  
> See [**DeepSeek-V4.1-Flash V14 Benchmark Summary**](results/2026-12-29/ds41-flash-2bit/README.md) and [**V14 Full Execution Report (`V14_EXECUTION_REPORT_ZH.md`)**](results/2026-12-29/ds41-flash-2bit/V14_EXECUTION_REPORT_ZH.md).

> **Upstream Project & Original Author**: This repository is a **Hexagon v75 + Linux aarch64** port of [**afsozer/hexagon-qwen4**](https://github.com/afsozer/hexagon-qwen4) by [**@afsozer**](https://github.com/afsozer) (MIT License). All core bare-metal Hexagon HVX kernels, Dual-Chip prefill, Asymmetric `g64` 128K KV cache, native 4-bit MTP speculative decoding, and `Q4LP` zero-LoRA recurrent depth (`40 → 72` layers) originate from upstream.

[Quick start](#quick-start-ventuno-q--hexagon-v75-linux) · [Six modes / 六种模式](#choose-a-server-mode) · [Parameters / 参数](#mode-parameters) · [Multi-turn chat / 多轮对话](#multi-turn-thinking-prefix-cache) · [Image input](#image-input) · [Board results](#current-default-and-board-benchmarks)

On VENTUNO Q, the default Stock server averaged [**17.05 tok/s decode**](#current-default-and-board-benchmarks) across four short tasks and reached [**151.2 tok/s prefill**](#multi-turn-thinking-prefix-cache) on a 4,399-token prompt. The separate [4K Fast benchmark](#ventuno-q-prefill-benchmarks) reached **156.12 tok/s**.

## Quick Start (VENTUNO Q / Hexagon v75 Linux)

On the board, run **`./qwen4-serve`** for fast text with the original Stock weights, or **`./qwen4-serve --menu`** to choose a mode. 无参数直接启动模式 1，使用 `--menu` 打开菜单。

**First install.** On the build host, run `./scripts/build_ventuno_v75.sh` with Docker and copy the contents of `build-ventuno-v75/` to `~/hexagon-qwen4/` on the board. Keep the engine, DSP library and launcher from the same build. [Build and verification guide](docs/VENTUNO_Q_V75.md#3-build-pack--run-on-ventuno-q)

```bash
# On the board
cd ~/hexagon-qwen4
./qwen4-serve --menu --model stock
```

Press **d** to choose a weights folder on NVMe, then **0** to install the base model, MTP and vision weights. Allow about 72 GB during packing. The installer uses a subfolder if it finds an incomplete pack of unknown origin. Select a mode and press **Enter**. When **`[READY]`** appears, open a second terminal on the board to check the server and send a first message.

```bash
curl -sS http://127.0.0.1:8765/v1/status
curl -sS http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 2 + 3?"}],"max_tokens":64}'
```

### Choose a server mode

Press **1–6** or **↑/↓** to select, **c** to preview the resolved command, **Enter** to start or **q** to quit. The menu shows missing files next to disabled modes. To skip the menu, run **one** of the commands below on the board.

| Key | Mode | When to use it | Direct launch with Stock weights |
| --- | --- | --- | --- |
| **1** | Fast text · 日常高速纯文本 | Chat, writing and coding | `./qwen4-serve` |
| **2** | Everyday multimodal · 日常多模态 | Photos and screenshots | `./qwen4-serve --preset v75-vision --model stock` |
| **3** | Full routing · 原生完整路由 | Text with all eight routed experts | `./qwen4-serve --preset v75-stock --model stock` |
| **4** | Adaptive reasoning · 自适应推理 | Vary the number of passes through the core | `./qwen4-serve --preset v75-loop-auto --model stock` |
| **5** | Maximum depth · 最大深度推理 | Run three passes for harder text tasks | `./qwen4-serve --preset v75-loop-3x --model stock` |
| **6** | High-precision multimodal · 高精度多模态 | Small print and fine image details | `./qwen4-serve --preset v75-precision --model stock` |

**Weights and routing are separate choices.** `--model stock` selects the original weights. Mode 1 uses those weights with four routed experts. Mode 3 selects eight. A plain `--menu` can use a saved or environment-selected directory. Check the model at the top of the menu or press **w** to switch.

### Mode parameters

**T1 / T2** are the expert cache budgets in MiB (`--cache-mb` / `--t2-mb`). Vision percentages show the NPU share requested through `--vit-split`. Use `./qwen4-serve --preset v75-vision --model stock --dry-run` to see the exact command for mode 2, or substitute any preset below.

| Key | `--preset` | Dense | Experts per token | Vision / NPU | `--loop-mode` | T1 / T2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `v75-demand` | Q4 | 4 + Eq. 4 | Off | Off | 2048 / 6144 |
| 2 | `v75-vision` | Q4 | 4 + Eq. 4 | Q4 / 90% or Q8 / 72% | Off | 2048 / 6144 |
| 3 | `v75-stock` | Q4 | 8 | Off | Off | 2048 / 6144 |
| 4 | `v75-loop-auto` | Q4 | 4 + Eq. 4 | Off | `auto` | 2048 / 6144 |
| 5 | `v75-loop-3x` | Q4 | 4 + Eq. 4 | Off | `t3` | 2048 / 6144 |
| 6 | `v75-precision` | Q8 | 8 | Q8 / 72% | Off | 1024 / 4096 |

- **Vision.** Mode 2 prefers `qwen4_vision_q4.bin` and falls back to `qwen4_vision.bin`. Mode 6 requires the Q8 vision file and Q8 dense weights (`qwen4_dense.bin`). The other modes use `--vision none`.
- **Reasoning depth.** Modes 4 and 5 require `qwen4_loop.bin`. Press **0** to install the Loop adapter with NumPy. Mode 5 runs 72 effective layers. Loop depth is independent of the [API thinking options](#multi-turn-thinking-prefix-cache).
- **Routing.** Four-expert modes use `--top-k 4 --eq4`. Eight-expert modes use the engine default of eight with Eq. 4 off. Router bias defaults to zero. Modes 1–5 set `--lm-split 100` for the output head. Mode 6 lets the engine choose the split.

#### Shared settings / 六种模式的通用参数

| Setting | Defaults passed by the [launcher](scripts/qwen4_launcher.py) |
| --- | --- |
| Compute and context | `--npu`, `--threads 4`, `--max-seq 131072` (128K) |
| Model loading | `--preload`, `--prewarm`, `--idle-unload 0`, with CPU pinning enabled |
| Drafting | `--mtp 2`, `Q4_SAM=on`, `Q4_SAM_K=3`, `Q4_SAM_MIN=4`, `Q4_SAM_COOLDOWN=6` |
| Prefill and layout | `Q4_PREFILL_HMX=fp16`, `Q4_TILE32_DENSE=1`, `Q4_LM_TILE32=1`, `Q4_VTCM_PRELOAD=0` |
| Expert reads | `--spec-p 4`, `Q4_ADAPTIVE_PREFETCH=1`, `Q4_DEMAND_FIRST=1`, `Q4_IO_COORD=1`, `Q4_L1_LOOKAHEAD=1` |
| Embedding and Engram | Each uses BF16 when available. The respective fallbacks are Q8 and Q4. |

<details>
<summary>Menu keys, command-line overrides and reference presets / 菜单快捷键、命令行参数和测试预设</summary>

| Menu | Launcher option | Purpose and default |
| --- | --- | --- |
| **w** / **Tab** | `--model stock` or `--model obliterated` | Select or cycle installed weight packs. |
| **d** / **e** | `--dir PATH` / `--bin-dir PATH` | Choose the packed weights directory or the engine and DSP directory. An explicit `--dir` takes priority over `--model`. |
| **p** / **b** | `--port 8765` / `--bind 127.0.0.1` | Change the port or bind address. The menu switches between localhost and all interfaces. |
| **c** | `--dry-run` | Preview the engine command and environment without starting a server. |
| CLI | `--max-seq 65536` / `--mtp 0` | Reduce context to 64K or disable MTP. Valid MTP depths are 0–3. |
| CLI | `--vision FILE` / `--vit-split PERCENT` | Select a vision file or `none`. Use 0 for CPU vision or 100 for NPU only. |
| CLI | `--embed FILE` / `--engram FILE` | Override automatic table selection. |
| CLI | `--router-bias 0.15` | Favor cached experts. Changes routing decisions. |
| CLI | `--no-preload` / `--no-prewarm` / `--no-pin` | Disable eager loading, expert cache warmup or CPU pinning individually. |
| CLI | `--idle-unload SECONDS` | Unload an idle model after the specified interval. The default `0` keeps it resident. |

Use `--list` for the six menu modes and additional CLI-only profiles. Existing scripts can still use `fast`, `stock`, `loop-auto`, `loop-3x` and `precision` with their earlier settings. Use the `v75-*` names above to reproduce menu settings. Engine flags such as `--top-k`, `--cache-mb` and `--t2-mb` appear in the preview and are handled by `qwen4_ventuno`.

```bash
./qwen4-serve --list
./qwen4-serve --preset v75-demand --model stock --dry-run
./qwen4-serve --preset v75-vision --model stock --max-seq 65536 --port 8766 --dry-run
./qwen4-serve --preset step2b --dry-run
```

</details>

### Multi-turn thinking prefix cache

**For everyday multi-turn chat, we recommend `preserve_thinking=false`.** This keeps previous answers in context and saves tokens when your client sends past reasoning. All six modes default to `true`. Send the conversation history in `messages` and set the following fields at the **top level of each `POST /v1/chat/completions` request**.

**日常多轮对话建议设置 `"preserve_thinking": false`。** 六种模式默认都保留客户端回传的历史推理内容。设为 `false` 可保留之前的正式回答，减少历史推理占用的上下文。若希望本轮继续思考，同时设置 `"enable_thinking": true`。这两个参数随请求发送，无需重启服务。

| Request field | Default | Effect |
| --- | --- | --- |
| `enable_thinking` | `false` for ordinary chat | Controls thinking on this turn. With a nonempty `tools` array, modes 1, 2, 4 and 5 automatically enable thinking unless explicitly overridden. |
| `preserve_thinking` | **`true`** in all six modes | Set to `false` to skip assistant `reasoning_content` before the last user message. Reasoning after that message stays available during the current tool exchange. |

The following request enables thinking for the new answer and omits reasoning from the earlier turn. To skip thinking on this turn too, set `"enable_thinking": false`.

```bash
curl -sS http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "enable_thinking": true,
    "preserve_thinking": false,
    "messages": [
      {"role":"user","content":"What is 2 + 3?"},
      {"role":"assistant","content":"5","reasoning_content":"..."},
      {"role":"user","content":"Now multiply that by 4."}
    ]
  }'
```

The example keeps the answer `5` and skips the previous reasoning. Clients may also omit `reasoning_content` when resending history. For skipped reasoning, the prompt template still contains an empty `<think></think>` pair. Literal `<think>…</think>` text embedded inside `content` passes through unchanged. New reasoning, when generated, is returned separately in `reasoning_content` for JSON and streaming responses. [Request handling](src/qwen4_openai.h)

**Prefix reuse is automatic.** With thinking enabled and Loop off (modes 1, 2, 3 and 6), the live server saves the prompt state before decoding. If the previous reasoning is omitted and the prompt tokens still match, it can reuse that checkpoint and prefill only the changed suffix. Modes 4 and 5 skip this extra checkpoint while Loop is active. Check `usage.prompt_tokens_details.cached_tokens` for the actual hit count.

In a [three-turn Stock Q4 board test](tests/test_v75_think_prefix.py) with disk caching disabled (`Q4_KVCACHE=0`), turn two used `preserve_thinking=false` and turn three omitted `reasoning_content` on the client. They reused **4,369** and **4,399** tokens respectively. Both runs of the second prompt below excluded prior reasoning and produced the same visible answer.

| Second turn | Cached tokens | Tokens to prefill | Prefill time |
| --- | ---: | ---: | ---: |
| Fresh prefill | 0 | 4,399 | 29.09 s |
| Matching live checkpoint | 4,369 | 30 | **0.66 s** |

**前缀缓存会自动尝试复用。** 两次对照都已省略历史推理。第二轮预填充从 29.09 秒缩短到 0.66 秒，是因为命中了 4,369 个前缀 token，只需处理新增的 30 个 token。可通过 `usage.prompt_tokens_details.cached_tokens` 查看实际命中量。

### Image input

Modes **2** and **6** accept images on the native streaming endpoint **`POST /v1/chat`**. Use `message` and an `images` array with up to four entries. Each entry contains `w`, `h` and `b64` (base64-encoded raw RGB24 pixels). Both dimensions must be positive multiples of 32 and each image can contain up to 1,048,576 pixels. The OpenAI-compatible `/v1/chat/completions` endpoint reads text parts only. [Native request parser](src/qwen4_serve.h)

<details>
<summary>Send a 448 × 256 RGB24 image on the board</summary>

Use a raw `image.rgb` file containing exactly 344,064 bytes (448 × 256 × 3). For JPEG or PNG input, decode the file to RGB pixels first.

```bash
{
  printf '%s' '{"message":"Describe this image.","images":[{"w":448,"h":256,"b64":"'
  base64 < image.rgb | tr -d '\n'
  printf '%s' '"}],"max_tokens":128}'
} | curl -sSN http://127.0.0.1:8765/v1/chat \
  -H 'Content-Type: application/json' --data-binary @-
```

</details>

## Arduino VENTUNO Q (`QCS8275` / Hexagon v75 / Ubuntu 24.04 aarch64) Highlights

Full port details, hardware verification (`test_v75_verify`), and step-by-step reproduction guide: **[docs/VENTUNO_Q_V75.md](docs/VENTUNO_Q_V75.md)**

> **VENTUNO Q prefill · 4K at 156.12 tok/s, 2K at 166.45–167.14 tok/s.** The Fast runs used Direct FP16 HMX and four routed experts with Eq. 4. HMX sparse QSA accelerates the second 2K chunk. [Run the prefill benchmarks](#ventuno-q-prefill-benchmarks) · [中文说明](docs/VENTUNO_Q_PREFILL_ZH.md#稀疏-qsa-的-hmx-加速)

The default `v75-demand` server already enables Direct FP16 HMX and uses HMX sparse QSA for eligible batches through 4K. In the [multi-turn test](#multi-turn-thinking-prefix-cache), a full prefill of 4,399 tokens took 29.09 s (about **151.2 tok/s**) on Stock weights. Only 30 new tokens needed prefill when the prefix was reused. For API requests, divide uncached prompt tokens by `timings.prefill_ms / 1000`.

### Current default and board benchmarks

The default **`v75-demand`** preset combines adaptive expert prefetch, capped at four, with demand-first reads. It averaged **17.05 tok/s** across four short API tasks on the VENTUNO Q. Adaptive prefetch alone (`v75`) reached **17.04 tok/s**, up **3.45%** from **16.47 tok/s** with fixed-width prefetch, and reduced prefetch reads by **23.85%**. The 2026-12-18 comparison used the same host and DSP binaries and unmodified Stock Q4 weights for all 32 requests, with 6 GiB Tier-2, Step 3 I/O coordination, MTP K=2, and SAM K=3.

| Expert prefetch | Demand-first reads | Mean decode (tok/s) | Prefetch reads (MiB/token) | Exposed expert I/O (ms/token) |
| --- | --- | ---: | ---: | ---: |
| Fixed width 2 | Off | 16.47 | 27.83 | 12.53 |
| Adaptive, cap 4 (`v75`) | Off | 17.04 | 21.19 | 11.49 |
| Fixed width 2 | On | 16.69 | 28.19 | 12.23 |
| **Adaptive, cap 4 (`v75-demand` default)** | **On** | **17.05** | **21.29** | **11.52** |

Demand-first reads cut the prefetch barrier from 1.78 to 1.19 ms/token when combined with adaptive prefetch. In this run, the added decode gain was 0.10% and exposed expert I/O was essentially unchanged. All eight flight JSON responses passed field validation. [Board comparison and optimization history (中文)](docs/VENTUNO_Q_PERFORMANCE_ZH.md#自适应专家预取与需求读优先)

#### Earlier `v75` cache and I/O comparison

On 2026-12-16, the 6 GiB fixed-prefetch `v75` profile averaged **16.87 tok/s**, up **30.8%** from **12.89 tok/s** for the former 2 GiB default. That comparison covered 10 configurations and 68 API requests with the same engine and unmodified Stock weights. The rows below use two passes of four short greedy prompts with MTP K=2, SAM K=3, `top-k=4 + Eq. 4`, and the Q6 Tile32 output head fully on the NPU.

| Settings | Tier-2 limit | Step 3 I/O | English | Chinese | C11 | Flight JSON | Mean | Total API time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous Step 2B default | 2 GiB | Off | 12.98 | 11.34 | 12.79 | 14.46 | 12.89 | 40.42 s |
| 2 GiB I/O comparison | 2 GiB | On | 13.41 | 11.36 | 13.02 | 14.59 | 13.09 | 40.12 s |
| 4 GiB I/O control | 4 GiB | Off | 15.00 | 13.57 | 17.38 | 16.82 | 15.70 | 34.32 s |
| Step 3, 4 GiB | 4 GiB | On | 14.51 | 13.89 | 16.54 | 16.58 | 15.38 | 33.15 s |
| 6 GiB I/O control | 6 GiB | Off | 16.26 | 15.44 | 17.06 | 17.75 | 16.62 | 32.69 s |
| **Earlier `v75`, fixed width 2** | **6 GiB** | **On** | **16.43** | **15.12** | **17.66** | **18.24** | **16.87** | **32.29 s** |

Decode rates are in tok/s. Total API time is the median wall time for four complete responses, including prefill. All 17 flight JSON responses in the full comparison passed tool-name and argument checks. The 6 GiB `v75` profile allocated 3,552 Tier-2 slots and kept at least 3,895 MiB of available RAM during the tests. The v75 hardware verifier reported zero failures. [Full cache and I/O comparison (中文)](docs/VENTUNO_Q_PERFORMANCE_ZH.md#主分支-api-对照)

[Faster decode on VENTUNO Q](docs/VENTUNO_Q_DECODE.md) documents the earlier 13.39 → 15.39 tok/s CLI comparison, the 15–20 tok/s latency budget, and standalone v75 User DMA at 47.06 GB/s. [中文优化路线图与性能上限分析](docs/VENTUNO_Q_OPTIMIZATION_ZH.md) covers the bottlenecks and bandwidth estimates.

The VENTUNO Q HMX build defaults to Direct FP16 prefill (`Q4_PREFILL_HMX=fp16`). Set `Q4_PREFILL_HMX=on` to use balanced-base-7 integer reconstruction, or `Q4_PREFILL_HMX=off` to disable HMX prefill. The balanced-base-7 2K Fast control measured 60.51 tok/s with hidden-state checks enabled. Direct FP16 rounding can change logits and expert routing. [Board results and reproduction guide (中文)](docs/VENTUNO_Q_PREFILL_ZH.md#direct-fp16-hmx-预填充)

Direct FP16 uses HMX sparse QSA by default for eligible text prefill batches through 4,096 tokens. The CPU uses the existing top-512 block selector. Set `Q4_PF_QSA_HMX=0` to use CPU sparse attention. The engine also uses CPU sparse attention beyond the 4K limit. If the DSP library lacks mask support, startup reports the CPU fallback and asks for the matching `libqwen4_skel.so`. [Sparse QSA board tests (中文)](docs/VENTUNO_Q_PREFILL_ZH.md#稀疏-qsa-的-hmx-加速)

### Historical VENTUNO Q benchmarks

All results were measured on physical **Arduino VENTUNO Q** (`QCS8275`, `4×A78C + 4×A55`, Hexagon v75 `4×HVX-128B` / `8 MiB` VTCM, `14 GiB` RAM, NVMe). The Direct FP16 prefill runs used Q4 dense weights, BF16 embedding and Engram, four compute threads, `--cache-mb 1792 --t2-mb 4096 --router-bias 0 --mtp 0`. The 2K rates are from fresh processes with diagnostics disabled.

| Capability / Optimization | Configuration | Physical Board Result | Key Gain / Status |
| --- | --- | --- | --- |
| **Earlier 4-task greedy CLI decode** | `k=4 + Eq. 4`, Dual-BF16, `--prewarm --router-bias 0`, `--mtp 2`, Dual-Chip Row-Split + Shortlist Split | **`15.39 tok/s`** 2-rep mean (`json 17.08 / c 16.24 / en 13.95 / zh 14.28`; peak **`17.17` JSON**) | **`+14.9%` (`+2.00 tok/s`)** vs `dac4d85` (`13.39`); `draft -19%`, `la_proj+fa_proj -25%`, `moe_npu -1 ms/tok` |
| **Turbo Low-IO Decode** | `k=4 + Eq. 4`, Dual-BF16, `--prewarm --router-bias 0.15` | JSON **`18.27 tok/s`** (`55 ms/tok`) / zh **`15.57 tok/s`** (`64 ms/tok`) | **`+20.7%` JSON / `+14.7%` zh** vs `15.14 / 13.58`; `93.8–94.5%` cache hit |
| **Stock Full `k=8` Decode** | `k=8`, Dual-BF16, `--prewarm --router-bias 0`, `--mtp 2` | **`11.20–12.17 tok/s`** (`en 12.17 / zh 11.20`) | **`+20.9%` en / `+5.8%` zh** vs `10.07 / 10.59`, 8/8 Math pass@1 |
| **2K Direct FP16 HMX Prefill** | `Q4_PREFILL_HMX=fp16`. Fast uses `k=4 + Eq. 4` and Stock uses `k=8`. | Fast **166.45–167.14 tok/s** / Stock **144.49–144.83 tok/s** | The balanced-base-7 Fast control measured **60.51 tok/s** with hidden-state checks enabled. |
| **Direct FP16 HMX Sparse QSA** | `Q4_PREFILL_HMX=fp16 Q4_PF_QSA_HMX=1`. Two paired runs for Fast and one for Stock. | 4,096-token Fast Needle **122.48–122.65 → 156.08–156.53 tok/s**. 4,225-token Stock Needle **107.22 → 130.69 tok/s** (39.41 → 32.33 s). | Fast attention in the second 2K chunk fell from **9.13–9.16 s to 2.14–2.16 s**. All eight generated IDs matched in every pair and recalled `849271.`. |
| **NVMe expert reads** | Samsung PM9C1a, ext4, `O_DIRECT`, four concurrent readers (QD4), median of three runs | **3.046 GB/s** for layer-sorted expert blocks (1,769,472 B per read), **2.478 GB/s** sequential (1 MiB per read) | Expert block throughput was **0.912 / 2.195 / 3.046 GB/s** at QD1 / QD2 / QD4. |
| **Sampling (`temp=0.6`) in `--serve`** | Leviathan rejection sampling, `--mtp 2` | JSON **`12.99 tok/s`** / zh **`9.55 tok/s`** | **`+36.0%`** JSON / **`+6.9%`** zh vs `--mtp 0` (`9.55 / 8.93 tok/s`), mathematically lossless |
| **Dual-BF16 NVMe Offload** | `qwen4_embed_bf16.bin` (1.02 GB) + `qwen4_engram_bf16.bin` (40.96 GB) | **`11.14 tok/s`** zh (`ple_io = 0.0 ms`, `0 MB` extra RAM) | `0.00%` embed/Engram quantization error (was `0.74%` / `8.13%`) |
| **Hot-Expert Tier-1 Pre-Warm** | `--prewarm --save-hot` (`qwen4_hot_experts.bin`, 40 KB) | Unseen zh **`11.13–11.81 tok/s`** (`0.20–1.36 s` warm-up for 2.04 GB) | Turn-1 decode **`+9.4% to +11.7%`**, prefill **`+7.6% to +31.4%`**, lossless |
| **Cache-Aware Router Bias** | `--router-bias 0.15 \| 0.30` (unbiased weights) | JSON **`13.39 tok/s`** (`96.3%` hit) / zh **`11.56 tok/s`** (`95.7%` hit) | Cuts NVMe `moe_io` by **`45–70%`** (`11.8 → 3.5 ms`), 100% identical valid JSON |
| **Chinese Stability & Determinism** | Unified Qwen4 chat template + ordered parallel MoE reduction | **`8/8` clean Chinese** (`9.40–11.18 tok/s`), **`80/80` bit-exact** repeats | Fixes English CoT leak; `<0.6%` 2K prefill overhead (`28.43 tok/s`) |
| **Dual-Chip Vision Encoder (ViT)** | Generalized Q4 HMX (`--vit-split 90` auto) / Q8 `Q4_OP_Q8_GEMM_LARGE` (`--vit-split 72`, `448×256` = 112 tok) | **`2.37–2.40 s`** Q4 HMX (`6.36×` vs CPU, `0` mismatches) / **`3.83 s`** lossless Q8 (`3.93×`) | `1.90×` Q4 ViT HMX speedup (`4.50 → 2.37 s`), `0` extra permanent IOVA |
| **Adaptive Recurrent Depth (`Q4LP`)** | `qwen4_loop.bin` (`22.8 MiB`, `40 → 72` layers, `1.00×` KV, Dual-BF16 + Zero-Copy Cache) | **`10.56 tok/s`** (`Auto T_avg=1.85`) / **`11.00 tok/s`** (`2x`) / **`8.76 tok/s`** (`3x 72L`) | Instant mid-chat `Off \| Auto \| 3x` switching (`sidecar 1.18–2.33 ms/tok`) |
| **Code / Math / Tool Eval (24-task)** | Automated HumanEval+LC (8) / GSM8K+MATH+AIME (8) / BFCL v3 (8) | Code **`8/8`** (`13.0 tok/s`), Tool **`8/8`** (`12.2 tok/s` auto-think), Math **`8/8`** (`k=8`, `10.8 tok/s`) / **`7/8`** (`k=4` think) | `--auto-think-tools` (default ON for `k<8`) lifts `fast` BFCL `50% → 100%` automatically |
| **Long Context, `.kvswap` & 17-Min HMX Soak** | Balanced-base-7 HMX + asymmetric `g64` paged KV + `.kvswap` + 4-core QSA | 16K **`53.75 tok/s`** (`9.77 tok/s` dec, `+21.7%`) / 32K+`.kvswap` **`48.44 tok/s`** (`6.28 tok/s` dec) | **`100%` exact `849271.` recall @ 4K/16K/32K**, NSP peak **`42.5°C`**, A78C **`2,112 MHz` (`0` throttling, `0` fallbacks)** |
| **Standard OpenAI API (`--serve`) & `.q4pc` Persistent KV** | `GET /v1/models`, `POST /v1/chat/completions` ([`src/qwen4_openai.h`](src/qwen4_openai.h), [`src/qwen4_kvcache.h`](src/qwen4_kvcache.h)) | **`12.96–13.00 tok/s`**, cold-restart `.q4pc` restore **`122.0 ms`** (`2,342/2,374` tok, TTFT **`17.87 s → 1.55 s` = `11.54×`**) | Streaming SSE, `tools[]` → `tool_calls`, `reasoning_content`, Leviathan sampling, atomic NVMe prefix cache |
| **Lossless `SAM + Prompt-Lookup` & Opt-in `DFlash-2`** | [`src/qwen4_sam.h`](src/qwen4_sam.h) (default ON, `0` weights) + [`src/qwen4_dflash2.h`](src/qwen4_dflash2.h) (`--dflash2`, `143.9 MiB` `DF2P v2`) | `code_edit` **`17.39 → 21.27 tok/s` (`+22.3%`, `94.9%` SAM)**; JSON `--dflash2` **`18.15 tok/s` (`+5.5%` vs MTP, `3.48 tok/r`)** | Zero-weight suffix automaton skips MTP scans on hot streaks; clean-room MIT DFlash-2 reuses 65K bilingual shortlist |
| **`QSA + MFlashKV-Edge` Scan-Resistant LRU-K KV Pool** | [`src/qwen4_mflash_kv.h`](src/qwen4_mflash_kv.h) (`--kv-pool-mb`, default **`160 MiB`** lazy 5 MiB chunks, QD=4 parallel `pread`) | 2K HMX **`164.92 tok/s`** (`0` regression); 8K/16K **0-byte diff PASS** (`849271.`); 16K `80 MiB` pool **`12.70 tok/s`** (`88.4%` hit, **`2.02×`** vs `.kvswap`) | Caps 128K KV RAM (`841 → ~201 MiB`, freeing **`~640 MiB`** for Tier-2 experts), `POSIX_FADV_DONTNEED`, clean-page zero-rewrite |

### What Changed for Hexagon v75 + VENTUNO Q

- **Direct FP16 HMX Prefill** converts Q4, Q8 and BF16 weights into FP16 tiles and reuses them across up to 128 tokens per submission. It runs chunked Gated DeltaNet and dense causal FlashAttention on the DSP. The sparse QSA path applies the CPU-selected block masks in the HVX softmax and runs QKᵀ and PV on HMX. The first macro batch can group up to four MoE expert slices per command. Later batches submit expert slices individually. [Projection and MoE kernels](src/qwen4_hmx_fp16.h), [DeltaNet and attention kernels](src/qwen4_hmx_dn_fa.h)
- **Hexagon v75 `4×HVX-128B` + Stack-Overflow Fix** ([`src/qwen4_skel.c`](src/qwen4_skel.c)): Auto-sets `N_HVX_THREADS=4` when `__HEXAGON_ARCH__ < 79`, fixes the `y_acc[352] → [512]` 4-thread stack overflow in `exec_moe_down` / `exec_moe_b_down` (`MOE_Q4` error `118.6% → 1.63%`), and expands HVX worker stacks to `32 KiB`.
- **Linux FastRPC, 8-Core A78C+A55 Scheduling & 6 GiB Tier-2 Cache** ([`src/qwen4_engine.c`](src/qwen4_engine.c), [`src/qwen4_batch.h`](src/qwen4_batch.h)): Decouples `Q4_HAS_HEXAGON_NPU` from Android, loads `libcdsprpc.so.1`, maps up to `3.31 GiB` contiguous FastRPC IOVA (`1,208` Tier-1 NPU slots at `--cache-mb 2100`), supports an elastic Tier-2 host RAM cache up to 6 GiB (`--t2-mb 6144` in the `v75` preset), pins 4 compute threads on A78C (`0–3`) and 4 striped async I/O workers on A55 (`4–7`), and fixes CLI/serve Chinese stability via unified Qwen4 chat templates ([`src/qwen4_tok.h`](src/qwen4_tok.h)) plus deterministic parallel MoE reduction.
- **Cortex-A78C ARMv8.2-A `DOTPROD` (`vdotq_s32`)** ([`src/qwen4_engine.c`](src/qwen4_engine.c), [`src/qwen4_batch.h`](src/qwen4_batch.h), [`src/qwen4_vision.h`](src/qwen4_vision.h)): Adds `Q4_HAS_ARM_DOT` for CPUs without `i8mm` (**`12.76×` Q4 / `10.41×` Q8** speedup over scalar FP32).
- **Dual-Chip Hexagon v75 Vision Encoder (`15.07 s → 3.83 s`, `3.93×`)** ([`src/qwen4_skel.c`](src/qwen4_skel.c), [`src/qwen4_vision.h`](src/qwen4_vision.h), [`src/pack_vision_fast.c`](src/pack_vision_fast.c)): Adds `Q4_OP_Q8_GEMM_LARGE` (zero extra VTCM, branchless HVX tail reductions) + `pthread` Dual-Chip NPU/CPU token split (`--vit-split 72`, `0` extra permanent IOVA via idle `ec->miss_buf` reuse) for 100% lossless Q8 `g64` ViT (`3.83 s` on `448×256` = 112 visual tokens, `48.2 GMAC/s`, verbatim OCR), plus optional 4-bit `Q4VS` v2 (`pack_vision.py --q4` / `--vision qwen4_vision_q4.bin`, `277 MB`, `3.71 s`).
- **Dual-BF16 NVMe Offload (`qwen4_embed_bf16.bin` 1.02 GB + `qwen4_engram_bf16.bin` 40.96 GB, `0 MB` RAM)** ([`src/qwen4_engine.c`](src/qwen4_engine.c), [`src/qwen4_batch.h`](src/qwen4_batch.h), [`scripts/download_embed_bf16.py`](scripts/download_embed_bf16.py), [`scripts/download_engram_bf16.py`](scripts/download_engram_bf16.py)): Streams official `Qwen/Qwen4-35B-A3B` BF16 input token embeddings (`1.02 GB`, `0.74% → 0.00%` error) and all 128 BF16 Engram shards (`40.96 GB`, `8.13% → 0.00%` error) directly to NVMe via resumable HTTP Range requests, auto-detects BF16 (`4 KB` / `256 B` rows, NEON `vshll_n_u16`), and runs at **`11.14–13.00 tok/s`** (`ple_io = 0.0 ms`, `0 MB` extra RAM).
- **Lossless Leviathan Speculative Rejection Sampling (`temp > 0`) & Optional `MTP K=3`** ([`src/qwen4_mtp.h`](src/qwen4_mtp.h), [`src/qwen4_serve.h`](src/qwen4_serve.h)): Upgrades `--serve` so non-greedy sampling (`temp > 0`) runs exact Leviathan et al. speculative rejection sampling instead of disabling MTP (at `temp=0.6`, JSON tool calls jump **`9.55 → 12.99 tok/s` (`+36.0%`)**, Chinese **`8.93 → 9.55 tok/s` (`+6.9%`)**), plus optional `--mtp 3` (`B=4` verify, `--k3-margin`) while keeping `--mtp 2` default (`11.77 vs 11.14 tok/s` 4-task mean on 4×HVX v75).
- **Generalized Balanced-Base-7 FP16 HMX Prefill, 4-Head `FA_SDOT` & Rebalanced Pipelines (`36.25 → 51.75 tok/s`, `+42.8%`)** ([`src/qwen4_hmx.h`](src/qwen4_hmx.h), [`src/qwen4_batch.h`](src/qwen4_batch.h), [`src/qwen4_skel.c`](src/qwen4_skel.c), [`src/qwen4_engine.c`](src/qwen4_engine.c)): Replaces scalar `hmx_pack_x` (`4.82 ms`) with a lookup-free pure-HVX balanced-base-7 SIMD packer + 5-stage `vshuff` transpose (`~0.15 ms`, lifting `2048×8192 B=64` to **`4.29 ms` = `3.27×` vs HVX**), generalizes HMX to `K ∈ {512, 2048, 4096}` (`la_qkv`, `fa_q`, `la_z`, `la_out`, `fa_o`) + `Q4_OP_MOE_Q4_MACRO` (`gate+up` sharing one `X`-pack + `down`, `B >= 20`), adds 4-head × 2-key Cortex-A78C `DOTPROD` FlashAttention (`fa_attn` `6.50 → 4.38 s`), balances v75 NPU/CPU splits + warm-chunk Tier-1 shedding + 3-wave LA / 2-wave FA overlap, and adds halving tail FastRPC IOVA recovery (`256→128→64→32 MiB`) so default-on HMX keeps **`1,226` Tier-1 slots (`2,069 MB`)**. Verified with **`0` mismatches across `1.636B` FP32 outputs** (`Q4_PREFILL_HMX=check`; `Q4_PREFILL_HMX=off` forces pure HVX).
- **Zero-Copy `spec_hit -> Tier-2` Swap, Tier-1 Admission Hysteresis & Cancellable Prefetch** ([`src/qwen4_engine.c`](src/qwen4_engine.c), [`src/qwen4_batch.h`](src/qwen4_batch.h)): Allocates Tier-2 Host-RAM slots individually (4 KB-aligned) for O(1) pointer swapping on `spec_hit -> Tier-2`, enforces Tier-1 admission hysteresis (`cf >= vf1 + 3`) and demotion filtering (`old_f >= 3`), and cancels unused `spec_io` chunks immediately on 0-miss warm layers. Cuts Phase-2 A55 `memcpy` volume by `~74%` (`xp_wait` `4.6–11.3 ms → 0.3–1.6 ms/tok`), lifting Fast cold-start to **`13.54 tok/s`** (`+6.8%`), Fast `--prewarm` to **`13.42 tok/s`** (`+10.4%`, up to `15.00 tok/s` C code), Turbo zh to **`13.58 tok/s`** (`+16.6%`), and Stock `k=8` to **`10.07–10.59 tok/s`** (`+12.0–13.7%`) while increasing cache hit rate with zero math approximation.
- **Persistent Hot-Expert Tier-1 Pre-Warm & Cache-Aware Router Bias** ([`src/qwen4_engine.c`](src/qwen4_engine.c), [`src/qwen4_batch.h`](src/qwen4_batch.h)): Persists cross-session expert hit counts to `qwen4_hot_experts.bin` (`40 KB`, `--save-hot`) and pre-warms all Tier-1 NPU `rpcmem` slots (`1,208` slots / `2.04 GB`) in `0.2–1.4 s` via 4-thread LBA-sorted reads (`--prewarm`, boosting unseen Turn-1 decode **`+9.4% to +11.7%`** and prefill **`+7.6% to +31.4%`**). Optional `--router-bias 0.15|0.30` biases RAM-resident expert selection while keeping routing weights unbiased, cutting NVMe `moe_io` by **`45–70%`** (up to `96.3%` hit rate and **`13.39 tok/s`** JSON / **`11.56 tok/s`** zh).
- **Standard OpenAI-Compatible API (`GET /v1/models`, `POST /v1/chat/completions`)** ([`src/qwen4_openai.h`](src/qwen4_openai.h), [`src/qwen4_serve.h`](src/qwen4_serve.h)): Drop-in compatibility with OpenAI Python SDK, Open WebUI, Cline, Roo Code, Continue.dev, and LangChain. Supports streaming SSE & non-streaming JSON, **automatic multi-turn KV prefix cache reuse** (`prompt_tokens_details.cached_tokens`), OpenAI `tools[]` → `tool_calls` (`finish_reason: "tool_calls"`, supporting both JSON and Qwen4 native XML `<function=...>` formats) with `--auto-think-tools` + `reasoning_content`, and full MTP K=2 + Leviathan lossless rejection sampling.
- **Server Launcher (`./qwen4-serve`)** starts `v75-demand` with Stock weights. Use `--menu` to choose a mode, install weights or configure the server. Use `--list` for all command-line presets. [Launcher](scripts/qwen4_launcher.py)
- **Lossless `SAM + Prompt-Lookup`, Persistent `.q4pc` KV Cache, `DFlash-2` & `MFlashKV-Edge`** ([`src/qwen4_sam.h`](src/qwen4_sam.h), [`src/qwen4_kvcache.h`](src/qwen4_kvcache.h), [`src/qwen4_dflash2.h`](src/qwen4_dflash2.h), [`src/qwen4_mflash_kv.h`](src/qwen4_mflash_kv.h)): Adds an online zero-weight Suffix Automaton + 64 KiB 4-way 3-gram Prompt-Lookup drafter (`code_edit` **`21.27 tok/s`**, `+22.3%`, 0-byte diff PASS), atomic NVMe `.q4pc` multi-prefix KV persistence (**`11.54×`** cold-restart TTFT speedup), active/idle `cpu_pool_t` spin-grace (`0%` idle CPU), an opt-in clean-room MIT `DFlash-2` parallel block-diffusion drafter (`--dflash2`, **`18.15 tok/s`** JSON / **`19.98 tok/s`** SAM+DF2), and a default-on `160 MiB` `QSA + MFlashKV-Edge` scan-resistant LRU-K 4 KiB block pool with QD=4 parallel `pread` (**`12.70 tok/s`** @ 16K `88.4%` hit, 0-byte diff PASS, freeing `~640 MiB` RAM at 128K).
- **Runtime `k=4 + Eq. 4` Rescaling & Zero-`numpy` Packing**: Adds `--top-k <1..8> --eq4` (EMNLP 2026 *"Watch Your Norms"*), zero-dependency C packers ([`src/pack_engram_fast.c`](src/pack_engram_fast.c), [`src/pack_vision_fast.c`](src/pack_vision_fast.c)), pure-Python MTP shortlist packing, Docker cross-build ([`scripts/build_ventuno_v75.sh`](scripts/build_ventuno_v75.sh)), and hardware verification harness ([`src/test_v75_verify.c`](src/test_v75_verify.c)).

#### One-shot engine benchmark

```bash
# For a one-shot CLI run, stop the server first and set the packed weights directory.
export QWEN4_PACKED_DIR=/path/to/qwen4-stock-packed
Q4_PREFILL_HMX=fp16 Q4_TILE32_DENSE=1 Q4_LM_TILE32=1 Q4_VTCM_PRELOAD=0 \
Q4_SAM=on Q4_SAM_K=3 Q4_SAM_MIN=4 Q4_SAM_COOLDOWN=6 Q4_IO_COORD=1 Q4_L1_LOOKAHEAD=1 \
Q4_ADAPTIVE_PREFETCH=1 Q4_DEMAND_FIRST=1 \
ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp" \
./qwen4_ventuno \
  --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
  --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
  --npu --lm-split 100 --threads 4 --cache-mb 2048 --t2-mb 6144 \
  --top-k 4 --eq4 --mtp 2 --spec-p 4 --prewarm --chat --gen 112 \
  --prompt "Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication."
```

### VENTUNO Q prefill benchmarks

The 4,096-token needle test took **26.24 s (156.12 tok/s)** with the v75 prefill defaults. Switching sparse attention to the CPU took 33.39 s (122.68 tok/s). Both returned `849271.` The separate **150.14 tok/s** run used `Q4_PF_MOE_LIST=0 Q4_PF_QSA_HMX=check` to compare sampled attention batches against the CPU. Use `Q4_PF_QSA_HMX=1` for normal HMX execution.

Run from the board directory containing a matching `qwen4_ventuno` and `libqwen4_skel.so`, with the server stopped. The December 14 tests used the `qwen4-packed` (Obliterated) weights, before Tile32. The commands below explicitly select the same prefill paths. Change `packed` for a different weights directory. Newer builds and Stock weights can give different timings and tokens.

```bash
packed="$HOME/ventuno-q-qwen4/models/qwen4-packed"
export ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp;/dsp/cdsp"
common=(--dir "$packed" --dense qwen4_dense_q4.bin
        --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin
        --npu --threads 4 --cache-mb 1792 --t2-mb 4096
        --router-bias 0 --mtp 0)

# 4K Fast, with the diagnostics used in the default-path run
Q4_PREFILL_HMX=fp16 Q4_PF_QSA_HMX=1 Q4_PF_MOE_LIST=1 Q4_PF_PROF=1 Q4_PREFILL_CHECK=1 \
  ./qwen4_ventuno "${common[@]}" --top-k 4 --eq4 --gen 8 --needle-bench 4096 --needle-pos 2048

# 2K Fast, with diagnostics disabled
Q4_PREFILL_HMX=fp16 Q4_PF_PROF=0 Q4_PREFILL_CHECK=0 \
  ./qwen4_ventuno "${common[@]}" --top-k 4 --eq4 --gen 4 --prefill-bench 2048
```

Read the `Prefill ... tok in ...` line for input throughput. Check for `[HMX] mode=fp16`, `fallback=0`, and no missing-QSA-mask warning. `Q4_PREFILL_HMX=on` selects the older integer reconstruction path. The `hmx` mode in `tests/bench_v75_prefill.sh` tests that older path.

For the paired 4K sweep (156.08–156.53 tok/s), set `Q4_PF_MOE_LIST=0` and compare `Q4_PF_QSA_HMX=0` with `1`. For full eight-expert routing, replace `--top-k 4 --eq4` with `--top-k 8`. It measured 144.49–144.83 tok/s at 2K. The longer eight-expert sweep used `--needle-bench 4225 --needle-pos 3073`. In these historical tests “Stock” denotes eight-expert routing on the same weights.

The v75 verifier reported `failures=0`, including the masked attention check at 0.152% peak-normalized maximum error against FP32. Against the CPU attention path on the board, the sampled batches had relative L2 errors of 0.283–0.458% at 4K and 0.300–0.483% in the 25-query tail. The generated IDs matched. Rounding changed the hidden and recurrent hashes in the HMX sparse chunk. The final 129 tokens in the Stock test used CPU attention.

With the prefill mode variables unset and default MoE scheduling, the board measured 156.12 tok/s for 4K Fast and 130.41 tok/s for 4,225-token Stock. Setting only `Q4_PF_QSA_HMX=0` measured 122.68 tok/s in the 4K Fast control with matching generated IDs.

A separate 2K experiment fused expert weighting and writes into the HMX down projection and summed router ranks on DSP. Hidden and recurrent hashes and generated IDs matched the control across three cache states. Whole-prefill times stayed within 0.06 s of the control, including 11.51 s for the CPU control and 11.56 s for DSP reduction when expert reads reached zero.

---

## Original Upstream README (`afsozer/hexagon-qwen4`)

A bare-metal C and Qualcomm Hexagon v79 NPU inference engine with a standalone Android app (**Hexa**) for running **Qwen4-35B-A3B** (35B MoE + 20B Engram = 55B total parameters, 33.8 GB packed weights) offline on a 12 GB **Snapdragon 8 Elite (SM8750)** smartphone and Apple Silicon Macs.

No Qualcomm Hexagon SDK, no `llama.cpp`, no Gradle, and no root are required. The `697 KB` Android APK embeds both the ARM64 JNI engine (`libhexa_engine.so`) and the custom LLVM-compiled Hexagon v79 HVX-128B DSP skeleton (`libqwen4_skel.so`), opening a live Unsigned PD FastRPC session directly from app process space. Starting in `v1.1`, an optional `22.8 MiB` zero-LoRA recurrent-depth sidecar (`qwen4_loop.bin`) expands the model from 40 to up to **72 effective layers** in **1.00x KV RAM** (`0` extra KV bytes at 128K) with instant mid-chat `Off | Auto | 3x` switching.

> Turkish technical log and benchmark history: [docs/README.md](docs/README.md)

| **58.56 tok/s** | **9.22-11.60 tok/s** | **40 -> 72 Layers** | **128K Context** | **697 KB APK** |
| :---: | :---: | :---: | :---: | :---: |
| 2K Dual-Chip Prefill | Stock & Adaptive Loop MTP | `22.8 MiB` Sidecar, `1.00x` KV | `841 MiB` KV + `.kvswap` | Zero SDK, Zero Gradle |

---

## Architecture Overview

A 33.8 GB sparse MoE + Engram model cannot live entirely in 12 GB mobile RAM. `hexagon-qwen4` splits both compute and memory across every hardware unit on Snapdragon 8 Elite concurrently:

![hexagon-qwen4 Dual-Chip Snapdragon 8 Elite Architecture](docs/assets/arch-overview.png)

---

## Measured Benchmarks

Measured on **Honor Magic7 Pro** (Snapdragon 8 Elite SM8750, 12 GB LPDDR5X, UFS 4.0) and **MacBook Pro M5** (32 GB, CPU-only without Metal/GPU).

![Snapdragon 8 Elite Optimization Progression](docs/assets/benchmarks.png)

### Hardware Comparison

| Workload | Honor Magic7 Pro (NPU + CPU) | Honor Magic7 Pro (CPU only) | MacBook Pro M5 (CPU only) |
|---|---:|---:|---:|
| Model Load | 1.8-2.8 s | 0.02 s | 0.01 s |
| 2K Prefill (`2,048` tok) | **58.56 tok/s** (`34.97 s`) | 14.63 tok/s | 100+ tok/s |
| 4K Needle Retrieval (`4,096` tok) | **54.56 tok/s** (100% recall) | - | **99.2-116.2 tok/s** (100% recall) |
| 16K Needle Retrieval (`16,384` tok) | **37.25 tok/s** (100% recall, throttled) | - | **113.4 tok/s** (8K, 100% recall) |
| Chat Decode (140 tok, dynamic MTP) | **11.60 tok/s** cool / **10.06 tok/s** throttled | 4.16-6.21 tok/s | **15.89-18.36 tok/s** |
| Vision Encoder (`256x448`, 112 tok) | **1.07 s** warm / 1.20 s cold | 1.07 s | **0.54 s** |
| 64K / 128K KV Cache Footprint | **420.6 MiB** / **841.3 MiB** | 420.6 / 841.3 MiB | 420.6 / 841.3 MiB |

*Notes on thermal states: 2K and 4K NPU benchmarks ran with Prime cores at `1.96 GHz`. The 16K soak ran under sustained passive chassis throttling (`1.02 GHz` Prime / `1.36 GHz` Performance), where sparse attention held completely flat across chunks 6K through 16K (`11.69-12.43 s` per 2K chunk) and Hexagon v79 offloaded `1.94M` routed expert-tokens with `0.19-0.25 s` sync wait. An extended 28.6K `.kvswap` soak evicted `8,790` cold pages (`171.7 MiB`) onto `f2fs` while holding `1,014-1,283 MB` free RAM and left zero orphan files even across an abrupt connection drop.*

### Snapdragon 8 Elite Optimization Progression

| Stage | Key Changes | 2K Prefill | 4K Needle | Chat Decode |
|---|---|---:|---:|---:|
| CPU Baseline | 8-core Oryon `i8mm` + `bf16`, UFS `O_DIRECT` | 14.63 tok/s | - | 4.16 tok/s |
| NPU + Vision | Hexagon v79 backend, 3.78x faster ViT (`4.04 -> 1.07 s`), 4K MTP ring, QSA sink pinning | 28.20 tok/s | 22.86 tok/s | 6.95-9.40 tok/s |
| Tier-2 Cache + Split LM Head | Elastic Host-RAM Tier-2, 2-Hit W-TinyLFU, 50/50 Row-Split `lm_head`, shared 65K shortlist | 28.20 tok/s | 22.86 tok/s | 10.32 tok/s |
| Speculative Prefetch + NPU MTP | Contiguous `shared_expert` on NPU, NPU MTP drafter, speculative UFS prefetch, Lazy-Replay DeltaNet | 28.20 tok/s | 22.86 tok/s | **11.60 tok/s** |
| Dual-Chip Prefill + 128K KV | Zero-spill large-batch HVX GEMM, `20 KiB` Asymmetric `g64` KV pages, flat INT8 QSA, split checkpoints | 44.83 tok/s | 34.47 tok/s | 10.56 tok/s |
| Macro-MoE + WY DeltaNet | 4-query union-block `i8mm` sparse FlashAttention, VTCM Macro-MoE, Chunkwise WY DeltaNet (`C=64`) | 50.04 tok/s | 48.57 tok/s | 9.51 tok/s |
| Fused mHC + Adaptive Split | Layer-once quantized reuse, ping-pong Macro-MoE, 32-ch 2D-`l2fetch` fused mHC, auto-adaptive Dual-Chip split | **58.56 tok/s** | **54.56 tok/s** | **10.06 tok/s** |
| **v1.1 Adaptive Loop + Unified MoE** | `22.8 MiB Q4LP` sidecar (`40->72` layers, `1.00x` KV), unified `B=1..4` NPU MoE, `seen_in_step`, Loop-Aware MTP | **58.56 tok/s** | **54.56 tok/s** | **9.48-10.00 stock / 7.98-9.22 Auto** |

### Adaptive Recurrent Depth (`v1.1`, 40 -> 72 Effective Layers in 1.00x KV RAM)

Measured on **Honor Magic7 Pro** (`--dense qwen4_dense_q4.bin --npu --threads 8 --cache-mb 2048 --mtp 2 --spec-p 2 --chat --gen 100`, greedy, 4 s cool-down between runs, zero base-weight edits):

| Prompt / Mode | Avg Passes (`T_avg`) | Effective Layers | Decode Speed | MTP Accept | Expert Cache Hit | Notes |
|---|---:|---:|---:|---:|---:|---|
| Prose / Stock (`Off`) | `1.00x` | 40 | **9.48 tok/s** | 67.2% | 78.5% | `sh_exp = 0.0 ms`, unified `B=1..4` NPU MoE |
| Prose / Adaptive (`Auto`, Strict MTP) | `1.64x` | ~50 | **9.22 tok/s** | 71.2% | 84.8% | Only `-2.7%` vs Stock, `sidecar = 1.04 ms/tok` |
| Prose / Full (`3x`, Strict MTP) | `3.00x` | **72** | **7.01 tok/s** | 77.6% | 85.3% | `+7.5%` over stock MTP (`6.52 tok/s`), `verify -13.1%` |
| C11 Code / Stock (`Off`) | `1.00x` | 40 | **10.00 tok/s** | 75.8% | 70.2% | `100 ms/tok`, `moe_iow = 39.7 ms/tok` |
| C11 Code / Adaptive (`Auto`) | `1.84x` / `1.98x` | ~53-56 | **7.98 / 7.91 tok/s** | **87.5%** *(Strict)* | 73.4% | `+17.5%` over initial batched loop (`6.79 tok/s`) |
| C11 Code / Full (`3x`) | `3.00x` | **72** | **6.42 tok/s** | **91.5%** *(Strict)* | 77.8% | `+9.2%` over initial `3x` (`5.88 tok/s`), `-17.9%` UFS misses |

*Strict Loop-Aware MTP (`margin=0.80, k2=3.0/1.6`) activates automatically whenever `loop_mode != off` and verified **100% token-for-token identical** to `--mtp 0` on macOS (`--loop-mode auto`, 32 tokens).*

---

## Key Engineering Details

### Zero-SDK Hexagon v79 DSP Backend
The DSP library (`src/qwen4_skel.c`, `145 KB`) compiles directly with upstream LLVM (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp`) and a custom QuRT linker script (`src/hexagon_skel.lds`). At startup, the host opens `libcdsprpc.so` via `dlopen`, votes Turbo+ clocks (`2,112 MHz` HVX, `37.1 GB/s` cold DDR), acquires `8.0 MB` VTCM, and launches a persistent 6-thread HVX pool over `dspqueue`. Every hot kernel is verified with `llvm-objdump` to have **zero HVX register spills**.

### Auto-Adaptive Dual-Chip Prefill
Rather than treating the NPU as a synchronous accelerator while 8 Oryon cores sit idle, prefill runs both chips in parallel across mHC collapse, DeltaNet projections, Full Attention projections, the shared expert, and routed MoE:
- **Fused mHC Collapse:** Computes `down -> SiLU -> up -> sigmoid collapse` inside VTCM in 32-channel tiles with hardware 2D strided `l2fetch`, eliminating `4x` of DRAM intermediate traffic.
- **Ping-Pong Macro-MoE:** Quantizes each layer's activations once into a shared DMA-BUF table so the NPU takes only `128 B` token index lists per expert batch, overlapping slab scatter and cold UFS reads behind Hexagon execution while CPU and NPU steal work from opposite ends of sorted queues.
- **Anti-Windup Adaptive Balance:** Tracks per-operator CPU, DSP, and sync-wait timings and shifts token shares automatically across cold (`4.32 GHz`) and thermally capped (`1.02-1.96 GHz`) CPU clocks, reducing dense sync wait to `0.19-0.34 s` per 2K chunk.

### 128K Context on 12 GB RAM

![128K Context and 33.8 GB Weights in 12 GB RAM](docs/assets/memory-kv-soak.png)

- **Asymmetric `g64` Paged KV:** Packs 32 tokens per `20 KiB` page using symmetric INT8 for rotary keys (`K_rot64`) and zero-shuffle half-split affine INT4 (`g64`) for `K_nope192` and `V256` (`Q*K` cosine `0.999509`, attention output cosine `0.996684`), cutting KV footprint `4.1x` vs INT8 (`420.6 MiB` at 64K, `841.3 MiB` at 128K).
- **Sparse QSA + Union-Block FlashAttention:** Uses flat contiguous INT8 block keys (`132 B/block`) to select top-512 blocks while always pinning the initial sink block and last 64 local tokens. Prefill groups 4 queries into union blocks and computes 2-head x 2-key ARMv8.4 `vmmlaq_s32` dot products with vectorized NEON `exp`.
- **Chunkwise WY DeltaNet (`C=64`):** Uses overflow-safe cumulative log-decay (`G[t] <= 0`) algebraic WY chunking with 4x4 NEON GEMM and register-resident forward substitution (`max_Y_err = 3.2e-7`, `max_S_err = 1.4e-6`), keeping FP16 state accurate across 16K+ tokens.
- **Crash-Safe `.kvswap`:** When Tier-2 RAM is exhausted under OS memory pressure, cold KV pages spill transparently to an immediately `unlink()`-ed temporary file on `f2fs` and read back lock-free via `pread()`, leaving zero orphan files even after an unexpected process kill.

### Lossless Speculative Decoding & Split Output Head
The native 4-bit Qwen4 MTP drafter (`29.7 MB` dense on NPU, 256/256 RAM-pinned experts, dedicated `4.1 MiB` lossless INT8 4K ring KV) shares a load-time permuted 65,536-token shortlist inside the main output head with zero extra `rpcmem`. Dynamic `K=0/1/2` gating skips multi-token verification when draft confidence is low, while full-vocabulary verification splits the `248,320` output rows 50/50 between Hexagon `Q4_OP_Q6_TOP48` (`<= 1.15 KB` DMA) and 8-core Oryon NEON split-plane `Q6S` (verified bit-exact, `48/48` IDs, `max_abs_err = 0.0`).

### Adaptive Recurrent Depth in 1.00x KV RAM (`src/qwen4_loop.h`)
Repeating the 16-layer core (`L12..L27`) up to `3x` normally inflates a 128K KV cache by `1.8x` and multiplies UFS expert I/O. `hexagon-qwen4 v1.1` avoids both penalties:
- **Zero-LoRA `22.8 MiB` `Q4LP` Sidecar:** Packs only the workspace entry and 4 core mixers (BF16 row-major projections, pre-folded single-`tanh` FP32 gates, and zero-centered RMSNorm weights) with fail-closed rejection of non-zero LoRA tensors, requiring zero edits to the 33.8 GB base weights and enabling instant mid-chat `Off | Auto | 3x` switching.
- **`commit_p1` 40-Slot Anchor KV (`0` Extra KV RAM):** Commits Pass 0 (`T=1`) DeltaNet and QSA KV states as the canonical 40-layer anchor (`100%` compatible with `Q4ST` v4 checkpoints) and runs extra passes (`p=1..2`) against a `5.2 KiB` stack snapshot and single-read L1 DeltaNet replay (`deltanet_loop_p1_batch_worker`), adding zero bytes to the 128K KV budget.
- **`Prompt-Split` Prefill & Unified `B=1..4` NPU MoE:** Prefill runs stock 40-layer Dual-Chip speed (`0%` prefill loss), while decode unifies `B=1` (`K=0` and `n_act=1` extra loop passes) with `B=2..4` into `Q4_OP_MOE_Q4_BATCH` (`sh_exp = 0.0 ms`), hides `B=1` `x_proxy` prefetch inside the NPU `attn_hc` shadow, and uses a `1.28 KB` `seen_in_step` bitmap so extra passes never inflate W-TinyLFU frequencies or evict prelude/coda experts.
- **Loop-Aware MTP (`Strict 0.80 / 3.0 / 1.6`):** Rejected drafts cost `2-3x` more inside recurrent loops. Automatically tightening the `K=0/1/2` margin gates when `loop_mode != off` prevents wrong-draft loop escalation, lifting code MTP acceptance from `71.0%` to `87.5%-91.5%`, cutting `3x` UFS misses by `17.9%`, and pushing full `3x` prose decode past `7.0 tok/s`.

### Offline Vision, Embedded Server & Reference Android App
- **On-Demand Multi-Image Vision (`src/qwen4_vision.h`):** Memory-maps the 27-layer Q8 `g64` Qwen4-VL ViT (`481 MB`) once per turn for up to 4 images (`images: [{w, h, b64}, ...]`) with exact cumulative 3D MRoPE + MTP seeding, then unmaps immediately (`0 MB` idle RAM, `0.9933` cosine vs MLX BF16 reference).
- **Embedded HTTP/1.1 + SSE Server (`src/qwen4_serve.h`):** Runs both as a CLI server (`--serve 8765`) and in-process over JNI (`127.0.0.1:8765`, `16 MB` request cap). Provides 128K context, split `Q4ST` v4 checkpoints (`.q4st` + append-only `.kvlog`), live `POST /v1/loop` + per-request `loop_ephemeral` overrides with `loop_t_avg` SSE telemetry, SELinux-safe atomic turn rewind (`POST /v1/state/rewind`, `~35 ms` on `f2fs`), `history_delta` KV injection, Qwen4 reasoning-effort control, native XML `<tool_call>` streaming, isolated `/v1/title` generation, and race-free state deletion (`POST /v1/state/delete`).
- **Standalone Reference Android App (`android/`):** Pure-Java, zero-Gradle `697 KB` offline client (`org.hexagonqwen4.hexa`) bundling `libhexa_engine.so` and `assets/libqwen4_skel.so`. Supports multi-session chat with instant checkpoint switching, streaming `<think>` blocks, on-device image and document (`.txt`, `.md`, `.pdf`) input, live `4-bit`/`8-bit` dense, MTP, and persistent `Loop: Off | Auto | 3x` controls with per-message depth telemetry (`· 1.7x`), a Markdown `system.md` / `skills/*.md` workspace, and optional local Web, Files, and Shizuku v13 shell tool calling with 1-tap approval for write/shell actions.

---

## Build & Run

![Zero-SDK LLVM Pipeline and 665 KB Standalone APK](docs/assets/zero-sdk-apk.png)

### Prerequisites

- **Hexagon DSP skeleton:** Upstream LLVM/Clang + `ld.lld` with Hexagon target support.
- **Android CLI & APK:** Android NDK r27 (`aarch64-linux-android35-clang`), Android SDK Build-Tools 36 (`aapt2`, `d8`, `zipalign`, `apksigner`), OpenJDK 21.
- **macOS CLI:** Apple Clang (Xcode Command Line Tools).

### 1. Build the Hexagon v79 DSP Skeleton

```bash
mkdir -p build
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp \
  -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
  -c src/qwen4_skel.c -o build/qwen4_skel.o

ld.lld -shared -T src/hexagon_skel.lds -soname libqwen4_skel.so \
  -o build/libqwen4_skel.so build/qwen4_skel.o
```

### 2. Build the Android APK

```bash
cd android && zsh build_apk.sh
# Produces android/build/Hexa.apk (~697 KB, embedding libhexa_engine.so and libqwen4_skel.so)
adb install -r android/build/Hexa.apk
```

Override `ANDROID_HOME`, `ANDROID_NDK_HOME`, or `JAVA_HOME` if your toolchains live in non-default paths. A local debug keystore is generated automatically on first build.

### 3. Build CLI Binaries

```bash
# Android ARM64 (Snapdragon 8 Elite / ARMv8.4+ i8mm + bf16)
aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 \
  -Wall -Wextra src/qwen4_engine.c -lm -ldl -o build/qwen4_android

# macOS Apple Silicon
clang -O3 -mcpu=apple-m4 -Wall -Wextra src/qwen4_engine.c -lm -lpthread -o build/qwen4_mac
```

### 4. Pack Model Weights

Convert a local Qwen4-35B-A3B safetensors directory into 128B/4KB-aligned runtime binaries:

```bash
export QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-oQ4e-mtp
export QWEN4_PACKED_DIR=./packed

python3 scripts/pack_tok.py
python3 scripts/pack_qwen4.py
python3 scripts/pack_mtp.py
python3 scripts/pack_vision.py
python3 scripts/pack_mtp_draft_head.py

clang -O3 src/requant_dense_q4.c -lm -o build/requant_dense_q4
./build/requant_dense_q4 packed/qwen4_dense.bin packed/qwen4_dense_q4.bin
./build/requant_dense_q4 packed/qwen4_mtp_dense.bin packed/qwen4_mtp_dense_q4.bin
```

Copy `packed/` to `/data/local/tmp/qwen4/` on your Android device.

#### Optional: Pack the Adaptive Recurrent-Depth Sidecar (`qwen4_loop.bin`, 22.8 MiB)

`scripts/pack_loop_sidecar.py` uses only standard Python and `numpy` (no `torch`, `mlx`, or `safetensors` package required). Download just the two sidecar files (`loop_adapter_mlx.safetensors` and `loop_adapter_mlx.json`, ~45 MB) from a compatible zero-LoRA recurrent-depth export:

- **Recommended (`commit_p1` + calibrated `Auto` thresholds):** `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX` (Apache-2.0)
- **Experimental (`default_t3`, 72-slot trained):** `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT)

```bash
python3 scripts/pack_loop_sidecar.py /path/to/sidecar_dir packed/qwen4_loop.bin
adb push packed/qwen4_loop.bin /data/local/tmp/qwen4/qwen4_loop.bin
```

Once `qwen4_loop.bin` is present in `/data/local/tmp/qwen4/`, the Hexa app automatically reveals the `Loop: Off | Auto | 3x` selector in Settings, and the CLI accepts `--loop /data/local/tmp/qwen4/qwen4_loop.bin --loop-mode auto` (or `t3`).

### 5. Run CLI Benchmarks on Device

> Do not set `LD_LIBRARY_PATH=/vendor/lib64` on Android 15/16, as it breaks system bionic linkage. Set `ADSP_LIBRARY_PATH` only.

```bash
adb push build/libqwen4_skel.so build/qwen4_android /data/local/tmp/
adb shell '
  ADSP_LIBRARY_PATH="/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp" \
  /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 \
    --dense qwen4_dense_q4.bin --npu --threads 8 --cache-mb 2048 \
    --mtp 2 --spec-p 2 --chat --gen 120 \
    --prompt "Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication."
'
```

---

## Repository Layout

| Path | Description |
|---|---|
| `src/qwen4_engine.c` | Core runtime, Linux/Android FastRPC/rpcmem/dspqueue bridge, Asymmetric `g64` KV + `.kvswap`, W-TinyLFU + persistent hot-expert Tier-1 pre-warm, Dual-BF16 Embed/Engram NVMe offload, Row-Split `lm_head`, CLI |
| `src/qwen4_skel.c`, `src/q4_npu_cmd.h`, `src/hexagon_skel.lds` | Zero-SDK Hexagon v75 (`4×HVX`) & v79 (`6×HVX`) HVX-128B kernels (incl. `Q4_OP_Q8_GEMM_LARGE` ViT), 128-byte command protocol, QuRT ELF linker script |
| `src/qwen4_batch.h` | Auto-adaptive & deterministic Dual-Chip prefill, ARMv8.2-A `DOTPROD` / `i8mm` FlashAttention, Chunkwise WY DeltaNet, parallel ordered Macro-MoE, cache-aware `--router-bias`, speculative NVMe/UFS prefetch |
| `src/qwen4_mtp.h` | Native 4-bit MTP drafter, 4K INT8 ring KV, dynamic `K=0..3` + Loop-Aware MTP gate, shared 65K shortlist verification |
| `src/qwen4_loop.h` | `22.8 MiB Q4LP` zero-LoRA recurrent-depth sidecar loader, `commit_p1` workspace entry, 4 core mixers, syndrome early-exit (`Auto`/`T2`/`T3`) |
| `src/qwen4_vision.h` | Dual-Chip NPU+CPU Q8 `g64` & Q4 `Q4VS` v2 27-layer Qwen4-VL ViT encoder |
| `src/qwen4_serve.h` | Embedded HTTP/1.1 + SSE server, Leviathan lossless speculative rejection sampling (`temp > 0`), JNI bridge, atomic split checkpoints, `/v1/loop` + `loop_ephemeral`, `history_delta` KV handoff, tool-calling parser |
| `src/qwen4_tok.h`, `src/requant_dense_q4.c`, `src/pack_*_fast.c` | Zero-dependency BPE tokenizer (unified Qwen4 chat templates), 4-bit dense requantizer, zero-`numpy` C packers for Engram & Vision |
| `qwen4-serve`, `scripts/qwen4_launcher.py` | Interactive VENTUNO Q server launcher with weight downloads and preset selection |
| `scripts/` | Cross-build ([`build_ventuno_v75.sh`](scripts/build_ventuno_v75.sh)), BF16 NVMe downloaders ([`download_embed_bf16.py`](scripts/download_embed_bf16.py), [`download_engram_bf16.py`](scripts/download_engram_bf16.py)), bilingual shortlist ([`ventuno_zh_shortlist.py`](scripts/ventuno_zh_shortlist.py)), weight packers (`pack_*.py`) |
| `tests/` | VENTUNO Q 4-task benchmark script ([`bench_ventuno.sh`](tests/bench_ventuno.sh)) and ARM kernel/I/O verification suite ([`ventuno_kernels.c`](tests/ventuno_kernels.c)) |
| `docs/` | VENTUNO Q Hexagon v75 port guide & full benchmarks ([docs/VENTUNO_Q_V75.md](docs/VENTUNO_Q_V75.md)), model spec ([docs/qwen4-spec.md](docs/qwen4-spec.md)), and upstream Turkish engineering log ([docs/README.md](docs/README.md)) |

---

## License

[MIT](LICENSE)
