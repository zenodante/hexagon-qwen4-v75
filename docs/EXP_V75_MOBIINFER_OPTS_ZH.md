# 实验分支归档：`exp/v75-mobiinfer-opts`（MobiInfer v0.5.9–v0.5.12 优化移植与实板评估）

> **分支状态：仅归档，不合并到 `main`**
>
> - **基线提交**：`main` @ `f98e4e8`（默认最快服务配置 `v75-demand`：`qwen4-stock-packed`，4 专家 `k=4 + Eq.4`，`T1=2048 MiB` / `T2=6144 MiB`，`--lm-split 100`，`--mtp 2`，`--spec-p 4`，`Q4_ADAPTIVE_PREFETCH=1 Q4_DEMAND_FIRST=1`）
> - **实验提交**：`exp/v75-mobiinfer-opts` @ `c8ea4d7`
> - **实板平台**：Arduino VENTUNO Q（QCS8275 / Hexagon v75 / `4×HVX-128B` / `8 MiB VTCM` / 14 GiB RAM / NVMe）
> - **决策结论**：端到端纯收益仅约 **+0.2% ~ +1.3%**（解码四任务均值 `16.88 → 16.91 tok/s`，墙钟 `32.79s → 32.37s` `-1.3%`；2K 预填 `+1.2% ~ +2.1%`；4K Needle 稀疏 QSA 预填 `+1.7% ~ +4.9%`）。在现有 `Q4 g64` 权重下，解码已受限于 QCS8275 物理 DDR 带宽与 NVMe 专家缺失等待，投入 7 个文件近 500 行优化代码的收益过小，**不合并到 `main`**。
> - **唯一合入 `main` 的修复**：`src/qwen4_openai.h` 中 `oai_sb_append_json_str` 的 RFC 3629 UTF-8 截断防护（修复 `max_tokens` 截断多字节中文字符时输出非法 UTF-8 JSON 导致严格 JSON 解析器报错的 bug）。

---

## 1. 调研背景：MobiInfer `e57f43b5` → `v0.5.12` (`5b8b26ae`) 适用性筛选

对上游 `IPADS-SAI/Mobiinfer-Android` 在 `v0.5.9–v0.5.12` 的主要改动按 Hexagon v75 硬件能力筛选如下：

| 上游优化 / PR | v75 适用性 | 说明 |
| --- | :---: | --- |
| HMX 权重量化反解 `Q6_Wh_vlut16_VbVhR`（`#198`/`#439`） | **可移植** | 替代 v75 上较慢的 `vunpack` + `Vhf_equals_Vh`，本分支已实施 |
| HVX 单指令 `Q6_Vub_vlsr_VubR` 高半字节解包 | **可移植** | 消除 113 处 `vlsr + vand` 双指令，本分支已实施 |
| GDN 无除法 FP32 WY 2-pass Verify（`#401`） | **可移植** | 减少 `B=2..4` 投机验证时的状态读写趟数，本分支已实施 |
| 长提示尾段 Prefill-Warm + 近因斜坡（`#398`） | **可移植** | 按 `M >= 128` 分段生效，本分支已实施 |
| SAM + MTP 协同门控 / 隔离 `p_geo_ema`（`#382`/`#395`） | **可移植但负收益** | 实测对 `c`/`json` 有 `-0.4 tok/s` 回落，改为显式开关默认关闭 |
| 非流式/流式 JSON UTF-8 截断防护（`#493`） | **Bug 修复** | 已单独 cherry-pick/合入 `main` |
| `IQ2_NL_G16` / `IQ3_NL_G16` 原生 `UE5M3` 权重（`#408`–`#462`） | **高收益、需新权重** | 专家体积从 1,856 KiB 降至 960/1,344 KiB，可打破 T1+T2 容量墙；需权重转换流水线，列为后续独立项目 |
| 分块专家池 `chunk_paging` / `extended_prepare` / `W=192` | **不适用 v75** | 硬件依赖 `dma64`（上游硬限定 `arch > 79`），v75 仅支持 32-bit FastRPC VMEM |
| `Q2_K` 零溢出点积 / `v79+` 专有 HVX 指令 | **不适用 v75** | 受 `__HVX_ARCH__ >= 79` 限制 |

---

## 2. 本分支实施的 5 项改动与开关

| # | 改动项 | 涉及文件 | 环境变量开关（默认） | 微基准 / 局部收益 |
| :---: | --- | --- | --- | --- |
| 1 | **HMX Q4 `vlut16` FP16 反量化** | `src/qwen4_hmx_fp16.h` (`hmx_f16_pack_w_q4`, `hmx_f16_pack_w_q4_tile32`) | 默认开启（无额外开关） | 2K HMX DSP `-211 ~ -253 ms`（`-2.9% ~ -3.4%`）；4K HMX DSP `-411 ~ -438 ms`；128-tok 64-bit 哈希逐位一致 |
| 2 | **HVX 单指令 `Q6_Vub_vlsr_VubR`** | `src/qwen4_skel.c`（113 处替换） | 默认开启 | CLI `moe_npu` 由 `2.6 ms/tok` 降至 `2.0–2.3 ms/tok`（`-12% ~ -23%`） |
| 3 | **无除法 FP32 WY 2-pass NEON GDN Verify** | `src/qwen4_batch.h` (`deltanet_batch_worker`, `B=2..4`) | `Q4_GDN_WY_DEC`（默认 `1`，设 `0` 回退） | CLI `la_state` 由 `4.6 ms/tok` 降至 `4.2 ms/tok`（`-8.7%`） |
| 4 | **长提示尾段 Prefill-Warm + `1×..4×` 近因斜坡 + 短提示共享专家重叠** | `src/qwen4_batch.h` | `Q4_PF_TAIL_WARM`（默认 `1`）、`Q4_PF_SH_MIN_M`（默认 `32`） | 4K 第 2 块 `cpu_pread` `1.08s → 0.95s`（`-12%`） |
| 5 | **SAM+MTP 协同门控（可选）+ UTF-8 JSON 截断防护** | `src/qwen4_sam.h`, `src/qwen4_mtp.h`, `src/qwen4_serve.h`, `src/qwen4_openai.h` | `Q4_SAM_SYNERGY`（默认 `0`）；UTF-8 校验常开 | 修复 `zh` `max_tokens=112` 严格 JSON 解析失败（**此项已合入 `main`**） |

---

## 3. 实板验证与配对 A/B 数据

### 3.1 安全性与正确性校验
- `audit-htp-safety.py --src-dir src`（外部 HTP 安全审计脚本）: **`0 ERROR(s), 0 WARN(s)`**
- `test_v75_verify`（VENTUNO Q 板端）: **`failures=0`**（3.31 GiB FastRPC IOVA 映射通过）
- 128-tok `Q4_PREFILL_CHECK=1`（`Q4_PF_TAIL_WARM=0 Q4_PF_SH_MIN_M=128`）：与 `main` 的 64-bit `hidden`（`2cff12d68b19a6f5`）、`recurrent`（`9ccd53ce2cb798fd`）哈希及首字 logit（`18.4501`）**逐位完全一致**
- 4K Needle 稀疏 QSA 召回：两组均精确生成 `849271.`（8/8 Gen IDs `[220,23,19,24,17,22,16,13]` 一致）

### 3.2 2K / 4K Direct FP16 HMX 预填充配对 A/B（`qwen4-stock-packed`，`k=4 + Eq.4`）

| 场景 | `main` (`f98e4e8`) | `exp/v75-mobiinfer-opts` (`opt-v3`) | 变化 |
| --- | ---: | ---: | ---: |
| **2K HMX 预填（配对）** | `12.53–12.56 s`（`163.04–163.43 tok/s`） | **`12.28–12.41 s`（`165.05–166.73 tok/s`）** | **`+1.2%` ~ `+2.1%`**（HMX DSP `-211 ~ -253 ms`） |
| **4K Needle 稀疏 QSA 预填** | `26.41–27.33 s`（`149.89–155.10 tok/s`） | **`25.96–26.04 s`（`157.28–157.78 tok/s`）** | **`+1.7%` ~ `+4.9%`**（HMX DSP `-411 ~ -438 ms`，已超 README `156.12 tok/s`） |

### 3.3 三轮正反交错 `v75-demand` 四任务 API 解码 A/B（`main` vs `opt-v3`）

| 版本 | `en` | `zh` | `c` | `json` | 四任务中位均值 | 四请求预填合计 | 四请求墙钟中位 | JSON 校验 | 严格 UTF-8 解析 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `main` (`f98e4e8`) | 15.44 | 16.09 | 17.80 | 18.18 | **16.88 tok/s** | 7.63 s | 32.79 s | 3/3 | 失败（`zh` 截断需容错） |
| **`opt-v3`** | 14.47 | **17.62** | 17.51 | 18.06 | **16.91 tok/s** | **7.61 s** | **32.37 s** | **3/3** | **3/3 严格通过** |

---

## 4. 消融教训与踩坑记录（供后续参考）

1. **`Q6_V_valign_VVR(..., 64)` 在 `hmx_f16_pack_w_q4` 中的拼接错误**
   - 最初在组装偶数/奇数半字节 LUT 输出时误用 `Q6_V_valign_VVR(v_hi, v_lo, 64)`，导致 2K 预填首字 logit 明显漂移。
   - 修正为 `Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), ...)` 后，128-tok 64-bit `hidden`/`recurrent` 哈希立即与 `main` 逐位一致。
2. **短提示（`M < 128`）盲目扩大 Tier-2 Prefill-Warm 上限导致缓存污染**
   - 早期将所有提示词的 Tier-2 prefill-warm 上限放开至 128 槽，实测 4 任务解码均值反从 **`17.13` 跌至 `16.70 tok/s`（`-2.5%`）**：原因是短提示中大量 1-hit 专家过早填满每层 89 槽 Tier-2，挤掉了真正高频的热专家。
   - 改为 `M < 128` 维持 64 槽保守上限、`M >= 128` 才启用 128 槽 + `1×..4×` 尾段近因斜坡后，4K 预填提速且短提示回归消除。
3. **`Q4_SAM_SYNERGY` 提高冷 SAM 门槛在代码/JSON 场景负收益**
   - 当 `p_geo_ema >= 0.65` 时将冷 SAM 最小匹配长度从 5 提到 6，导致重复度高的 `c`/`json` 场景错失早期 SAM 命中，3 轮交错实测回落约 **`-0.4 tok/s`**。因此改为默认关闭（`Q4_SAM_SYNERGY=0`）。
4. **为什么纯算子优化只能挤出 ~1%？**
   - 在 `qwen4-stock-packed`（Q4 g64，每专家 1,856 KiB）下，稠密层 `Q4_TILE32_DMA`（42.5 GB/s）与输出头 `Q6_TILE32_DMA`（46.9 GB/s）已跑在 QCS8275 `51.2 GB/s` 物理 DDR 带宽的 ~90%。
   - 解码关键路径约 45% 卡在 **NVMe 专家缺失等待（`moe_iow ≈ 16–20 ms/tok`）** 和 **Tier-2 CPU 专家计算（`moe_t2c ≈ 7–8 ms/tok`）**；即便把 NPU 专家计算再砍 20%（`-0.5 ms/tok`），折算到 59 ms/tok 的端到端周期也只占不到 1%。

---

## 5. 同期对照：MobiInfer `v0.5.12` 在同一块 VENTUNO Q 实测摘要

为确认差距来源，同期将上游 MobiInfer `v0.5.12`（`5b8b26ae`，HTP ABI v8）交叉编译并在同一块 VENTUNO Q 上实测（8 专家，`O_DIRECT=1`，完整数据见工作区归档 `results/2026-12-25/mobiinfer-v75-v0.5.12/README.md`）：

| 引擎 / 配置 | 8 专家纯 target Decode | 8 专家 + 投机 Decode | 4K Prefill | 关键瓶颈 |
| --- | ---: | ---: | ---: | --- |
| MobiInfer `e57f43b5` (`Q2_K` W=24) | `3.69 tok/s` | `4.09 tok/s` (DFlash2 d=2) | `46.41 tok/s` | 无 `dma64`，小窗同步读盘占 60%–65% |
| MobiInfer `v0.5.12` (`Q2_K` W=32) | `4.05 tok/s` | **`4.66 tok/s`** (需 `LLAMA_MOE_OWNERSHIP_GROUP=40`) | `48.75 tok/s` | 同步 `pmgmt` `147.7 ms/tok` (59.5%)；纯 DSP `66.2 ms/tok` |
| **本项目 `hexagon-qwen4` (`main`)** | **`9.71–9.94 tok/s`** (Stock Q4 g64) | **`11.20–12.17 tok/s`** (k=8 + MTP K=2) / **`16.9 tok/s`** (k=4 生产档) | **`155–158 tok/s`** (4K HMX QSA) | Tier-1 FastRPC + 4–6 GiB 主机 RAM Tier-2 + 异步预取 |

**注**：MobiInfer `v0.5.12` 在 v75 上默认将 `ownership_group` 从 `40` 改为 `1`（按层 40 块小 arena），导致 `llama-speculative-simple` 加载 286 MB DFlash2 草稿时因 32-bit VMEM 碎片化而 `fastrpc_mmap failed`，需显式传 `LLAMA_MOE_OWNERSHIP_GROUP=40` 才能跑通 `W=32` 投机解码。

---

## 6. 复现方式与后续方向

### 在本实验分支编译与测试
```bash
# 切到本分支（或直接使用工作树 experiments/v75-mobiinfer-opts）
git checkout exp/v75-mobiinfer-opts

# 交叉编译 VENTUNO Q (Hexagon v75) 目标产物
bash scripts/build_ventuno_v75.sh

# 在 VENTUNO Q 上可按需关闭单个特性做消融对照
Q4_GDN_WY_DEC=0 Q4_PF_TAIL_WARM=0 Q4_PF_SH_MIN_M=128 ...
```

### 后续真正能突破 20+ tok/s（或恢复 8 专家高速运行）的方向
不再继续在现有 Q4 g64 上抠 1% 级别的微算子，而是转向**降低专家字节体积**以打破 32-bit FastRPC + 14 GiB RAM 的容量与 I/O 墙：
- 引入原生 **`IQ2_NL_G16`（~960 KiB/专家）** 或 **`IQ3_NL_G16`（~1,344 KiB/专家）** 量化布局（基于 `UE5M3` 查表），可将 T1+T2 专家驻留覆盖率从当前 Q4 g64 的 **46.5%** 提升至 **~70%**，同时将单次 NVMe 缺失读取量腰斩。
