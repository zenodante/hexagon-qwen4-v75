# DeepSeek-V4.1-Flash-1214 (2-bit) VENTUNO Q — V13 复盘优化与板端验收执行报告

- **执行日期**：2026-12-30
- **硬件平台**：Arduino VENTUNO Q（`Qualcomm QCS8275`：2×Cortex-A78C @ 2.11 GHz + 2×Cortex-A78C @ 2.36 GHz + 4×Cortex-A55 @ 1.96 GHz，Hexagon v75 HVX/HMX NPU w/ 8 MiB VTCM，16 GB LPDDR5 [~14 GiB 可用]，PCIe Gen4 NVMe SSD）
- **基线参照**：V12 归档提交 `af6f27d` / 代码提交 `9ae12c5`（分支 `exp/v75-ds41-flash-2bit`），严格对照 [`V12_REVIEW_V13_ZH.md`](V12_REVIEW_V13_ZH.md) 全部 6 个章节的止损闸门与统计口径
- **审计脚本与原始日志**：
  - 全量统计与代码/数字质量审计：[`scripts/audit_v13_results.py`](../../../scripts/audit_v13_results.py)
  - 12 文档独立多域 NLL 审计：[`scripts/make_v13_holdout.py`](../../../scripts/make_v13_holdout.py) · [`scripts/analyze_nll_v13.py`](../../../scripts/analyze_nll_v13.py) · [`runs/v13-sec4/holdout/nll_summary_v13.txt`](runs/v13-sec4/holdout/nll_summary_v13.txt)
  - 微基准与探针日志：[`runs/v13-probe/`](runs/v13-probe/)（`p1_iq1m_v13.log`、`p2a_15restarts.log`、`p2ab_verify.log`、`p2b_ram_5tps_v2.log`）
  - Sec 4 质量 / 数值一致 / Cold4 / Suffix Macro-Prefill 日志：[`runs/v13-sec4/`](runs/v13-sec4/)
  - Sec 6 顺序平衡 3-rep 热稳态核心验收（52 组）：[`runs/v13-accept/`](runs/v13-accept/)（含 `env_telemetry.csv`、`master.log`）
  - Sec 6 常驻 Server 验收：[`runs/v13-server/`](runs/v13-server/)（`server_test.log`、`server.log`、`env.log`）

---

## 0. 执行摘要与门控判定总览

本轮严格按照 `V12_REVIEW_V13_ZH.md` 的优先级、止损闸门与反自欺口径，完成了所有 6 个章节的板端实测、代码落地与全量审计。**结论总览如下**：

| V13 章节 / 任务 | 门控 / 验收判定 | 核心实测结果 | 处置动作 |
|---|---|---|---|
| **Sec 2 — P1: `IQ1_M` 12-bit 折叠 32 KiB LUT** | **未达 ≥4% 闸门（REJECT）** | L0 真权重 12-bit 索引熵 `11.82/12.00 bits`（`28.3 KiB`），4T A78C 冷环反而 **`-1.63%`**；混合 qtype 真实时间占比 `IQ1_M=53.2%`，净收益 **`+0.00%`（全启用）/`+0.44%`（仅 GU）** | **不合入默认路径**；仅保留 `DS41_TYPE_IQ1_M_FOLDED=103` 于微基准 |
| **Sec 3A — P2A: `dense+head+engram` 两档根因与修复** | **部分达成（诚实收口）** | 定位 V12 `qwen4_skel.c` 手写字节偏移 Bug（向 `latency` 写入 `460,551 us` 且 `set_core/bus_params=0`），修复为 SDK `DCVS_v3`；发现 `usleep(9000)` 导致 CPU3/DDR OPP 跌档，改为 `npu_exec_head` 连续 busy-spin。**24 vs 23 稳态对照证实**：`head-spin` 在快/慢两档均稳定省 **`-0.61 ~ -1.05 ms/tok`**，但跨进程两档概率（`52.2%` vs V12 `66.7%`）由主机 DDR 互联 OPP 决定，无法仅凭 CDSP 投票消除 | **保留** SDK `DCVS_v3` 修复与 `--npu-head-spin`（稳定 `-0.65 ms/tok`），**不宣称**消除 `+6.5 ms` 两档总线跳变 |
| **Sec 3B — P2B: A55 Partial `gate/up` Work-Stealing** | **重大突破（PASS，合入默认 `fast`）** | 4×A55 按 256 行块偷跑最后 1 个 RAM-hit 专家的 `gate+up+SiLU+Q8_K`（`cap=9/9, mode=2`，覆盖 `full_hit + 1_miss`），4×A78C 原子抢占余块并做 `down`。冻结 KV 逐比特 **`0.00000` 一致**；端到端 `moe_hit` 直降 **`-19.7 ms/tok`**，`het_wait = 1.3 ms`，零 I/O 反跳，热稳态 `v13_partgu` **全 4 任务 ≥ 3.01 tok/s**（均速 **`3.054 tok/s`**，`P95 -7.2~-18.9 ms`） | **合入默认 `fast`（V13 Fast）**，保留 `fast-v12` 与 `standard` 回滚预设 |
| **Sec 4A — GGUF 官方 127,741-Merge BPE 修复** | **100% 治愈（PASS）** | 查明 V12 `lru_eict` / `48 TOP SDRAM` / `LPDPR5X` / `intervalIs` 系 `ds41_meta.h` 贪心最长前缀分词器未加载 GGUF BPE merges 所致。重写官方 GPT-2 BPE + DeepSeek-V3/V4 预分词器后，`code_gen` + `code_sys` 原始输出直接执行 **`6/6 = 100% PASS`**，`num_summary` 规格/单位 **`19/19 = 100% exact`**（`Fast` 与 `k=6` 全满分） | **合入默认分词器**，保留 `--tok-legacy` 回退开关 |
| **Sec 4B/4C — 数值一致 / 状态拆分 / Cold4 2×2** | **PASS** | `/v1/status` 拆分为 `routing_deterministic: true` 与 `full_output_reproducible: false`；`Cold4` 2×2 同温消融证实确定性默认 `t066_r00`（`3.07 / 3.07 tok/s`，`P95 362–366 ms`）速度与尾延迟均最优 | **保持确定性 `t066_r00` 默认**，Web UI 与 TUI 保持 **0 CJK 纯英文** |
| **Sec 4D — Suffix Macro-Prefill (`start_pos > 0`)** | **13/13 完胜（PASS）** | 跨越 128-SWA 与奇偶 CSA2 边界 13/13 点 `top1_match=1, dec1_match=1`；在 `prefix ∈ {104,105,512,2048} × delta ∈ {32,54,78,162}` 全矩阵同时击败 `incr_B4`（**1.28–3.13×**）与 `full_macro`（**1.11–12.16×**） | **接入 Server 多轮主路径**，`incr_prefill_max` 由 `48` 下调至 **`16`** |
| **Sec 4E — 12 文档独立多域 NLL 评估** | **诚实收口（PASS）** | 4 域 × 3 文档（372 步配对 decode）：`V13 Fast vs k=6` **`+1.78%`（DocBoot 95% CI `[-2.35%, +5.81%]`）**，`V11 vs k=6` **`+0.22%`（`[-3.58%, +3.99%]`）**，CI 均覆盖 0 且高度重叠 | **不宣称 Fast NLL 优于 V11**，如实定位为“置信区间内质量持平、速度大幅领先” |
| **Sec 5 — `5 tok/s` 全常驻 RAM 门控** | **NO-GO（物理证伪）** | 40 层真实 Fast 轨迹（135 exp/tok，0 SSD I/O）：`4×A78C` = `296.2 ms (3.38 tok/s)`；`+A55 PartGU 9/9` = **`268.3 ms (3.73 tok/s)`**；`+HVX 1 exp/L` 真实拷贝 **`336.7 ms (2.97)`**、零拷贝理想上界 **`302.7 ms (3.30)`**，均远超 `200 ms` 门控线 | **正式终止单 token `5 tok/s` 幻觉**，明确需真草稿模型（MTP/EAGLE）才能突破 `3.7 tok/s` 物理墙 |
| **Sec 6 — 3-rep 热稳态验收 & 常驻 Server** | **分项达标（详见下表）** | **常驻 Server Fast 均速 `3.08 tok/s`（4/4 Fast 回合 `3.00–3.14 tok/s`）**；CLI 热稳态 `v13_partgu` 12/12 原始均速 **`3.054 tok/s`（4/4 任务 ≥ 3.01）**；`v13_fast` 11/11 洁净均速 **`3.045 tok/s`**（原始 12/12 `2.962` 因 `en_qa r1` 遭遇 `apt-daily.service` 抢占 `31.84s` CPU），同档快/慢两档均 **`> 3.00 tok/s`（`3.068 / 3.019`）** | **全量原始数据与 `journalctl` 证据完整归档** |

### 3 tok/s 达标口径逐项核对（严格按 Sec 6 拆开声明）

- **常驻 Server Fast `>= 3.0 tok/s`**：**PASS** — 3 个 256-tok 回合 `3.11 / 3.00 / 3.14 tok/s`（均值 **`3.08 tok/s`**），短 delta 回合 `3.03 tok/s`（全部 4/4 Fast 回合 ≥ `3.00 tok/s`）。
- **CLI 热稳态 4 任务均速 `>= 3.0 tok/s`**：
  - `v13_partgu`（12/12 原始未剔除）：**PASS**（**`3.054 tok/s`**，`327.42 ms/tok`，vs `v12_fast` `2.930 tok/s` 提升 **`+4.2% / -13.85 ms/tok`**）。
  - `v13_fast`（12/12 原始未剔除）：`2.962 tok/s`（受 `en_qa r1` 外部 `apt-daily.service` 抢占 `31.841s` CPU 拖累，`439.9 ms/tok`）；**11/11 洁净运行**：**PASS**（**`3.045 tok/s`**，`328.35 ms/tok`，`P95_med = 368.2 ms`）。
- **CLI 热稳态 4 个核心任务全部 `>= 3.0 tok/s`**：
  - `v13_partgu`（12/12 原始）：**PASS**（`en_qa=3.059`, `zh_qa=3.137`, `num_summary=3.015`, `code_gen=3.008 tok/s`）。
  - `v13_fast`（11/11 洁净）：**3/4 达标**（`zh_qa=3.116`, `num_summary=3.050`, `code_gen=3.026`；`en_qa=2.968` 因 2/2 洁净轮次均落入 SLOW NPU 总线档位 `+6.5 ms`）。
- **CLI 最慢单次运行 `>= 3.0 tok/s`**：**未达标** — 任何落入主机 SLOW DDR OPP 档位（`dense+head ~85 ms`）且命中率最低的单次 CLI 运行落在 `337.4–339.1 ms/tok`（`2.95–2.96 tok/s`），这是无内核 `devfreq/icc` 控制权时的客观硬件边界。

---

## 1. Priority 1（Sec 2）：`IQ1_M` 12-bit 折叠 32 KiB LUT — 板端实测与止损淘汰

根据 `V12_REVIEW_V13_ZH.md` 第 2 节，我们在 [`src/ds41_quants.h`](../../../src/ds41_quants.h) 实现了 `DS41_TYPE_IQ1_M_FOLDED = 103`（每 12-bit 网格 ID 查 8 字节 `int8x8_t` 表，表总长 `4096 × 8 = 32 KiB`，保持 `iq1_m` 16×3 块结构不变），并在 [`src/ds41_microbench.c`](../../../src/ds41_microbench.c)（`--only iq1m_v13`）中用 **L0 真实权重** 完成了熵分布、位级一致性、1T/2T/4T 冷环与 40 层真实混合 qtype 时间占比验证（原始日志：[`runs/v13-probe/p1_iq1m_v13.log`](runs/v13-probe/p1_iq1m_v13.log)）：

1. **真实 L0 `IQ1_M` 12-bit 索引分布**：
   - `unique_12bit_IDs = 4096 / 4096`（全覆盖），信息熵 **`11.82 / 12.00 bits`**，等效工作集 **`3,626` 项 = `28.3 KiB`**。
   - **位级一致性**：真实 L0 Expert 0 `gate` 与 `down` 均为 **`bit_diff = 0, max_err = 0.00e+00`**。
2. **L0 `IQ1_M` 16-Expert 冷环线程扩展（ms/expert）**：

| 线程配置 | 原始 `IQ1_M` (ms) | 折叠 32 KiB LUT (ms) | 变化 | 仅 GU 折叠混合版 (ms) | 变化 |
|---|---:|---:|---:|---:|---:|
| **1T A78C** | `5.341` (`gu=3.596, dn=1.745`) | `5.032` (`gu=3.304, dn=1.728`) | `+5.78%` | `5.049` | `+5.47%` |
| **2T A78C** | `3.006` (`gu=2.019, dn=0.988`) | `2.584` (`gu=1.702, dn=0.881`) | `+14.06%` | `2.690` | `+10.52%` |
| **4T A78C（实际运行态）** | **`1.370`** (`gu=0.934, dn=0.436`) | **`1.392`** (`gu=0.926, dn=0.466`) | **`-1.63%` 退化** | **`1.363`** | **`+0.53%`** |

3. **40 层真实 Fast 混合 qtype 冷环墙钟占比与 ≥4% 止损闸门**（137 exp/tok）：
   - `IQ1_M`（L00）：`gu=0.850, dn=0.406, full=1.256 ms` → Fast 加权占比 **`53.2%`（`88.5 ms`）**
   - `IQ2_XXS`（L09）：`gu=0.764, dn=0.382, full=1.146 ms` → **`25.6%`（`42.5 ms`）**
   - `IQ2_XS`（L11）：`gu=0.853, dn=0.418, full=1.271 ms` → **`21.1%`（`35.1 ms`）**
   - **合计基准**：`166.13 ms/tok`；启用 Folded LUT（全量）= `166.13 ms`（**`+0.00%`**）；仅 GU 启用 = `165.39 ms`（**`-0.73 ms, +0.44%`**）→ **远低于 ≥4% 止损线，判定 FAIL**。
   - **根因**：`28.3 KiB` 随机查表工作集占掉 A78C 64 KiB 4-way L1D 近半容量，与 4 核共享 L2/流式权重和 `x_q` 在 4T 高带宽下发生严重的 L1D 组相联冲突与缺失流水停顿（尤其在 `down` 短矩阵上 `0.436 → 0.466 ms` 退化 `-6.9%`）。**严格执行止损：不合入引擎默认路径。**

---

## 2. Priority 2A（Sec 3A）：`dense + head + engram` 两档 `78 ms vs 85 ms` 根因剖析与收口

### 2.1 根因定位
1. **代码级 Bug 确认（V12 `src/qwen4_skel.c`）**：旧版 `set_turbo_power()` 手写了一个裸 `uint32_t` 数组来模拟 `HAP_power_set_DCVS_v3`，实际字节偏移错位——把 `0x00070707`（`460,551 us`）写进了 `latency` 字段，而 `set_core_params=0`、`set_bus_params=0`、`set_sleep_disable=0` 全部失效！
2. **SDK 正确投票与 `mips_bw` 冲突发现**：改用 Hexagon SDK 官方头文件结构体 `HAP_power_request_t`（`HAP_power_set_apptype=COMPUTE` + `HAP_power_set_DCVS_v3`：`dcvs_enable=0`、`core_params=MAX`、`bus_params=MAX`、`sleep_disable=HAP_DCVS_LPM_LEVEL1`），并发现紧接着调用旧版 `HAP_power_set_mips_bw` 会与 `DCVS_v3` 冲突（带 `mips_bw` 时 49 次重启仅 41% FAST；移除 `mips_bw` 后，[`Q4_OP_POWER_PROBE`](../../../src/q4_npu_cmd.h) 返回 `rcs=[0,0,0,0,0,0,0,0]`、`Q6=1497.6 MHz`）。
3. **15 次独立重启揭示 CPU 休眠—DDR OPP 耦合**（[`runs/v13-probe/p2a_15restarts.log`](runs/v13-probe/p2a_15restarts.log)）：
   - 在全部 15 次重启中，CPU3 持续活跃的单片探针 `c0/c1/c2`（`n_mats=1`）**15/15 次**跑在 **`4.85 / 4.87 / 1.26 ms`（`49.3 GB/s` FAST 档）**；
   - 在其中 `6/15` 次重启（R1/4/9/10/11/14）中，调用 `usleep(9000)` 等待的 `full1/2/3` 立刻跌至 **`11.83–11.97 ms`（`45.2 GB/s` SLOW 档）**，紧随其后的 `c0_after` 同步跌至 `5.21–5.32 ms`（`+8.3%`）；
   - 而立刻改用 CPU3 连续 `dq_read_nb` 轮询（零 `usleep`）的 `full_busyspin` 在这 6 次 SLOW 重启中**100% 立即拉回 `-0.45 ~ -0.55 ms`**（`11.92 → 11.42 ms`），且在全部 FAST 重启中消除 **`+0.67 ~ +0.80 ms`** 的 FastRPC IRQ 唤醒开销（host/dsp 差值从 `0.80 ms` 降至 **`0.01 ms`**：`10.89 / 10.88 ms`）。
   - 据此我们将 [`src/ds41_ventuno.c`](../../../src/ds41_ventuno.c) 中的 `npu_exec_head()` 升级为连续 `dq_read_nb` busy-spin（默认 `--npu-head-spin`，支持 `--no-npu-head-spin` 对照）。

### 2.2 Sec 6 热稳态 `N=24 vs N=23` 严格统计判定（诚实收口）
在 Sec 6 48 组热稳态验收（剔除 1 组 `apt-daily` 抢占后为 V12 skel `24` 组 vs V13 skel `23` 组）中，实测两档分布与 `dense+head` 耗时如下：

| 组别（NPU Skel + head-spin） | 有效运行数 | FAST 档次数 (`d+h < 84 ms`) | 总均 `d+h` (`dense / head`) | FAST 档 `d+h` (`head`) | SLOW 档 `d+h` (`head`) |
|---|---:|---:|---:|---:|---:|
| **V12 Skel + 无 head-spin** (`v12_fast` + `v13_partgu`) | 24 | **16 / 24 (`66.7%`)** | `81.07 ms` (`68.70 / 12.36`) | `78.88 ms` (`12.03`) | `85.45 ms` (`13.03`) |
| **V13 Skel + 有 head-spin** (`v13_pwr` + `v13_fast`) | 23 | **12 / 23 (`52.2%`)** | `81.26 ms` (`69.40 / 11.85`) | **`77.83 ms` (`11.33`)** | **`84.99 ms` (`12.42`)** |
| **净差值（V13 − V12）** | — | `-14.5 pp`（统计无显著差） | `+0.19 ms`（受档位抽签主导） | **`-1.05 ms` (`head -0.70`)** | **`-0.46 ms` (`head -0.61`)** |

**科学结论**：
1. **在同档位内**，V13 `head-spin` 100% 确定性地节省 **`-0.61 ~ -1.05 ms/tok`**（`head` 由 `12.03→11.33 ms`、`13.03→12.42 ms`），且 SDK `DCVS_v3` 修复消除了旧代码的非法偏移写入，应当保留。
2. **在跨进程层面**，热稳态下 `+6.5 ms` 两档跳变（`dense 66.5 vs 72.5 ms`、`engram 4.0 vs 4.4 ms`、`head 11.3 vs 12.4 ms`，同比例 `+8.5%` 对应 `49.3 vs 45.2 GB/s` DDR 互联档位）**仍未因 CDSP 用户态 `DCVS_v3` 投票而被消除**（52% vs 67% 仍为系统 DDR OPP 随机档位）。按 Sec 3 纪律，本报告**不将两档消除计入 V13 净收益**。

---

## 3. Priority 2B（Sec 3B）：A55 Partial `gate/up` Block Work-Stealing — 核心热稳态突破

### 3.1 架构设计（消除 V11 `het_wait = 12.6 ms` 根因）
- **为什么 V11 整专家下放给 A55 会卡尾延迟**：V11 将 1 个完整专家（`gate + up + down`）静态分配给 4×A55，但 A55 算完 1 个专家需 `~4.6–5.2 ms`，在 Fast 模式仅剩 `2–3` 个专家时，4×A78C 只需 `~2.4–3.6 ms` 就算完其余专家并空等 A55，造成 `het_wait = 12.6 ms/tok`。
- **V13 Partial `gate/up` 块级 Work-Stealing**：
  - 将当前层**最后一个 RAM-hit 专家**的 `gate + up + SiLU + Q8_K` 切分为 **`9` 个 256 行独立块**（`FF = 2304 = 9 × 256`），每块直接写入私有有序槽 `xq_mid[0..8]`；
  - **异步启动**：在 4×A78C 开始计算前 `n_hit - 1` 个命中专家的同时，4×A55 并发从原子游标 `next_blk` 领取块执行；
  - **原子 Work-Stealing**：4×A78C 算完前 `n_hit - 1` 个命中专家后，**绝不傻等 A55**，而是直接加入竞争 `next_blk` 偷跑剩余块，仅等待 A55 正在扫尾的最后一个 256 行块（`< 0.4 ms`），随后 4×A78C 接管全部 `xq_mid[0..8]` 完成高速 `down` 投影与有序归约；
  - **I/O 零干扰门控**：`--a55-part-gu 9 --a55-part-gu-mode 2` 仅在 **`full_hit`（0 miss）与 `1_miss`（且 `n_hit >= 2`）** 层触发，完全避开 `2+ miss` 高 SSD I/O 层，防止与 NVMe DMA 争抢内存带宽。

### 3.2 冻结 KV 逐比特数值一致性与 `-n 128` 实测扫描
- **冻结 KV + 确定性归约严格校验**（[`runs/v13-sec4/parity/`](runs/v13-sec4/parity/)，`--prefill-macro 0 --prefill-batch 1 --deterministic-merge`）：
  - `cap=0` vs `cap=9 mode=2`：`x_norm_rms=0.181847`、`x0=0.295785`、`x1=-0.113210`、全部 Top-8 logits 与 `margin01=6.81188` **5 位小数逐比特完全一致（`0.00000` 误差）**，证明按块写入有序 `xq_mid[0..8]` 并交由 A78C 做 `down` 不引入任何浮点顺序漂移。
- **真实 Fast 模式 `-n 128` 档位扫描**（最难任务 `en_qa`，hit `66–68%`，SSD `0.38–0.40 GB/tok`，[`runs/v13-probe/p2ab_verify.log`](runs/v13-probe/p2ab_verify.log)）：

| 配置 (`cap / mode`) | Decode (ms/tok) | 速度 (tok/s) | Δ vs `cap=0` | `moe_hit` | `io_wait` | `het_wait` | `P50 / P95` (ms) | A55 块 / A78C 偷块 (`blks/t`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cap=0`（V12 基线） | `345.9` | `2.89` | ref | `124.9` | `37.1` | `0.5` | `341.4 / 384.0` | `0 / 0` |
| `cap=5, mode=1` (仅 `full_hit`) | `341.5` | `2.93` | `-4.4 ms` | `119.4` | `37.5` | `0.2` | `339.6 / 381.4` | `58.0 / 0.0` |
| `cap=6, mode=1` | `336.7` | `2.97` | `-9.2 ms` | `119.2` | `33.9` | `0.7` | `332.4 / 379.9` | `70.7 / 0.0` |
| `cap=9, mode=1` | `337.9` | `2.96` | `-8.0 ms` | `115.5` | `36.8` | `1.0` | `336.9 / 377.2` | `87.4 / 17.3` |
| `cap=6, mode=2` (`full_hit + 1_miss`) | `332.8` | `3.01` | `-13.1 ms` | `113.2` | `36.3` | `1.3` | `327.6 / 379.9` | `158.3 / 5.7` |
| **`cap=9, mode=2`（V13 默认）** | **`328.3`** | **`3.05`** | **`-17.6 ms`** | **`110.4` (`-14.5`)** | **`35.2` (`-1.9`)** | **`1.1`** | **`325.6 / 365.1` (`P95 -18.9`)** | **`188.6 / 57.7`** |

> **关键亮点**：扩展至 `mode=2`（`full_hit + 1_miss`，覆盖每步约 `27.4 / 40` 层）后，`io_wait` 不仅没有反跳反而微降 `-1.9 ms`，`P95` 直降 **`-18.9 ms`**，`het_wait` 仅 `1.1 ms`。

---

## 4. Sec 4：质量修复、分词器纠错、Cold4 2×2、Suffix Macro-Prefill 与 12 文档 NLL

### 4.1 Sec 4A：GGUF 官方 127,741-Merge BPE 修复（彻底治愈 V12 共同拼写错误）
- **根因查明**：V12 报告中 `Fast` 与 `Standard k=6` 共同出现的拼写畸变（`def lru_eict`、`48 TOP SDRAM`、`LPDPR5X`、`intervalIs`）**并非量化或路由退化**，而是旧版 [`src/ds41_meta.h`](../../../src/ds41_meta.h) 仅实现了贪心最长前缀匹配，完全忽略了 GGUF Shard 1 中的 **`127,741` 条 `tokenizer.ggml.merges`** 与 DeepSeek-V3/V4（`joyai-llm`）预分词规则，导致例如 `def lru_evict(` 被错误切分为 `[17856, 113954]` 而非官方 BPE 的 `[65, 6384, 1435]`。
- **修复与 `-n 512` 重测审计**（[`runs/v13-sec4/tok/`](runs/v13-sec4/tok/)，`--tok-legacy` 保留回滚）：

| 测试任务（`-n 512`） | V12 旧贪心分词器 | V13 官方 GGUF BPE (`Fast`) | V13 官方 GGUF BPE (`Standard k=6`) |
|---|---|---|---|
| **`code_gen`**（3 函数原始 Python 直接执行） | `intervalIs` 拼写错误导致失败 | **`3/3 PASS`（100% 原始直跑通过）**，`3.02 tok/s` | — |
| **`code_sys`**（`lru_evict` / `sort_semver` / `topo_sort` 原始直跑） | `lru_eict` 函数名错误导致失败 | **`3/3 PASS`（`def lru_evict` 精确）**，`3.02 tok/s` | **`3/3 PASS`**，`2.05 tok/s` |
| **`num_summary`**（19 项关键硬件指标与单位核对） | `48 TOP SDRAM` / `LPDPR5X` 失真 | **`19/19 exact`（`missing=[]`）**，`2.99 tok/s` | **`19/19 exact`（`missing=[]`）**，`2.07 tok/s` |

### 4.2 Sec 4B / 4C：`/v1/status` 确定性拆分与 `Cold4` 2×2 析因消融
- **确定性口径拆分**：[`src/ds41_serve.h`](../../../src/ds41_serve.h) `/v1/status` 与 `/v1/mode` 显式拆分 `routing_deterministic: true`（路由与 `k` 选择无缓存依赖）与 `full_output_reproducible: false`（默认开启 Direct FP16 HMX macro-prefill 与多线程无序归约，完整复现需 `--prefill-macro 0 --prefill-batch 1 --deterministic-merge`）。
- **`Cold4` 2×2 同温析因消融**（`-n 128`，SoC `41.2–41.4 °C`，NVMe `75.8–77.8 °C`，[`runs/v13-sec4/cold4/summary.log`](runs/v13-sec4/cold4/summary.log)）：

| 配置 (`L5-9 阈值 × cold4_relax`) | `en_qa` (ms/tok → tok/s) | `en_qa P95` | `num_summary` (ms/tok → tok/s) | `num P95` | 备注 |
|---|---:|---:|---:|---:|---|
| **`t066_r00`（V13 确定性默认）** | **`326.1` (`3.07`)** | **`366.3`** | **`325.3` (`3.07`)** | **`362.3`** | 速度最快、尾延迟最低、路由完全确定 |
| `t068_r00`（确定性） | `332.5` (`3.01`) | `371.6` | `328.8` (`3.04`) | `370.8` | 阈值上调后 miss 增加，反慢 `3.5–6.4 ms` |
| `t066_r08`（非确定性 cache-aware） | `328.3` (`3.05`) | `383.0` | `330.4` (`3.03`, SLOW) | `366.5` | 未击败 `t066_r00` 且丧失路由确定性 |
| `t068_r08`（非确定性 cache-aware） | `327.8` (`3.05`) | `365.4` | `330.3` (`3.03`, SLOW) | `367.4` | 同上 |

> **结论**：确定性默认 `t066_r00` 在开启 A55 PartGU 后已全面压过非确定性 `cold4` 变体，继续保持确定性为唯一默认 `fast`。

### 4.3 Sec 4D：Suffix Macro-Prefill（`start_pos > 0`）全边界一致性与 3×4 交叉矩阵
在 [`src/ds41_prefill_macro.h`](../../../src/ds41_prefill_macro.h) 新增 `ds41_prefill_macro_ex(..., int start_pos, ...)`（`start_pos > 0` 时自动设 `ced_end = 0` 与 `cand_cap = M_cap` 保护已有前缀 KV 与奇偶 CSA2 压缩状态），并接入 [`src/ds41_serve.h`](../../../src/ds41_serve.h) 多轮复用路径（[`runs/v13-sec4/suffix/crossover.log`](runs/v13-sec4/suffix/crossover.log)）：

| `prefix` | `delta` | `incr_B4` (s) | **`suffix_macro` (s)** | `full_macro` (s) | 加速 vs `incr_B4` | 加速 vs `full_macro` | 边界一致性 (`top1 / dec1`) |
|---:|---:|---:|---:|---:|---:|---:|---|
| `104`（偶） | `32` | `11.91` | **`6.83`** | `22.50` | **1.74×** | **3.29×** | `1 / 1` PASS（跨 128-SWA） |
| `105`（奇） | `32` | `12.49` | **`7.71`** | `22.17` | **1.62×** | **2.88×** | `1 / 1` PASS（奇起跨 SWA+CSA2） |
| `105`（奇） | `54` | `22.76` | **`17.74`** | `23.70` | **1.28×** | **1.34×** | `1 / 1` PASS |
| `105`（奇） | `78` | `32.34` | **`22.01`** | `24.52` | **1.47×** | **1.11×** | `1 / 1` PASS |
| `105`（奇） | `162` | `74.44` | **`23.80`** | `27.20` | **3.13×** | **1.14×** | `1 / 1` PASS |
| `512` | `32` | `13.19` | **`7.77`** | `36.98` | **1.70×** | **4.76×** | `1 / 1` PASS |
| `512` | `54` | `21.85` | **`10.68`** | `37.34` | **2.05×** | **3.50×** | `1 / 1` PASS |
| `512` | `78` | `32.71` | **`16.83`** | `38.31` | **1.94×** | **2.28×** | `1 / 1` PASS |
| `512` | `162` | `72.50` | **`24.81`** | `38.47` | **2.92×** | **1.55×** | `1 / 1` PASS |
| `2048` | `32` | `13.76` | **`7.98`** | `97.02` | **1.72×** | **12.16×** | `1 / 1` PASS |
| `2048` | `54` | `24.27` | **`10.77`** | `96.60` | **2.25×** | **8.97×** | `1 / 1` PASS |
| `2048` | `78` | `34.69` | **`13.76`** | `100.64` | **2.52×** | **7.31×** | `1 / 1` PASS |
| `2048` | `162` | `72.07` | **`26.87`** | `101.06` | **2.68×** | **3.76×** | `1 / 1` PASS |

- **13/13 点全部实现 `top1_match=1, dec1_match=1` 精确一致**，且从 `delta = 32` 起就全面同时碾压 `incr_B4`（**1.62–3.13×**）与 `full_macro`（**1.11–12.16×**）。据此将默认 `serve_incr_max` 从 `48` 下调至 **`16`**（仅极短跟问 `delta ≤ 16` 走 `exact_prefix_incr`，其余长跟问全走 `exact_prefix_suffix_macro`）。

### 4.4 Sec 4E：12 文档独立多域 Holdout NLL 套件（文档级 Bootstrap 95% CI）
使用全新构造的 12 篇无重叠独立文本（`en / zh / num / code` 各 3 篇，每篇 31 个 decode token，总计 372 步配对比较，[`runs/v13-sec4/holdout/nll_summary_v13.txt`](runs/v13-sec4/holdout/nll_summary_v13.txt)）：

| 对比组 | 总文档 / Token | Ref NLL (`k=6`) | Cand NLL | 总体 ΔNLL | **文档级 Bootstrap 95% CI** | Token 级 95% CI | Top-1 (`Ref → Cand`) | 去 Top-2 极值敏感性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V11 dyn070 vs k=6`** | 12 / 372 | `1.3895` | `1.3926` | **`+0.22%`** | **`[-3.58%, +3.99%]`** | `[-2.99%, +3.58%]` | `67.2% → 67.2%` | `+1.21%` |
| **`V13 Fast vs k=6`** | 12 / 372 | `1.3895` | `1.4142` | **`+1.78%`** | **`[-2.35%, +5.81%]`** | `[-1.72%, +5.33%]` | `67.2% → 66.7%` | **`+1.79%`**（无极值扭曲） |

- **分域明细（`V13 Fast vs k=6`）**：`en -0.89%`（Top-1 `60.2%→62.4%`），`zh +3.56%`（`55.9%→52.7%`），`num +2.30%`（`61.3%→60.2%`），`code +4.69%`（**Top-1 `91.4%→91.4%` 持平**）。
- **诚实口径**：`V13 Fast` 与 `V11` 的文档级 95% CI 均覆盖 `0%` 且大幅重叠，**不宣称 Fast NLL 优于 V11**；Fast 的价值在于保持统计不可区分的语言建模质量与 100% 代码/数字任务准确度，同时将稳态速度由 V11 的 `2.69 tok/s` 拉升至 `3.05–3.08 tok/s`（**`+13% ~ +15%`**）。

---

## 5. Sec 5：`5 tok/s` 全常驻 RAM 门控实验（正式 NO-GO 证伪）

按 `V12_REVIEW_V13_ZH.md` 第 5 节，我们在 [`src/ds41_microbench.c`](../../../src/ds41_microbench.c)（`--only ram_5tps`）中基于真实 40 层 Fast 轨迹（`135 exp/tok`，真实逐层 qtype，**0 SSD I/O**，叠加实测稳态非 MoE 固定项 `rest = 128.6 ms`）完成了四组对照（原始日志：[`runs/v13-probe/p2b_ram_5tps_v2.log`](runs/v13-probe/p2b_ram_5tps_v2.log)，全部 `bad=0, err=0.0e+00`）：

| 全常驻 RAM 方案（0 SSD I/O，135 exp/tok） | MoE 耗时 (ms/tok) | 相对 4×A78C | 关键开销 (`copy / wait / dsp`) | 总步时 (`+128.6 ms rest`) | 理论上限 (tok/s) | `<=200 ms (5 tok/s)` 门控 |
|---|---:|---:|---|---:|---:|---|
| **[a] 仅 `4×A78C`** | `167.61` | ref | `1.242 ms/exp` | `296.2 ms` | `3.38 tok/s` | **NO-GO** |
| **[b] `+A55 Partial GU (6/9)`** | `144.76` | `-22.85 ms (+13.6%)` | `wait=0.00 ms, a55=240/t` | `273.4 ms` | `3.66 tok/s` | **NO-GO** |
| **[b] `+A55 Partial GU (9/9)`** | **`139.67`** | **`-27.94 ms (+16.7%)`** | `wait=1.66 ms, a55=308/t, stole=52/t` | **`268.3 ms`** | **`3.73 tok/s`** | **NO-GO** |
| **[c1] `+HVX 1 exp/L`（真实 `memcpy→rpcmem`）** | `208.05` | **`+40.44 ms` 变慢** | `copy=25.4, wait=62.4, dsp=163.3 ms` | `336.7 ms` | `2.97 tok/s` | **NO-GO** |
| **[c2] `+HVX 1 exp/L`（零拷贝静态 rpcmem 上界）** | `174.12` | **`+6.51 ms` 变慢** | `copy=0.0, wait=53.8, dsp=164.5 ms` (`4.11 ms/exp`) | `302.7 ms` | `3.30 tok/s` | **NO-GO** |

**物理边界结论**：
1. HVX 单 token（`B=1`）执行 1 个专家需 **`4.11 ms/exp`**，而 4×A78C 算完同层其余 `2.38` 个专家仅需 `~2.95 ms`，即使完全消除拷贝（零拷贝理想上界 `[c2]`），A78C 仍要白等 HVX **`53.8 ms/tok`**，净速度反而慢于纯 A78C！
2. 即使在 **0 SSD I/O 全常驻 RAM** 下，`rest (128.6 ms) + A78C+A55 最优 MoE (139.7 ms) = 268.3 ms`（**`3.73 tok/s`**），距离 `200 ms (5.0 tok/s)` 仍有 `68.3 ms` 的硬物理缺口。**在不改动模型权重/不引入真正的多 token 草稿模型（MTP/EAGLE 投机解码）的前提下，单 token `5 tok/s` 在 VENTUNO Q 上已被硬件实证为 NO-GO。**

---

## 6. Sec 6：最终顺序平衡 3-Rep 热稳态验收 & 常驻 Server 验收

### 6.1 核心 4 任务 × 4 模式 × 3-Rep 顺序平衡热稳态验收（52 次运行，255 步/次）
实验脚本 [`scripts/run_v13_acceptance.sh`](../../../scripts/run_v13_acceptance.sh) 先执行 64 步热预热，随后对 `en_qa / zh_qa / num_summary / code_gen` 各运行 3 轮拉丁方轮换（每模式在每任务中严格平衡位置），并追加 1 轮 `std_k6` 对照；全程记录 `env_telemetry.csv`（热稳态 SoC **`42.2–44.4 °C`**，NVMe **`73.8–78.8 °C`**，52/52 全部 `rc=0`）。

#### (1) 全量原始汇总表（统一按总步数 / 总 decode 时间核算，原始 12 组未剔除 + `v13_fast` 11 组洁净对照）

| 模式 | 组数 | 总 Decode (tok/s) | 均步时 (ms) | `Dense+Head` | `MoeHit` | `MissCp` | `IO_W` | `HetW` | `P50` 中位 | `P95` 中位 | 最慢单次 (ms) | 均请求总时 (s) | 均 NVMe / SoC (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v12_fast`**（V12 基线） | 12 | `2.930` | `341.27` | `80.81` | `135.59` | `49.10` | `30.99` | `0.18` | `336.9` | `381.4` | `353.2` | `106.4` | `76.7 / 43.1` |
| **`v13_pwr`**（仅 SDK 功耗 + head-spin） | 12 | `2.912` | `343.38` | `81.43` | `135.12` | `49.96` | `31.82` | `0.15` | `338.6` | `383.3` | `353.2` | `106.9` | `76.8 / 43.1` |
| **`v13_partgu`**（仅 A55 PartGU 9/9 m2） | **12** | **`3.054`** | **`327.42`** | `81.33` | **`115.87`** | `50.47` | `33.63` | `1.30` | **`323.7`** | **`374.2`** | **`337.4`** | **`102.8`** | `77.6 / 43.1` |
| **`v13_fast`（全部 12 组原始）** | 12 | `2.962` | `337.65` | `82.33` | `117.22` | `51.98` | `34.72` | `4.88` | **`324.1`** | **`368.2`** | `439.9*` | `105.5` | `77.8 / 43.2` |
| **`v13_fast`（11 组洁净，剔除 `apt-daily`）** | **11** | **`3.045`** | **`328.35`** | `81.06` | **`115.54`** | `50.56` | `34.48` | `1.66` | **`323.5`** | **`368.2`** | `339.1` | `102.0` | `77.9 / 43.3` |
| **`std_k6`**（V13 精确 `k=6` 对照） | 4 | **`2.049`** | `488.05` | `78.55` | `207.0` | `82.1` | `66.1` | `0.6` | `485.0` | `561.2` | `499.0` | `149.2` | `77.8 / 43.4` |

> **`*` 异常取证（`en_qa__v13_fast-1.log`，`439.9 ms/tok`, `P95=1306.1 ms`, `het_wait=40.2 ms`）**：经检查板端 `journalctl` 精确时间窗（`17:55:24–17:57:48`），Ubuntu 系统定时任务 **`apt-daily.service`** + `packagekit.service` 恰好在 **`17:56:00–17:56:39`** 自动触发，单次吞噬 **`31.841 s` CPU 时间**（与该次运行 `+28.0 s` 墙钟超时完全吻合），导致全部自旋屏障同时被抢占。原始 12 组数据完整保留于表内与归档日志中，不做静默删改。

#### (2) 分任务均值对照（tok/s）

| 模式 | `en_qa` | `zh_qa` | `num_summary` | `code_gen` | 均速 ≥ 3.0 | 4 任务全 ≥ 3.0 |
|---|---:|---:|---:|---:|:---:|:---:|
| `v12_fast` (12 组) | `2.942` | `3.008` | `2.858` | `2.916` | 否 | 否（1/4） |
| `v13_pwr` (12 组) | `2.901` | `3.000` | `2.836` | `2.915` | 否 | 否（1/4） |
| **`v13_partgu` (12 组原始)** | **`3.059`** | **`3.137`** | **`3.015`** | **`3.008`** | **是** | **是（4/4）** |
| `v13_fast` (12 组原始 / **11 组洁净**) | `2.693*` / `2.968` | **`3.116`** | **`3.050`** | **`3.026`** | 原始否 / **洁净是** | 3/4（`en_qa` 两洁净轮均 SLOW） |
| `std_k6` (4 组) | `2.08` | `2.11` | `2.00` | `2.01` | — | 全 ≥ 2.00 |

#### (3) 同 NPU 总线档位（FAST `<84 ms` vs SLOW `>=84 ms`）2×2 配对验证

| 模式 × NPU 总线档位 | 样本数 | 均速 (tok/s) | 均步时 (ms) | `dense` | `head` | `d+h` | `moe_hit` | `io_wait` | `P95` 中位 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v12_fast` — FAST / SLOW | `8` / `4` | `2.962` / `2.868` | `337.6` / `348.7` | `66.6` / `72.3` | `11.94` / `13.00` | `78.55` / `85.33` | `136.2` / `134.4` | `30.0` / `32.9` | `376.5` / `388.4` |
| `v13_pwr` — FAST / SLOW | `6` / `6` | `2.967` / `2.859` | `337.0` / `349.7` | `66.8` / `72.3` | **`11.37` / `12.40`** | `78.15` / `84.72` | `136.7` / `133.6` | `30.0` / `33.7` | `375.6` / `387.7` |
| `v13_partgu` — FAST / SLOW | `8` / `4` | **`3.084`** / `2.997` | `324.3` / `333.7` | `67.1` / `72.5` | `12.12` / `13.05` | `79.20` / `85.57` | **`115.9` / `115.9`** | `32.4` / `36.1` | `373.2` / `377.4` |
| **`v13_fast` — FAST / SLOW** | `6` / `5` | **`3.068` / `3.019`** | **`326.0` / `331.2`** | `66.2` / `72.9` | **`11.30` / `12.44`** | **`77.52` / `85.32`** | **`115.7` / `115.3`** | `34.4` / `34.5` | **`368.2` / `379.7`** |

> **最具说服力的对照**：在 V12（`v12_fast`）与仅功耗修复（`v13_pwr`）下，**哪怕抽中 FAST 档位也达不到 3 tok/s（`2.96 tok/s`）**；而启用 A55 PartGU + `head-spin` 的 **`v13_fast` 甚至在 SLOW 总线档位下也实现了 `3.019 tok/s`（`331.2 ms`）**，FAST 档位达到 **`3.068 tok/s`、`P95_med = 368.2 ms`（较 V12 FAST 档下降 `-8.3 ms`，较 V12 总基线下降 `-13.2 ms`）**！

### 6.2 常驻 HTTP/SSE Server V13 验收（[`runs/v13-server/server_test.log`](runs/v13-server/server_test.log)）
使用 [`scripts/run_v13_server_accept.sh`](../../../scripts/run_v13_server_accept.sh) + [`scripts/run_v13_server_test.py`](../../../scripts/run_v13_server_test.py) 在板端热稳态下（NVMe `68.9 → 76.9 °C`，SoC `40.9 → 43.8 °C`，服务 18s 就绪，`NPU-DIAG:INIT Q6=1497.6MHz, full1=10.92/10.91ms`）完成全流程断言：

| 检查项 / 对话回合 | 实测结果 | TTFT（独立核算） | Decode（独立核算） | 断言状态 |
|---|---|---|---|---|
| **Web UI (`GET /`)** | HTTP 200，`len=9300`，**`CJK_chars = 0`** | — | — | **PASS** |
| **状态端点 (`GET /v1/status`)** | `mode=fast`, `routing_deterministic=true`, `full_output_reproducible=false`, `tokenizer=gguf_bpe`, `a55_part_gu=9`, `a55_part_gu_mode=2`, `suffix_macro_prefill=true`, `incr_prefill_max=16` | — | — | **PASS** |
| **Turn 1（EN, 256 tok, `empty_kv`）** | `prompt=44`, `hit=71.3%`, `SSD=0.339 GB/t` | `8.32 s` | **`3.11 tok/s`** | **PASS** |
| **Turn 2（短跟问 `delta=9 ≤ 16`）** | `prompt=308`, `cached=299` (**`exact_prefix_incr`**) | **`4.00 s`** | **`3.03 tok/s`** | **PASS** |
| **Turn 3（长跟问 `delta=133 > 16`, 256 tok）** | `prompt=504`, `cached=371` (**`exact_prefix_suffix_macro`**), `hit=73.6%`, `SSD=0.31 GB/t` | **`19.99 s`**（免全量 `45s` 重算） | **`3.00 tok/s`** | **PASS** |
| **Turn 4（`Fast → Standard k=6` 切换）** | `prompt=775`, `cached=0` (**`mode_mismatch`** 安全失效) | `45.11 s` | `2.12 tok/s` | **PASS** |
| **热切换回滚（`fast-v12 ↔ fast`）** | `POST /v1/mode` 零重载切换 `a55_part_gu: 0 ↔ 9` | — | — | **PASS** |
| **Turn 5（ZH, 256 tok, `empty_kv`）** | `prompt=63`, `hit=76.3%`, `SSD=0.280 GB/t` | `10.79 s` | **`3.14 tok/s`** | **PASS** |
| **常驻 Server Fast 256-tok 均速** | `T1=3.11, T3=3.00, T5=3.14` | — | **`3.08 tok/s`（4/4 Fast 回合 ≥ 3.00）** | **PASS** |

---

## 7. V13 代码变更清单与可复现命令

- **核心代码修改**：
  - [`src/ds41_meta.h`](../../../src/ds41_meta.h)：完整实现 GGUF 127,741-merge GPT-2 BPE 与 DeepSeek-V3/V4 预分词器，保留 `--tok-legacy` 回退开关。
  - [`src/ds41_ventuno.c`](../../../src/ds41_ventuno.c)：实现 A55 Partial `gate/up` Block Work-Stealing（`--a55-part-gu 9 --a55-part-gu-mode 2`），升级 `npu_exec_head` 为连续 `dq_read_nb` busy-spin（`--npu-head-spin`），下调 `serve_incr_max=16`，增加 `[NPU-DIAG]` 与 `--verify-suffix-macro` 诊断。
  - [`src/ds41_prefill_macro.h`](../../../src/ds41_prefill_macro.h)：新增 `ds41_prefill_macro_ex(..., int start_pos, ...)` 支持任意 `start_pos > 0` Suffix Macro-Prefill。
  - [`src/ds41_serve.h`](../../../src/ds41_serve.h)：接入 `exact_prefix_suffix_macro` / `exact_prefix_incr`，更新 `fast` 为 V13 默认并新增 `fast-v12` 回滚模式，拆分 `routing_deterministic` / `full_output_reproducible`，保持纯英文 Web UI（0 CJK）。
  - [`src/qwen4_skel.c`](../../../src/qwen4_skel.c) & [`src/q4_npu_cmd.h`](../../../src/q4_npu_cmd.h)：以 SDK 结构体修复 `set_turbo_power()`（`DCVS_v3`-only）并新增 `Q4_OP_POWER_PROBE = 31`。
  - [`src/ds41_quants.h`](../../../src/ds41_quants.h) & [`src/ds41_microbench.c`](../../../src/ds41_microbench.c)：新增 `--only iq1m_v13 / dense_head / ram_5tps` 探针与门控基准。
  - [`scripts/ds41_launcher.py`](../../../scripts/ds41_launcher.py)：更新英文 TUI 预设菜单（默认 `fast` 指向 V13 Fast，保留 `fast-v12`、`fast-v11`、`standard`、`v8d-baseline` 全套回滚，0 CJK）。
- **新增复现脚本**：[`scripts/run_v13_sec4_audits.sh`](../../../scripts/run_v13_sec4_audits.sh) · [`scripts/run_v13_acceptance.sh`](../../../scripts/run_v13_acceptance.sh) · [`scripts/run_v13_server_accept.sh`](../../../scripts/run_v13_server_accept.sh) · [`scripts/run_v13_server_test.py`](../../../scripts/run_v13_server_test.py) · [`scripts/make_v13_holdout.py`](../../../scripts/make_v13_holdout.py) · [`scripts/analyze_nll_v13.py`](../../../scripts/analyze_nll_v13.py) · [`scripts/audit_v13_results.py`](../../../scripts/audit_v13_results.py)。

```bash
# 板端启动 V13 英文交互菜单或直连预设
./ds41-serve --menu
./ds41-serve --preset fast       # V13 Fast (A55 PartGU 9/9 m2 + GGUF BPE + Suffix Macro + head-spin, ~3.05-3.08 tok/s)
./ds41-serve --preset fast-v12   # V12 Fast 回滚对照
./ds41-serve --preset standard   # 精确 k=6 无损模式 (~2.05-2.12 tok/s)
```
