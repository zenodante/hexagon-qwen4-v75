# Ventuno Q · DeepSeek V4.1 Flash 2-bit · V14 深度分析与实施优化方案

基于 [`V13_REVIEW_V14_ZH.md`](V13_REVIEW_V14_ZH.md) 与分支 `exp/v75-ds41-flash-2bit`（`d4d51a3`）源码审计制定。严格保持默认 `Fast` 路由、动态 `k` 策略（`k_min=3`）、GGUF BPE 分词、权重格式与缓存容量不变，**零质量回退、全项开关可控、先过冻结状态位级一致性再上热稳态验收**。

---

## 1. 对 V13 复盘的关键诊断与补充发现

1. **目标预算（基于 V13 Fast 11 轮洁净基线 `328.35 ms/tok = 3.045 tok/s`）**：
   - **P0（底线交付）**：保住最慢任务（`en_qa`，`336.95 ms/tok = 2.968 tok/s`，距 3.0 差 `3.62 ms/tok`）与最慢正常单轮（`339.1 ms/tok`，距 3.0 差 `5.77 ms/tok`）全部稳过 **`3.0 tok/s`**（即使落入 SLOW DDR OPP 档）。
   - **P1（冲刺目标）**：四任务热稳态均值向 **`3.1–3.2 tok/s`** 推进（需净省 `5.77–15.85 ms/tok`）。
2. **源码逐行核查识别出的 5 处串行隐藏空间（均 0 ULP 位级一致）**：
   - **V14-B1（`DS41_V14_OB_MHC=1`）**：将 Attention `compute_hc_mixes` 移入 `v14_project_ob` 与 NPU `attn_o_b`（37 层，约 `0.45 ms/层`）并行；同步对比 `dense + mhc` 核查 DDR 争用。预期净省 `2.5–4.0 ms/tok`。
   - **V14-B2（`DS41_V14_EARLY_IO=1`）**：在 CPU 尾层（L37–39，`k=4` 且 miss 偏高）运行 `cpu_shexp_gu` 时由主线程提前提交已准备好的 `io_uring` 冷读 SQE，为 NVMe 争取约 `1.3 ms/层` 提前量。预期净省 `1.5–3.0 ms/tok`。
   - **V14-B3（`DS41_V14_FFN_MHC=1` + 原地融合 `hc_post_expand`）**：源码审计发现 `run_moe_layer` 全程只读不改 `E->H`，而 `hc_pre_collapse(H, ap)` 与 `ffn_norm` 仅依赖 Attention 的 `ap`，并不需要 FFN 的 `fp / fpost / fcomb`！因此可将 FFN `compute_hc_mixes` 延迟到 `run_moe_layer` 的首次 `io_wait` 空等窗口（此时 NPU 共享专家已完成，零 NPU DDR 争用）或 `FINISH_PART_GU` 偷块前执行；同时将 `hc_post_expand` 改为按维度外循环的 NEON 单遍原地更新（完全保持原 FMA 顺序，0 ULP 误差），消除 `H_tmp` 与 80 次 `80 KiB memcpy`（减少 `32 MB/tok` 访存）。预期净省 `3.0–4.5 ms/tok`。
   - **V14-B4（`DS41_V14_ENG_OVERLAP=1`）**：源码审计发现 Engram 仅位于 `L1`（`em=0`）与 `L14`（`em=1`），其 `25600×6144` Q4 NPU 投影（各约 `1.8 ms`，合计 `~3.6–4.0 ms/tok`）仅依赖词元哈希行 `engram_rows[0..1]`，完全不依赖 `E->H`！可在 `L0` 与 `L13` 的 `run_moe_layer` 完成 `shexp_dn` 后（Hexagon v75 空闲 `~3–5 ms`）异步提交下一层的 `engram_kv`，在 `L1 / L14` 入口直接回收结果。预期净省 `2.5–3.5 ms/tok`。
   - **V14-C（`DS41_V14_INTERLEAVE=1|2`）**：修复 V13 单 miss 分支（14.68 层/tok，占大核接回块 `66%`）的两处阻塞：
     1. 首次检查仅在 `(ready_mask & 3) == 3` 才推迟 `FINISH_PART_GU`，遇到 `ready_mask == 1`（冷 `gate` 已到但 `up` 未到）时直接抢占热块；
     2. 推迟 `FINISH_PART_GU` 后，冷专家在等待 `up` 或 `down` 期间会干等 I/O，而未把未完成的热块/`down` 插入空等间隙。
     V14 统一为冷热交错循环（使用独立 `cold_g/cold_u/cold_xq` scratch，严格保留确定性归约与短读退出）：`mode=1` 支持冷 `gate` 优先 + 首次 `pick < 0` 空等时执行完整 `FINISH_PART_GU`；`mode=2` 进一步支持空等时**每次从尾部偷取 1 块（256 行，`~95 us`）或执行热 `down`**并在块间轮询 CQE，最大限度把热块留给 A55 且填满短 I/O 空隙。同时按 `(k, miss, qtype, layer)` 细粒度统计首次 `ready_mask` 分布及 `wait_first / wait_up / wait_down`。预期净省 `2.5–5.0 ms/tok`。

> **叠加预期**：保守计入部分 DDR 重叠与并发折损后，5 项位级一致调度优化合计预期净省 **`10–16 ms/tok`**，具备先保最慢任务/最慢单轮稳过 `3.0 tok/s`、再冲击四任务均值 `3.15–3.20 tok/s` 的工程余量。

---

## 2. 六大实施工作包（全部代码落地 + 交叉编译 + 可复现板测脚本）

| 模块 | 目标文件 | 核心实现内容 | 验收 / 止损门控 |
|---|---|---|---|
| **WP-1：NPU 档位诊断、Skel 构建标识与 `lm_head` 模式探针（Sec 2A）** | `src/qwen4_skel.c`<br>`scripts/build_ds41_bench.sh`<br>`src/ds41_ventuno.c` | 1. `Q4_OP_POWER_PROBE` 清零 32×u32 并返回编译期 `Q4_SKEL_BUILD_ID`（Git 短哈希）与能力标志；<br>2. 主机调用前清零输出缓冲，`pr.status != 0` 时禁止打印无效字段；<br>3. 解析并打印 `ADSP_LIBRARY_PATH` 实际命中的 `libqwen4_skel.so` 真实路径、大小与 FNV-1a 校验；<br>4. 启动记录 `full1/2/3` DSP 中位耗时与 `FAST/SLOW` 预测档位（`<11.5 ms`）；<br>5. 缓冲每 32 步滚动诊断（`[ROLLING-32]`）于 `TELEMETRY` 与 Server 日志输出，不污染 `[OUTPUT]`；<br>6. `--probe-head-modes`：同 skel 固定输入对比 3 矩阵、3×1 矩阵（全局 ID 合并 Top-48 校验一致）、短预热+3 矩阵，并连测紧随其后的真实 dense 批次。 | 10 轮稳态对比中若 3×1 矩阵或预热仅省首个 head 或拖慢后续 dense 则直接止损不接入主路径。 |
| **WP-2：V14 单步并行调度与单 miss 冷热交错（Sec 2B + 2C）** | `src/ds41_ventuno.c` | 1. 完整合入并扩展 `v14_overlap.patch` 全部开关（默认 0，支持环境变量与 CLI 参数）：`DS41_V14_OB_MHC`、`DS41_V14_EARLY_IO`、`DS41_V14_FFN_MHC`、`DS41_V14_ENG_OVERLAP`、`DS41_V14_INTERLEAVE=0\|1\|2`；<br>2. 原地单遍 NEON `hc_post_expand`（同 FMA 顺序）；<br>3. `ready_mask` 首次分布与 `wait_first / wait_up / wait_down` 按 `k × miss × qtype × layer` 细粒度遥测；<br>4. `--parity-digest`：冻结 B=1 + `--deterministic-merge` 下输出中间 `H`（L0/L1/L6/L14/L20/L39）、全词表 129,280 logits 原始字节 FNV-1a 摘要、全部路由专家 ID 摘要及 `ssd_bytes`。 | 全项开启对比基线 A，冻结 B=1 确定性下中间向量、全 logits 摘要、专家 ID、请求字节必须 **100% 一致**；短读重试、永久短读退出、零命中、L37-39 与 lookahead 回退全通过。 |
| **WP-3：多轮后缀测量修复与 LRFU 缓存衔接 3 组对照（Sec 2D）** | `src/ds41_prefill_macro.h`<br>`src/ds41_serve.h`<br>`src/ds41_ventuno.c` | 1. `--profile-prefill-layers` 输出每层 `n_hit / n_cold / rq_empty / io_wait / io_sub / cold_ms / npu_wait / ssd_mb`，配合 `--prefill-qd 4/6/8` 定位 `105+78` I/O 等待尖峰；<br>2. 修复 `--verify-suffix-macro`：每条路径前用 `exp_cache_reset` + `ds41_kv_reset` 从同前缀重建完全一致的 KV+缓存状态，支持 `--suffix-order 0..5` 轮换顺序、`--prompt-file` 真实多轮对话、按 **token ID 对齐**比较 Top-8/Top-48 logits、校验后续 32 步（含 SWA=128 与 CSA2 边界），覆盖 `delta ∈ {8,12,16,20,24,32,54,78}`；<br>3. 实现 3 组 Suffix LRFU 衔接开关 `--suffix-lrfu-mode 0\|1\|2`（`0=keep` 现状、`1=rebuild` 按槽位重建、`2=replay` 沿用历史并按后缀各 token 路由严格因果递推衰减），接入 CLI 与 HTTP Server，对比续答前 32/64 步命中率、读量与总延迟。 | 严格禁止使用任何未来生成信息；仅在 `replay` 或 `rebuild` 实测提升续答命中率/总延迟时升级默认。 |
| **WP-4：Fast 动态 k 双位置（B=2）理想验证器（Sec 4 研究门控）** | `src/ds41_ventuno.c` | 1. 抽取统一动态 k 选槽函数 `ds41_select_layer_experts()` 供 B=1 与 B=2..4 共享；<br>2. 新增 `--dyn-k-batch`：解除 `ds41_forward_batch` 在动态 k 下的串行回退，支持每位置精确动态 k 路由、逐位置 LRFU 更新与可选 `--deterministic-merge`；<br>3. 统计 B=2 真实相邻 token 专家并集、去重比例、节省读量及按层缓存事件（`hit_both / hit_one / miss_shared / miss_one`）；<br>4. 扩展 `--verify-rollback-test` 覆盖 `--mode fast --dyn-k-batch` 逐位置路由与 SWA/CSA2 回滚验证，配合 `--replay-tokens --verify-batch 2 --dyn-k-batch` 直测每轮耗时。 | 门控线：`p=1` 无草稿开销需 `<=400 ms/轮`；`p=0.8` 含 `20 ms` 草拟回滚需 `<=340 ms/轮`。未过线则不投入草稿模型/MTP。 |
| **WP-5：质量扩展、4×4 拉丁方验收与 30 分钟服务压测（Sec 3）** | `scripts/run_v14_parity.sh`<br>`scripts/run_v14_probes.sh`<br>`scripts/run_v14_acceptance.sh`<br>`scripts/run_v14_server_endurance.sh`<br>`scripts/make_v14_holdout.py`<br>`scripts/audit_v14_decode.py` | 1. 4×4 严格拉丁方验收（每任务 `ABCD / BDAC / CADB / DCBA`，各组均位次 `2.50`），保留全量原始轮次，另附外部抢占敏感性分析与 `FAST/SLOW` 启动档位分层汇总；<br>2. 扩充留出 NLL 集至 24 文档（增加中文、低置信度与长文本），加入同模式重复运行以估计噪声下限；<br>3. 30 分钟常驻服务热稳态耐久验收 + 跨重启档位记录；<br>4. 独立标准库审计脚本 `audit_v14_decode.py` 复算全部指标与门控线。 | 全部报告指标由 `audit_v14_decode.py` 直接从原始日志复算，禁止挑快档验收。 |
| **WP-6：本地交叉编译与主机单元测试** | Docker `arm64-linux:v0.7` + 本地 C/Python 测试 | 1. 编译 `libqwen4_skel.so`、`ds41_ventuno`、`ds41_microbench`、`ds41_pack_dense` 零 error、零新增 warning；<br>2. 编写并执行本地单元测试，验证原地 `hc_post_expand` 0 ULP 位级一致、3×1-mat Top-48 全局合并、`ds41_select_layer_experts` 一致性、`suffix_lrfu_mode` 衰减递推逻辑及全部 V14 Python/Shell 脚本语法。 | 编译与本地单测 100% 通过后即可直接部署上板执行全套脚本。 |
