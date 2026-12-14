# VENTUNO Q 预填充优化与 HMX 验证

2026-12-13 · QCS8275 / Hexagon v75 · 基于 `84a37f3`

本次只优化预填充。发布候选沿用原版 `libqwen4_skel.so`，在四个 A78C 上为 Q4 g64 大批量计算加入 SDOT 内核。HMX 分为独立探针和模型实验版。实验版可以在真实权重上切换 HVX 与 HMX，普通构建不含 HMX 指令。

## 实板对照

| 输入与配置 | 关闭新内核 | 开启新内核 | 吞吐变化 | 两次末层隐藏向量校验值 |
| --- | ---: | ---: | ---: | --- |
| 2,048 token，Fast k=4 + Eq.4 | 72.77 s，28.15 tok/s | 56.60 s，36.18 tok/s | **+28.5%** | `7d6c4248dc876672` |
| 511 token，Stock k=8，Tier-1 1,208 槽 | 20.38 s，25.07 tok/s | 15.87 s，32.19 tok/s | +28.4% | `bf5db190fcd4a02b` |
| 511 token，Stock k=8，Tier-1 1,057 槽 | 20.28 s，25.20 tok/s | 15.62 s，32.72 tok/s | +29.8% | `bf5db190fcd4a02b` |

2K 先开后关，两次 Tier-1 均为 1,208 槽。Stock 连续跑了两组先关后开的对照，两次脚本都因两臂的实际槽数不同而报错。上表按相同槽数跨轮重新配对，四次运行全部列入。所有运行的 Tier-2 均为 2,368 槽，生成 ID 均为 `[11751, 13, 561, 6511]`，配对输出字节一致。每个配置只有一对样本，未验证长时间持续吞吐或真实业务语料。原始记录保存在工作区 `results/2026-12-13/prefill-hmx/`。

2K 用例节省 **16.17 秒**，其中线性注意力投影从 24.82 秒缩短到 14.78 秒，HC 阶段从 9.36 秒缩短到 7.60 秒。相同输入下，主机等待大矩阵 DSP 任务的累计时间从 0.02 秒上升到 2.57 秒。后续应重新测量两端的工作量分配。

[内核测试](../tests/ventuno_kernels.c)覆盖输入维度 256、512、1024、2048、4096、8192，每种测 11 个批量，包含 1–3 列尾部和 257 个输出行的不均匀线程分片。66 组新旧路径的 FP32 输出全部逐位相同，原有 24 组小批量及 8 组读写对照均通过。

## 如何使用

在 VENTUNO Q 上，候选版与原安装并存。使用以下命令启动候选版。

```bash
cd ~/ventuno-q-qwen4/hexagon-qwen4-prefill
./qwen4-serve --preset fast
```

运行时可设置 `Q4_PREFILL_SDOT=0` 恢复原计算路径。默认使用新内核的条件为 Linux NPU 构建、ARM DOTPROD 且无 i8mm、已启用 VENTUNO 分核调度、Q4 g64、输入维度为 64 的倍数且不超过 8192、输出至少 128 行、批量大于 4。单 token 解码与 B=2–4 的推测验证仍走原路径。模型、分层缓存、专家选择和归约顺序保持原样。

## 为什么能提速

旧版在每一行、每四个 token 上重复展开 Q4 权重，对每个 token 分别做水平归约。新版在每个工作线程上先把四个 token 的激活按奇偶位置分离，再以四字节为单位交错排列。SDOT 直接广播对应的权重，四个累加通道分别对应四个 token。每组按原顺序计算偏置乘积、乘加及 FP32 累加。最后不足四个 token 沿用原实现。

最大临时空间为每线程 36 KiB 栈内存。没有额外权重副本、持久缓存或 DSP 映射。CPU 更早完成后，部分耗时会转为等待 DSP，因而小矩阵微基准的提速不能直接等比换算成预填充速度。

## 如何复现

按[项目构建说明](VENTUNO_Q_V75.md)交叉编译引擎。将引擎、DSP 动态库和[对照脚本](../tests/bench_v75_prefill.sh)放在板上同一目录。每次指定新的日志目录。

```bash
cd ~/ventuno-q-qwen4/hexagon-qwen4-prefill
bash bench_v75_prefill.sh . ../models/qwen4-packed results-2k 2048 4
bash bench_v75_prefill.sh . ../models/qwen4-packed results-511 511 8
```

每组使用同一二进制，分别关闭和打开新内核。输入由 `--prefill-bench` 生成，为重复英文句子加末尾问句。显式指定 BF16 输入嵌入和 Engram，关闭路由偏置、预热和 MTP。每轮新进程，不清理系统页缓存。两臂都启用 `Q4_PREFILL_CHECK=1`，对每个宏批次末层的全部隐藏向量做 FNV-1a 64 位校验。该校验增加少量时间，日常运行默认关闭。

脚本比较实际槽数、隐藏向量校验值、首 token 与打印精度下的 logit、生成 ID 和输出字节。校验值匹配只能为本次输入提供回归证据，无法证明所有上下文的 KV、logits 或回答质量完全等价。

## 独立运行 HMX 探针

在构建主机上运行 `bash scripts/build_v75_hmx_probe.sh`，把输出目录 `build-ventuno-v75/hmx-probe/` 复制到板上。确保没有其他程序占用该会话所需的 VTCM，再从该目录执行以下命令。

```bash
ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/dsp/cdsp" timeout 15 ./v75_hmx_probe
```

[探针](../tests/v75_hmx_probe.c)使用独立 FastRPC 会话，申请 HMX 供电、256 KiB VTCM 和 HMX 锁。每次测试 32 个 token、32 个输出通道、64 个输入元素，包含不对称伪随机矩阵和极值。主机按 INT32 直接计算参考答案。FP16 的矩阵排布与指令可对照 [MNN 的 Hexagon 实现说明](https://github.com/alibaba/MNN/blob/master/source/backend/hexagon/htp-ops-lib/README.md)。

直接将整数点积写回 FP16 会损失整数精度，最坏情况下还会溢出。探针把无符号 Q4 权重减 8，并把每个 INT8 激活分成三个平衡七进制数位，各位在 −3 到 3 之间。单次点积的绝对值至多为 64 × 8 × 3 = 1536，落在 FP16 连续可精确表示的整数范围内。对三份结果按下式恢复原始点积。

```text
x = d0 + 7*d1 + 49*d2
dot(x, w) = dot(d0, w-8) + 7*dot(d1, w-8) + 49*dot(d2, w-8) + 8*sum(x)
```

计时只覆盖 VTCM 内已排好布局的重复计算。按 19.2 MHz 系统计时器和每组 65,536 个有效 MAC 折算。三次矩阵操作只计一次逻辑工作量。权重解包、激活分解、DDR 搬运、逐组缩放、偏置和跨组 FP32 归约仍需单独评估。

## HMX 实测与接入条件

板上 8 组矩阵共 8,192 个点积。将未拆分的 FP16 输出直接与整数参考比较，有 4,021 个不一致。采用三份平衡七进制分解后，主机复原与 DSP 端 HVX 复原各自均为 **0 / 8,192 错误**。错误个数仅适用于这组刻意包含极值的测试输入。

| VTCM 微基准，每个种子重复 4,096 组 | 8 组中位有效吞吐 |
| --- | ---: |
| 三次 HMX 乘法和半精度结果写回 | 488.37 GMAC/s |
| 以上工作加 HVX 转换、重组与 INT32 写回 | 172.65 GMAC/s |

## 真实模型上的 HMX 预填充

**最终实验版在 2,048 token 上从 36.11 提到 37.82 tok/s，节省 2.57 秒。** 增益主要来自线性注意力的 QKV 投影。HMX 默认关闭。两轮合成输入尚不足以判断长时间运行、真实对话或功耗方面的收益。

[实验内核](../src/qwen4_hmx.h)覆盖线性注意力的 QKV 和全注意力的 Q 投影。入口只接受单矩阵 Q4 g64、输入维度 2,048、输出维度 8,192，且分到 DSP 的批量 B 为 32 或 44–64。这里的 B 与提示词长度不同。举例来说，128 个 token 的线性注意力分成两轮，每轮 50 个给 DSP，14 个给 CPU。原来的分工、激活量化和权重文件都保持不变。小批量、其他矩阵和单 token 解码沿用原路径。

1. 四个线程将量化后的激活分解一次。把矩阵乘法转置，让 HMX 的左操作数为减去 8 的 Q4 权重，右操作数为三个数位的激活。每块覆盖 32 个输出行和 32 个 token。尾块补零，只写真实 token。
2. 队列线程持有 HMX 锁。另外三个线程各用两个缓冲区，在准备下一块权重时重组上一块的点积。额外暂存约 4 MiB，取自引擎申请的 8 MiB VTCM。资源不足或无法加锁时回到 HVX。
3. HVX 复原 INT32 点积，按原算法乘以激活与权重的缩放系数，加上 BF16 偏置与原激活组和的乘积。32 个组按间距 16、8、4、2、1 相加。第一轮加法并入重组，减少中间写回。最后将结果转回引擎需要的 token 顺序。

### 为什么跳过 33–43 个 token

用[板上验证程序](../src/test_v75_verify.c)连续扫描了 31–64 个 token。首次扫描强制 B ≥ 32 都执行双算，比对 12,976,128 个 FP32 值，无位差。下表为单次扫描的耗时，HVX 列用 DSP 总时间减去 HMX 计时段估算，含公共量化。HMX 列含逐位比较。两者适合寻找大致交叉点，正式收益以端到端测试为准。

| DSP 批量 B | HVX 参考时间 | HMX 实验段 | 当前选择 |
| ---: | ---: | ---: | --- |
| 32 | 6.92 ms | 4.53 ms | HMX |
| 33 | 6.95 ms | 8.86 ms | HVX |
| 42 | 8.80 ms | 8.77 ms | HVX |
| 44 | 9.40 ms | 8.72 ms | HMX |
| 50 | 10.60 ms | 8.64 ms | HMX |
| 64 | 13.90 ms | 8.49 ms | HMX |

多出第 33 个 token 就要再算整块 32 列，到 42 列时才接近持平。第二块从 B=44 开始启用，预留少量波动空间。新测试同时断言 B=31、33–43 走 HVX，B=32、44–64 必须实际执行 HMX 并返回零差异。实验版目录中可执行以下命令复测。

```bash
ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/dsp/cdsp" timeout 60 ./test_v75_verify
```

### 实验开关与复现

构建主机上执行以下命令。默认输出目录为 `build-ventuno-v75/hmx-dense/`，请将整个实验目录单独复制到板上，保持主程序和 DSP 库配套。

```bash
Q4_BUILD_HMX=1 bash scripts/build_ventuno_v75.sh
```

在板上的实验目录中运行以下命令。第二个参数按模型实际位置填写。

```bash
bash bench_v75_prefill.sh . ~/ventuno-q-qwen4/models/qwen4-packed results-2k 2048 4 hmx
```

脚本依次设置 `Q4_PREFILL_HMX=off`、`on`、`check`。三次都开启 CPU SDOT、隐藏向量校验，申请 1,792 MiB 一级缓存和 4,096 MiB 二级缓存。第七个参数可覆盖一级缓存大小。对照要求实际槽数、投影调用次数、输出元素数、隐藏向量校验值、首 token 与显示精度下的 logit、生成 ID 及输出字节相同。HMX 未启用、运行时回退或发现位差都会导致脚本失败。

| 模式 | 后续层使用 | 日志说明 |
| --- | --- | --- |
| `off` 或未设置 | 原 HVX 结果 | `dsp` 是目标投影的 DSP 总耗时，含输入量化 |
| `on` | HMX 与 HVX 协同计算的结果 | `dsp` 口径同上，`hmx` 包括加锁、打包、矩阵计算、重组、缩放、归约和写回，排除共同的输入量化 |
| `check` | 原 HVX 结果 | 对同一份量化输入跑两条路径，按 FP32 原始位比较所有有效输出。只用 `mismatches` 判断正确性，不用双算时间衡量收益 |

### 模型实测与收益上限

Fast k=4 + Eq.4，双 BF16，四线程，一级缓存 1,057 槽，二级缓存 2,368 槽。以下两组都固定了 SDOT，使用加入批量门槛前的同一份实验版 DSP 库。512 token 的主程序使用早期计时日志，2K 使用上面的三模式脚本。顺序分别为先开后关、先关后开。两组的目标投影 DSP 批量都是 50 和 64。

| 合成输入 | HVX | HMX + HVX | 吞吐变化 | 末层隐藏向量校验值 |
| --- | ---: | ---: | ---: | --- |
| 512 | 13.23 s，38.71 tok/s | 12.58 s，40.71 tok/s | +5.2% | `e708d30d9ce878f0` |
| 2,048 | 56.77 s，36.07 tok/s | 54.04 s，37.90 tok/s | **+5.1%** | `7d6c4248dc876672` |

两组核对模式分别比较 119,275,520 和 477,102,080 个 FP32 输出，均为零位差、零回退。两组各自的三种模式生成 ID 和输出字节也相同。

2K 的 1,120 次目标投影按每个输出 2,048 个有效 MAC 计。DSP 时间从 13.891 秒降至 9.577 秒，减少 31.1%，有效吞吐从 70.34 升至 102.03 GMAC/s。CPU 与 DSP 并行，端到端只节省了 2.73 秒。其中线性注意力投影从 14.82 秒降至 12.00 秒，全注意力投影从 6.42 秒升至 6.56 秒。单次测试无法解释这 0.14 秒的变化，下一轮应单独开关全注意力投影。

**仅加速这两个投影能达到多少？** 若其余工作耗时不变，假设 9.577 秒 DSP 时间可以全部移除且完全没有与 CPU 重叠，乐观上界为 `2048 / (54.04 − 9.577) ≈ 46.1 tok/s`。实际有并行重叠，且计时还含量化。这个估算只适用于当前工作分配。独立探针的 488 GMAC/s 也只覆盖已打包的矩阵乘和写回。下一步更值得量化的是 15.52 秒的 MoE、7.61 秒的 HC 和 6.50 秒的全注意力计算，逐项确认哪些时间能从完整预填充中省掉。

首轮 512 token 未配对的测试中，一级缓存分别拿到 1,057 和 1,208 槽，隐藏向量和首 token 相同，后续生成 ID 有差异。固定 1,057 槽后，三种模式都得到 `[11751,13,561,3841]`。槽数会改变部分专家落在 CPU 或 DSP 的位置，因此脚本会拒绝跨槽数比较。已有记录不足以单独确认首次分歧的原因。

### 批量门槛回归

Stock k=8，173 token，使用与上表相同的缓存槽数。末段 45 个 token 中，线性注意力的 DSP 批量为 35，走 HVX，全注意力的 DSP 批量为 45，走 HMX。三种模式的隐藏向量校验值均为 `c345b331ce5b7e8f`，生成 ID 均为 `[11751,13,561,6511]`。80 次目标投影共 33,505,280 个输出逐位一致。单次对照从 5.92 秒降至 5.75 秒，吞吐从 29.21 升至 30.08 tok/s。

Fast k=4 + Eq.4，2,048 token，加入批量门槛后重新构建并复测。两次运行选中的投影形状与前一轮相同。

| 指标 | HVX | HMX + HVX |
| --- | ---: | ---: |
| 完整预填充 | 56.72 s | 54.15 s |
| 吞吐 | 36.11 tok/s | **37.82 tok/s** |
| 目标矩阵 DSP 时间 | 13.918 s | 9.569 s |
| 线性注意力投影 | 14.74 s | 12.07 s |
| 全注意力投影 | 6.48 s | 6.57 s |

两轮 2K 吞吐分别提高 5.1% 和 4.7%。全注意力投影阶段两轮各增加 0.14 秒和 0.09 秒。该阶段还包含 CPU 并行任务，不能据此判定单独的 Q 矩阵变慢。开关分开测试前保留实验属性。

最终 2K 三种模式的隐藏向量校验值均为 `7d6c4248dc876672`，首 token 为 11751（logit 显示值 19.1514），生成 ID 均为 `[11751,13,561,6511]`，输出字节相同。核对模式的 1,120 次投影共 477,102,080 个 FP32 输出，零差异、零回退。逐位核对只覆盖指定矩阵的输出，没有逐元素比较全部 KV 或所有 logits。

验证程序原先把专家描述符放在输入区第 65,536 字节处，后续 16 个 token 的测试复用了前 131,072 字节，地址位模式可能被读成 NaN。将描述符移到输入之后，保留原有误差阈值，普通版一次、实验版连续三次均通过，覆盖两种映射地址。此修复只改测试数据布局。

工作区 `results/2026-12-13/prefill-hmx/dense/` 中，`gated-2048/` 和 `gated-stock/` 是最终模型日志，`verify-final/` 是修复验证程序后的四次运行，`verify-hmx.log` 是最初的全批量扫描。较早的 2K、512 token 日志分别在 `bench-2048/` 和 `v2/`。板上的最终可执行文件和配套库保存在以下目录，未替换日常使用的版本。

```bash
cd ~/ventuno-q-qwen4/experiments/hmx.kmqcjO/gated
bash bench_v75_prefill.sh . ~/ventuno-q-qwen4/models/qwen4-packed repeat-2k 2048 4 hmx
```

---

## 第二阶段优化：v75 负载再平衡、4-Head `FA_SDOT` 与通用纯 HVX 打包 HMX（36.25 → 51.75 tok/s）

在首版 HMX 探针与基线剖面的基础上，按「先 1、2，后 3」顺序在实体 VENTUNO Q 上完成了三项端到端预填充突破，并已默认集成到标准 `build_ventuno_v75.sh` 构建中（默认开启 HMX，可用 `Q4_PREFILL_HMX=off` 切回纯 HVX 或 `Q4_PREFILL_HMX=check` 逐位核对）：

### 方向 1：v75 异构分担比再平衡 + 暖块 Tier-1 溢出修复
- 原代码沿用 Snapdragon 8 Elite（Oryon + 6×HVX v79）的固定比例（`hc_inj=50%`、`faq_c1=32`、`sh=55%`，以及按专家数 20% 切分的 MoE 导致 **78.4% 的路由 token 被堆给 NPU**，产生 `6.49 s` 的 NPU 尾延迟）。
- 针对 VENTUNO Q（`4×A78C SDOT + 4×HVX v75`）重新标定为确定性均衡值（HVX 模式：`hc=42%、faq_c1=0、sh=46%、moe_npu_pct=53%`；同时移除 `macro_moe_worker` 在 `Q4_HAS_ARM_DOT` 下的冗余 `x_sub` `memcpy`）。
- 在 4K Needle 实测中发现并修复了暖块（Chunk 2+ / `--prewarm`）隐藏瓶颈：当 Tier-1 已缓存超过目标比例的专家时（原占 89% token，CPU 空等 9.64 s），将最小批量的 Tier-1 专家直接划给 CPU 做零 I/O 内存读取，使 Chunk 2 `routed` 从 `12.02 s` 降至 **`5.51 s`**。

### 方向 2：Cortex-A78C 4-Head × 2-Key `DOTPROD` FlashAttention（`fa_attn` 6.50 → 4.38 s）
- 在 [`src/qwen4_batch.h`](../src/qwen4_batch.h) 中新增 `fa_g64_pack_q_sdot4` 与 `fa_g64_accum_pair_tile_sdot`（`#elif defined(__ARM_FEATURE_DOTPROD)`，同时覆盖稠密 `<2K` 与稀疏 QSA `2K–128K` 路径）：
  - 利用 `vtrn1/2q_u32 + vtrn1/2q_u64` 将每查询 8 头打包为 2 组 4-head 交织向量，配合 8 个独立 `vdotq_laneq_s32` 累加器打满 A78C 双 ASIMD 流水线，彻底消除每个 key 对的 256 次 `vaddvq_s32` 水平归约；
  - 复用现有纯 NEON `fa_g64_update_8heads_pair_vexp` 与融合双 key `V` 累加，将 Q 读取量与 `acc[32 KB]` 访存量双双减半。
- 端到端效果：`fa_attn` 从 `6.50 s` 降至 **`4.38–4.45 s`（提速 1.48×）**，2K `k=4+Eq.4` 率先突破 **41.14 tok/s**。

### 方向 3：纯 HVX 无查表 `hmx_pack_x` + 全形状广义 HMX + 流水线隐藏（51.75 tok/s）
- **关键微基准发现**：扩展 HMX 至全形状后，实测发现原版纯标量逐字节查表的 `hmx_pack_x` 在 `K=2048, B=64` 上独占 **`4.82 ms`**（超过旧版 HMX 总耗时 `8.73 ms` 的一半！）。
- **纯 HVX-128B 平衡 7 进制打包**：利用精确定点近似 `q = round(x * 4681 / 32768)`（256 个 `int8` 全域零误差）+ 5 级 `vshuff(-4 / -64)` 向量转置与 VTCM 零栈暂存，将 `hmx_pack_x` 压至 `~0.15 ms`（提速 ~30×）：
  - `2048×8192`（`la_qkv` / `fa_q`, `B=64`）：HVX `14.01 ms` → 旧 HMX `8.73 ms` → **新 HMX `4.29 ms`（3.27× vs HVX，~250 GMAC/s）**
  - `2048×4096`（`la_z`, `B=64`）：HVX `6.58 ms` → **新 HMX `2.29 ms`（2.87×）**
  - `4096×2048`（`la_out` / `fa_o`, `B=64`）：HVX `5.37 ms` → **新 HMX `3.27 ms`（1.64×）**
  - `Q4_OP_MOE_Q4_MACRO`（`gate+up` 共享一次 X 打包 + `down 512→2048`, `B=64`）：HVX `~2.65 ms` → **新 HMX `~1.30 ms`（~2.0×）**
  - 批量门槛随之放宽至 **`B >= 20`**（`B=20..32` 单块与 `B=33..64` 双块全段大幅领先 HVX）。
- **双/三波异构流水线**：HMX 提速后 DSP 反向空等 CPU，新增 `fa_q` 双波隐藏（`fa_q[0..63]` + `fa_q[64..127]` 全程藏在 CPU `fa_k+fa_v+qsa_qk` 背后，`w=0.00s`）与 `la_qkv + la_z(32)` 三波流水（CPU `4.75 s` vs DSP `4.75 s` 精确平衡），并给 Tier-1 `rpcmem` 补上 `256→128→64→32 MiB` 尾部折半回收，使默认 HMX 下可用 Tier-1 槽数达到 **`1,226` 槽（`2,069 MB`）**。

### 实体 VENTUNO Q 端到端阶段对比（Dual-BF16，4 线程，`T1=1,226` / `T2=4,096 MB`）

| 阶段 | 2K Fast (`k=4 + Eq.4`) | 2K Stock (`k=8`) | 4K Needle (`849271.`) | 逐位核对 |
| --- | ---: | ---: | ---: | --- |
| 基线 (`bdbb049`, SDOT + HVX) | `56.49 s` (`36.25 tok/s`) | `67.26 s` (`30.45 tok/s`) | `~125 s` (`~32.8 tok/s`) | — |
| + 方向 1（分担比再平衡） | `52.02 s` (`39.37 tok/s`) | `59.97 s` (`34.15 tok/s`) | — | — |
| + 方向 2（4-Head `FA_SDOT`） | `49.78 s` (`41.14 tok/s`) | `57.87 s` (`35.39 tok/s`) | `108.45 s` (`37.77 tok/s`) | 精确召回 `849271.` |
| **+ 方向 3（广义纯 HVX HMX + 三波/双波 + 暖块溢出修复，默认开启）** | **`39.58 s` (`51.75 tok/s`, `+42.8%`)** | **`45.22 s` (`45.29 tok/s`, `+48.7%`)** | **`83.25 s` (`49.20 tok/s`)** | **`6,664` 次调用 / `16.36 亿` FP32 零位差 (`b6be7772f99e4f60`)，`test_v75_verify` `failures=0`** |
| **+ 第三阶段极限推进（混合 HMX `hc_up` + 3 波 FA Q8 + FP16 DeltaNet + 100% NPU 隐藏 `sh_exp` + NPU/并行 PLE）** | **`33.95 s` (`60.32 tok/s`, `+66.4%`)** | **`39.67 s` (`51.63 tok/s`, `+69.6%`)** | **`72.23 s` (`56.71 tok/s`)** | **`8,600` 次调用 / `19.32 亿` FP32 零位差，重复校验逐位一致，`849271.` 精确召回** |

---

## 第三阶段极限推进：突破 60 tok/s 预填充与 Q4 视觉编码器 HMX（51.75 → 60.32 tok/s）

针对 `51.75 tok/s` 剖面中的剩余瓶颈逐项击破，最终在实体 VENTUNO Q 上实现 **2K Fast `60.32 tok/s` / 2K Stock `51.63 tok/s` / 4K Needle `56.71 tok/s` / Q4 ViT `2.37 s`（1.90×）**：

1. **混合 HMX `Q4_OP_HC_COLLAPSE_LARGE`**（[`src/qwen4_hmx.h`](../src/qwen4_hmx.h), [`src/qwen4_skel.c`](../src/qwen4_skel.c)）：`hc_down (8192→256)` 仅 8 个输出 tile，保留在 HVX（`1.75 ms`）；`hc_up (256→8192)` + 融合 `sigmoid(mv) * Hn_all` 跨流归约（256 tiles × 4 groups）迁移至 HMX（`~0.84–2.06 ms`），`hc` 从 `6.34 s` 降至 **`5.89 s`**，与 HVX 逐位一致。
2. **双波 `la_out / fa_o` 异构均衡（64 HMX + 16 HVX || 36 + 12 CPU）**：消除原 `64+32` 第二波 CPU 空等，`gemm` 等待从 `1.66 s` 降至 **`0.47 s`**。
3. **3 波 `FA` Q8 卸载（0 额外 IOVA）**：`fa_k` 与 `fa_v` 本已在 DSP `rpcmem`（Q8 `g64`），直接复用 `Q4_OP_Q8_GEMM_LARGE` 组成三波均衡（Wave 1 `fa_q[0..63]` || CPU `quantize+fa_k[64..127]+fa_v[96..127]`；Wave 2 `fa_q[64..127]` || CPU `fa_v[64..95]+qsa_qk[0..79]`；Wave 3 DSP `Q8(fa_k+fa_v)[0..63]` || CPU `qsa_qk[80..127]`），`fa_p` 从 `4.95 s` 压至 **`2.84 s`**。
4. **ARMv8.2-A 原生 FP16 NEON DeltaNet 状态更新（`Q4_PF_FP16=1`，默认开启）**：将 `dn_gemm_nt_128_f16` 与 `dn_state_rank_update_f16` 引入 Chunkwise WY DeltaNet（32 KB L1D 常驻 `S_h[128][128]` + 8 路 `vfmaq_f16`），`la_state` 从 `4.10 s` 降至 **`3.42 s`**，4K Needle `849271.` 召回稳定无损。
5. **100% NPU `shared_expert` 异步双缓冲隐藏于 CPU `router` 背后**：提前完成 `quantize_x + deinterleave_qx`，在独立 `pthread` 上以双缓冲 ping-pong 调度 32 波 `B=64` HMX `shared_expert`（`1.58 s`）与 CPU `router`（4×4 FP16/FP32 寄存器分块）完全并发执行，将 `shexp` 暴露耗时从 `1.53 s` 压至 **`0.02 s`**。
6. **PLE Engram NPU 卸载 + 去 `memmove` 并行化**：在 `run_ple_engram_batch` 中将批大小提升至 `cb=64`，`key_proj (8192×2048)` 卸载至 NPU 与 CPU `value_proj` 并行，用 9 帧前导滑动窗口彻底消除每 token `262 KB memmove` 并并行化 `rmsnorm + conv1d`，`ple` 从 `0.98 s` 降至 **`0.55 s`**。
7. **Q4 视觉编码器（ViT）全形状 HMX 泛化**：将 `q4_hmx_shape` 扩展至 `K ∈ [256, 4608]`（256 对齐，`HMX_MAX_G=72`）及 `M % 16 == 0` 尾行处理（覆盖 `fc1 M=4304` 与 `K=1280/4352/4608` 全部 110 个 Q4 ViT 矩阵），自动将 Q4+HMX 默认 `--vit-split` 调至 `90%`。实体板 `arch-overview.png (448×256 → 112 visual tokens)` 实测：
   - `HMX=off (--vit-split 72)`: **`4.50 s`**（TTFT `9.19 s`）
   - `HMX=on (--vit-split 86 / 92)`: **`2.40 s` / `2.37 s`（1.90× 提速**，视觉预填充 `3.80 s`，TTFT 降至 `6.21 s`）
   - `HMX=check (--vit-split 100)`: 全 110 个矩阵 **0 `[ViT-HMX] WARNING`、逐位 0 误差**。
8. **解码端微调（`--lm-split 55` 默认、`--mtp 2` vs `3` 及 `Q4LP` 复测）**：
   - 将 Linux v75 默认 `g_lm_split_pct` 调为 **`55`**（实测 `lm_head` 从 `7.9 → 7.1 ms/tok` 达到 NPU/CPU 最优均衡，同时保持 `1,225` Tier-1 槽位 / `2,067 MB`）。
   - `--mtp 2` 仍是四任务均值最优（`12.87 tok/s`，JSON `14.45 tok/s`），`--mtp 3`（默认阈值 `2.6/1.5`）在 C/EN/ZH 上领先（`13.38 / 12.66 / 12.18 tok/s`）。
   - `Q4LP` 在新引擎下复测：`loop-auto` **`10.56 tok/s`**（`T_avg=1.85`）、`loop-t2` **`11.00 tok/s`**、`loop-t3` **`8.76 tok/s`**。

## Direct FP16 HMX 预填充

VENTUNO Q 的 Linux v75 HMX 构建默认使用 Direct FP16（`Q4_PREFILL_HMX=fp16`）。Q4、Q8 和 BF16 投影共用单平面 FP16 HMX 内核，按 token 缩放激活，并在一个提交中处理最多 128 个 token。Macro-MoE 在首个预填块可合批提交最多四个专家切片，后续块使用单切片提交。DeltaNet 的两个 64-token WY 块共用 VTCM 中的状态，离开 DSP 路径前将状态写回。密集 FlashAttention 在连续的前 2,048 个 token 内使用 HMX 和 HVX，符合条件的稀疏 QSA 批次也默认使用 HMX。用 `Q4_PF_QSA_HMX=0` 可切回 CPU 稀疏注意力。FP16 舍入可能改变 logits 和专家路由。用 `Q4_PREFILL_HMX=on` 可选择原有整数重建路径，用 `Q4_PREFILL_HMX=off` 可关闭 HMX 预填充。

板端使用 Q4 dense、BF16 embedding 和 Engram、四个 A78C 计算线程、`--cache-mb 1792 --t2-mb 4096 --router-bias 0 --mtp 0`。下表的 2K 速度取自最终构建，每轮启动新进程，关闭诊断。

| 工作负载 | 两轮预填时间 | 两轮速度 |
| --- | ---: | ---: |
| Fast，`k=4 + Eq.4` | 12.30 / 12.25 s | 166.45 / 167.14 tok/s |
| Stock，`k=8` | 14.17 / 14.14 s | 144.49 / 144.83 tok/s |

Fast 的 FlashAttention 阶段为 0.57 s，DeltaNet 状态更新为 1.39–1.40 s，MoE 为 3.88–3.90 s。DSP 处理 296,714 个 routed 专家 token，占 90.55%。内核检查包括 Q4/Q8/BF16 投影、HC、MoE 合批、DeltaNet 输出和状态、带因果掩码的 FlashAttention，板端结果为 `failures=0`。137-token 测试覆盖 128-token DSP 批次接 9-token CPU 尾批，合批与单切片提交的隐藏向量、DeltaNet 状态哈希和生成 token ID 均相同。

`Q4_PF_HC_NPU` 控制 128-token 批次中由 DSP 处理的 HC token 数。交接构建上，104 和 112 的 Fast 2K 中位时间分别为 12.17 s 和 12.19 s，128 实测 12.77 s。默认值为 104。`Q4_PF_MOE_LIST=0` 可用于对照单切片提交。`Q4_PF_HMX_DMA=1` 对可容纳在双缓冲中的权重 tile 启用 User DMA。 同配置 2K Fast 对照中，L2 取权重为 12.42 s，User DMA 为 12.44 s，隐藏向量、DeltaNet 状态哈希和生成结果一致。默认使用 L2 取权重。

首版 Direct FP16 的 4K Needle 使用 `--needle-bench 4096 --needle-pos 2048`。原主线用时 72.22 s（56.72 tok/s），Direct FP16 用时 33.23 s（123.27 tok/s）。两者都召回 `849271.`，八个生成 token 的 ID 相同。启用后续块合批时板端曾重启，关闭后通过这项回归。2K 默认 HMX 对照的隐藏状态哈希均为 `cf3add0ae8c77dc7`，首 token、logit 和生成 ID 一致。服务端在 3,510-token 请求中取消预填后提交了已完成的 2,048-token 宏批，生成 0 个 token。后续请求继续生成 8 个 token，清空会话后也可正常生成。

### 稀疏 QSA 的 HMX 加速

CPU 继续为每个 query 选出 top-512 个块。DSP 按 64 个 key 读取 FP16 K/V，用 HMX 计算 QKᵀ 和 PV，并由 HVX 在 online softmax 中应用选块掩码和因果掩码。结果在 DSP 上直接进入 `fa_o`。该路径覆盖 4,096 个 token 以内符合批次条件的文本预填。DSP 库在初始化时报告掩码支持情况。旧库走 CPU 稀疏注意力，启动时会提示更新配套的 `libqwen4_skel.so`。

| VENTUNO Q 用例 | CPU 稀疏注意力 | HMX 稀疏注意力 | 第二段 2K 的注意力 |
| --- | ---: | ---: | ---: |
| 4,096-token Fast Needle，两轮 A/B | 33.40–33.44 s / 122.48–122.65 tok/s | 26.17–26.24 s / 156.08–156.53 tok/s | 9.13–9.16 → 2.14–2.16 s |
| 4,225-token Stock Needle | 39.41 s / 107.22 tok/s | 32.33 s / 130.69 tok/s | 9.14 → 2.16 s |

所有配对测试均召回 `849271.`，每对的八个生成 token ID 均一致。Stock 用例超过 4K 的最后 129 个 token 走 CPU 注意力。板端 verifier 零失败，掩码算子相对 FP32 参考的峰值归一化最大误差为 0.152%。`Q4_PF_QSA_HMX=check` 对比了 4K 的 20 个采样批次，CPU 与 DSP 的相对 L2 误差为 0.283–0.458%。2,073-token 用例的 25-query 尾批覆盖 10 个全注意力层，误差为 0.300–0.483%，生成 ID 与 CPU 对照一致。启用 HMX 的稀疏段中，隐藏向量和 recurrent 状态哈希会随浮点舍入变化。[README 复测命令](../README.md#quick-start-ventuno-q--hexagon-v75-linux)

### 板载 NVMe 直读

在 Samsung PM9C1a 512 GB（ext4、PCIe Gen4 ×4）上，用 `O_DIRECT` 打开实际专家文件，并用页对齐缓冲区同步 `preadv`。每组取三轮中位数。顺序读每轮 1 GiB，以 1 MiB 发起读取。专家读每轮取 16 层，各层固定随机抽 64 个专家，按专家文件偏移排序，每次读取 1,769,472 字节。QD 等于并发读取线程数。

| QD | 顺序直读（GB/s） | 专家块直读（GB/s） |
| ---: | ---: | ---: |
| 1 | 0.725 | 0.912 |
| 2 | 1.754 | 2.195 |
| 4 | 2.478 | 3.046 |

用对应构建的主机和 DSP 二进制运行下列命令即可复测 Fast。Stock 改用 `--top-k 8`，去掉 `--eq4`。

```bash
export ADSP_LIBRARY_PATH="$Q4_BIN;/usr/lib/rfsa/adsp;/dsp/cdsp"
"$Q4_BIN/qwen4_ventuno" \
    --dir "$QWEN4_PACKED_DIR" --dense qwen4_dense_q4.bin \
    --embed qwen4_embed_bf16.bin --engram qwen4_engram_bf16.bin \
    --npu --threads 4 --cache-mb 1792 --t2-mb 4096 \
    --top-k 4 --eq4 --router-bias 0 --mtp 0 --temp 0 --gen 4 --prefill-bench 2048
```

设置 `Q4_PF_PROF=1` 可输出阶段耗时。设置 `Q4_PREFILL_CHECK=1` 可记录隐藏向量和 DeltaNet 状态的哈希。性能测试关闭这两个诊断选项。
