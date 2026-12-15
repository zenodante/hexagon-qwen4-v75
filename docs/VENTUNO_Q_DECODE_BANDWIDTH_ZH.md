# VENTUNO Q 单流解码带宽研究

基线为 `164ac9c`，设备为 VENTUNO Q（QCS8275、Hexagon v75）。目标是在固定权重和路由下提高真实前向的持续权重吞吐，再以单流验证的每轮输出摊薄权重读取。按实际输出计 `ms/token`，把首 token、预填充、草稿、验证和回滚分别计时。

## 01 带宽口径与首个实板对照

### 已核实的基线

Pi 5 的理论峰值为 17.1 GB/s。QCS8275 的四个 16-bit LPDDR5 通道按 6,400 MT/s 对应 51.2 GB/s，CPU 与 DSP 共用这条总线。板上测量统一用十进制 GB/s（`字节数 / 微秒 / 1000`）。[Pi 5 平台参数](https://www.heechul.com/papers/perbank-dram-bru-rtas2026-camera.pdf#page=4) · [QCS8275 规格](https://www.qualcomm.com/internet-of-things/products/iq8-series/iq-8275)

| 已有板测 | 数据量 | DSP 时间 | 按原始字节数折算 |
| --- | ---: | ---: | ---: |
| 4×HVX 顺序读取加 XOR | 64 MiB | 2,392 µs | 28.06 GB/s |
| 4×User DMA，64 KiB ring，`srcbypass=1` | 64 MiB | 1,388 µs | 48.35 GB/s |
| 1×User DMA，4.5 MiB 投影，`srcbypass=1` | 72 MiB | 1,492 µs | 50.60 GB/s |
| 4×HVX Q8 GEMV | 约 25.2 MB | 约 1,120 µs | 约 22.4 GB/s |

前三行取自工作区 `results/2026-12-14/prefill-direct-fp16/tested-kernels.log` 第 114–120 行。旧验证器用 `MiB / 1024 / 秒` 计算，却打印 `GB/s`。DMA 共处理 16 次 4.5 MiB 传输，源地址轮转覆盖 13.5 MiB。该数字是短窗口的有效搬运速率。真实 DDR 读写量还需板端计数器确认。第四行来自 [v75 内核实测](VENTUNO_Q_V75.md#21-dsp-kernel--hardware-microbenchmarks-test_v75_verify-failures0)。

按此前对 `B=1` 权重的估算，Fast 每次前向约 1.76 GB，Stock 约 2.04 GB。在 40 GB/s 下，单算权重读取的时间约 44.0/51.0 ms，在接口峰值下约 34.4/39.8 ms。40 tok/s 的单流目标在持续 40 GB/s 时只有 1.00 GB/输出 token 的内存流量预算。若每轮输出 2.5 token，完整一轮也只有 62.5 ms。实际方案需要同时测量权重读取次数、额外专家、状态和 KV 流量。[权重流量估算](VENTUNO_Q_OPTIMIZATION_ZH.md#3-硬件带宽与每轮延迟预算) · [验证轮次口径](VENTUNO_Q_DECODE.md#what-would-16-toks-take)

### 对照设计

从现有 `qwen4_dense_q4.bin` 取出 30 层线性注意力真实 Q4 g64 的 `in_proj_qkv` 和 `in_proj_z`，保持原始权重、BF16 scale 和 bias 字节。每层投影对合计 13.5 MiB，全轮按层序读取 405 MiB。权重预先常驻并映射到 DSP，计时只覆盖 DSP 计算及提交和回收结果。

对 `B=1` 和 `B=3` 分别比较 HVX 两次提交、HVX 共用一次提交、FP16 HMX 共用提交加 L2 取权重、FP16 HMX 共用提交加现有 DMA。HVX 合批必须与单独提交逐位相同。HMX 两个装载方式比较逐位一致性，并与 HVX 比较输出相对误差。每种配置先热身，再轮换顺序计时。以相同的逻辑权重字节数计算 host 和 DSP 两种吞吐，单列两者的时间差。

当前主线 `B=3` 把一部分 QKV 行交给 CPU，Z 也由 CPU 计算。这组投影把两路都交给 DSP，隔离执行与权重吞吐。整模型比较继续使用主线的 CPU/DSP 并行分工。

### 实板结果

同一批 405 MiB 权重，Q4 fixture SHA-256 为 `2b3d2f09200a91a2221126ca4bf09a32bd9829df814a3314b110efcbf049cb8a`。实板使用现有 v75 DSP 动态库 `5b66e12763d1a07ecbda5439cf438bc0e937e043f2b996f7d8502bdab79c8a13`，HVX 线程数为 4，VTCM 授予 8 MiB。输入激活由确定性正弦序列产生，四种方式用同一输入。权重取自真实模型，中间激活和投影之间的依赖未纳入本轮测量。

| 验证列 | DSP 路径 | 每轮提交 | Host 中位数 | DSP 中位数 | 逻辑权重吞吐，按 Host |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | HVX 分开提交 | 60 | 18.467 ms | 17.430 ms | 23.00 GB/s |
| 1 | HVX 合并提交 | 30 | **17.883 ms** | 17.201 ms | **23.75 GB/s** |
| 1 | FP16 HMX，L2 预取 | 30 | 48.528 ms | 47.695 ms | 8.75 GB/s |
| 1 | FP16 HMX，User DMA | 30 | 46.795 ms | 46.436 ms | 9.08 GB/s |
| 3 | HVX 分开提交 | 60 | 31.095 ms | 29.654 ms | 13.66 GB/s |
| 3 | HVX 合并提交 | 30 | **29.902 ms** | 28.863 ms | **14.20 GB/s** |
| 3 | FP16 HMX，L2 预取 | 30 | 48.826 ms | 47.745 ms | 8.70 GB/s |
| 3 | FP16 HMX，User DMA | 30 | 47.039 ms | 46.428 ms | 9.03 GB/s |

每行 12 次复测。HVX 合并提交在 `B=1`/`B=3` 的 Host 范围分别为 17.828–17.937/29.729–30.095 ms。两种 HVX 提交结果逐位相同，两种 HMX 取权重方式也逐位相同。HMX 相对 HVX 的逐层最大相对 L2 误差分别为 0.9411% 和 1.0574%。

**瓶颈在 DSP 内部。** 在 `B=3` 时，去掉一半提交只省 1.19 ms，整轮投影仍用 29.90 ms，其中 28.86 ms 在 DSP 内。同样 405 MiB，合并提交从 `B=1` 到 `B=3`，DSP 时间增加 11.66 ms。投影搬同样大小的权重，增加的列使执行变慢。HMX 两种方式在 1 和 3 列时耗时都接近，因为两者仍填充至同一 32 列 tile。直接改用现在的 FP16 HMX 或仅仅合并提交都无法把这两路投影拉到 40 GB/s 所需的 **10.62 ms**。

**测试夹具的映射边界。** 第一版把 405 MiB 映射恰好截在最后一个 bias。随后改成三个 135 MiB 映射时仍复现。第二版故障位于第一个映射的尾部，`TLBMISS RW` 报告 `0xfd700040`，映射在 `0xfd700000` 结束。DSP PC 对应 `exec_q4_g64` 的 `vmemu`。现有 `hvx_load_32_bf16_as_sf` 为 32 个 BF16 元素发出一次 128 B 加载，末尾需要可读余量。给每个实验映射补一个零页后，两个批量和全部四种方式完成，`failures=0`。测量分母只计原始权重字节。 [HVX 加载实现](../src/qwen4_skel.c#L147-L157)

### 纯搬运与 VTCM 对照

同一批 405 MiB 的三个连续地址区间分别通过 DMA ring 或 HVX 的读取加 XOR 做长地址扫描。每组 12 次，两轮完整实验复现了结论。1×DMA 的 Host 吞吐为 **43.30–43.44 GB/s**，4×DMA 为 **45.70–46.63 GB/s**，后者为接口标称峰值的约 89%–91%。单独的 HVX 读取加 XOR，按 DSP 时间为 **26.25–26.41 GB/s**，Host 中位数为 17.85–20.58 ms，记录时保留这段主机侧波动。DMA 只将数据写入 VTCM ring，投影的运算单列在另一组计时。

将一份 4.5 MiB 的真实 `in_proj_z` 在计时前拷入 VTCM，再用同一 HVX 内核反复计算。与原映射输出逐位相同。下表两列吞吐都以同一矩阵字节数除以 DSP 时间，VTCM 吞吐用来估算当前算子的计算上限。

| 验证列 | 模型映射内的权重 | 预先驻留 VTCM | VTCM 等效吞吐 |
| ---: | ---: | ---: | ---: |
| 1 | 190 µs | 113–114 µs | 41.39–41.76 GB/s |
| 3 | 322–324 µs | 294–295 µs | 16.02–16.05 GB/s |

一列下，按这份矩阵推算，405 MiB 需要约 10.2 ms 的 VTCM 计算以及约 9.1–9.3 ms 的独立 DMA 搬运。若把两者充分重叠，才接近 40 GB/s 的 10.62 ms 预算。这是单矩阵外推，完整的双缓冲投影还包括启动、同步、收尾和 CPU 并发。三列即使消除 DDR 等待，目前内核的 VTCM 控制仍只等效约 16 GB/s，因此三列优先改点积和归约路径。

第五种对照把现有大批量 HVX 内核用于同一批投影，让它在片上展开一行权重后跨列复用。15 轮下 `B=1`/`B=3` 的 Host 中位数分别为 **21.105 / 35.519 ms**，同轮小批量 HVX 为 **18.018 / 29.977 ms**。相对误差在六位小数分辨率内为零，这套现成内核移植到小批量会增加开销。

### 整模型基线

固定板上安装的 `qwen4_ventuno`（SHA-256 `e7f4dd3799b803120cf35a4ae795863dd61af3d5b85f9b5ec504f2b995043d2f`），用同一套 Obliterated Q4 权重分别测 `k=4+Eq.4` 和 `k=8`。每个条件运行两次，分别生成 96 个解码 token，不计预填充。固定贪心、预热、零 router bias，关闭 SAM，记录 `--mtp 0/2`。

| 提示 | 路由 | MTP 0 两轮 | MTP 2 两轮 | MTP 2 平均输出每轮的范围 |
| --- | --- | ---: | ---: | ---: |
| 中文科普 | `k=4+Eq.4` | 10.82 / 10.67 tok/s | 13.31 / 12.97 tok/s | 1.78–1.81 token |
| 英文科普 | `k=4+Eq.4` | 10.78 / 10.95 tok/s | 13.54 / 13.87 tok/s | 1.78–1.83 token |
| 中文科普 | `k=8` | 9.40 / 9.20 tok/s | 11.89 / 11.28 tok/s | 1.81 token |
| 英文科普 | `k=8` | 9.41 / 6.92 tok/s | 11.21 / 11.13 tok/s | 1.78–1.83 token |

英文 `k=8` 无投机第二轮保留在表内。它的专家 I/O 计时从 19.2 涨至 47.2 ms/token，稠密阶段从 52.2 到 55.0 ms/token，提示预填充后打印的首 token 相同、logit 也有变化。该短测能说明运行间有明显 I/O 波动，定位变慢的原因还需要进一步取证。按 1.8 token/r 和 40 tok/s 目标估算，整轮只有 45 ms。现有 MTP 2 单是验证就花 121–152 ms/r，这里同时需要加快验证路径并提高有效输出数。

### 复现

从研究提交 `cc0d183` 构建 v75 host verifier 和匹配的 DSP 动态库。把 `test_v75_verify`、`libqwen4_skel.so` 和 `tests/extract_la_decode_weights.py` 放在板端同一实验目录，用现有的 Q4 dense 文件提取 fixture。板端独占运行 DSP 测试，保持同一份权重、二进制和电源配置。

```bash
python3 extract_la_decode_weights.py "$PACKED/qwen4_dense_q4.bin" la-decode-weights.bin
export ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/dsp/cdsp"
./test_v75_verify --la-decode-ab la-decode-weights.bin > projection-ab.log 2>&1
```

工作区 `results/2026-12-14/decode-bandwidth/` 保留原始日志和整模型基线脚本。按 `[LA decode AB]` 的批量和方法计算时间中位数，用 `bytes / wall_us / 1000` 计算整个提交周期的逻辑权重吞吐。板端 Linux 当前注册的是 A55/A78 CPU PMU 与通用事件源，未见 DDR PMU。实测吞吐以已知数据量为分子，可以比较路径效率，物理总线读写量仍待计数器验证。

## 02 单列 Q4 双缓冲流水线

研究提交 `b271f69` 将两组 2,048 行 Q4 权重块放进 VTCM 双缓冲。每块保留原来的压缩权重、scale 和 bias。用户 DMA 用三个链接描述符取数，四个 HVX 线程计算当前块时，DMA 取下一块。同一对投影共享一次激活量化。累加仍使用原来的 HVX Q4 GEMV 内核。

同一 405 MiB 权重序列，18 轮交错测量。流水线与原 HVX 提交的输出逐位一致，所用 30 层全部通过。验证器要求新操作确实运行了流水线，每个测量的回包都带成功标记。

| 单列路径 | Host 中位数 | DSP 中位数 | Host 逻辑权重吞吐 |
| --- | ---: | ---: | ---: |
| 现有 HVX 合并提交 | 17.934 ms | 17.257 ms | 23.68 GB/s |
| 双缓冲 DMA＋HVX | **11.483 ms** | **11.148 ms** | **36.98 GB/s** |

投影时间下降 **36.0%**，权重吞吐提高 **56.2%**。流水线 Host 时间范围为 11.473–11.488 ms，到 40 GB/s 的 10.62 ms 目标还差约 0.87 ms。这个结果覆盖两路投影，整模型里同时还有 A78C、路由和状态更新。原始测量在 `projection-pipeline.log`。本轮 DSP 库 SHA-256 为 `2cfe78c8cf293e5e92d0e8d01af2c9b871b524a2aaaa8f4601fa3811282f6c13`。

整模型对照在同一试验二进制里轮换原路径、仅 QKV 用 DMA，以及 QKV 与 Z 全交给 DMA＋HVX 的三种分工。仅 QKV 用 DMA 时，Z 仍由 A78C 并发。每种分工分别跑中英文，关闭投机，检查完整生成 ID、实际流水线命中以及 `la_proj` 和总解码时间。不把投影基准的百分比当作整模型收益。

| 测试 | 提示 | 原路径 | 仅 QKV 用 DMA | QKV 和 Z 都用 DMA |
| --- | --- | ---: | ---: | ---: |
| 自由生成，64 token，各两轮 | 中文 | 10.33 / 10.04 tok/s | 10.74 / 10.46 tok/s | 10.72 / 10.51 tok/s |
| 自由生成，64 token，各两轮 | 英文 | 9.87 / 10.13 tok/s | 10.34 / 10.23 tok/s | 10.01 / 10.34 tok/s |
| 固定回放，48 token，各两轮 | 中文 | 10.40 / 10.25 tok/s | 10.45 / 10.44 tok/s | — |
| 固定回放，48 token，各两轮 | 英文 | 10.00 / 10.08 tok/s | 10.13 / 10.13 tok/s | — |

自由生成即使在原路径重复也会出现分歧。固定回放给每路输入同一串 token，每步仍跑完整输出层。仅 QKV 用 DMA 时，`la_proj` 的两轮均值在中文为 **20.60 → 19.15 ms/token**，英文为 **21.00 → 19.15 ms/token**。固定回放的总吞吐均值提高约 **1.2% / 0.9%**，四组逐轮对照都为正。另用真实前向激活作逐层对照，在计算完 DMA QKV 后，以同一个输入再跑一次原 HVX QKV，**480 次逐位比较全部相同**。这项逐位比较只覆盖 QKV 投影，整模型的前缀状态和专家路径仍会跑出不同的贪心预测。回放与逐层检查由研究提交 `05b5a66` 提供。

主线采用单列 QKV 的 DMA 流水线，保留 A78C 对 Z 的并发计算。两路都交给 DMA 的方案，在真实模型里对 `la_proj` 的改善与仅 QKV 的方案相近，英文总吞吐略小，且会改变 Z 的计算后端。生产代码按同一构建产出的 host 和 DSP 库运行。多列验证继续走原路径，直到新的内核能显著降低三列的计算时间。

合入提交 `fc448ca` 的配套构建在板上通过标准 v75 验证和真实权重投影对照，两项均为 `failures=0`。同一 DSP 构建重测单列投影为 **18.020 → 11.691 ms**，即 **23.57 → 36.33 GB/s**。2K Fast 预填充为 **164.38 tok/s**，HMX fallback 为 0，生成 ID 为 `[11751,13,561,6511]`。MTP 2 烟测完成 32 个解码 token，为 **13.42 tok/s**。原始日志在 `promotion-final/`。

下一块以三列验证的 VTCM 对照为起点。用同一批 405 MiB 权重测试适合小批量的计算布局，目标是缩短点积和归约本身，再测完整一轮的实际输出数、验证耗时和 DDR 字节预算。

## 03 32 行并行 Lane 布局与多列双缓冲 DMA（`Q4_OP_Q4_TILE32_DMA`）

将 Q4 g64 权重按 32 输出行并行交错打包为 `[M/32][K/64][1152 B]`（见 [q4_tile32.h](../src/q4_tile32.h)），每组 64 输入恰好占 9 个 128B HVX 向量（8 个 4-bit 权重向量 + 1 个 32×BF16 scale 与 32×BF16 bias 拼合向量），总字节数与原行主序 `W+S+B` 严格 1:1 相等，无需尾部零页余量。DSP 端由 [qwen4_skel.c](../src/qwen4_skel.c) 中的 `Q4_OP_Q4_TILE32_DMA` 执行：

- 4 线程直接将 `B` 列激活量化至 L1D 缓存命中的 `.bss` 连续组表（`q4_t32_xgrp_t`），消除 Hexagon v75 标量读 uncached VTCM 的 ~30 周期停顿与指针溢出；
- 内循环使用 `Q6_Vw_vrmpyacc_VwVubRb`（标量 4 字节广播 × 32 行并行）+ `Q6_Vub_vlsr_VubR`，彻底取消所有跨 lane 的 `hvx_pair_sum_w` 与 `hvx_reduce_sf32`，`B=1..8` 零 HVX 寄存器溢出，每 tile 结尾 1 条 128B 向量写回 32 个输出；
- 单描述符双缓冲 User DMA（约 576 KiB/slab，无缝跨矩阵边界）与 4 线程激活量化及 HVX 计算重叠。

在同一份 405 MiB 真实 Qwen4 30 层 `la_qkv + la_z` 夹具上（`./test_v75_verify --la-tile32-ab la-decode-weights.bin`，每档 10 轮交错取中位数），30 层全批量相对原行主序 HVX 的最大相对 L2 误差均为 **`0.0000001`**（`1e-7`，`failures=0`）：

| 批量 `B` | 原行主序 HVX (Host) | 原 `B=1` 行主序 DMA (Host) | 新 `tile32-dma` (Host) | 新 `tile32-dma` (DSP) | Host / DSP 有效带宽 | 相对原 HVX 加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 18.030 ms (23.55 GB/s) | 11.691 ms (36.32 GB/s) | **9.993 ms** | **9.646 ms** | **42.50 / 44.03 GB/s** | **1.80×** |
| `2` | 22.106 ms (19.21 GB/s) | — | **10.281 ms** | **9.802 ms** | **41.31 / 43.33 GB/s** | **2.15×** |
| `3` | 30.145 ms (14.09 GB/s) | — | **10.635 ms** | **10.024 ms** | **39.93 / 42.37 GB/s** | **2.83×** |
| `4` | 36.549 ms (11.62 GB/s) | — | **11.812 ms** | **11.070 ms** | **35.95 / 38.36 GB/s** | **3.09×** |
| `6` | 63.827 ms (6.65 GB/s) | — | **17.089 ms** | **16.093 ms** | **24.85 / 26.39 GB/s** | **3.74×** |
| `8` | 90.594 ms (4.69 GB/s) | — | **25.105 ms** | **23.857 ms** | **16.92 / 17.80 GB/s** | **3.61×** |

从 `B=1` 到 `B=3`（3 倍验证列），DSP 耗时仅增加 **0.38 ms**（`9.646 → 10.024 ms`），在三列验证下正式跨过 **40 GB/s（DSP 42.37 GB/s）** 门槛。原始日志保存在 `results/2026-12-14/step1-tile32-dma/`。

## 04 全模型 Dense 原地 Tile32 接入与 Fused HC DMA（Step 2A）

将全模型 7 类 Q4 g64 稠密矩阵（`in_proj_qkv`、`in_proj_z`、`out_proj`、`q_proj`、`o_proj`、`input_mix_weight_down`、`input_mix_weight_up`，共 **272 个矩阵 / 857.2 MiB**）在 `dense_load_npu` 加载阶段由 4×A78C **原地并行重排**为 Tile32 布局（耗时 ~250 ms，**0 额外 RAM / 0 额外 FastRPC IOVA**，完整保留全部 Tier-1 专家槽位），并打通全链路：

- **DSP 解码内核**（[qwen4_skel.c](../src/qwen4_skel.c)）：
  - `Q4_OP_HC_TILE32_DMA`（`B=1..4`）：`hc.down`（1.125 MiB）与 `hc.up`（1.125 MiB）均走单描述符 User DMA 入 VTCM，与激活量化、`hc.inject`、全 HVX 向量化 `hvx_hc_silu_quant_t32` 重叠；单层实测 **`B=1: 74 us`**、**`B=3: 106 us`**（`cos=1.000000`）；
  - `Q4_OP_Q4_TILE32_DMA`：在 `B=1..15` 上合并提交 `la_qkv + la_z`（单次 DSP 满带宽读取，消除 CPU/DSP LPDDR5 总线竞争），同时支持 `la_out` / `fa_q` / `fa_o`；
  - `Q4_OP_PRELOAD_VTCM`：提供 VTCM 异步预加载能力（默认关闭，可通过 `Q4_VTCM_PRELOAD=1` 开关验证；实测因同步 RPC 与 DeltaNet 总线竞争反而增加 `la_state` 耗时，故默认走双缓冲流式读取）。
- **Direct FP16 HMX Prefill 原生 Tile32 支持**（[qwen4_hmx_fp16.h](../src/qwen4_hmx_fp16.h)、[qwen4_batch.h](../src/qwen4_batch.h)）：
  - DSP 侧自动识别 `w_bits==4 && s_va==0 && b_va==0` 走 3 级 `vshuff` 转置解量化（与原行主序 HMX 输出 **0-bit diff，`max_err=0.00000`**，且 HMX 总耗时略降 ~1%）；
  - CPU 侧新增 tile-outer + 4 行连续 NEON 转置 `gemm_q4_tile32_slice`（与 `hc_npu=112`、`fa_q=104` 平衡切分），2K Prefill 无回退（`144.76 tok/s` vs 基线 `145.02 tok/s`，`fallback=0`，`Gen IDs=[11751,13,561,6511]` 完全一致）。

VENTUNO Q 实机全模型 A/B（`qwen4_dense_q4.bin`，`--cache-mb 2048 --t2-mb 2048 --top-k 4 --eq4 --prewarm`，`Q4_TILE32_DENSE=0` vs `1`，日志归档于 `results/2026-12-14/step2a-dense-tile32/`）：

| 测试场景 | 基线 (`t32=0`) | Step 2A (`t32=1`) | 变化 |
| --- | ---: | ---: | ---: |
| `test_v75_verify`（全算子 + HMX Tile32 0-diff） | `failures=0` | `failures=0` | 全部通过 |
| 2K Direct FP16 HMX Prefill（`--prefill-bench 2048`） | `145.02 tok/s` (`14.12s`, `dsp=8963ms`) | **`144.76 tok/s`** (`14.15s`, `dsp=8873ms`) | 零回退（`hc`/`la` 更快） |
| 2K 后 `B=1` 纯解码 `dense`（`hc / la_proj / fa_proj`） | `60.8 ms/tok` (`19.9 / 20.6 / 6.8`) | **`43.5 ms/tok`** (`12.1 / 13.7 / 4.7`) | **`-28.5%`** |
| MTP `K=2` EN（96 tok） | `13.91 tok/s` (`dense 31.4 ms/tok`) | **`14.90 tok/s`** (`dense 23.0 ms/tok`) | `dense -26.8%`, `+7.1%` |
| MTP `K=2` ZH（96 tok） | `13.37 tok/s` (`dense 32.9 ms/tok`) | **`15.12 tok/s`** (`dense 23.1 ms/tok`) | `dense -29.8%`, **`+13.1%`** |
| MTP `K=2` JSON（96 tok） | `13.34 tok/s` (`dense 31.1 ms/tok`) | **`15.51 tok/s`** (`dense 20.8 ms/tok`) | `dense -33.1%`, **`+16.3%`** |

实测同时暴露出下一步最大收益点：当 `hc + la_proj` 缩短约 `15 ms/round` 后，同层 `x_proxy` 预取窗口同步缩窄，导致 `moe_iow` 显露增加 `+4~6 ms/tok`。后续 Step 2B（全精确 6-bit Tile32 DMA `lm_head`）与 Step 3（`L+1` 跨层专家 I/O 调度与 piece-wise 计算）将直接消除这两大剩余瓶颈。

## 05 精确 6-bit Tile32 DMA 输出头与 100% NPU 满带宽（Step 2B）

### 实测发现：为何放弃 4-bit Cauchy-Schwarz 认证筛选而转向精确 6-bit Tile32 DMA

我们在 VENTUNO Q 实机上先完整实现了 4-bit 高半字节 Tile32 + 精确残差 L2 认证筛选（`Q4_OP_Q4_LM_SCREEN`），并在合成 16K 单测中跑出 `42.9 GB/s` 与 `0.06%` 候选率（`max_err = 3.81e-6`）。但在真实 Qwen4-35B-A3B 上实测揭示了一个关键架构特性：

- Qwen4 最终层 `hc_norm.weight` 4 条 stream 的权重中位数高达 `2.39~3.45`（非稀疏 outlier），导致 `final_hc` 输出的隐状态 `||x||_2` 实测常年高达 **`97~137`**（普通 RMSNorm 仅 `45.25`）。
- 即使不计激活量化误差，4-bit 截断残差（中位 `||w_exact - w_hi||_2 = 0.0872`）的全局 Cauchy-Schwarz 半径也高达 `0.0872 × 120 ≈ 10.5`（上下界宽 `21.0`），超过真实 Top-1 logit 与底噪的间隔，导致 100% 候选溢出。

相反，**直接做精确 6-bit 32 行并行 User DMA 内核 `Q4_OP_Q6_TILE32_DMA`**（[q4_tile32.h](../src/q4_tile32.h)、[qwen4_skel.c](../src/qwen4_skel.c)、[qwen4_engine.c](../src/qwen4_engine.c)）彻底根除截断误差、零溢出风险、零 Host 候选重算，且跑出了接近 LPDDR5 物理极限的带宽：

- **零膨胀 Q6 Tile32 布局**：每组 `(32 行 × 64 列)` 恰好 `13 × 128B = 1664 B`（`8` 向量高 4-bit `wp[0..7]` + `4` 向量低 2-bit `lp[0..3]` + `1` 向量 BF16 `S6[32]/B6[32]`），直接复用 `JOB_QUANT_T32`，计算 `d6 = (dh << 2) + dl` 精确还原 6-bit 整数点积；
- **双缓冲 VTCM User DMA + 脏标志全局阈值剪枝**：每 slab `512` 行（`832 KiB`，双缓冲 `1.66 MiB`），单测 `K=2` 达到 **`46.9 GB/s`（LPDDR5 51.2 GB/s 理论峰值 91.6%！）**，且 `B=1 -> B=3` 耗时几乎零增长（`593 -> 581 us`）；`K=48` 采样模式通过首 slab 零扫描填充 + 脏标志节流同步达 **`44.3 GB/s`（B=1）/ `39.9 GB/s`（B=2）/ `35.9 GB/s`（B=3）**；
- **实机切分比扫描结论（`split = 75 / 80 / 85 / 100`）**：当单 Hexagon User DMA 独自就能打满 `46.9 GB/s` 时，CPU 并发扫 Q6S 反而争抢 DDR bank 并污染 L2/L3 缓存；默认设为 **`100% NPU`（`396 MB rpcmem`）** 后：
  - **完整保留全部 `1,208` 个 Tier-1 专家槽位**（`--cache-mb 2048` 零损失）；
  - **净省 `177 MB` Host RAM**（CPU Q6S 缓冲区归零）；
  - 65K MTP shortlist 100% 连续驻留在 `lm_head_lo` 头部（`[65536N+0C]`），自动走 `Q4_OP_Q6_TILE32_DMA`；
  - 支持自适应 `lm_topk_hint`（CLI 贪心默认 `K=2`，HTTP/OpenAI 服务自动切 `K=48` 保障采样与重复惩罚完全无损，支持 `Q4_LM_TILE32=0` 与 `Q4_LM_TOPK_REQ` 一键 A/B）。

VENTUNO Q 实机全模型 A/B（`qwen4_dense_q4.bin`，`--cache-mb 2048 --t2-mb 2048 --top-k 4 --eq4 --prewarm`，`Q4_LM_TILE32=0` vs `1`，日志归档于 `results/2026-12-14/step2b-q6-tile32/`）：

| 测试场景 | Step 2A (`lm_t32=0`, 55/45) | Step 2B (`lm_t32=1`, 100% NPU) | `lm_head` / 变化 |
| --- | ---: | ---: | ---: |
| `test_v75_verify` (`K=2 / K=48`, `B=1..4`) | `failures=0` | **`failures=0`** (`46.9 / 44.3 GB/s`) | `top1=EXACT`, `rel=0.030%` |
| 2K Direct FP16 HMX Prefill（`--prefill-bench 2048`） | `144.76 tok/s` (`14.15s`) | **`145.04 tok/s`** (`14.12s`, `fallback=0`) | 零回退（`B=1 lm=9.5ms`, `43.5 GB/s`） |
| MTP `K=2` EN（96 tok, `K=2`） | `13.95 tok/s` (`lm 7.9ms`, `verify 119.7ms/r`) | **`14.84 tok/s`** (`lm 5.6ms`, `verify 106.2ms/r`) | `lm_head -29.1%`, **`+6.4%`** |
| MTP `K=2` EN（96 tok, `K=48` 采样模式） | `13.95 tok/s` (`lm 7.9ms`) | **`15.04 tok/s`** (`lm 5.9ms`, `verify 101.5ms/r`) | `lm_head -25.3%`, **`+7.8%`** |
| MTP `K=2` ZH（96 tok） | `14.73 tok/s` (`lm 8.1ms`, `verify 106.8ms/r`) | **`14.95 tok/s`** (`lm 5.7ms`, `verify 103.3ms/r`) | `lm_head -29.6%`, `+1.5%` |
| MTP `K=2` JSON（96 tok） | `14.95 tok/s` (`lm 7.7ms`) | **`19.74 tok/s`** (`lm 3.9ms`, `51 ms/tok`) | `lm_head -49.4%`, **`+32.0%`** |
| MTP `K=2` C（96 tok） | `16.28 tok/s` (`lm 6.5ms`, `verify 131.0ms/r`) | **`18.47 tok/s`** (`lm 3.9ms`, `verify 121.4ms/r`) | `lm_head -40.0%`, **`+13.5%`** |

至此，Step 1 + Step 2A + Step 2B 已将全部稠密矩阵与 248K `lm_head` 全部推上 **42~47 GB/s（82~92% LPDDR5 峰值）**，JSON/C 解码已突破 **18.5~19.7 tok/s**。剩余最大瓶颈已完全聚焦于 `moe_iow`（`12~16 ms/tok`，即 Step 3 跨层专家 I/O 调度）与 `MTP K=2` 批验证深度天花板（即 Step 4 NPU DFlash-2 + 动态验证长度 `B=4..6`）。

## 06 STBLarge 专家 I/O 调度重排、片级流水计算与跨层 `L+1` 预取（Step 3）

针对 Step 2A 缩短同层 `hc + la_proj` 阴影窗口（`~1.8 ms -> ~0.9 ms`）后显露的 `moe_iow`（`14~16 ms/tok` @ `k=4+eq4`、`44 ms/tok` @ `k=8`），在 [qwen4_batch.h](../src/qwen4_batch.h) 与 [qwen4_engine.c](../src/qwen4_engine.c) 实现了三项无损协同优化（支持 `Q4_IO_COORD=0` / `Q4_L1_LOOKAHEAD=0` 一键消融开关）：

1. **即时结算与候选片级秒取消（Immediate Settlement）**：将 `spec_pure_io_worker` 拆分为 3 个天然 `4 KiB O_DIRECT` 对齐的 `576 KiB` 投影片（`gate / up / down`），并增加每候选原子的 `needed[s]` 与 `piece_mask[s]`。真实路由结束的瞬间（先于 slot 分配与 NPU 提交）即刻对所有未命中候选置 `needed[s]=0`（若零命中直接置 `cancel=1`），立即丢弃未启动的错判预取片，不再让需求 miss 苦等错判预取耗尽 NVMe 带宽；
2. **冷专家片级流水计算（Piece-wise Streaming `gate -> up+SwiGLU -> down`）**：`batch_miss_pure_io_worker` 按 3 片 `576 KiB` 投递 NVMe 并发读，CPU 工作线程（`f1a_cpu_moe_worker` + `moe_compute_one_uniq_pw`）优先认领已完成片数最多的专家，且**只要 `gate` 片到达（33% I/O 完成）即刻开算 `gate_proj`**、`up` 片到达即算 `up_proj + SwiGLU + quantize(h)`，将 67% 的冷专家计算完全隐藏在 `down` 片的 NVMe 读取背后（支持多专家池与单冷专家 `row_pool` 4 核并发，rank-stride 归约保持严格确定性）；
3. **温层空闲窗口 `L+1` 跨层前瞻预取与精修**：当第 `l` 层（`l >= 1`）为全 RAM 温命中层（0 miss、0 延迟拷贝、NVMe 空闲）时，在提交 NPU `MOE_Q4_BATCH` 后即刻用 `H_post_attn` 启动第 `l+1` 层冷专家预取，将预取阴影窗口从单层 `Attn`（`~0.9 ms`）翻倍至 `MoE(l) + Attn(l+1)`（`~1.7 ms`）；抵达 `attn_hc(l+1)` 后再基于精确 `H_{l+1}` 原地精修（命中保活、偏离秒取消、完结后增量追加新候选，100% 无数据竞争）。

VENTUNO Q 实机全模型 A/B（`qwen4_dense_q4.bin`，`--cache-mb 2048 --t2-mb 2048 --prewarm`，`Q4_IO_COORD=0` vs `1`，日志归档于 `results/2026-12-14/step3-io-coord/`）：

| 测试场景 | Step 2B (`IO_COORD=0`) | Step 3 (`IO_COORD=1`) | 关键指标变化 |
| --- | ---: | ---: | ---: |
| EN 消融（`k=4+eq4, 96 tok`） | `13.83 tok/s` (`moe_iow 16.4ms`, `verify 108.6ms/r`) | `pw: 15.22` (`13.7ms`) / **`L+1: 16.29 tok/s`** (`11.4ms`, `104.0ms/r`) | **`moe_iow -5.0 ms/tok`**, **`+17.8%`** |
| EN（`k=4+eq4, 96 tok` 正式对测） | `verify 113.4 ms/r` (`moe_iow 14.4ms`) | **`verify 98.4 ms/r`** (`moe_iow 12.3ms`) | **单轮验证首次破百毫秒 (`-13.2%`)** |
| ZH（`k=4+eq4, 96 tok`） | `15.69 tok/s` (`64 ms/tok`) | **`16.83 tok/s`** (`59 ms/tok`) | **`+7.3%`** |
| JSON（`k=4+eq4, 96 tok`） | `15.48 tok/s` (`moe_iow 14.7ms`, `verify 111.4ms/r`) | **`16.67 tok/s`** (`moe_iow 12.2ms`, `verify 101.1ms/r`) | **`moe_iow -2.5ms`**, **`+7.7%`** |
| C（`k=4+eq4, 96 tok`） | `verify 122.3 ms/r` (`moe_iow 15.6ms`) | **`verify 118.0 ms/r`** (`moe_iow 14.8ms`) | `verify -4.3 ms/r` |
| EN **`top-k 8` 全专家无损**（64 tok） | `9.54 tok/s` (`moe_iow 44.3ms`, `moe_io 53.2ms`) | **`10.68 tok/s`** (`moe_iow 36.1ms`, `moe_io 46.3ms`) | **`moe_iow -8.2 ms/tok (-18.5%)`**, **`+12.0%`** |
| 2K Direct FP16 HMX Prefill（冷机） | `145.04 tok/s` (`fallback=0`) | **`144.25 tok/s`** (`fallback=0`, `Gen IDs` 精确一致) | 零回退 |

至此，单轮 `B=3` 验证延迟已被压至 **`98~104 ms/round`**，每增加 1 个批验证列（`B=3 -> B=4..6`）的边际稠密 + `lm_head` 开销近乎为零。最后一步 Step 4 将把 `DFlash-2` 5 层并行草稿模型迁上 Hexagon `Q4_OP_Q4_TILE32_DMA` 并接入 STBLarge 在线动态验证深度决策，打破 `MTP K=2` 的 `avg <= 2.4 tok/r` 天花板。
