#!/usr/bin/env python3
"""V14 Expanded Multi-Document Holdout Corpus (24 independent documents):
- Original 12 V13 docs (en_1..3, zh_1..3, num_1..3, code_1..3)
- +3 extra Chinese docs (zh_4..6: finance/systems/biology, addressing V13 ZH Top-1 drop)
- +3 low-confidence / open-ended / noisy technical docs (lc_1..3)
- +6 longer-context docs (long_en_1..2, long_zh_1..2, long_code_1..2, ~250-350 toks each)
"""
import os
import sys

# Reuse V13 12 base docs verbatim for strict V13-vs-V14 comparability
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v13_holdout as v13

EXTRA_DOCS = {
    "zh_4": """在高频分布式撮合引擎的架构演进中，单核确定性状态机往往比多线程锁竞争架构更具尾延迟优势。撮合核心将订单簿维护在连续预分配的扁平数组与定长价格档位索引中，避免运行时动态内存分配与垃圾回收引发的微秒级抖动。外部网关通过无锁环形队列将规范化后的限价单、市价单及撤单指令按严格序号投递至撮合线程，成交回报与行情增量快照则异步写入持久化日志并由独立广播线程推送。即使在开盘集合竞价的突发流量洪峰下，只要日志落盘采用批量顺序追加且与核心撮合解耦，第九十九点九百分位处理时延依然可以稳定控制在十微秒以内。""",

    "zh_5": """青藏高原东缘的横断山脉在新生代印度板块与欧亚板块持续碰撞过程中经历了剧烈的地壳缩短与河流深切，形成了高山峡谷相间并列、垂直气候带谱极为完整的独特地理格局。金沙江、澜沧江与怒江在不足百公里的水平跨度内并行南流，海拔从河谷干热地带的不足两千米骤升至雪线以上的五千余米。这种强烈的地形隔离不仅阻断了低海拔物种的基因交流，也在冰期与间冰期交替期间为众多古老孑遗植物提供了垂直迁移的避难所，使该区域成为北半球温带生物多样性最为富集、特有种比例最高的关键演化热点之一。""",

    "zh_6": """低功耗广域物联网节点在脱离市电供电的野外监测场景中，必须围绕平均微安级休眠电流与突发毫安级射频发射之间的巨大落差进行软硬件协同设计。微控制器在绝大多数时间停留在深度停机模式，仅保留低速实时时钟与外部中断引脚处于供电状态；传感器采样前先由负载开关独立上电并等待基准电压稳定，随后通过直接内存访问将模数转换结果搬运至静态存储区以缩短核心唤醒时长。通信协议栈根据链路信噪比自适应调节扩频因子与发射功率，同时将多条周期遥测数据打包压缩后一次性上报，从而在保证丢包重传可靠性的前提下将单节锂亚硫酰氯电池的服役寿命延长至五年以上。""",

    "lc_1": """Unusual field notes from Station K-19 (weather balloon recovery, undated):
The barometer housing arrived dented along the north seam, yet the brass thermistor coil still clicked whenever tilted past forty degrees. Someone penciled three alternate call signs—Wren-4, Cobalt-9, and Tamarack—inside the battery door alongside a half-erased grocery tally (oats, paraffin wicks, two spools of waxed linen thread, salt tablets). Nobody on the night shift remembers authorizing a second release before squall line alpha crossed the ridge, though the winch drum shows forty-two meters of fresh braided nylon spooled backwards over frayed hemp.""",

    "lc_2": """Design brainstorm fragments for a speculative tabletop simulation:
What if supply lines decay geometrically whenever a convoy crosses unmapped salt flats, except during lunar tides when mirrored dunes double optical telegraph range? Players could bid hidden fuel vouchers to reroute weather dirigibles, trading certainty for speed, while neutral cartographers sell contradictory elevation charts whose inaccuracies only surface once a steam tractor stalls on a false pass. Keep turn bookkeeping under ninety seconds: three wooden tokens for morale, one brass dial for boiler pressure, and a single shared deck of sudden mechanical quirks.""",

    "lc_3": """杂记碎片（旧港灯塔值班日志补录，字迹斑驳）：
十月十七日薄雾未散，西南风转偏北，雾号每隔四十五秒鸣响一次，回声撞在防波堤外侧的礁群上显得格外沉闷。机房备用的煤油压力灯昨晚换了新纱罩，亮度反倒比电弧灯柔和些，只是玻璃罩边缘结了一层细密盐霜。巡检时在工具箱夹层翻出半本一九八四年的潮汐手抄表，页边用红蓝铅笔勾着几处渔船暗礁标记和一串早已停用的短波呼号，仿佛上一任守塔人随时还会推门进来继续核对气压计读数。""",

    "long_en_1": """Designing a predictable storage-backed inference runtime for sparse Mixture-of-Experts transformers on memory-constrained edge systems requires balancing four tightly coupled subsystems: asynchronous block I/O, heterogeneous CPU execution, NPU matrix acceleration, and eviction-aware expert caching. Unlike cloud servers where all routed expert weights reside permanently in high-bandwidth memory, a 16 GB embedded board must keep only a curated working set of roughly twenty to thirty expert slots per layer in LPDDR5 while streaming cache misses directly from PCIe Gen4 NVMe storage through O_DIRECT io_uring queues.

At single-stream decode batch size one, arithmetic intensity collapses below two floating-point operations per weight byte. Consequently, naive offloading to a vector DSP often degrades end-to-end latency because host-to-DSP copy overhead and synchronization stalls outweigh raw compute speed whenever active expert count per layer drops to three or four. By contrast, block-level work-stealing across big and little CPU clusters allows little cores to make opportunistic forward progress on the gate and up projections of a cached expert while big cores drain earlier hits, with atomic block claims ensuring big cores never idle waiting for slow little-core tails.

Equally critical is cache continuity across multi-turn conversations. During suffix macro-prefill, promoting high-frequency suffix experts into resident RAM slots without updating the decayed LRFU frequency and recency tables leaves newly promoted weights vulnerable to immediate eviction on the very first decode miss. Replaying causal per-token router updates across the suffix tokens restores eviction consistency without touching any future decode information, preserving both strict causality and steady-state cache hit rates across long interactive sessions.""",

    "long_en_2": """High-precision inertial navigation in GNSS-denied underwater vehicles combines ring-laser gyroscopes, quartz accelerometers, Doppler velocity logs, and pressure depth sensors inside an error-state extended Kalman filter. Because double integration of raw accelerometer bias produces quadratic position drift over hours of submerged transit, the filter explicitly augments its state vector with three-axis gyro biases, three-axis accelerometer biases, scale-factor residuals, and lever-arm misalignment terms between the inertial measurement unit and the acoustic transducer array.

When the vehicle operates within bottom-lock altitude—typically under two hundred meters above the seabed—four-beam Janus Doppler echoes yield centimeter-per-second ground-referenced velocity updates that strongly observe horizontal tilt errors and constrain Schuler oscillation growth. However, traversing steep canyon walls or acoustically absorbent mud flats frequently causes partial beam dropouts where only two or three beams return valid correlation peaks. Tightly coupled beam-space measurement updates allow the filter to ingest each valid slant-range velocity independently rather than discarding the entire epoch whenever a four-beam velocity solution cannot be formed.

At longer mission durations, terrain-relative navigation compares multibeam bathymetric swaths against a prior digital elevation map using a Rao-Blackwellized particle filter. Maintaining numerical stability requires periodic covariance symmetrization, Joseph-form measurement updates, and conservative Mahalanobis gating so spurious acoustic multipath reflections from kelp canopies or schooling fish never corrupt the navigation solution.""",

    "long_zh_1": """在端侧十六吉字节内存设备上运行超百吉字节参数的稀疏混合专家模型，本质上是一场围绕局部性、并发重叠与尾延迟控制展开的系统工程实践。传统密集模型在自回归解码阶段受限于片外内存带宽，而盘外流式混合专家模型则同时面对内存带宽与固态硬盘随机读延迟的双重约束：如果不能把冷专家的异步直读隐藏在热专家计算、注意力投影与多流残差混合的间隙之中，每层哪怕多出一毫秒的显式等待，在四十层网络中就会直接放大为四十毫秒的单步延迟。

针对单流解码的异构协同，工程实践表明静态整专家划分极易在低激活专家数场景下制造严重的异构尾延迟。当路由层仅激活三到四个专家时，小核集群计算一个完整专家的时间往往超过大核处理其余专家的总时间，导致大核在层尾被迫空转等待。将最后一个命中专家的门控与上投影拆分为九个二百五十六行独立子块，由小核顺序领取、大核从尾部原子窃取并统一接管下投影，不仅彻底消除了大核空等，还保持了与纯大核路径逐比特一致的数值结果。

此外，多轮对话场景下的缓存衔接与吞吐评估同样容易出现隐蔽偏差。若仅在前缀复用时恢复键值缓存而忽略后缀宏预填充对常驻专家槽位的改写，频率与近因联合淘汰表就会与实际槽位脱节，导致续答前几十步出现非预期的冷读回升。只有建立覆盖冻结状态位级一致校验、严格拉丁方顺序平衡、按启动档位分层统计以及三十分钟热稳态耐久压测的完整审计链路，才能确保每一毫秒的优化收益真实可复现。""",

    "long_zh_2": """现代大型射电干涉阵通过将分布于数十公里乃至跨洲基线上的众多天线接收信号进行精密时间同步与互相关处理，在厘米波与毫米波波段等效合成超高角分辨率的虚拟望远镜孔径。每台天线前端的低噪声制冷接收机将极其微弱的宇宙射电信号放大并下变频，再经由高速模数转换器量化为多比特复数基带数据流，通过光纤网络实时汇集至中央相关器集群。由于地球自转导致同一天体到达不同天线的几何传播路径持续变化，相关器必须以皮秒级精度动态补偿几何延迟与多普勒频移，并在频域完成窄带通道化与全基线复共轭相乘累加。

观测数据的成像反演属于典型的病态逆问题：有限的天线数量与观测时长使空间频率平面存在大量未采样空洞，直接对可见度函数执行逆傅里叶变换得到的脏图充斥着明亮源旁瓣伪影。天文学家通常结合多尺度洁净反卷积与相位自校准迭代求解，在利用强点源实时修正大气对流层水汽与电离层电子密度起伏引起的相位畸变的同时，逐步恢复延展星系盘与暗弱喷流的真实亮度分布。面对新一代平方公里阵列每秒太比特级的原始数据洪流，实时标定管线与在轨压缩存储已经成为制约科学产出的核心计算瓶颈。""",

    "long_code_1": """from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class SlotMeta:
    expert_id: int = -1
    hits: int = 0
    last_use: int = 0


class GhostLRFUCache:
    def __init__(self, n_layers: int, n_experts: int, slots_per_layer: int, decay: float = 0.98) -> None:
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.slots_per_layer = slots_per_layer
        self.decay = decay
        self.tick = 0
        self.slots: List[List[SlotMeta]] = [
            [SlotMeta() for _ in range(slots_per_layer)] for _ in range(n_layers)
        ]
        self.freq: List[List[float]] = [[0.0] * n_experts for _ in range(n_layers)]
        self.last: List[List[int]] = [[-1000] * n_experts for _ in range(n_layers)]
        self.step: List[int] = [0] * n_layers

    def init_from_prefill(self) -> None:
        for layer in range(self.n_layers):
            self.freq[layer] = [0.0] * self.n_experts
            self.last[layer] = [-1000] * self.n_experts
            max_h = max((s.hits for s in self.slots[layer] if s.expert_id >= 0), default=1)
            scale = 2.0 / max(1, max_h)
            for s in self.slots[layer]:
                if 0 <= s.expert_id < self.n_experts:
                    self.freq[layer][s.expert_id] = s.hits * scale
                    self.last[layer][s.expert_id] = -1
            self.step[layer] = 0

    def begin_layer(self, layer: int, expert_ids: List[int]) -> None:
        fr = self.freq[layer]
        ls = self.last[layer]
        st = self.step[layer]
        self.step[layer] += 1
        d = self.decay
        for e in range(self.n_experts):
            fr[e] *= d
        for eid in expert_ids:
            if 0 <= eid < self.n_experts:
                fr[eid] += 1.0
                ls[eid] = st

    def pick_victim(self, layer: int, pinned: List[int]) -> int:
        layer_slots = self.slots[layer]
        for idx, s in enumerate(layer_slots):
            if s.expert_id == -1:
                return idx
        pinned_set = set(pinned)
        cur_st = self.step[layer] - 1
        fr = self.freq[layer]
        ls = self.last[layer]
        best_idx = -1
        best_key: Tuple[float, int] = (1e30, 1 << 62)
        for idx, s in enumerate(layer_slots):
            if s.expert_id < 0 or s.expert_id in pinned_set:
                continue
            age = max(1, cur_st - ls[s.expert_id] + 1)
            score = fr[s.expert_id] + 1.0 / float(age)
            key = (score, s.last_use)
            if key < best_key:
                best_key = key
                best_idx = idx
        return best_idx
""",

    "long_code_2": """#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t id;
    float   val;
} top_ent_t;

static int cmp_top_desc(const void *a, const void *b) {
    const top_ent_t *ea = (const top_ent_t *)a;
    const top_ent_t *eb = (const top_ent_t *)b;
    if (ea->val > eb->val) return -1;
    if (ea->val < eb->val) return 1;
    return (ea->id < eb->id) ? -1 : ((ea->id > eb->id) ? 1 : 0);
}

void merge_chunk_topk(const top_ent_t *chunks, int n_chunks, int k_per_chunk,
                      top_ent_t *out, int k_out) {
    int total = n_chunks * k_per_chunk;
    top_ent_t *buf = (top_ent_t *)malloc((size_t)total * sizeof(top_ent_t));
    int n = 0;
    for (int i = 0; i < total; i++) {
        if (chunks[i].id >= 0) buf[n++] = chunks[i];
    }
    qsort(buf, (size_t)n, sizeof(top_ent_t), cmp_top_desc);
    for (int k = 0; k < k_out; k++) {
        if (k < n) {
            out[k] = buf[k];
        } else {
            out[k].id = -1;
            out[k].val = -1e30f;
        }
    }
    free(buf);
}

uint64_t fnv1a_bytes(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}
"""
}


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    all_docs = dict(v13.DOCS)
    all_docs.update(EXTRA_DOCS)
    for k, v in all_docs.items():
        with open(os.path.join(out_dir, f"{k}.txt"), "w") as f:
            f.write(v.strip() + "\n")
    print(f"Wrote {len(all_docs)} V14 holdout documents ({len(v13.DOCS)} base + {len(EXTRA_DOCS)} expanded) to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
