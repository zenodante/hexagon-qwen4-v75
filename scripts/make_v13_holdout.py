#!/usr/bin/env python3
"""Generate 12 independent multi-domain holdout documents (3 per domain: en, zh, num, code)
for V13 paired NLL & document-level bootstrap evaluation."""

import os
import sys

DOCS = {
    "en_1": """Modern out-of-order superscalar processors hide main-memory latency through deep reorder buffers, speculative branch prediction, and non-blocking multi-level caches. When a load instruction misses in the L1 data cache, the miss status holding register tracks the outstanding request so subsequent independent instructions can continue issuing into execution ports. However, pointer-chasing workloads such as hash tables, B-trees, and sparse graph traversals still stall once the reorder buffer fills with dependent loads waiting on DRAM row activations. Hardware stride prefetchers help sequential scans, yet irregular memory access patterns require software prefetching, compact structure-of-arrays layouts, or batching requests across independent queries to sustain high memory-level parallelism without exhausting translation lookaside buffer entries.""",

    "en_2": """Distributed consensus protocols such as Raft and Multi-Paxos separate leader election from log replication so a cluster of replicas can agree on a linearizable sequence of state machine commands despite crash failures and network partitions. Each append request carries the leader's current term and the index and term of the preceding log entry, guaranteeing that followers reject divergent histories until a matching prefix is located. Once a majority quorum persists an entry to non-volatile storage, the leader advances its commit index and applies the command deterministically. In production databases, group commit batches concurrent transactions into a single fsync flush, while read-index leases avoid unnecessary log writes for linearizable reads when clock drift bounds remain strictly enforced.""",

    "en_3": """Lithium-ion battery degradation arises from coupled electrochemical and mechanical processes that accelerate under elevated temperature, high state of charge, and rapid charging currents. On the graphite anode, continuous electrolyte reduction thickens the solid electrolyte interphase layer, permanently consuming cyclable lithium inventory and raising internal impedance. Simultaneously, repeated lithium intercalation induces anisotropic volume expansion in layered nickel-manganese-cobalt cathodes, initiating microcracks that expose fresh surface area to parasitic side reactions. Battery management systems mitigate these aging pathways by constraining charge cutoff voltages, tapering constant-current profiles near low temperatures to suppress metallic lithium plating, and balancing cell voltages across series modules.""",

    "zh_1": """现代固态硬盘控制器在闪存颗粒之上运行着复杂的闪存转换层，用于屏蔽擦除前必须整块清空以及单块写入寿命有限的物理约束。主控通过动态磨损均衡与静态磨损均衡将热点写入分散到全部可用物理块，并在后台垃圾回收阶段把有效页迁移到新块中，以释放连续的空白擦除单元。为了控制混合随机读写场景下的尾延迟，控制器通常配备大容量片外动态随机存取内存缓存逻辑到物理映射表，并在主机队列深度升高时按优先级调度前台读请求与后台擦除任务。当持续写入导致封装温度接近阈值时，固件会主动触发热节流以保护闪存电荷保持能力与数据完整性。""",

    "zh_2": """在边缘嵌入式异构计算平台上部署大语言模型推理，核心矛盾往往不是峰值算力不足，而是内存带宽、片上静态存储容量与外部闪存随机读取延迟之间的协同失衡。以稀疏混合专家模型为例，预填充阶段可以借助大批量矩阵乘法充分压榨张量加速单元的算力密度，但在单流自回归解码阶段，每个新词元仅触发少量路由专家的矩阵向量乘运算，算术强度骤降至每字节两次浮点运算以下。因此，高效推理引擎必须同时设计命中率敏感的常驻缓存替换策略、异步直接读取流水线以及大小核无等待分块并行调度，才能在不牺牲生成质量的前提下跨越实时交互的吞吐门槛。""",

    "zh_3": """海洋环流在全球气候系统中扮演着巨大的热量与碳库调节器角色。表层风生环流在副热带海域形成顺时针与逆时针大洋环涡，将赤道地区吸收的太阳辐射能向中高纬度输送；而在北大西洋和南大洋的高纬边缘海，冬季剧烈冷却与海冰析盐使表层海水密度显著升高，进而下沉形成深层温盐环流分支。卫星高度计与漂流浮标观测表明，过去数十年海洋上层两千米吸收了人类活动引起的大部分额外热量，导致局部热膨胀与海平面持续上升，同时增强了表层水体层结，对深海溶解氧输运与海洋生态系统生产力产生深远影响。""",

    "num_1": """Benchmark Report: Atlas-9 Edge Module Telemetry Summary.
CPU complex: 4x Cortex-A78C @ 2361.6 MHz (64 KiB L1D, 512 KiB L2) + 4x Cortex-A55 @ 1958.4 MHz (32 KiB L1D).
Accelerator: Hexagon v75 NSP @ 1497.6 MHz, 48 TOPS INT8 NPU, 8.0 MiB VTCM SRAM, 49.3 GB/s measured DMA read bandwidth.
Memory subsystem: 16 GiB LPDDR5X-8533 (64-bit quad-channel, 54.8 GB/s STREAM Triad, 8580 MiB reserved for 1040 MoE expert slots).
Storage: 1 TB PCIe Gen4 x4 NVMe SSD delivering 3240 MB/s sequential reads and 2343 MB/s QD16 random O_DIRECT reads at 76.5 C steady-state composite temperature.
Measured results: 2048-token prefill in 44.2 s (46.3 tok/s), 255-step decode at 322.4 ms/tok (3.10 tok/s, P50 318.5 ms, P95 352.1 ms), SSD traffic 0.348 GB/tok, average board power 14.6 W, junction temperature 39.2 C.""",

    "num_2": """Financial and Capacity Ledger: Q4 2026 Infrastructure Rollout.
Cluster North-01 deployed 128 inference nodes at $2,480.00 per unit ($317,440.00 capital cost), consuming 18.4 kW peak and 14.2 kW average (PUE 1.18, electricity rate $0.092/kWh -> $1,128.45/month).
Storage tier provisioned 64x 3.84 TB U.2 NVMe drives (245.76 TB raw, 196.61 TB usable RAID-Z2) sustaining 42.8 GB/s aggregate throughput and 1.45M 4 KiB random IOPS at 99.9th percentile latency of 1.84 ms.
Network fabric utilized dual 100 GbE QSFP28 links per rack (200 Gbps bidirectional, 0.0012% packet drop rate under 87.5% sustained utilization).
Total quarterly operating expenditure reached $48,920.50 across 412.6 million served tokens, yielding an effective unit cost of $0.1186 per million tokens.""",

    "num_3": """Laboratory Calibration Log: Optical Interferometer Run #4082.
Laser source wavelength: 1550.12 nm +/- 0.003 nm, output power 24.5 mW (13.89 dBm), linewidth 1.8 kHz.
Photodiode responsivity: 0.94 A/W at 25.0 C, dark current 1.2 nA, transimpedance gain 47.0 kOhm, noise floor -112.4 dBm/Hz.
Sample chamber pressure stabilized at 1.01325e+05 Pa (1013.25 hPa), relative humidity 42.8%, ambient temperature 21.35 C +/- 0.08 C.
Across 16,384 FFT bins sampled at 250.0 kS/s (duration 65.536 ms), primary fringe frequency measured 12,480.47 Hz with SNR 68.4 dB, THD -74.2 dBc, and phase jitter 0.0145 rad RMS over 300 consecutive sweeps.""",

    "code_1": """from collections import OrderedDict
from typing import Dict, List, Optional, Tuple


class ExpertLRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._store: OrderedDict[int, bytes] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, expert_id: int) -> Optional[bytes]:
        if expert_id not in self._store:
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(expert_id)
        return self._store[expert_id]

    def lru_evict(self, pinned: set[int]) -> Optional[int]:
        for key in list(self._store.keys()):
            if key not in pinned:
                self._store.pop(key)
                return key
        return None

    def put(self, expert_id: int, payload: bytes, pinned: Optional[set[int]] = None) -> None:
        if expert_id in self._store:
            self._store[expert_id] = payload
            self._store.move_to_end(expert_id)
            return
        if len(self._store) >= self.capacity:
            victim = self.lru_evict(pinned or set())
            if victim is None:
                raise RuntimeError("all cache slots are pinned")
        self._store[expert_id] = payload
""",

    "code_2": """from typing import List, Tuple


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def interval_coverage(intervals: List[Tuple[int, int]]) -> int:
    merged = merge_intervals(intervals)
    return sum(end - start for start, end in merged)


def find_gaps(intervals: List[Tuple[int, int]], lo: int, hi: int) -> List[Tuple[int, int]]:
    merged = merge_intervals(intervals)
    gaps: List[Tuple[int, int]] = []
    cursor = lo
    for start, end in merged:
        if end <= cursor:
            continue
        if start >= hi:
            break
        if start > cursor:
            gaps.append((cursor, min(start, hi)))
        cursor = max(cursor, end)
    if cursor < hi:
        gaps.append((cursor, hi))
    return gaps
""",

    "code_3": """#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    uint8_t *buf;
    size_t   cap_mask;
    size_t   head;
    size_t   tail;
} ring_buffer_t;

int ring_buffer_init(ring_buffer_t *rb, uint8_t *backing, size_t cap_pow2) {
    if (!rb || !backing || cap_pow2 < 2 || (cap_pow2 & (cap_pow2 - 1u)) != 0) return -1;
    rb->buf      = backing;
    rb->cap_mask = cap_pow2 - 1u;
    rb->head     = 0;
    rb->tail     = 0;
    return 0;
}

size_t ring_buffer_size(const ring_buffer_t *rb) {
    return rb->head - rb->tail;
}

size_t ring_buffer_push(ring_buffer_t *rb, const uint8_t *src, size_t n) {
    size_t cap  = rb->cap_mask + 1u;
    size_t free_bytes = cap - (rb->head - rb->tail);
    if (n > free_bytes) n = free_bytes;
    size_t idx   = rb->head & rb->cap_mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    memcpy(rb->buf + idx, src, first);
    if (n > first) memcpy(rb->buf, src + first, n - first);
    rb->head += n;
    return n;
}

size_t ring_buffer_pop(ring_buffer_t *rb, uint8_t *dst, size_t n) {
    size_t avail = rb->head - rb->tail;
    if (n > avail) n = avail;
    size_t cap   = rb->cap_mask + 1u;
    size_t idx   = rb->tail & rb->cap_mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    memcpy(dst, rb->buf + idx, first);
    if (n > first) memcpy(dst + first, rb->buf, n - first);
    rb->tail += n;
    return n;
}
"""
}


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    for k, v in DOCS.items():
        with open(os.path.join(out_dir, f"{k}.txt"), "w") as f:
            f.write(v.strip() + "\n")
    print(f"Wrote {len(DOCS)} independent holdout documents to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
