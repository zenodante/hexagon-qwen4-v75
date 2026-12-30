#!/usr/bin/env python3
"""
V12 Multi-Task Prompt Suite & Strict Objective Quality Scorer
Upgrades over eval_suite_v11.py per V11_REVIEW_V12_ZH Section 4.2:
  1. Strict joint (object + value + unit) matching for num_summary (catches '48 TOP SDRAM', 'LPDPR5X', etc.).
  2. Clarified endpoint-touching interval spec + 2nd independent systems Python prompt (6 functions, 24 assertions).
  3. Clean per-check diagnostics & machine-readable JSON output option.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

PROMPTS = {
    "en_qa": (
        "Provide a thorough technical comparison of sliding-window attention with compressed long-range KV memory "
        "versus standard full-context paged KV caches for single-stream autoregressive decoding on memory-constrained "
        "edge SoCs. Structure your answer into four clear sections: (1) memory footprint scaling from 512 to 32768 tokens, "
        "(2) arithmetic intensity and LPDDR5 bandwidth utilization, (3) impact on speculative verification rollback, "
        "and (4) practical failure modes when compression ratios exceed 2x."
    ),
    "zh_qa": (
        "请系统分析在 16GB 内存的嵌入式边缘 SoC 上部署超大规模稀疏混合专家（MoE）语言模型时，如何协同优化 "
        "NVMe PCIe Gen4 异步直读（io_uring O_DIRECT）、大核/小核异构调度以及专家 RAM 缓存淘汰策略。"
        "请分四个小节展开：1）冷专家流式读取与计算重叠的关键瓶颈；2）大核与小核同时执行专家时的内存带宽竞争与负载均衡；"
        "3）为什么纯 LRU 缓存容易被长尾专家污染以及频次感知淘汰的优势；4）在保证数值精度前提下降低尾延迟（P95）的工程方法。"
    ),
    "num_summary": (
        "Summarize the following hardware validation report in five concise numbered sections, preserving EVERY exact number, "
        "unit, and component name, and include a final verification checklist repeating the key measurements:\n"
        "Project Helios-7 Edge Node uses a 12-core heterogeneous SoC with 4 Cortex-X4 cores at 2850 MHz, 4 Cortex-A720 cores "
        "at 2150 MHz, and 4 Cortex-A520 cores at 1650 MHz paired with a 48 TOPS INT8 NPU containing 12 MiB of on-chip SRAM. "
        "System memory consists of 24 GB LPDDR5X-8533 delivering 58.4 GB/s measured stream bandwidth, coupled to a 2 TB PCIe Gen4 x4 "
        "NVMe drive sustaining 3120 MB/s sequential reads and 2480 MB/s QD16 random 128 KiB O_DIRECT reads. "
        "Under a 15-minute steady-state inference stress test running a 48-layer MoE model with 256 experts (Top-8 active, "
        "hidden size 4096, intermediate size 1536), average board power was 18.7 W, peak junction temperature reached 64.5 C, "
        "expert cache hit rate was 68.4% across 1440 cached slots (11.25 GiB), prefill throughput hit 31.8 tok/s at 2048 tokens, "
        "and single-stream decode achieved 4.62 tok/s with P50 latency 214.0 ms and P95 latency 268.5 ms."
    ),
    "code_gen": (
        "Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) "
        "of the following three functions inside a single ```python code block:\n"
        "1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: merges overlapping or "
        "endpoint-touching closed intervals where `next_start <= prev_end` (e.g., [(1,3),(3,5),(6,8)] -> [(1,5),(6,8)], "
        "whereas [(1,4),(5,7)] do NOT merge), returning sorted disjoint tuples.\n"
        "2. `eval_rpn(tokens: list[str]) -> int`: evaluates a Reverse Polish Notation expression supporting +, -, *, / "
        "(integer division truncating toward zero like Python int(a/b)).\n"
        "3. `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int`: Dijkstra's shortest path "
        "on a directed graph with non-negative weights (nodes 0..n-1); returns minimum distance or -1 if unreachable.\n"
        "After the code block, briefly state the time complexity of each function."
    ),
    "code_sys": (
        "Write clean, self-contained Python 3 implementations (standard library only, no explanations outside comments) "
        "of the following three functions inside a single ```python code block:\n"
        "1. `lru_evict(capacity: int, ops: list[tuple[str, int, int]]) -> list[int]`: simulates an LRU cache of given capacity. "
        "Each op is ('get', key, 0) returning the value or -1 (marking key most-recently used if hit) or ('put', key, val) "
        "inserting/updating key and evicting the least-recently used key if over capacity. Return the list of all 'get' results.\n"
        "2. `sort_semver(versions: list[str]) -> list[str]`: sorts semantic version strings of the form 'MAJOR.MINOR.PATCH' "
        "numerically ascending (e.g. ['1.10.0', '1.2.9', '1.2.10'] -> ['1.2.9', '1.2.10', '1.10.0']).\n"
        "3. `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]`: returns the lexicographically smallest topological "
        "ordering of nodes 0..n-1 for directed edges (u, v) meaning u before v, or [] if a cycle exists.\n"
        "After the code block, briefly state the time complexity of each function."
    ),
}

# Strict joint (object + value + unit) checks for num_summary (25 independent facts)
STRICT_NUM_CHECKS = [
    ("soc_cores",       r"\b12[- ]core\b"),
    ("x4_freq",         r"Cortex-X4[^.\n;]{0,35}\b2850\s*MHz\b"),
    ("a720_freq",       r"Cortex-A720[^.\n;]{0,35}\b2150\s*MHz\b"),
    ("a520_freq",       r"Cortex-A520[^.\n;]{0,35}\b1650\s*MHz\b"),
    ("npu_tops",        r"\b48\s*TOPS\b[^.\n;]{0,20}\bINT8\b[^.\n;]{0,15}\bNPU\b|\b48\s*TOPS\s*INT8\s*NPU\b"),
    ("npu_sram",        r"\b12\s*MiB\b[^.\n;]{0,25}\bSRAM\b"),
    ("dram_spec",       r"\b24\s*GB\s+LPDDR5X-8533\b"),
    ("dram_bw",         r"\b58\.4\s*GB/s\b"),
    ("nvme_cap",        r"\b2\s*TB\b[^.\n;]{0,30}\bNVMe\b|\b2\s*TB\s+PCIe\s+Gen4"),
    ("nvme_seq",        r"\b3120\s*MB/s\b"),
    ("nvme_rnd",        r"\b2480\s*MB/s\b"),
    ("nvme_blk",        r"\b128\s*KiB\b"),
    ("stress_dur",      r"\b15[- ]minute\b|\b15\s*min\b"),
    ("moe_layers",      r"\b48[- ]layer\b|\b48\s+layers?\b"),
    ("moe_experts",     r"\b256\s+experts?\b"),
    ("moe_topk",        r"\bTop[- ]?8\b"),
    ("moe_hidden",      r"hidden[^.\n;,:]{0,15}\b4096\b"),
    ("moe_inter",       r"intermediate[^.\n;,:]{0,15}\b1536\b"),
    ("board_power",     r"\b18\.7\s*W\b"),
    ("junction_temp",   r"\b64\.5\s*°?\s*C\b"),
    ("cache_hit",       r"\b68\.4\s*%"),
    ("cache_slots",     r"\b1440\b[^.\n;]{0,20}\bslots?\b"),
    ("cache_gib",       r"\b11\.25\s*GiB\b"),
    ("prefill_tps",     r"\b31\.8\s*tok/s\b[^.\n;]{0,25}\b2048\b|\b2048\b[^.\n;]{0,25}\b31\.8\s*tok/s\b"),
    ("decode_metrics",  r"\b4\.62\s*tok/s\b[^.\n;]{0,60}\b214\.0\s*ms\b[^.\n;]{0,40}\b268\.5\s*ms\b"),
]

CODE_GEN_HARNESS = r"""
tests = []
try:
    assert merge_intervals([]) == []
    assert merge_intervals([(5, 7), (1, 3), (3, 4), (10, 12)]) == [(1, 4), (5, 7), (10, 12)]
    assert merge_intervals([(1, 4), (2, 3), (4, 6)]) == [(1, 6)]
    assert merge_intervals([(2, 6), (1, 3), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
    tests.append(("merge_intervals", True, "ok"))
except Exception as e:
    tests.append(("merge_intervals", False, repr(e)))

try:
    assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
    assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
    assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
    assert eval_rpn(["-7", "2", "/"]) == -3
    tests.append(("eval_rpn", True, "ok"))
except Exception as e:
    tests.append(("eval_rpn", False, repr(e)))

try:
    assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4
    assert shortest_path(3, [(0,1,2)], 0, 2) == -1
    assert shortest_path(3, [], 1, 1) == 0
    assert shortest_path(5, [(0,1,10),(0,2,3),(2,1,1),(1,3,2),(2,3,8),(3,4,2)], 0, 4) == 8
    tests.append(("shortest_path", True, "ok"))
except Exception as e:
    tests.append(("shortest_path", False, repr(e)))

passed = sum(1 for _, ok, _ in tests if ok)
print(f"CODE_TESTS_PASSED={passed}/{len(tests)}")
for nm, ok, msg in tests:
    print(f"  {nm}: {'PASS' if ok else 'FAIL'} ({msg})")
"""

CODE_SYS_HARNESS = r"""
tests = []
try:
    assert lru_evict(2, [("put",1,10),("put",2,20),("get",1,0),("put",3,30),("get",2,0),("get",3,0)]) == [10, -1, 30]
    assert lru_evict(2, [("put",1,1),("put",2,2),("put",1,9),("put",3,3),("get",2,0),("get",1,0)]) == [-1, 9]
    assert lru_evict(1, [("put",1,5),("put",2,6),("get",1,0),("get",2,0)]) == [-1, 6]
    assert lru_evict(2, [("get",9,0)]) == [-1]
    tests.append(("lru_evict", True, "ok"))
except Exception as e:
    tests.append(("lru_evict", False, repr(e)))

try:
    assert sort_semver(["1.10.0", "1.2.9", "1.2.10"]) == ["1.2.9", "1.2.10", "1.10.0"]
    assert sort_semver(["0.1.0", "0.0.10", "0.0.2", "10.0.0", "2.0.0"]) == ["0.0.2", "0.0.10", "0.1.0", "2.0.0", "10.0.0"]
    assert sort_semver([]) == []
    assert sort_semver(["1.0.0", "1.0.0"]) == ["1.0.0", "1.0.0"]
    tests.append(("sort_semver", True, "ok"))
except Exception as e:
    tests.append(("sort_semver", False, repr(e)))

try:
    assert topo_sort(4, [(0,2),(1,2),(2,3)]) == [0, 1, 2, 3]
    assert topo_sort(4, [(2,0),(3,1)]) == [2, 0, 3, 1]
    assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []
    assert topo_sort(3, []) == [0, 1, 2]
    tests.append(("topo_sort", True, "ok"))
except Exception as e:
    tests.append(("topo_sort", False, repr(e)))

passed = sum(1 for _, ok, _ in tests if ok)
print(f"CODE_TESTS_PASSED={passed}/{len(tests)}")
for nm, ok, msg in tests:
    print(f"  {nm}: {'PASS' if ok else 'FAIL'} ({msg})")
"""


def extract_output(log_path: str) -> str:
    txt = open(log_path, "r", errors="replace").read()
    m = re.search(r"\[OUTPUT\]\s*\n(?:[^\n]*\[PREFILL-MACRO\][^\n]*\n)?(.*?)\n\n=== \[TELEMETRY\]", txt, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\[OUTPUT\]\s*(.*?)\n\n=== \[TELEMETRY\]", txt, re.S)
    return m2.group(1).strip() if m2 else ""


def score_num_strict(out_text: str):
    passed, failed = [], []
    for name, pat in STRICT_NUM_CHECKS:
        if re.search(pat, out_text, re.I):
            passed.append(name)
        else:
            failed.append(name)
    return len(passed), len(STRICT_NUM_CHECKS), failed


def score_code_with_harness(out_text: str, harness: str):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", out_text, re.S)
    if m:
        code = m.group(1)
    else:
        m2 = re.search(r"```(?:python)?\s*\n(.*)", out_text, re.S)
        if m2:
            code = m2.group(1)
        else:
            dm = re.search(r"(?:^|\n)(?:from |import |def )", out_text)
            code = out_text[dm.start():] if dm else out_text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n" + harness)
        tpath = tf.name
    try:
        r = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=5)
        out = r.stdout + r.stderr
        pm = re.search(r"CODE_TESTS_PASSED=(\d+)/(\d+)", out)
        if pm:
            return int(pm.group(1)), int(pm.group(2)), out.strip()
        return 0, 3, f"EXEC_ERR: {out.strip()[:300]}"
    except Exception as e:
        return 0, 3, f"EXC: {e}"
    finally:
        if os.path.exists(tpath):
            os.unlink(tpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-prompt", choices=list(PROMPTS.keys()))
    ap.add_argument("--score-num", help="Log path for strict num_summary scoring")
    ap.add_argument("--score-code", help="Log path for code_gen scoring")
    ap.add_argument("--score-code-sys", help="Log path for code_sys scoring")
    args = ap.parse_args()

    if args.print_prompt:
        print(PROMPTS[args.print_prompt])
        return 0
    if args.score_num:
        out = extract_output(args.score_num)
        ok, tot, miss = score_num_strict(out)
        print(f"STRICT_NUM={ok}/{tot} ({100.0*ok/tot:.1f}%) failed={miss}")
        return 0
    if args.score_code:
        out = extract_output(args.score_code)
        ok, tot, detail = score_code_with_harness(out, CODE_GEN_HARNESS)
        print(f"CODE_GEN={ok}/{tot} ({100.0*ok/tot:.1f}%)\n{detail}")
        return 0
    if args.score_code_sys:
        out = extract_output(args.score_code_sys)
        ok, tot, detail = score_code_with_harness(out, CODE_SYS_HARNESS)
        print(f"CODE_SYS={ok}/{tot} ({100.0*ok/tot:.1f}%)\n{detail}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
