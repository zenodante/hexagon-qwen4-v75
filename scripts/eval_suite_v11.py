#!/usr/bin/env python3
"""
V11 / Section 7 Multi-Task Prompt Suite & Objective Quality Scorer
  - EN QA (non-repeating, 256-tok target)
  - ZH QA (non-repeating, 256-tok target)
  - Numerical Long-Text Summary (exact figure preservation check)
  - Python Code Generation (automated syntax + unit test execution check)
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
        "1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: merges overlapping or adjacent "
        "closed intervals (e.g. [(1,3),(3,5),(6,8)] -> [(1,5),(6,8)]), returning sorted disjoint tuples.\n"
        "2. `eval_rpn(tokens: list[str]) -> int`: evaluates a Reverse Polish Notation expression supporting +, -, *, / "
        "(integer division truncating toward zero like Python int(a/b)).\n"
        "3. `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int`: Dijkstra's shortest path "
        "on a directed graph with non-negative weights (nodes 0..n-1); returns minimum distance or -1 if unreachable.\n"
        "After the code block, briefly state the time complexity of each function."
    ),
}

NUM_SUMMARY_EXPECTED = [
    "12", "2850", "2150", "1650", "48", "12", "24", "8533", "58.4",
    "3120", "2480", "128", "15", "48", "256", "4096", "1536",
    "18.7", "64.5", "68.4", "1440", "11.25", "31.8", "2048", "4.62", "214.0", "268.5",
]

CODE_TEST_HARNESS = r"""
tests = []
# 1. merge_intervals
try:
    assert merge_intervals([]) == []
    assert merge_intervals([(5, 7), (1, 3), (3, 4), (10, 12)]) == [(1, 4), (5, 7), (10, 12)]
    assert merge_intervals([(1, 4), (2, 3), (4, 6)]) == [(1, 6)]
    assert merge_intervals([(2, 6), (1, 3), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
    tests.append(("merge_intervals", True, "ok"))
except Exception as e:
    tests.append(("merge_intervals", False, repr(e)))

# 2. eval_rpn
try:
    assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
    assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
    assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
    assert eval_rpn(["-7", "2", "/"]) == -3
    tests.append(("eval_rpn", True, "ok"))
except Exception as e:
    tests.append(("eval_rpn", False, repr(e)))

# 3. shortest_path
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


def extract_output(log_path: str) -> str:
    txt = open(log_path, "r", errors="replace").read()
    m = re.search(r"\[OUTPUT\]\s*\n(?:[^\n]*\[PREFILL-MACRO\][^\n]*\n)?(.*?)\n\n=== \[TELEMETRY\]", txt, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\[OUTPUT\]\s*(.*?)\n\n=== \[TELEMETRY\]", txt, re.S)
    return m2.group(1).strip() if m2 else ""


def score_num_summary(out_text: str):
    unique_nums = sorted(set(NUM_SUMMARY_EXPECTED))
    found = [num for num in unique_nums if num in out_text]
    return len(found), len(unique_nums), [n for n in unique_nums if n not in found]


def score_code(out_text: str):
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
        tf.write(code + "\n\n" + CODE_TEST_HARNESS)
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
    ap.add_argument("--score-num", help="Log path for num_summary")
    ap.add_argument("--score-code", help="Log path for code_gen")
    args = ap.parse_args()

    if args.print_prompt:
        print(PROMPTS[args.print_prompt])
        return 0
    if args.score_num:
        out = extract_output(args.score_num)
        ok, tot, miss = score_num_summary(out)
        print(f"NUM_ACCURACY={ok}/{tot} ({100.0*ok/tot:.1f}%) missing={miss}")
        return 0
    if args.score_code:
        out = extract_output(args.score_code)
        ok, tot, detail = score_code(out)
        print(f"CODE_PASS={ok}/{tot} ({100.0*ok/tot:.1f}%)\n{detail}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
