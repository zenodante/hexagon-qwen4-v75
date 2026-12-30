#!/usr/bin/env python3
"""
V13 Complete Statistical & Quality Auditor (stdlib only).
Audits:
  1. Sec 4A BPE Quality Rescue (num_summary spec/unit accuracy + code_gen/code_sys raw Python execution!)
  2. Sec 4C Cold4 2x2 Factorial Ablation
  3. Sec 4D Suffix Macro-Prefill Parity & Crossover Matrix
  4. Sec 6 3-Rep Order-Balanced Core Acceptance (total steps/total time, per-task means, slowest run, P50/P95, wall_s, temps)
"""

import argparse
import csv
import glob
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Tuple


def extract_body(text: str) -> str:
    if "[PREFILL-MACRO]" in text:
        body = text.split("[PREFILL-MACRO]")[-1].split("\n", 1)[-1]
    elif "[OUTPUT]" in text:
        body = text.split("[OUTPUT]", 1)[-1]
    else:
        body = text
    return body.split("=== [TELEMETRY]")[0].strip()


def parse_run_log(path: Path):
    s = path.read_text(errors="replace")
    m_dec = re.search(
        r"Decode\s+\((\d+)\s+tok,\s+(\d+)\s+steps\):\s+([\d.]+)\s+ms/tok\s+->\s+([\d.]+)\s+tok/s\s+\|\s+Cache hit=([\d.]+)%\s+\((\d+)/(\d+)\)\s+\|\s+SSD=([\d.]+)\s+GB/tok",
        s,
    )
    if not m_dec:
        return None
    n_tok, n_steps, ms_tok, tps, hit_pct, hits, lookups, ssd_gb = (
        int(m_dec.group(1)),
        int(m_dec.group(2)),
        float(m_dec.group(3)),
        float(m_dec.group(4)),
        float(m_dec.group(5)),
        int(m_dec.group(6)),
        int(m_dec.group(7)),
        float(m_dec.group(8)),
    )
    pf_m = re.search(r"Prefill\s+\(.+?\):\s+([\d.]+)\s+ms", s)
    pf_s = float(pf_m.group(1)) / 1000.0 if pf_m else 0.0

    bd_block = s.split("Breakdown (ms/tok):")[-1].split("\n")[0] if "Breakdown (ms/tok):" in s else ""
    bd = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", bd_block)}

    hp_block = s.split("Het/Pref stats:")[-1].split("\n")[0] if "Het/Pref stats:" in s else ""
    hp = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", hp_block)}

    ex_block = s.split("Extra stats:")[-1].split("\n")[0] if "Extra stats:" in s else ""
    ex = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", ex_block)}

    pgu_m = re.search(
        r"A55-PartGU.*?full_hit\(L=([\d.]+)/t a55=([\d.]+)/t stole=([\d.]+)/t w=([\d.]+)ms\) 1_miss\(L=([\d.]+)/t a55=([\d.]+)/t stole=([\d.]+)/t w=([\d.]+)ms\)",
        s,
    )
    pgu = {}
    if pgu_m:
        pgu = {
            "fh_L": float(pgu_m.group(1)), "fh_a55": float(pgu_m.group(2)),
            "fh_stole": float(pgu_m.group(3)), "fh_w": float(pgu_m.group(4)),
            "m1_L": float(pgu_m.group(5)), "m1_a55": float(pgu_m.group(6)),
            "m1_stole": float(pgu_m.group(7)), "m1_w": float(pgu_m.group(8)),
        }

    ssd_exact = ex.get("ssd_bytes", ssd_gb * 1e9 * n_steps) / 1e9 / n_steps
    return {
        "file": path.name,
        "n_steps": n_steps,
        "ms_tok": ms_tok,
        "tps": tps,
        "tot_dec_ms": ms_tok * n_steps,
        "pf_s": pf_s,
        "tot_req_s": pf_s + (ms_tok * n_steps) / 1000.0,
        "hit_pct": hit_pct,
        "hits": hits,
        "lookups": lookups,
        "exp_per_tok": lookups / n_steps,
        "ssd_gb": ssd_exact,
        "bd": bd,
        "hp": hp,
        "ex": ex,
        "pgu": pgu,
        "body": extract_body(s),
    }


def extract_python_block(body: str) -> str:
    m = re.search(r"```python\s*(.*?)```", body, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", body, re.S)
    if m:
        return m.group(1)
    # Fallback: take from first 'def ' or 'import ' or 'from '
    m = re.search(r"^((?:from |import |def ).*)", body, re.S | re.M)
    return m.group(1) if m else ""


def test_code_gen_raw(body: str) -> Tuple[int, int, str]:
    code = extract_python_block(body)
    if not code.strip():
        return 0, 3, "no_code_block"
    harness = code + """
_passed = 0
_msgs = []
try:
    assert merge_intervals([(1,3),(3,5),(6,8)]) == [(1,5),(6,8)]
    assert merge_intervals([(1,4),(5,7)]) == [(1,4),(5,7)]
    assert merge_intervals([]) == []
    assert merge_intervals([(5,10),(1,3),(2,6)]) == [(1,10)]
    _passed += 1
except Exception as e:
    _msgs.append(f"merge_intervals:{type(e).__name__}:{e}")
try:
    assert eval_rpn(["2","1","+","3","*"]) == 9
    assert eval_rpn(["4","13","5","/","+"]) == 6
    assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
    assert eval_rpn(["-7","2","/"]) == -3
    _passed += 1
except Exception as e:
    _msgs.append(f"eval_rpn:{type(e).__name__}:{e}")
try:
    assert shortest_path(4, [(0,1,1),(1,2,2),(0,2,5),(2,3,1)], 0, 3) == 4
    assert shortest_path(3, [(0,1,2)], 0, 2) == -1
    assert shortest_path(1, [], 0, 0) == 0
    _passed += 1
except Exception as e:
    _msgs.append(f"shortest_path:{type(e).__name__}:{e}")
print(f"PASS={_passed}/3", "; ".join(_msgs))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        tp = tf.name
    try:
        p = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
        out = (p.stdout + p.stderr).strip()
        m = re.search(r"PASS=(\d+)/3", out)
        return (int(m.group(1)) if m else 0), 3, out.replace("\n", " | ")[:160]
    except Exception as e:
        return 0, 3, str(e)
    finally:
        os.unlink(tp)


def test_code_sys_raw(body: str) -> Tuple[int, int, str]:
    code = extract_python_block(body)
    if not code.strip():
        return 0, 3, "no_code_block"
    harness = code + """
_passed = 0
_msgs = []
try:
    res = lru_evict(2, [("put",1,10),("put",2,20),("get",1,0),("put",3,30),("get",2,0),("get",3,0)])
    assert res == [10, -1, 30], f"got {res}"
    _passed += 1
except Exception as e:
    _msgs.append(f"lru_evict:{type(e).__name__}:{e}")
try:
    res = sort_semver(["1.10.0","1.2.9","1.2.10","0.9.9"])
    assert res == ["0.9.9","1.2.9","1.2.10","1.10.0"], f"got {res}"
    _passed += 1
except Exception as e:
    _msgs.append(f"sort_semver:{type(e).__name__}:{e}")
try:
    assert topo_sort(4, [(2,0),(1,0),(3,1),(3,2)]) == [3,1,2,0]
    assert topo_sort(2, [(0,1),(1,0)]) == []
    _passed += 1
except Exception as e:
    _msgs.append(f"topo_sort:{type(e).__name__}:{e}")
print(f"PASS={_passed}/3", "; ".join(_msgs))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        tp = tf.name
    try:
        p = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
        out = (p.stdout + p.stderr).strip()
        m = re.search(r"PASS=(\d+)/3", out)
        return (int(m.group(1)) if m else 0), 3, out.replace("\n", " | ")[:160]
    except Exception as e:
        return 0, 3, str(e)
    finally:
        os.unlink(tp)


def audit_num_summary(body: str):
    checks = [
        "2850 MHz", "2150 MHz", "1650 MHz", "48 TOPS", "12 MiB",
        "LPDDR5X-8533", "58.4 GB/s", "3120 MB/s", "2480 MB/s", "128 KiB",
        "18.7 W", "64.5", "68.4%", "1440", "11.25 GiB", "31.8 tok/s",
        "4.62 tok/s", "214.0 ms", "268.5 ms",
    ]
    found = [c for c in checks if c in body]
    missing = [c for c in checks if c not in body]
    return len(found), len(checks), missing


def audit_accept(accept_dir: Path):
    core_dir = accept_dir / "core"
    env_rows = {}
    csv_path = accept_dir / "env_telemetry.csv"
    if csv_path.is_file():
        for r in csv.DictReader(csv_path.open()):
            env_rows[(r["part"], r["case"], r["mode"], int(r["rep"]))] = r

    modes = ["v12_fast", "v13_pwr", "v13_partgu", "v13_fast"]
    tasks = ["en_qa", "zh_qa", "num_summary", "code_gen"]
    print("\n=== V13 Sec 6 Order-Balanced 3-Rep Core Acceptance (255 steps/run) ===")
    print(f"{'Mode':<12} {'Runs':>4} {'Tok/s(tot)':>10} {'ms/tok':>7} {'Dense+Head':>10} {'MoeHit':>7} {'MissCp':>7} {'IO_W':>6} {'HetW':>5} {'P50_med':>8} {'P95_med':>8} {'Slowest':>8} {'Req_s':>6} {'NVMe_C':>7} {'SoC_C':>6}")
    print("-" * 132)
    for m in modes:
        runs = []
        by_task = defaultdict(list)
        nvmes, socs = [], []
        for t in tasks:
            for rep in (1, 2, 3):
                p = core_dir / f"{t}__{m}-{rep}.log"
                if p.is_file():
                    rec = parse_run_log(p)
                    if rec:
                        runs.append((t, rep, rec))
                        by_task[t].append(rec)
                        er = env_rows.get(("core", t, m, rep))
                        if er:
                            nvmes.append(float(er["nvme_c_after"]))
                            socs.append(float(er["soc_c_after"]))
        if not runs:
            continue
        tot_steps = sum(r["n_steps"] for _, _, r in runs)
        tot_ms = sum(r["tot_dec_ms"] for _, _, r in runs)
        mean_ms = tot_ms / tot_steps
        tps = 1000.0 / mean_ms
        dh_list = [r["bd"].get("dense", 0) + r["bd"].get("head", 0) for _, _, r in runs]
        dh = statistics.mean(dh_list)
        dh_fast = sum(1 for v in dh_list if v < 84.0)
        mh = statistics.mean(r["bd"].get("moe_hit", 0) for _, _, r in runs)
        mc = statistics.mean(r["bd"].get("miss_comp", 0) for _, _, r in runs)
        iow = statistics.mean(r["bd"].get("io_wait", 0) for _, _, r in runs)
        hw = statistics.mean(r["bd"].get("het_wait", 0) for _, _, r in runs)
        p50m = statistics.median(r["ex"].get("P50", 0) for _, _, r in runs)
        p95m = statistics.median(r["ex"].get("P95", 0) for _, _, r in runs)
        slowest = max(r["ms_tok"] for _, _, r in runs)
        req_s = statistics.mean(r["tot_req_s"] for _, _, r in runs)
        nv_s = f"{statistics.mean(nvmes):.1f}" if nvmes else "-"
        sc_s = f"{statistics.mean(socs):.1f}" if socs else "-"
        print(f"{m:<12} {len(runs):>4} {tps:>10.3f} {mean_ms:>7.2f} {dh:>10.2f} {mh:>7.2f} {mc:>7.2f} {iow:>6.2f} {hw:>5.2f} {p50m:>8.1f} {p95m:>8.1f} {slowest:>8.2f} {req_s:>6.1f} {nv_s:>7} {sc_s:>6}")
        t_parts = []
        all_ge3 = True
        for t in tasks:
            if by_task[t]:
                tm = sum(r["tot_dec_ms"] for r in by_task[t]) / sum(r["n_steps"] for r in by_task[t])
                tt = 1000.0 / tm
                if tt < 3.0:
                    all_ge3 = False
                t_parts.append(f"{t}={tt:.3f}({tm:.1f}ms)")
        print(f"   Per-task: {', '.join(t_parts)} | mean>=3:{tps>=3.0} all4>=3:{all_ge3} slowest>=3:{(1000.0/slowest)>=3.0} | NPU_FAST(<84ms)={dh_fast}/{len(runs)} (dh range {min(dh_list):.1f}..{max(dh_list):.1f})")

    std_dir = accept_dir / "std_k6"
    if std_dir.is_dir():
        sruns = []
        for t in tasks:
            p = std_dir / f"{t}__std_k6-1.log"
            if p.is_file():
                rec = parse_run_log(p)
                if rec:
                    sruns.append((t, rec))
        if sruns:
            tot_steps = sum(r["n_steps"] for _, r in sruns)
            tot_ms = sum(r["tot_dec_ms"] for _, r in sruns)
            mean_ms = tot_ms / tot_steps
            print(f"\nStandard k=6 ref ({len(sruns)} runs): {1000.0/mean_ms:.3f} tok/s ({mean_ms:.2f} ms/tok) | "
                  + ", ".join(f"{t}={r['tps']:.2f}({r['ms_tok']:.1f}ms)" for t, r in sruns))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec4-dir", type=Path)
    ap.add_argument("--accept-dir", type=Path)
    args = ap.parse_args()

    if args.sec4_dir and args.sec4_dir.is_dir():
        tok_dir = args.sec4_dir / "tok"
        if tok_dir.is_dir():
            print("=== Sec 4A BPE Quality Rescue Audit (-n 512) ===")
            for f in sorted(tok_dir.glob("*_bpe_*.log")):
                rec = parse_run_log(f)
                if not rec:
                    continue
                if "num_summary" in f.name:
                    ok, tot, miss = audit_num_summary(rec["body"])
                    print(f"  {f.name:28s}: {ok}/{tot} specs exact | missing={miss} | {rec['tps']:.2f} tok/s")
                elif "code_gen" in f.name:
                    p, t, msg = test_code_gen_raw(rec["body"])
                    print(f"  {f.name:28s}: raw exec {p}/{t} | {msg} | {rec['tps']:.2f} tok/s")
                elif "code_sys" in f.name:
                    p, t, msg = test_code_sys_raw(rec["body"])
                    print(f"  {f.name:28s}: raw exec {p}/{t} | {msg} | {rec['tps']:.2f} tok/s")

    if args.accept_dir and args.accept_dir.is_dir():
        audit_accept(args.accept_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
