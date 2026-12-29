#!/usr/bin/env python3
"""
Structured telemetry parser & CSV aggregator for VENTUNO Q DeepSeek-V4.1-Flash-1214 benchmark logs.
Parses ds41_ventuno stdout logs (+ optional `/usr/bin/time -v` Max RSS) and emits Section 7 CSV:
  commit,case,mode,rep,n_out,decode_ms,tok_s,p95_ms,ssd_bytes,hit_rate,peak_rss,quality_status
plus full breakdown & median summaries.
"""

import argparse
import csv
import glob
import os
import re
import statistics
import sys
from typing import Dict, List, Optional


RE_PROMPT = re.compile(r"^\[PROMPT\]\s+(\d+)\s+tokens")
RE_PREFILL = re.compile(r"^\s*Prefill\s+\((\d+)\s+tok,\s+B=(\d+)\):\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)")
RE_DECODE = re.compile(
    r"^\s*Decode\s+\((\d+)\s+tok,\s+(\d+)\s+steps\):\s+([0-9.]+)\s+ms/tok\s+->\s+([0-9.]+)\s+tok/s\s+\|\s+"
    r"Cache hit=([0-9.]+)%\s+\((\d+)/(\d+)\)\s+\|\s+SSD=([0-9.]+)\s+GB/tok"
)
RE_BREAK = re.compile(
    r"^\s*Breakdown \(ms/tok\):\s+dense=([0-9.]+)\s+attn=([0-9.]+)\s+pref=([0-9.]+)\s+mhc=([0-9.]+)\s+"
    r"engram=([0-9.]+)\s+router=([0-9.]+)\s+io_sub=([0-9.]+)\s+q8x=([0-9.]+)\s+moe_hit=([0-9.]+)\s+"
    r"miss_comp=([0-9.]+)\s+io_wait=([0-9.]+)\s+het_wait=([0-9.]+)\s+head=([0-9.]+)\s+misc=([0-9.]+)"
)
RE_EXTRA = re.compile(
    r"^\s*Extra stats:\s+PeakRSS=([0-9.]+)\s+MiB\s+\|\s+P50=([0-9.]+)\s+P95=([0-9.]+)\s+ms/tok\s+\|\s+"
    r"ssd_bytes=(\d+)\s+\|\s+pref_iss_bytes=(\d+)\s+\|\s+short_reads=(\d+)"
)
RE_TIME_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s+(\d+)")
RE_WEIGHTS = re.compile(r"^\[WEIGHTS\]\s+Loaded:\s+(\d+)/40\s+layers")
RE_CACHE = re.compile(r"^\[CACHE\]\s+Expert RAM Cache.*:\s+(\d+)\s+slots/layer")
RE_HMX = re.compile(r"^\[NPU\].*HMX[_ ]FP16=([A-Z]+)")
RE_ENGRAM = re.compile(r"^\[INIT\].*top_k=(\d+),.*engram=(ON|OFF)")
RE_REPLAY = re.compile(r"^\[REPLAY-VERIFY\]\s+B=(\d+)\s+ref_toks=(\d+)\s+first_tok=(\w+)\s+\|\s+step_matches=(\d+)/(\d+)\s+mismatches=(\d+)")


def parse_log(path: str) -> Dict[str, object]:
    d: Dict[str, object] = {
        "file": path,
        "n_prompt": None,
        "prefill_ms": None,
        "prefill_tps": None,
        "n_out": None,
        "n_dec_toks": None,
        "n_steps": None,
        "ms_per_tok": None,
        "decode_ms": None,
        "tok_s": None,
        "hit_rate": None,
        "hits": None,
        "lookups": None,
        "ssd_gb_tok": None,
        "ssd_bytes": None,
        "p50_ms": None,
        "p95_ms": None,
        "peak_rss": None,
        "short_reads": 0,
        "npu_layers": None,
        "slots_per_layer": None,
        "hmx": None,
        "top_k": None,
        "engram": None,
        "breakdown": {},
        "replay_b": None,
        "replay_matches": None,
        "replay_total": None,
        "replay_mismatches": None,
    }
    with open(path, "r", errors="replace") as f:
        for line in f:
            if m := RE_PROMPT.match(line):
                d["n_prompt"] = int(m.group(1))
            elif m := RE_PREFILL.match(line):
                d["prefill_ms"] = float(m.group(3))
                d["prefill_tps"] = float(m.group(4))
            elif m := RE_DECODE.match(line):
                n_em = int(m.group(1))
                n_dec = max(0, n_em - 1)
                ms_pt = float(m.group(3))
                d["n_out"] = n_em
                d["n_dec_toks"] = n_dec
                d["n_steps"] = int(m.group(2))
                d["ms_per_tok"] = ms_pt
                d["decode_ms"] = ms_pt * n_dec
                d["tok_s"] = float(m.group(4))
                d["hit_rate"] = float(m.group(5))
                d["hits"] = int(m.group(6))
                d["lookups"] = int(m.group(7))
                d["ssd_gb_tok"] = float(m.group(8))
                if d["ssd_bytes"] is None:
                    d["ssd_bytes"] = int(round(float(m.group(8)) * 1e9 * n_dec))
            elif m := RE_BREAK.match(line):
                keys = [
                    "dense", "attn", "pref", "mhc", "engram", "router", "io_sub",
                    "q8x", "moe_hit", "miss_comp", "io_wait", "het_wait", "head", "misc",
                ]
                d["breakdown"] = {k: float(m.group(i + 1)) for i, k in enumerate(keys)}
            elif m := RE_EXTRA.match(line):
                d["peak_rss"] = float(m.group(1))
                d["p50_ms"] = float(m.group(2))
                d["p95_ms"] = float(m.group(3))
                d["ssd_bytes"] = int(m.group(4))
                d["short_reads"] = int(m.group(6))
            elif m := RE_TIME_RSS.search(line):
                if d["peak_rss"] is None:
                    d["peak_rss"] = int(m.group(1)) / 1024.0
            elif m := RE_WEIGHTS.match(line):
                d["npu_layers"] = int(m.group(1))
            elif m := RE_CACHE.match(line):
                d["slots_per_layer"] = int(m.group(1))
            elif m := RE_HMX.match(line):
                d["hmx"] = m.group(1)
            elif m := RE_ENGRAM.match(line):
                d["top_k"] = int(m.group(1))
                d["engram"] = m.group(2)
            elif m := RE_REPLAY.match(line):
                d["replay_b"] = int(m.group(1))
                d["replay_matches"] = int(m.group(4))
                d["replay_total"] = int(m.group(5))
                d["replay_mismatches"] = int(m.group(6))
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="Log files to parse")
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--mode", default="k6")
    ap.add_argument("--quality-status", default="unchecked")
    ap.add_argument("--csv", help="Output CSV path")
    args = ap.parse_args()

    rows = []
    by_case: Dict[str, List[Dict[str, object]]] = {}
    for pat in args.logs:
        for path in sorted(glob.glob(pat)):
            bn = os.path.basename(path)
            if bn.startswith("._"):
                continue
            info = parse_log(path)
            m = re.match(r"(.+)-(\d+)\.log$", bn)
            if m:
                case, rep = m.group(1), int(m.group(2))
            else:
                case, rep = os.path.splitext(bn)[0], 1
            info["case"] = case
            info["rep"] = rep
            rows.append(info)
            by_case.setdefault(case, []).append(info)

    print(f"{'Case':<16} {'Rep':>3} {'In':>4} {'Out':>4} {'PF(t/s)':>8} {'Dec(ms)':>8} {'Dec(t/s)':>8} {'Hit%':>6} {'GB/t':>6} {'P95':>6} {'RSS(MiB)':>9} {'NPU':>4}")
    print("-" * 102)
    for r in rows:
        pf_s = f"{r['prefill_tps']:.2f}" if r['prefill_tps'] else "-"
        ms_s = f"{r['ms_per_tok']:.1f}" if r['ms_per_tok'] else "-"
        ts_s = f"{r['tok_s']:.2f}" if r['tok_s'] else "-"
        ht_s = f"{r['hit_rate']:.1f}" if r['hit_rate'] is not None else "-"
        gb_s = f"{r['ssd_gb_tok']:.2f}" if r['ssd_gb_tok'] is not None else "-"
        p9_s = f"{r['p95_ms']:.1f}" if r['p95_ms'] is not None else "-"
        rs_s = f"{r['peak_rss']:.1f}" if r['peak_rss'] is not None else "-"
        print(
            f"{r['case']:<16} {r['rep']:>3} {str(r['n_prompt'] or '-'):>4} {str(r['n_out'] or '-'):>4} "
            f"{pf_s:>8} {ms_s:>8} {ts_s:>8} {ht_s:>6} {gb_s:>6} {p9_s:>6} {rs_s:>9} {str(r['npu_layers'] or '-'):>4}"
        )

    print("\n=== Medians by Case ===")
    for case, items in by_case.items():
        valid = [x for x in items if x["tok_s"] is not None]
        if not valid:
            continue
        med_tps = statistics.median(x["tok_s"] for x in valid)
        med_ms = statistics.median(x["ms_per_tok"] for x in valid)
        med_pf = statistics.median(x["prefill_tps"] for x in valid if x["prefill_tps"])
        med_hit = statistics.median(x["hit_rate"] for x in valid)
        med_gb = statistics.median(x["ssd_gb_tok"] for x in valid)
        tot_toks = sum(x["n_dec_toks"] for x in valid)
        tot_s = sum(x["decode_ms"] / 1000.0 for x in valid)
        unif_tps = tot_toks / tot_s if tot_s > 0 else 0.0
        bks = [x["breakdown"] for x in valid if x["breakdown"]]
        bk_str = ""
        if bks:
            keys = ["dense", "attn", "engram", "router", "moe_hit", "miss_comp", "io_wait", "het_wait", "head"]
            bk_str = " | " + " ".join(f"{k}={statistics.median(b[k] for b in bks):.1f}" for k in keys)
        print(f"  {case:<14}: med={med_tps:5.2f} tok/s ({med_ms:5.1f} ms/tok) | unif={unif_tps:5.2f} tok/s | "
              f"PF={med_pf:5.2f} | hit={med_hit:4.1f}% | SSD={med_gb:.2f} GB/t{bk_str}")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "commit", "case", "mode", "rep", "n_out", "decode_ms", "tok_s",
                "p95_ms", "ssd_bytes", "hit_rate", "peak_rss", "quality_status",
            ])
            for r in rows:
                w.writerow([
                    args.commit, r["case"], args.mode, r["rep"],
                    r["n_out"] if r["n_out"] is not None else "",
                    f"{r['decode_ms']:.1f}" if r["decode_ms"] is not None else "",
                    f"{r['tok_s']:.3f}" if r["tok_s"] is not None else "",
                    f"{r['p95_ms']:.1f}" if r["p95_ms"] is not None else "",
                    r["ssd_bytes"] if r["ssd_bytes"] is not None else "",
                    f"{r['hit_rate']:.2f}" if r["hit_rate"] is not None else "",
                    f"{r['peak_rss']:.1f}" if r["peak_rss"] is not None else "",
                    args.quality_status,
                ])
        print(f"[WRITE] Saved {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
