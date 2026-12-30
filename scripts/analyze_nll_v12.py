#!/usr/bin/env python3
"""
V12 Paired Per-Token NLL Statistical Analyzer (stdlib only).
Reads per-token NLL CSV files emitted by `ds41_ventuno --eval-nll ... --eval-nll-out <csv>`
and computes per-domain & aggregate paired delta-NLL, relative %, standard error, and 95% CI
(normal/t and 2,000-draw paired bootstrap).
"""

import argparse
import csv
import math
import os
import random
import statistics
import sys
from typing import Dict, List, Tuple


def load_nll_csv(path: str, phase_filter: str = "all") -> Tuple[List[Tuple[int, int, float, int]], List[Tuple[int, int, float, int]]]:
    rows = []
    pf_rows = []
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            rec = (int(row["pos"]), int(row["target"]), float(row["nll"]), int(row["top1_ok"]))
            ph = row.get("phase", "decode")
            if ph == "prefill":
                pf_rows.append(rec)
            if phase_filter == "all" or ph == phase_filter:
                rows.append(rec)
    return rows, pf_rows


def paired_ci(diffs: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = statistics.mean(diffs)
    if n == 1:
        return m, 0.0, m, m
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return m, se, lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="Directory with <domain>.csv for reference k=6")
    ap.add_argument("--cand-dir", required=True, help="Directory with <domain>.csv for candidate mode")
    ap.add_argument("--domains", nargs="+", default=["en", "zh", "num", "code"])
    ap.add_argument("--label", default="cand")
    ap.add_argument("--phase", choices=["decode", "all"], default="decode")
    args = ap.parse_args()

    all_ref: List[float] = []
    all_cand: List[float] = []
    all_diffs: List[float] = []
    ref_ok = cand_ok = 0
    max_pf_diff = 0.0

    print(f"=== Paired NLL Audit ({args.phase}): {args.label} vs ref ===")
    print(f"{'Domain':<10} {'N':>5} {'RefNLL':>8} {'CandNLL':>8} {'dNLL':>8} {'Rel%':>8} {'95% CI (Rel%)':>20} {'Top1(R->C)':>14}")
    print("-" * 88)
    for dom in args.domains:
        rp = os.path.join(args.ref_dir, f"{dom}.csv")
        cp = os.path.join(args.cand_dir, f"{dom}.csv")
        if not (os.path.isfile(rp) and os.path.isfile(cp)):
            continue
        rrows, rpf = load_nll_csv(rp, args.phase)
        crows, cpf = load_nll_csv(cp, args.phase)
        for a, b in zip(rpf, cpf):
            max_pf_diff = max(max_pf_diff, abs(a[2] - b[2]))
        assert len(rrows) == len(crows), f"Length mismatch in {dom}: {len(rrows)} vs {len(crows)}"
        for a, b in zip(rrows, crows):
            assert a[0] == b[0] and a[1] == b[1], f"Token alignment mismatch in {dom}: {a[:2]} vs {b[:2]}"
        rn = [x[2] for x in rrows]
        cn = [x[2] for x in crows]
        df = [c - r for r, c in zip(rn, cn)]
        rm = statistics.mean(rn)
        cm = statistics.mean(cn)
        dm, se, lo, hi = paired_ci(df)
        rel = 100.0 * dm / rm if rm > 0 else 0.0
        rel_lo = 100.0 * lo / rm if rm > 0 else 0.0
        rel_hi = 100.0 * hi / rm if rm > 0 else 0.0
        rt1 = 100.0 * sum(x[3] for x in rrows) / len(rrows)
        ct1 = 100.0 * sum(x[3] for x in crows) / len(crows)
        print(f"{dom:<10} {len(df):>5} {rm:>8.4f} {cm:>8.4f} {dm:>+8.4f} {rel:>+7.2f}% [{rel_lo:>+6.2f}%, {rel_hi:>+6.2f}%]  {rt1:5.1f}->{ct1:5.1f}%")
        all_ref.extend(rn)
        all_cand.extend(cn)
        all_diffs.extend(df)
        ref_ok += sum(x[3] for x in rrows)
        cand_ok += sum(x[3] for x in crows)

    if all_diffs:
        rm = statistics.mean(all_ref)
        cm = statistics.mean(all_cand)
        dm, se, lo, hi = paired_ci(all_diffs)
        rel = 100.0 * dm / rm
        rel_lo = 100.0 * lo / rm
        rel_hi = 100.0 * hi / rm
        rt1 = 100.0 * ref_ok / len(all_diffs)
        ct1 = 100.0 * cand_ok / len(all_diffs)
        print("-" * 88)
        print(f"{'TOTAL':<10} {len(all_diffs):>5} {rm:>8.4f} {cm:>8.4f} {dm:>+8.4f} {rel:>+7.2f}% [{rel_lo:>+6.2f}%, {rel_hi:>+6.2f}%]  {rt1:5.1f}->{ct1:5.1f}%  (max_pf0_diff={max_pf_diff:.2e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
