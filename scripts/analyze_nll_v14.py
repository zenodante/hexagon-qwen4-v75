#!/usr/bin/env python3
"""
V14 Expanded Multi-Document Paired NLL & Document-Level Bootstrap Analyzer.
Supports V13 base domains (en, zh, num, code) AND V14 expanded domains
(lc = low-confidence, long = longer-context) plus any additional domain prefixes,
reporting:
  - Per-domain and aggregate paired delta-NLL (%)
  - V13-compatible 12-doc subset summary (en_1..3, zh_1..3, num_1..3, code_1..3)
  - Document-level paired bootstrap 95% CI (resampling whole documents!)
  - Token-level paired bootstrap 95% CI
  - Top-1 accuracy delta, prefill max |dNLL|, and top-2 outlier influence diagnostic
"""

import argparse
import csv
import glob
import os
import random
import statistics
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

V13_BASE_DOCS = {
    "en_1", "en_2", "en_3",
    "zh_1", "zh_2", "zh_3",
    "num_1", "num_2", "num_3",
    "code_1", "code_2", "code_3",
}


def load_csv(path: str, phase: str = "decode") -> Tuple[List[Tuple[int, int, float, int]], List[Tuple[int, int, float, int]]]:
    rows, pf = [], []
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            rec = (int(row["pos"]), int(row["target"]), float(row["nll"]), int(row["top1_ok"]))
            ph = row.get("phase", "decode")
            if ph == "prefill":
                pf.append(rec)
            if phase == "all" or ph == phase:
                rows.append(rec)
    return rows, pf


def token_bootstrap_rel_ci(ref_vals: List[float], cand_vals: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    n = len(ref_vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    sr = sum(ref_vals)
    rel = 100.0 * (sum(cand_vals) - sr) / sr if sr > 0 else 0.0
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        br = bc = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            br += ref_vals[idx]
            bc += cand_vals[idx]
        boots.append(100.0 * (bc - br) / br if br > 0 else 0.0)
    boots.sort()
    return rel, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def doc_bootstrap_rel_ci(doc_pairs: List[Tuple[float, float]], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    m = len(doc_pairs)
    if m == 0:
        return 0.0, 0.0, 0.0
    tot_r = sum(x[0] for x in doc_pairs)
    tot_c = sum(x[1] for x in doc_pairs)
    rel = 100.0 * (tot_c - tot_r) / tot_r if tot_r > 0 else 0.0
    if m == 1:
        return rel, rel, rel
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        br = bc = 0.0
        for _ in range(m):
            r, c = doc_pairs[rng.randrange(m)]
            br += r
            bc += c
        boots.append(100.0 * (bc - br) / br if br > 0 else 0.0)
    boots.sort()
    return rel, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--label", default="cand")
    ap.add_argument("--phase", choices=["decode", "all"], default="decode")
    args = ap.parse_args()

    ref_files = sorted(glob.glob(os.path.join(args.ref_dir, "*.csv")))
    if not ref_files:
        print(f"[ERR] No CSV files in {args.ref_dir}", file=sys.stderr)
        return 1

    by_dom_docs: Dict[str, List[Tuple[str, List[float], List[float], int, int]]] = defaultdict(list)
    all_ref: List[float] = []
    all_cand: List[float] = []
    all_doc_sums: List[Tuple[float, float]] = []
    v13_ref: List[float] = []
    v13_cand: List[float] = []
    v13_doc_sums: List[Tuple[float, float]] = []
    v13_rok = v13_cok = 0
    all_tok_records: List[Tuple[str, int, int, float, float]] = []
    tot_rok = tot_cok = 0
    max_pf_diff = 0.0

    for rp in ref_files:
        base = os.path.basename(rp)
        cp = os.path.join(args.cand_dir, base)
        if not os.path.isfile(cp):
            continue
        doc_id = base[:-4]
        dom = doc_id.split("_")[0]
        rrows, rpf = load_csv(rp, args.phase)
        crows, cpf = load_csv(cp, args.phase)
        for a, b in zip(rpf, cpf):
            max_pf_diff = max(max_pf_diff, abs(a[2] - b[2]))
        assert len(rrows) == len(crows), f"Length mismatch in {doc_id}: {len(rrows)} vs {len(crows)}"
        for a, b in zip(rrows, crows):
            assert a[0] == b[0] and a[1] == b[1], f"Token mismatch in {doc_id}: {a[:2]} vs {b[:2]}"
        rn = [x[2] for x in rrows]
        cn = [x[2] for x in crows]
        rok = sum(x[3] for x in rrows)
        cok = sum(x[3] for x in crows)
        by_dom_docs[dom].append((doc_id, rn, cn, rok, cok))
        all_ref.extend(rn)
        all_cand.extend(cn)
        all_doc_sums.append((sum(rn), sum(cn)))
        if doc_id in V13_BASE_DOCS:
            v13_ref.extend(rn)
            v13_cand.extend(cn)
            v13_doc_sums.append((sum(rn), sum(cn)))
            v13_rok += rok
            v13_cok += cok
        for x, y in zip(rrows, crows):
            all_tok_records.append((doc_id, x[0], x[1], x[2], y[2]))
        tot_rok += rok
        tot_cok += cok

    preferred_order = ["en", "zh", "num", "code", "lc", "long"]
    dom_order = [d for d in preferred_order if d in by_dom_docs] + sorted(
        d for d in by_dom_docs if d not in preferred_order
    )

    print(f"=== V14 Multi-Document Paired NLL Audit ({args.phase}): {args.label} vs ref ===")
    print(f"{'Domain':<8} {'Docs':>4} {'Toks':>5} {'RefNLL':>7} {'CandNLL':>7} {'Rel%':>7} {'DocBoot 95% CI':>20} {'TokBoot 95% CI':>20} {'Top1(R->C)':>13}")
    print("-" * 102)
    for dom in dom_order:
        docs = by_dom_docs[dom]
        dr = [v for _, rn, _, _, _ in docs for v in rn]
        dc = [v for _, _, cn, _, _ in docs for v in cn]
        dsums = [(sum(rn), sum(cn)) for _, rn, cn, _, _ in docs]
        rm, cm = statistics.mean(dr), statistics.mean(dc)
        rel_d, dlo, dhi = doc_bootstrap_rel_ci(dsums)
        _, tlo, thi = token_bootstrap_rel_ci(dr, dc)
        rt1 = 100.0 * sum(x[3] for x in docs) / len(dr)
        ct1 = 100.0 * sum(x[4] for x in docs) / len(dc)
        print(f"{dom:<8} {len(docs):>4} {len(dr):>5} {rm:>7.4f} {cm:>7.4f} {rel_d:>+6.2f}% [{dlo:>+6.2f}%, {dhi:>+6.2f}%] [{tlo:>+6.2f}%, {thi:>+6.2f}%] {rt1:5.1f}->{ct1:5.1f}%")
        for doc_id, rn, cn, rok, cok in docs:
            drel = 100.0 * (sum(cn) - sum(rn)) / sum(rn) if sum(rn) > 0 else 0.0
            print(f"  - {doc_id:<10} N={len(rn):>4} ref={statistics.mean(rn):.4f} cand={statistics.mean(cn):.4f} rel={drel:>+6.2f}% top1={100.0*rok/len(rn):4.1f}->{100.0*cok/len(cn):4.1f}%")

    if all_ref:
        print("-" * 102)
        if v13_doc_sums and len(v13_doc_sums) < len(all_doc_sums):
            rm13, cm13 = statistics.mean(v13_ref), statistics.mean(v13_cand)
            rel13, dlo13, dhi13 = doc_bootstrap_rel_ci(v13_doc_sums)
            _, tlo13, thi13 = token_bootstrap_rel_ci(v13_ref, v13_cand)
            rt13 = 100.0 * v13_rok / len(v13_ref)
            ct13 = 100.0 * v13_cok / len(v13_cand)
            print(f"{'V13_12':<8} {len(v13_doc_sums):>4} {len(v13_ref):>5} {rm13:>7.4f} {cm13:>7.4f} {rel13:>+6.2f}% [{dlo13:>+6.2f}%, {dhi13:>+6.2f}%] [{tlo13:>+6.2f}%, {thi13:>+6.2f}%] {rt13:5.1f}->{ct13:5.1f}%")
        rm, cm = statistics.mean(all_ref), statistics.mean(all_cand)
        rel_d, dlo, dhi = doc_bootstrap_rel_ci(all_doc_sums)
        _, tlo, thi = token_bootstrap_rel_ci(all_ref, all_cand)
        rt1 = 100.0 * tot_rok / len(all_ref)
        ct1 = 100.0 * tot_cok / len(all_cand)
        print(f"{'TOTAL':<8} {len(all_doc_sums):>4} {len(all_ref):>5} {rm:>7.4f} {cm:>7.4f} {rel_d:>+6.2f}% [{dlo:>+6.2f}%, {dhi:>+6.2f}%] [{tlo:>+6.2f}%, {thi:>+6.2f}%] {rt1:5.1f}->{ct1:5.1f}%  (max_pf0_diff={max_pf_diff:.2e})")
        by_abs = sorted(all_tok_records, key=lambda x: abs(x[4] - x[3]), reverse=True)
        top2 = by_abs[:2]
        top2_set = set((x[0], x[1], x[2]) for x in top2)
        nr = [x[3] for x in all_tok_records if (x[0], x[1], x[2]) not in top2_set]
        nc = [x[4] for x in all_tok_records if (x[0], x[1], x[2]) not in top2_set]
        rel_ex2 = 100.0 * (sum(nc) - sum(nr)) / sum(nr) if sum(nr) > 0 else 0.0
        print(f"  [Sensitivity diag] Top-2 |dNLL| tokens: {[(x[0], x[1], x[2], round(x[4]-x[3], 3)) for x in top2]} | Rel% ex-top2 = {rel_ex2:+.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
