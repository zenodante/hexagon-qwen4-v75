#!/usr/bin/env python3
"""Unified V12 Acceptance Auditor (extends audit_v11_decode.py methodology).

Uses identical mean-over-total-steps accounting:
  experts_ms = moe_hit + miss_comp
  io_ms      = io_wait
  het_ms     = het_wait
  rest_ms    = ms - experts_ms - io_ms - het_ms
  tok_s      = 1000 / mean(ms)
  request_s  = mean((pf_ms + ms * steps) / 1000)

Reads logs + env_telemetry.csv from runs/v12-accept/ and emits:
  - v12_core_audit.csv     (order-balanced core 4-task paired table, 5 modes)
  - v12_short_audit.csv    (real short-output crossover at n=32, 48, 64)
  - v12_quality512.csv     (full-completion strict num_summary + code_gen + code_sys)
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from statistics import mean, median

import sys
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_suite_v12 as ev12  # noqa: E402

CORE_CASES = ("en_qa", "zh_qa", "num_summary", "code_gen")
CORE_MODES = ("base_k6", "v10_k6", "v11_dyn070", "v12_det", "v12_cold4")
SHORT_MODES = ("base_k6", "v10_k6", "v11_dyn070", "v12_det")


def parse_log(path: Path) -> dict:
    s = path.read_text(errors="replace")

    def match(rx: str):
        found = re.search(rx, s, re.M)
        if not found:
            raise ValueError(f"{path} lacks {rx}")
        return found.groups()

    def fields(rx: str) -> dict[str, float]:
        return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", match(rx)[0])}

    p = fields(r"^\[PREFILL-MACRO\] (.*)$")
    t = fields(r"^  Breakdown \(ms/tok\): (.*)$")
    prompt, pf, pf_gb = match(r"^  Prefill \((\d+) tok,.*?\): ([\d.]+) ms .*?SSD=([\d.]+) GB")
    out, steps, ms, hits, lookups, gb = match(
        r"^  Decode +\((\d+) tok, (\d+) steps\): ([\d.]+) ms/tok .*?\((\d+)/(\d+)\) \| SSD=([\d.]+) GB/tok"
    )
    out, steps, ms = int(out), int(steps), float(ms)
    if steps != out - 1 or abs(sum(t.values()) - ms) > 1.2:
        raise ValueError(f"Unexpected decode accounting in {path}: sum={sum(t.values()):.2f} vs ms={ms:.2f}")
    exact = re.search(r"\bssd_bytes=(\d+)", s)
    read = int(exact[1]) / 1e9 / steps if exact else float(gb)
    p95_m = re.search(r"\bP95=([\d.]+)\s*ms", s)
    p95 = float(p95_m.group(1)) if p95_m else float("nan")
    rss_m = re.search(r"Peak RSS:\s*([\d.]+)\s*MiB", s)
    rss = float(rss_m.group(1)) if rss_m else float("nan")
    c4_m = re.search(r"cold4_drop=(\d+)\s+kept_hot=(\d+)", s)
    cold4_drop = int(c4_m.group(1)) if c4_m else 0
    cold4_kept = int(c4_m.group(2)) if c4_m else 0
    experts = t["moe_hit"] + t["miss_comp"]
    rest = ms - experts - t["io_wait"] - t["het_wait"]
    body = ev12.extract_output(str(path))
    return dict(
        prompt=int(prompt),
        out=out,
        steps=steps,
        pf_s=float(pf) / 1000.0,
        pf_cold_s=p.get("cold", 0.0) / 1000.0,
        pf_iowait_s=p.get("io_wait", 0.0) / 1000.0,
        pf_gb=float(pf_gb),
        ms=ms,
        p95_ms=p95,
        rss_mb=rss,
        experts_ms=experts,
        io_ms=t["io_wait"],
        het_ms=t["het_wait"],
        rest_ms=rest,
        gb=read,
        hit_pct=100.0 * int(hits) / int(lookups) if int(lookups) > 0 else 0.0,
        miss=(int(lookups) - int(hits)) / steps,
        k=int(lookups) / (40.0 * steps),
        cold4_drop=cold4_drop,
        cold4_kept=cold4_kept,
        request_s=(float(pf) + ms * steps) / 1000.0,
        body=body,
    )


def load_env(path: Path) -> dict[tuple[str, str, str, str], dict]:
    env = {}
    if not path.exists():
        return env
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["part"], row["case"], row["mode"], row["rep"], row["n_gen"])
            env[key] = row
    return env


def summarize_group(group: list[tuple[dict, dict]], case: str, mode: str) -> dict:
    base = [a for a, _ in group]
    test = [b for _, b in group]

    def avg(key: str) -> float:
        vals = [r[key] for r in test if r[key] == r[key]]
        return mean(vals) if vals else float("nan")

    p95_vals = [r["p95_ms"] for r in test if r["p95_ms"] == r["p95_ms"]]
    nvme_b = [r["nvme_c_before"] for r in test if "nvme_c_before" in r]
    pos_l = [r["pos_in_rep"] for r in test if "pos_in_rep" in r]
    return dict(
        case=case,
        mode=mode,
        pairs=len(test),
        avg_pos=mean(pos_l) if pos_l else float("nan"),
        avg_nvme_c=mean(nvme_b) if nvme_b else float("nan"),
        pf_s=avg("pf_s"),
        pf_cold_s=avg("pf_cold_s"),
        pf_iowait_s=avg("pf_iowait_s"),
        pf_gb=avg("pf_gb"),
        ms=avg("ms"),
        p95_med_ms=median(p95_vals) if p95_vals else float("nan"),
        experts_ms=avg("experts_ms"),
        io_ms=avg("io_ms"),
        het_ms=avg("het_ms"),
        rest_ms=avg("rest_ms"),
        gb=avg("gb"),
        hit_pct=avg("hit_pct"),
        miss=avg("miss"),
        k=avg("k"),
        rss_mb=avg("rss_mb"),
        request_s=avg("request_s"),
        tok_s=1000.0 / avg("ms"),
        no_wait_tok_s=1000.0 / (avg("experts_ms") + avg("rest_ms")),
        pf_delta_s=avg("pf_s") - mean(x["pf_s"] for x in base),
        request_delta_s=avg("request_s") - mean(x["request_s"] for x in base),
        pf_wins=sum(b["pf_s"] < a["pf_s"] for a, b in group),
        request_wins=sum(b["request_s"] < a["request_s"] for a, b in group),
        text_matches=sum(b["body"] == a["body"] for a, b in group),
    )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) and v == v else ("" if isinstance(v, float) else v)) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True, help="Directory containing core/, short/, quality512/, synth2k/, env_telemetry.csv")
    ap.add_argument("--out-dir", type=Path, default=None, help="Where to save audit CSVs (defaults to --runs)")
    args = ap.parse_args()
    out_dir = args.out_dir or args.runs
    env = load_env(args.runs / "env_telemetry.csv")

    # 1. Core 4-task order-balanced audit
    core_rec = {}
    for c in CORE_CASES:
        for m in CORE_MODES:
            for r in ("1", "2"):
                p = args.runs / "core" / f"{c}__{m}-{r}.log"
                if not p.exists():
                    continue
                rec = parse_log(p)
                er = env.get(("core", c, m, r, "256"))
                if er:
                    rec["nvme_c_before"] = float(er["nvme_c_before"])
                    rec["pos_in_rep"] = float(er["pos_in_rep"])
                core_rec[c, m, r] = rec

    core_rows = []
    print("=== CORE 4-TASK ORDER-BALANCED AUDIT (Unified Mean-Over-Total-Steps) ===")
    print(f"{'Case':<12} {'Mode':<11} {'Pos':>4} {'NVMeC':>6} {'PF_s':>6} {'Tok/s':>6} {'ms/t':>6} {'Exp':>6} {'IO':>6} {'Het':>5} {'Rest':>6} {'GB/t':>6} {'k':>5} {'Req_s':>7} {'ΔReq':>7}")
    for case in ("core", *CORE_CASES):
        cases = CORE_CASES if case == "core" else (case,)
        for m in CORE_MODES:
            grp = [(core_rec[c, "base_k6", r], core_rec[c, m, r]) for c in cases for r in ("1", "2") if (c, "base_k6", r) in core_rec and (c, m, r) in core_rec]
            if not grp:
                continue
            row = summarize_group(grp, case, m)
            core_rows.append(row)
            print(f"{case:<12} {m:<11} {row['avg_pos']:4.1f} {row['avg_nvme_c']:6.1f} {row['pf_s']:6.2f} {row['tok_s']:6.3f} "
                  f"{row['ms']:6.2f} {row['experts_ms']:6.2f} {row['io_ms']:6.2f} {row['het_ms']:5.2f} {row['rest_ms']:6.2f} "
                  f"{row['gb']:6.3f} {row['k']:5.2f} {row['request_s']:7.2f} {row['request_delta_s']:+7.2f}")
    write_csv(out_dir / "v12_core_audit.csv", core_rows)

    # 2. Short-output crossover audit (n=32, 48, 64)
    short_rows = []
    print("\n=== REAL SHORT-OUTPUT CROSSOVER (en_qa, balanced fwd+rev) ===")
    print(f"{'Len':<6} {'Mode':<11} {'Pos':>4} {'NVMeC':>6} {'PF_s':>6} {'Dec_s':>6} {'Tok/s':>6} {'Req_s':>7} {'ΔPF_s':>7} {'ΔReq_s':>7}")
    for nlen in ("32", "48", "64"):
        srec = {}
        for m in SHORT_MODES:
            for r in ("1", "2"):
                p = args.runs / "short" / f"en_qa_n{nlen}__{m}-{r}.log"
                if not p.exists():
                    continue
                rec = parse_log(p)
                er = env.get(("short", "en_qa", m, r, nlen))
                if er:
                    rec["nvme_c_before"] = float(er["nvme_c_before"])
                    rec["pos_in_rep"] = float(er["pos_in_rep"])
                srec[m, r] = rec
        for m in SHORT_MODES:
            grp = [(srec["base_k6", r], srec[m, r]) for r in ("1", "2") if ("base_k6", r) in srec and (m, r) in srec]
            if not grp:
                continue
            row = summarize_group(grp, f"en_n{nlen}", m)
            dec_s = row["request_s"] - row["pf_s"]
            short_rows.append(row)
            print(f"n={nlen:<4} {m:<11} {row['avg_pos']:4.1f} {row['avg_nvme_c']:6.1f} {row['pf_s']:6.2f} {dec_s:6.2f} "
                  f"{row['tok_s']:6.3f} {row['request_s']:7.2f} {row['pf_delta_s']:+7.2f} {row['request_delta_s']:+7.2f}")
    write_csv(out_dir / "v12_short_audit.csv", short_rows)

    # 3. Quality -n 512 strict scoring
    q_rows = []
    print("\n=== FULL-COMPLETION STRICT QUALITY (-n 512: num_summary + code_gen + code_sys) ===")
    for cname in ("num_summary", "code_gen", "code_sys"):
        for m in ("v10_k6", "v11_dyn070", "v12_det", "v12_cold4"):
            p = args.runs / "quality512" / f"{cname}__{m}-512.log"
            if not p.exists():
                continue
            rec = parse_log(p)
            body = rec["body"]
            if cname == "num_summary":
                ok, tot, miss = ev12.score_num_strict(body)
                detail = f"failed={miss}"
            elif cname == "code_gen":
                ok, tot, det = ev12.score_code_with_harness(body, ev12.CODE_GEN_HARNESS)
                detail = det.replace("\n", " | ")
            else:
                ok, tot, det = ev12.score_code_with_harness(body, ev12.CODE_SYS_HARNESS)
                detail = det.replace("\n", " | ")
            q_rows.append(dict(
                case=cname, mode=m, out_tok=rec["out"], tok_s=1000.0 / rec["ms"],
                gb_tok=rec["gb"], avg_k=rec["k"], score_ok=ok, score_tot=tot,
                score_pct=100.0 * ok / tot, detail=detail,
            ))
            print(f"  {cname:<12} {m:<11} out={rec['out']:3d} {1000.0/rec['ms']:5.2f} tok/s  k={rec['k']:.2f}  score={ok}/{tot} ({100.0*ok/tot:5.1f}%)  {detail[:90]}")
    write_csv(out_dir / "v12_quality512.csv", q_rows)

    # 4. 2K synth check
    print("\n=== 2K SYNTHETIC PREFILL CHECK ===")
    for m in ("base_k6", "v10_k6", "v12_det"):
        p = args.runs / "synth2k" / f"synth_2048__{m}-1.log"
        if not p.exists():
            continue
        rec = parse_log(p)
        print(f"  synth_2048   {m:<11} PF={rec['pf_s']:.2f}s (cold={rec['pf_cold_s']:.2f}s io_wait={rec['pf_iowait_s']:.2f}s) | Dec={1000.0/rec['ms']:.2f} tok/s ({rec['ms']:.1f} ms/t)")


if __name__ == "__main__":
    main()
