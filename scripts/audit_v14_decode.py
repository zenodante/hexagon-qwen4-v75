#!/usr/bin/env python3
"""Independent V14 decode, parity, suffix, B=2, and Latin-square acceptance auditor.
Python 3 standard library only. Read-only, uses no board.
Usage:
  python3 audit_v14_decode.py --accept-dir <runs/v14-accept> [--probes-dir <runs/v14-probes>] [--parity-dir <runs/v14-parity>]
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def _parse_kv_line(text: str, prefix: str) -> dict[str, float]:
    m = re.search(rf"^\s*{re.escape(prefix)}(.*)$", text, flags=re.MULTILINE)
    if not m:
        return {}
    return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(1))}


def parse_decode_log(path: Path, env: dict | None = None) -> dict:
    s = path.read_text(errors="replace")
    m = re.search(r"Decode +\(\d+ tok, (\d+) steps\): ([\d.]+) ms/tok .*?\((\d+)/(\d+)\)", s)
    if not m:
        raise ValueError(f"Missing Decode line in {path}")
    n, ms, hits, total = map(float, m.groups())
    d: dict = {}
    d.update(_parse_kv_line(s, "Breakdown (ms/tok):"))
    d.update(_parse_kv_line(s, "Het/Pref stats:"))
    d.update(_parse_kv_line(s, "Extra stats:"))
    full_dsps = [float(x) for x in re.findall(r"full[123]=[\d.]+/([\d.]+)", s)]
    startup_med = median(full_dsps) if full_dsps else -1.0
    m_tier = re.search(r"\[NPU-DIAG:TIER\].*?predicted_tier=(FAST|SLOW).*?skel_id=(0x[0-9a-fA-F]+)", s)
    m_pf = re.search(r"Prefill \(.+?\): ([\d.]+) ms", s)
    d.update(
        n=n,
        ms=ms,
        tok_s=1000.0 / ms,
        hit_pct=100.0 * hits / total if total else 0.0,
        miss=(total - hits) / n if n else 0.0,
        k=total / (n * 40.0) if n else 0.0,
        gb=d.get("ssd_bytes", 0.0) / 1e9 / n if n else 0.0,
        dh=d.get("dense", 0.0) + d.get("head", 0.0),
        dmhc=d.get("dense", 0.0) + d.get("mhc", 0.0),
        startup=startup_med,
        pred_slow=int(startup_med >= 11.5) if startup_med >= 0 else -1,
        obs_slow=int(d.get("dense", 0.0) + d.get("head", 0.0) >= 84.0),
        skel_id=m_tier.group(2) if m_tier else "unknown",
        pf_s=(float(m_pf.group(1)) / 1000.0) if m_pf else 0.0,
    )
    d["req_s"] = d["pf_s"] + n * ms / 1000.0
    d["rest"] = ms - d.get("moe_hit", 0.0) - d.get("miss_comp", 0.0) - d.get("io_wait", 0.0) - d.get("het_wait", 0.0)
    if env:
        d["pos"] = float(env.get("pos_in_rep", 0))
        d["nvme"] = float(env.get("nvme_c_before", 0))
        d["soc"] = float(env.get("soc_c_before", 0))
        d["wall"] = float(env.get("wall_s", 0))
        d["bg"] = env.get("top_bg_proc", "")
        d["rc"] = int(env.get("rc", 0))
    m_rm = re.search(
        r"\[V14-RM-WAIT\] checks=(\d+) \| rm0=([\d.]+)% rm1_gate_only=([\d.]+)% rm3_gu=([\d.]+)% rm7_all=([\d.]+)% \| wait_first=([\d.]+) wait_up=([\d.]+) wait_down=([\d.]+)",
        s,
    )
    if m_rm:
        d["rm_checks"] = float(m_rm.group(1))
        d["rm0_pct"] = float(m_rm.group(2))
        d["rm1_pct"] = float(m_rm.group(3))
        d["rm3_pct"] = float(m_rm.group(4))
        d["rm7_pct"] = float(m_rm.group(5))
        d["wait_first"] = float(m_rm.group(6))
        d["wait_up"] = float(m_rm.group(7))
        d["wait_down"] = float(m_rm.group(8))
    return d


def audit_parity(pdir: Path) -> int:
    print(f"=== V14 Parity Digest Audit ({pdir}) ===")
    logs = sorted(pdir.glob("*.log"))
    if not logs:
        print(f"[SKIP] No .log files in {pdir}")
        return 0
    ref_digests = None
    ref_name = None
    failures = 0
    for log in logs:
        lines = re.findall(r"\[PARITY-DIGEST\].*", log.read_text(errors="replace"))
        if not lines:
            print(f"  {log.stem:<28} [NO PARITY-DIGEST LINES]")
            continue
        if ref_digests is None:
            ref_digests = lines
            ref_name = log.stem
            print(f"  {log.stem:<28} [REF] {len(lines)} steps")
        else:
            ok = (lines == ref_digests)
            if not ok:
                failures += 1
            print(f"  {log.stem:<28} {'PASS (100% bit-exact)' if ok else 'FAIL (MISMATCH vs ' + ref_name + ')'} ({len(lines)} steps)")
    return failures


def audit_acceptance(acc: Path) -> None:
    csv_path = acc / "env_telemetry.csv"
    if not csv_path.is_file():
        print(f"[SKIP] No env_telemetry.csv in {acc}")
        return
    rows = defaultdict(dict)
    with csv_path.open() as fp:
        for env in csv.DictReader(fp):
            part = env["part"]
            cname = env["case"]
            mode = env["mode"]
            rep = int(env["rep"])
            log = acc / part / f"{cname}__{mode}-{rep}.log"
            if not log.is_file():
                continue
            rows[mode][(cname, rep)] = parse_decode_log(log, env)

    core_modes = [m for m in ("A", "B", "C", "D") if m in rows]
    print(f"=== V14 Acceptance Audit ({acc}) ===")
    print(f"{'Mode':<8} {'N':>3} {'PosAvg':>6} {'tok/s':>7} {'ms/tok':>7} {'At3':>5} {'WorstMs':>8} {'P95med':>7} {'d+h':>6} {'d+mhc':>6} {'io_w':>6} {'NVMe':>5}")
    print("-" * 92)
    for m in core_modes + [m for m in ("std_k6",) if m in rows]:
        rs = list(rows[m].values())
        avg_ms = mean(r["ms"] for r in rs)
        at3 = sum(1 for r in rs if r["ms"] <= 1000.0 / 3.0)
        print(
            f"{m:<8} {len(rs):>3} {mean(r['pos'] for r in rs):>6.3f} {1000.0/avg_ms:>7.4f} "
            f"{avg_ms:>7.2f} {at3:>2}/{len(rs):<2} {max(r['ms'] for r in rs):>8.2f} "
            f"{median(r.get('P95', 0.0) for r in rs):>7.1f} {mean(r['dh'] for r in rs):>6.2f} "
            f"{mean(r['dmhc'] for r in rs):>6.2f} {mean(r.get('io_wait', 0.0) for r in rs):>6.2f} "
            f"{mean(r['nvme'] for r in rs):>5.1f}"
        )

    all_rs = [r for m in core_modes for r in rows[m].values()]
    valid_tier = [r for r in all_rs if r["pred_slow"] >= 0]
    if valid_tier:
        hits = sum(1 for r in valid_tier if r["pred_slow"] == r["obs_slow"])
        print(f"\n[TIER-PREDICT] startup DSP full_med>=11.5ms vs d+h>=84ms: {hits}/{len(valid_tier)} ({100.0*hits/len(valid_tier):.1f}%)")
    for m in core_modes:
        rs = list(rows[m].values())
        tasks = sorted({t for t, _ in rows[m].keys()})
        t_avgs = {t: mean(rows[m][(t, rep)]["ms"] for (tt, rep) in rows[m] if tt == t) for t in tasks}
        worst_t = max(t_avgs, key=t_avgs.get)
        fast_rs = [r for r in rs if r["obs_slow"] == 0]
        slow_rs = [r for r in rs if r["obs_slow"] == 1]
        bg_flagged = [k for k, r in rows[m].items() if r.get("bg")]
        fast_s = f"FAST({len(fast_rs)})={mean(r['ms'] for r in fast_rs):.2f}ms" if fast_rs else "FAST(0)"
        slow_s = f" | SLOW({len(slow_rs)})={mean(r['ms'] for r in slow_rs):.2f}ms" if slow_rs else ""
        bg_s = f" | bg_flagged={bg_flagged}" if bg_flagged else ""
        print(
            f"  Mode {m}: worst_task={worst_t}({1000.0/t_avgs[worst_t]:.3f} t/s, {t_avgs[worst_t]:.2f}ms) | {fast_s}{slow_s}{bg_s}"
        )

    if "A" in rows:
        print("\n=== Paired Diffs vs Baseline A (ms/tok, negative = faster) ===")
        for m in core_modes:
            if m == "A":
                continue
            shared = sorted(set(rows["A"]).intersection(rows[m]))
            if not shared:
                continue
            diffs = [rows[m][k]["ms"] - rows["A"][k]["ms"] for k in shared]
            faster = sum(1 for x in diffs if x < 0)
            dmhc = mean(rows[m][k]["dmhc"] - rows["A"][k]["dmhc"] for k in shared)
            dio = mean(rows[m][k].get("io_wait", 0.0) - rows["A"][k].get("io_wait", 0.0) for k in shared)
            dmh = mean(rows[m][k].get("moe_hit", 0.0) - rows["A"][k].get("moe_hit", 0.0) for k in shared)
            deng = mean(rows[m][k].get("engram", 0.0) - rows["A"][k].get("engram", 0.0) for k in shared)
            print(
                f"  {m} - A (n={len(shared)}, faster={faster}/{len(shared)}): "
                f"total={mean(diffs):+.2f}ms | dense+mhc={dmhc:+.2f} | moe_hit={dmh:+.2f} | io_wait={dio:+.2f} | engram={deng:+.2f}"
            )


def audit_probes(pdir: Path) -> None:
    print(f"\n=== V14 Probes Summary ({pdir}) ===")
    sdir = pdir / "sched"
    if sdir.is_dir():
        print("-- Decode Schedule Probes --")
        for log in sorted(sdir.glob("*.log")):
            try:
                d = parse_decode_log(log)
                rm_s = f" rm1={d['rm1_pct']:.1f}% wf={d['wait_first']:.1f} wu={d['wait_up']:.1f} wd={d['wait_down']:.1f}" if "rm1_pct" in d else ""
                print(
                    f"  {log.stem:<24} {d['tok_s']:6.3f} t/s ({d['ms']:6.2f}ms) tier={'S' if d['obs_slow'] else 'F'}"
                    f" dh={d['dh']:5.1f} d+mhc={d['dmhc']:5.1f} mh={d.get('moe_hit',0):5.1f} io={d.get('io_wait',0):5.1f} eng={d.get('engram',0):4.1f}{rm_s}"
                )
            except Exception as exc:
                print(f"  {log.stem:<24} [PARSE ERR: {exc}]")
    b2dir = pdir / "b2"
    if b2dir.is_dir():
        print("-- Fast Dynamic-k B=2 Ideal Verifier --")
        for log in sorted(b2dir.glob("*_b2_replay.log")):
            s = log.read_text(errors="replace")
            for tag in ("REPLAY-VERIFY", "B2-IDEAL-VERIFIER"):
                for line in re.findall(rf"\[{tag}\].*", s):
                    print(f"  {log.stem}: {line}")
    sufdir = pdir / "suffix"
    if sufdir.is_dir():
        print("-- Suffix LRFU 3-Way Continuity --")
        for log in sorted(sufdir.glob("lrfu_*.log")):
            s = log.read_text(errors="replace")
            for line in re.findall(r"\[SUFFIX-CONT:suffix\].*", s):
                print(f"  {log.stem}: {line}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-dir", type=Path, help="Path to runs/v14-accept")
    ap.add_argument("--probes-dir", type=Path, help="Path to runs/v14-probes")
    ap.add_argument("--parity-dir", type=Path, help="Path to runs/v14-parity")
    args = ap.parse_args()
    rc = 0
    if args.parity_dir:
        rc |= audit_parity(args.parity_dir)
    if args.accept_dir:
        audit_acceptance(args.accept_dir)
    if args.probes_dir:
        audit_probes(args.probes_dir)
    if not args.accept_dir and not args.probes_dir and not args.parity_dir:
        ap.print_help()
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
