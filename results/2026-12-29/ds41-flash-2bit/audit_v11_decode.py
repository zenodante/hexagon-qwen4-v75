"""Audit the 54 Sec7 raw logs and print paired V11 latency budgets. Python stdlib."""
from pathlib import Path
from statistics import mean
import argparse
import csv
import re

HERE = Path(__file__).resolve().parent
CORE = ('en_qa', 'zh_qa', 'num_summary', 'code_gen')
MODES = ('base_k6', 'v10_k6', 'v11_dyn070')


def parse(path):
    s = path.read_text()
    def match(rx):
        found = re.search(rx, s, re.M)
        if not found:
            raise ValueError(f'{path} lacks {rx}')
        return found.groups()
    def fields(rx):
        return {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', match(rx)[0])}
    p = fields(r'^\[PREFILL-MACRO\] (.*)$')
    t = fields(r'^  Breakdown \(ms/tok\): (.*)$')
    prompt, pf, pf_gb = match(r'^  Prefill \((\d+) tok,.*?\): ([\d.]+) ms .*?SSD=([\d.]+) GB')
    out, steps, ms, hits, lookups, gb = match(
        r'^  Decode +\((\d+) tok, (\d+) steps\): ([\d.]+) ms/tok .*?\((\d+)/(\d+)\) \| SSD=([\d.]+) GB/tok')
    out, steps, ms = int(out), int(steps), float(ms)
    if steps != out - 1 or abs(sum(t.values()) - ms) > 0.9:
        raise ValueError(f'Unexpected decode accounting in {path}')
    exact = re.search(r'\bssd_bytes=(\d+)', s)
    read = int(exact[1])/1e9/steps if exact else float(gb)
    experts = t['moe_hit'] + t['miss_comp']
    rest = ms - experts - t['io_wait'] - t['het_wait']
    body = match(r'^\[PREFILL-MACRO\].*\n([\s\S]*?)\n\n=== \[TELEMETRY\]')[0].strip()
    return dict(prompt=int(prompt), out=out, steps=steps, pf_s=float(pf)/1000,
                pf_cold_s=p['cold']/1000, pf_iowait_s=p['io_wait']/1000, pf_gb=float(pf_gb),
                ms=ms, experts_ms=experts, io_ms=t['io_wait'], het_ms=t['het_wait'],
                rest_ms=rest, gb=read, miss=(int(lookups)-int(hits))/steps,
                k=int(lookups)/(40*steps), request_s=(float(pf)+ms*steps)/1000, body=body)


def summarize(group, case, mode):
    base = [a for a,b in group]
    test = [b for a,b in group]
    def avg(key):
        return mean(r[key] for r in test)
    return dict(case=case, mode=mode, pairs=len(test),
                **{k:avg(k) for k in test[0] if k not in ('body','prompt','out','steps')},
                tok_s=1000/avg('ms'), no_wait_tok_s=1000/(avg('experts_ms')+avg('rest_ms')),
                pf_delta_s=avg('pf_s')-mean(x['pf_s'] for x in base),
                request_delta_s=avg('request_s')-mean(x['request_s'] for x in base),
                pf_wins=sum(b['pf_s']<a['pf_s'] for a,b in group),
                request_wins=sum(b['request_s']<a['request_s'] for a,b in group),
                text_matches=sum(b['body']==a['body'] for a,b in group))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runs', type=Path, default=HERE/'runs'/'sec7-accept')
    cli.add_argument('--csv', type=Path)
    args = cli.parse_args()
    records = {}
    with (args.runs/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            c, m, r = row['case'], row['mode'], row['rep']
            item = parse(args.runs/('rep'+r)/f'{c}__{m}-{r}.log')
            if abs(float(row['decode_ms']) - item['ms']*item['steps']) > 0.1:
                raise ValueError(f'CSV/log mismatch {c} {m} {r}')
            if (c,m,r) in records:
                raise ValueError('Duplicate run')
            records[c,m,r] = item
    result = []
    for case in ('core', *CORE, 'summary', 'synth'):
        for mode in MODES:
            group = [(records[c,MODES[0],r],records[c,mode,r])
                     for c in (CORE if case=='core' else [case]) for r in ('1','2','3')]
            if any((a['prompt'],a['steps']) != (b['prompt'],b['steps']) for a,b in group):
                raise ValueError('Unpaired lengths')
            if len({x['steps'] for _,x in group}) != 1:
                raise ValueError('Unequal number of timed steps')
            row = summarize(group, case, mode)
            result.append(row)
            print(f"{case:12} {mode:11} {row['tok_s']:.3f} tok/s  PF {row['pf_s']:.2f}s  "
                  f"PF + decode {row['request_s']:.2f}s  delta {row['request_delta_s']:+.2f}s")
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=result[0].keys())
            writer.writeheader()
            for row in result:
                writer.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})


if __name__ == '__main__':
    main()
