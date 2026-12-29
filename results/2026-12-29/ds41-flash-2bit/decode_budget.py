"""Recalculate V8d single-stream decode budgets from the board log (standard library only)."""
from pathlib import Path
import argparse
import re


def parse_runs(path):
    for section in re.split(r"(?m)^=== (?=V8d-)", path.read_text())[1:]:
        run = section.split(':', 1)[0]
        def capture(pattern):
            match = re.search(pattern, section, re.M)
            if not match:
                raise ValueError(f"Missing data for {run}: {pattern}")
            return match.groups()
        (k,) = capture(r"Ready in .*?top_k=(\d+)")
        (prompt, pf_ms) = capture(r"^  Prefill \((\d+) tok, .*?\): ([\d.]+) ms")
        out, steps, ms, hits, requests, gb = capture(
            r"^  Decode +\((\d+) tok, (\d+) steps\): ([\d.]+) ms/tok .*?\((\d+)/(\d+)\) \| SSD=([\d.]+) GB/tok")
        (parts,) = capture(r"^  Breakdown \(ms/tok\): (.*)$")
        times = {key: float(val) for key, val in re.findall(r"(\w+)=([\d.]+)", parts)}
        if int(out)-1 != int(steps) or int(requests) != int(steps)*40*int(k):
            raise ValueError(f"{run}: requires unbatched decode without speculation")
        if abs(sum(times.values()) - float(ms)) > 0.8:
            raise ValueError(f"{run}: inconsistent stage timings")
        yield run, k, prompt, int(out), float(pf_ms), float(ms), int(hits)/int(requests), float(gb), times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rate', type=float, default=5.0, help='target output tokens/s')
    p.add_argument('--bw', type=float, default=2.343, help='hypothetical sustained GB/s')
    p.add_argument('--other-ms', type=float, help='override time outside expert work and waits')
    p.add_argument('--hit', type=float, help='hypothetical cache hit percentage, e.g. 80')
    p.add_argument('--speedup', type=float, default=1.0, help='expert path speedup for --hit scenario')
    p.add_argument('--log', type=Path, default=Path(__file__).with_name('ds41_v8d_bench.log'))
    a = p.parse_args()
    if min(a.rate, a.bw) <= 0 or (a.other_ms is not None and a.other_ms < 0):
        p.error("rate and bandwidth must be positive, other-ms nonnegative")
    if (a.hit is not None and not 0 <= a.hit <= 100) or a.speedup <= 0:
        p.error("hit must be between 0 and 100, speedup positive")
    goal = 1000 / a.rate
    print(f'Target {goal:.1f} ms/tok, SSD {a.bw:g} GB/s. reqBW = GB/t at measured traffic × target rate (GB/s).')
    print('run     k   in/out    pf_s  wall_s   t/s    ms expert   wait  other   GB/t  reqBW | room_ms  minX hit_full hit_local')
    for name,k,n,out,pf,ms,hit,gb,t in parse_runs(a.log):
        expert = t['moe_hit'] + t['miss_comp']
        wait = t['io_wait'] + t['het_wait']
        other = ms - expert - wait
        room = goal - (other if a.other_ms is None else a.other_ms)
        # Approximate equal mean size for future hits/misses. Counts exclude Engram.
        full = gb / (1-hit)
        def hit_needed(window):
            return max(0, 1 - a.bw*window/1000/full)
        prefix = (f'{name:7} {k} {n:>4}/{out:<3} {pf/1000:6.2f} {(pf+ms*(out-1))/1000:7.2f} '
                  f'{1000/ms:5.2f} {ms:5.1f} {expert:6.1f} {wait:6.1f} {other:6.1f} {gb:6.2f} {gb*a.rate:6.2f} |')
        print(prefix, f'{room:7.1f} {expert/room:5.2f} {hit_needed(goal):8.1%} {hit_needed(room):9.1%}'
              if room > 0 else 'no time left for experts')
        if a.hit is not None:
            io = full * (1 - a.hit/100) * 1000/a.bw
            calc = expert/a.speedup
            base = goal - room
            print(f'  What-if: {a.hit:g}% hit, experts {a.speedup:g}x; I/O {io:.1f} ms, experts {calc:.1f} ms; '
                  f'ideal tok/s (local overlap) {1000/(base+max(io, calc)):.2f}, '
                  f'(full overlap) {1000/max(io, base+calc):.2f}')
    print('wall_s excludes startup. minX assumes zero exposed waits. hit_full uses the entire token, hit_local only room_ms.')
    print('These are separate optimistic constraints, not predictions. GB/t rounded to 0.01 in the source.')


if __name__ == '__main__':
    main()
