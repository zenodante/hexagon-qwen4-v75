#!/usr/bin/env python3
"""
V9.1 Offline Cache Replay & Slot-Allocation Evaluator for DeepSeek-V4.1-Flash-1214 (VENTUNO Q).

Reads V9.0 binary trace files (cache_start.bin, routes.bin, io.bin, tokens.bin) and compares:
  1. anchor_lru_fixed26       : Exact bit-for-bit replica of engine exp_cache_find/pick_victim
                                (reconciled to 0 error against engine telemetry & routes.bin).
  2. belady_fixed26_nobypass  : Fixed 26 slots/layer Belady farthest-next-use without bypass.
  3. belady_fixed26_bypass    : Fixed 26 slots/layer Belady farthest-next-use WITH bypass.
  4. var_oracle_alru          : Oracle per-layer variable slots (same arena_bytes) + Anchor+LRU.
  5. var_oracle_belady_bypass : Oracle per-layer variable slots (same arena_bytes) + Belady+Bypass.
  6. var_causal_prefill_alru  : Causal prefill-only variable slots (cache_start hits only) + Anchor+LRU.
  7. var_causal_w{16,32,64}_alru : Causal online-window variable slots (past W tokens only) + Anchor+LRU.

Also includes --self-test covering synthetic edge cases:
  all-hit, all-cold, same-layer repeat, concurrent reservation, insufficient capacity, bypass read.
"""

import argparse
import csv
import math
import os
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

N_LAYERS = 40
HDR_FMT = "<8sIIIIIIQQ16s"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 64
CACHE_SLOT_FMT = "<HHiI3IQ"
CACHE_SLOT_SIZE = struct.calcsize(CACHE_SLOT_FMT)  # 32
ROUTE_FMT = "<IiHH3BB8i8f24I8B8B"
ROUTE_SIZE = struct.calcsize(ROUTE_FMT)  # 192
IO_FMT = "<IIiHHiBBHIidd"
IO_SIZE = struct.calcsize(IO_FMT)  # 48
TOKENS_META_FMT = "<IIIiiIddQQQQQQQQ"
TOKENS_META_SIZE = struct.calcsize(TOKENS_META_FMT)  # 104
STEP_FMT = "<IiIId4i"
STEP_SIZE = struct.calcsize(STEP_FMT)  # 40
CACHE_META_FMT = "<QQII120Q120Q120I"
CACHE_META_SIZE = struct.calcsize(CACHE_META_FMT)  # 2424

SSD_BW_GBS = 2.343
BUDGET_5TPS_GB = 0.469
BUDGET_3TPS_GB = 0.781
INF_STEP = 10**12


@dataclass
class TraceHeader:
    magic: bytes
    version: int
    endian: int
    n_layers: int
    top_k: int
    record_size: int
    count: int
    overflow: int
    model_id: str


@dataclass
class SlotState:
    exp_id: int
    hits: int
    last_use: int


@dataclass
class CacheStart:
    global_tick: int
    arena_bytes: int
    slots_per_layer: int
    n_layers: int
    slice_cap: List[Tuple[int, int, int]]
    exp_stride: List[Tuple[int, int, int]]
    exp_qtype: List[Tuple[int, int, int]]
    slot_bytes: List[int]
    slots: List[List[SlotState]]  # [layer][slot_idx]


@dataclass
class RouteRec:
    step: int
    pos: int
    layer: int
    k_act: int
    qtype: Tuple[int, int, int]
    eids: Tuple[int, ...]
    weights: Tuple[float, ...]
    al_bytes: Tuple[int, ...]  # sum of 3 aligned slices per expert
    is_hit: Tuple[int, ...]
    from_pref: Tuple[int, ...]


@dataclass
class IoRec:
    req_id: int
    step: int
    pos: int
    layer: int
    slice_idx: int
    eid: int
    is_prefetch: int
    status: int
    req_bytes: int
    ret_bytes: int
    submit_us: float
    complete_us: float


@dataclass
class TokensMeta:
    n_prompt: int
    n_emitted: int
    n_steps: int
    first_tok: int
    eos_id: int
    hit_eos: int
    prefill_ms: float
    decode_ms: float
    decode_lookups: int
    decode_hits: int
    decode_ssd_bytes: int
    io_demand_bytes: int
    io_pref_issued_bytes: int
    io_pref_used_bytes: int
    io_pref_wasted_bytes: int
    io_short_reads: int


@dataclass
class SimResult:
    name: str
    lookups: int
    hits: int
    misses: int
    ssd_bytes: int
    bypass_reads: int
    layer_lookups: List[int]
    layer_hits: List[int]
    layer_ssd_bytes: List[int]
    layer_slots: List[int]
    used_arena_bytes: int
    temp_buf_bytes: int
    n_dec_toks: int


def read_header(f, expected_magic: bytes, expected_rec_size: int) -> TraceHeader:
    raw = f.read(HDR_SIZE)
    if len(raw) != HDR_SIZE:
        raise ValueError(f"Truncated header for {expected_magic!r}")
    magic, ver, endian, n_layers, top_k, rec_sz, _res, cnt, ovf, mid = struct.unpack(HDR_FMT, raw)
    if magic != expected_magic:
        raise ValueError(f"Bad magic: got {magic!r}, expected {expected_magic!r}")
    if ver != 1:
        raise ValueError(f"Unsupported trace version: {ver}")
    if endian != 0x01020304:
        raise ValueError(f"Bad endian marker: {endian:#x}")
    if rec_sz != expected_rec_size:
        raise ValueError(f"Record size mismatch for {magic!r}: got {rec_sz}, expected {expected_rec_size}")
    if ovf != 0:
        raise ValueError(f"Trace overflow detected in {magic!r}: overflow={ovf}")
    return TraceHeader(
        magic=magic, version=ver, endian=endian, n_layers=n_layers,
        top_k=top_k, record_size=rec_sz, count=cnt, overflow=ovf,
        model_id=mid.split(b"\x00", 1)[0].decode("ascii", errors="replace"),
    )


def load_cache_start(path: str) -> Tuple[TraceHeader, CacheStart]:
    with open(path, "rb") as f:
        hdr = read_header(f, b"DS41CS01", CACHE_SLOT_SIZE)
        mraw = f.read(CACHE_META_SIZE)
        if len(mraw) != CACHE_META_SIZE:
            raise ValueError("Truncated cache_meta")
        vals = struct.unpack(CACHE_META_FMT, mraw)
        global_tick, arena_bytes, slots_per_layer, n_layers = vals[0:4]
        sc_flat = vals[4 : 4 + 120]
        es_flat = vals[4 + 120 : 4 + 240]
        qt_flat = vals[4 + 240 : 4 + 360]
        slice_cap = [(sc_flat[3 * l], sc_flat[3 * l + 1], sc_flat[3 * l + 2]) for l in range(n_layers)]
        exp_stride = [(es_flat[3 * l], es_flat[3 * l + 1], es_flat[3 * l + 2]) for l in range(n_layers)]
        exp_qtype = [(qt_flat[3 * l], qt_flat[3 * l + 1], qt_flat[3 * l + 2]) for l in range(n_layers)]
        slot_bytes = [sum(slice_cap[l]) for l in range(n_layers)]
        slots: List[List[SlotState]] = [[SlotState(-1, 0, 0) for _ in range(slots_per_layer)] for _ in range(n_layers)]
        for _ in range(hdr.count):
            sraw = f.read(CACHE_SLOT_SIZE)
            layer, slot, exp_id, hits, _l0, _l1, _l2, last_use = struct.unpack(CACHE_SLOT_FMT, sraw)
            slots[layer][slot] = SlotState(exp_id=exp_id, hits=hits, last_use=last_use)
    return hdr, CacheStart(
        global_tick=global_tick, arena_bytes=arena_bytes,
        slots_per_layer=slots_per_layer, n_layers=n_layers,
        slice_cap=slice_cap, exp_stride=exp_stride, exp_qtype=exp_qtype,
        slot_bytes=slot_bytes, slots=slots,
    )


def load_routes(path: str) -> Tuple[TraceHeader, List[RouteRec]]:
    recs: List[RouteRec] = []
    with open(path, "rb") as f:
        hdr = read_header(f, b"DS41RT01", ROUTE_SIZE)
        for _ in range(hdr.count):
            raw = f.read(ROUTE_SIZE)
            u = struct.unpack(ROUTE_FMT, raw)
            step, pos, layer, k_act = u[0], u[1], u[2], u[3]
            qtype = (u[4], u[5], u[6])
            eids = tuple(u[8 : 8 + k_act])
            weights = tuple(u[16 : 16 + k_act])
            al_flat = u[24:48]
            al_bytes = tuple(al_flat[3 * k] + al_flat[3 * k + 1] + al_flat[3 * k + 2] for k in range(k_act))
            is_hit = tuple(u[48 : 48 + k_act])
            from_pref = tuple(u[56 : 56 + k_act])
            recs.append(RouteRec(
                step=step, pos=pos, layer=layer, k_act=k_act, qtype=qtype,
                eids=eids, weights=weights, al_bytes=al_bytes,
                is_hit=is_hit, from_pref=from_pref,
            ))
    return hdr, recs


def load_io(path: str) -> Tuple[TraceHeader, List[IoRec]]:
    recs: List[IoRec] = []
    with open(path, "rb") as f:
        hdr = read_header(f, b"DS41IO01", IO_SIZE)
        for _ in range(hdr.count):
            raw = f.read(IO_SIZE)
            req_id, step, pos, layer, slice_idx, eid, is_pref, status, _pad, req_b, ret_b, sub_us, cmp_us = struct.unpack(IO_FMT, raw)
            recs.append(IoRec(req_id, step, pos, layer, slice_idx, eid, is_pref, status, req_b, ret_b, sub_us, cmp_us))
    return hdr, recs


def load_tokens(path: str) -> Tuple[TraceHeader, TokensMeta]:
    with open(path, "rb") as f:
        hdr = read_header(f, b"DS41TK01", STEP_SIZE)
        mraw = f.read(TOKENS_META_SIZE)
        vals = struct.unpack(TOKENS_META_FMT, mraw)
        meta = TokensMeta(*vals)
    return hdr, meta


# ---------------------------------------------------------------------------
# Cache Simulators
# ---------------------------------------------------------------------------

def _init_layer_slots_from_start(
    start_slots: List[SlotState], target_n: int
) -> List[SlotState]:
    """Build initial slot array of size target_n from post-prefill snapshot without future info."""
    if target_n == len(start_slots):
        return [SlotState(s.exp_id, s.hits, s.last_use) for s in start_slots]
    if target_n == 0:
        return []
    if target_n > len(start_slots):
        out = [SlotState(s.exp_id, s.hits, s.last_use) for s in start_slots]
        out.extend(SlotState(-1, 0, 0) for _ in range(target_n - len(start_slots)))
        return out
    # target_n < len(start_slots): keep hottest experts from prefill (hits desc, last_use desc)
    valid = [s for s in start_slots if s.exp_id >= 0]
    valid.sort(key=lambda s: (s.hits, s.last_use), reverse=True)
    kept = [SlotState(s.exp_id, s.hits, s.last_use) for s in valid[:target_n]]
    while len(kept) < target_n:
        kept.append(SlotState(-1, 0, 0))
    return kept


def simulate_anchor_lru_layer(
    layer_routes: Sequence[RouteRec],
    init_slots: List[SlotState],
    init_tick: int,
    exact_engine_tiebreak: bool = True,
) -> Tuple[int, int, int, int, List[SlotState], int]:
    """
    Exact replica of ds41_ventuno.c exp_cache_find + exp_cache_pick_victim + run_moe_layer.
    Supports slots < k_act safely via bypass read (never evicting active/reserved slots).
    Returns (lookups, hits, ssd_bytes, bypass_reads, final_slots, final_tick).
    """
    slots = [SlotState(s.exp_id, s.hits, s.last_use) for s in init_slots]
    S = len(slots)
    tick = init_tick
    lookups = 0
    hits = 0
    ssd_bytes = 0
    bypass_reads = 0

    for rr in layer_routes:
        active_ids = rr.eids
        active_set = set(active_ids)
        pending_commits: List[Tuple[int, int]] = []  # (slot_idx, eid)

        for k in range(rr.k_act):
            eid = rr.eids[k]
            lookups += 1
            # exp_cache_find
            found = -1
            for i in range(S):
                if slots[i].exp_id == eid:
                    tick += 1
                    slots[i].last_use = tick
                    slots[i].hits += 1
                    found = i
                    break
            if found >= 0:
                hits += 1
                continue

            # Miss -> must read aligned bytes from SSD
            ssd_bytes += rr.al_bytes[k]

            if S == 0:
                bypass_reads += 1
                continue

            # exp_cache_pick_victim (never evict exp_id == -2 reserved, or active_ids!)
            vic = -1
            for i in range(S):
                if slots[i].exp_id == -1:
                    vic = i
                    break
            if vic < 0:
                anchor = 0
                max_hits = 0
                for i in range(S):
                    if slots[i].exp_id >= 0 and slots[i].hits > max_hits:
                        max_hits = slots[i].hits
                        anchor = i
                best = -1
                oldest = (1 << 64) - 1
                for i in range(S):
                    if i == anchor or slots[i].exp_id < 0:
                        continue
                    if slots[i].exp_id in active_set:
                        continue
                    if slots[i].last_use < oldest:
                        oldest = slots[i].last_use
                        best = i
                if best < 0:
                    for i in range(S):
                        if slots[i].exp_id < 0:
                            continue
                        if slots[i].exp_id in active_set:
                            continue
                        best = i
                        break
                if best < 0:
                    if exact_engine_tiebreak and S >= rr.k_act:
                        best = 0
                    else:
                        # Insufficient capacity (< active experts): safe bypass!
                        bypass_reads += 1
                        continue
                vic = best

            tick += 1
            slots[vic].exp_id = -2  # reserved / in-flight
            slots[vic].hits = 1
            slots[vic].last_use = tick
            pending_commits.append((vic, eid))

        # End of layer: commit reserved miss slots (sl->exp_id = mj->eid)
        for vic, eid in pending_commits:
            slots[vic].exp_id = eid

    return lookups, hits, ssd_bytes, bypass_reads, slots, tick


def simulate_anchor_lru_full(
    cache_start: CacheStart,
    routes: Sequence[RouteRec],
    layer_slots: Sequence[int],
    name: str,
    check_reconcile: bool = False,
) -> SimResult:
    """Global-tick exact Anchor+LRU replay across all 40 layers in chronological order."""
    n_layers = cache_start.n_layers
    slots_all = [
        _init_layer_slots_from_start(cache_start.slots[l], layer_slots[l])
        for l in range(n_layers)
    ]
    tick = cache_start.global_tick
    layer_lookups = [0] * n_layers
    layer_hits = [0] * n_layers
    layer_ssd = [0] * n_layers
    bypass_reads = 0
    mismatches = 0

    for rr in routes:
        l = rr.layer
        slots = slots_all[l]
        S = len(slots)
        active_set = set(rr.eids)
        pending_commits: List[Tuple[int, int]] = []

        for k in range(rr.k_act):
            eid = rr.eids[k]
            layer_lookups[l] += 1
            found = -1
            for i in range(S):
                if slots[i].exp_id == eid:
                    tick += 1
                    slots[i].last_use = tick
                    slots[i].hits += 1
                    found = i
                    break
            sim_hit = 1 if found >= 0 else 0
            if check_reconcile and sim_hit != rr.is_hit[k]:
                mismatches += 1
                if mismatches <= 5:
                    print(
                        f"[RECONCILE-ERR] step={rr.step} pos={rr.pos} L{l} k={k} eid={eid}: "
                        f"sim_hit={sim_hit} vs trace_hit={rr.is_hit[k]}",
                        file=sys.stderr,
                    )
            if sim_hit:
                layer_hits[l] += 1
                continue

            layer_ssd[l] += rr.al_bytes[k]
            if S == 0:
                bypass_reads += 1
                continue

            vic = -1
            for i in range(S):
                if slots[i].exp_id == -1:
                    vic = i
                    break
            if vic < 0:
                anchor = 0
                max_hits = 0
                for i in range(S):
                    if slots[i].exp_id >= 0 and slots[i].hits > max_hits:
                        max_hits = slots[i].hits
                        anchor = i
                best = -1
                oldest = (1 << 64) - 1
                for i in range(S):
                    if i == anchor or slots[i].exp_id < 0:
                        continue
                    if slots[i].exp_id in active_set:
                        continue
                    if slots[i].last_use < oldest:
                        oldest = slots[i].last_use
                        best = i
                if best < 0:
                    for i in range(S):
                        if slots[i].exp_id < 0:
                            continue
                        if slots[i].exp_id in active_set:
                            continue
                        best = i
                        break
                if best < 0:
                    bypass_reads += 1
                    continue
                vic = best

            tick += 1
            slots[vic].exp_id = -2
            slots[vic].hits = 1
            slots[vic].last_use = tick
            pending_commits.append((vic, eid))

        for vic, eid in pending_commits:
            slots[vic].exp_id = eid

    if check_reconcile and mismatches > 0:
        raise RuntimeError(f"Anchor+LRU reconciliation failed with {mismatches} per-lookup mismatches!")

    max_k = max((rr.k_act for rr in routes), default=6)
    temp_buf_bytes = compute_temp_buf_bytes(cache_start, layer_slots, max_k)
    used_arena = sum(layer_slots[l] * cache_start.slot_bytes[l] for l in range(n_layers))
    n_steps = len(set(rr.step for rr in routes))
    return SimResult(
        name=name,
        lookups=sum(layer_lookups),
        hits=sum(layer_hits),
        misses=sum(layer_lookups) - sum(layer_hits),
        ssd_bytes=sum(layer_ssd),
        bypass_reads=bypass_reads,
        layer_lookups=layer_lookups,
        layer_hits=layer_hits,
        layer_ssd_bytes=layer_ssd,
        layer_slots=list(layer_slots),
        used_arena_bytes=used_arena,
        temp_buf_bytes=temp_buf_bytes,
        n_dec_toks=n_steps,
    )


def precompute_next_use(layer_routes: Sequence[RouteRec]) -> List[Dict[int, int]]:
    """For each step t in layer_routes, returns map eid -> next step index > t (or INF_STEP)."""
    n = len(layer_routes)
    next_use: List[Dict[int, int]] = [{} for _ in range(n)]
    last_seen: Dict[int, int] = {}
    for t in range(n - 1, -1, -1):
        rr = layer_routes[t]
        d = {}
        for eid in rr.eids:
            d[eid] = last_seen.get(eid, INF_STEP)
        # Also record next_use for any previously seen expert via direct lookup table
        next_use[t] = dict(last_seen)
        for eid in rr.eids:
            last_seen[eid] = t
    return next_use


def simulate_belady_layer(
    layer_routes: Sequence[RouteRec],
    init_slots: List[SlotState],
    allow_bypass: bool = True,
    next_use_after: Optional[List[Dict[int, int]]] = None,
) -> Tuple[int, int, int, int]:
    """
    Belady farthest-next-use optimal replacement for a single layer.
    Protects ALL active experts of the current (step, layer) simultaneously!
    When allow_bypass=True, a cold expert whose next use is >= farthest evictable resident is read
    without evicting the resident (bypass read).
    Also automatically bypasses if S < number of active experts (no evictable non-active slot).
    """
    S = len(init_slots)
    cache = {s.exp_id for s in init_slots if s.exp_id >= 0}
    if len(cache) > S:
        # Shouldn't happen if init_slots already sized to S, but guard anyway
        cache = set(list(cache)[:S])

    if next_use_after is None:
        next_use_after = precompute_next_use(layer_routes)

    lookups = 0
    hits = 0
    ssd_bytes = 0
    bypass_reads = 0

    for t, rr in enumerate(layer_routes):
        nxt = next_use_after[t]
        active_unique: List[int] = []
        active_set = set()
        misses_idx: List[int] = []

        for k in range(rr.k_act):
            eid = rr.eids[k]
            lookups += 1
            if eid in cache:
                hits += 1
            else:
                ssd_bytes += rr.al_bytes[k]
                if eid not in active_set:
                    misses_idx.append(k)
            if eid not in active_set:
                active_set.add(eid)
                active_unique.append(eid)

        if S == 0 or not misses_idx:
            if S == 0:
                bypass_reads += len(misses_idx)
            continue

        # Sort misses by earliest next use so best misses get admitted first!
        misses_sorted = sorted(misses_idx, key=lambda k: nxt.get(rr.eids[k], INF_STEP))
        # Protected set: resident experts that are active in this layer (cannot be evicted during this layer)
        protected = active_set & cache

        for k in misses_sorted:
            eid = rr.eids[k]
            if eid in cache:
                continue
            eid_next = nxt.get(eid, INF_STEP)
            if len(cache) < S:
                if allow_bypass and eid_next >= INF_STEP:
                    # Optional: never used again, bypass (free slot stays clean)
                    bypass_reads += 1
                else:
                    cache.add(eid)
                    protected.add(eid)
                continue

            # Find evictable resident (not protected in this layer) with farthest next use
            evictable = cache - protected
            if not evictable:
                # Insufficient capacity (S < active experts): must bypass!
                bypass_reads += 1
                continue
            victim = max(evictable, key=lambda x: (nxt.get(x, INF_STEP), x))
            vic_next = nxt.get(victim, INF_STEP)
            if allow_bypass and eid_next >= vic_next:
                bypass_reads += 1
            else:
                cache.remove(victim)
                cache.add(eid)
                protected.add(eid)

    return lookups, hits, ssd_bytes, bypass_reads


def simulate_belady_full(
    cache_start: CacheStart,
    by_layer: List[List[RouteRec]],
    layer_slots: Sequence[int],
    allow_bypass: bool,
    name: str,
    next_use_by_layer: Optional[List[List[Dict[int, int]]]] = None,
) -> SimResult:
    n_layers = cache_start.n_layers
    layer_lookups = [0] * n_layers
    layer_hits = [0] * n_layers
    layer_ssd = [0] * n_layers
    bypass_reads = 0
    max_k = 0
    steps = set()

    for l in range(n_layers):
        lroutes = by_layer[l]
        for rr in lroutes:
            if rr.k_act > max_k:
                max_k = rr.k_act
            steps.add(rr.step)
        init_s = _init_layer_slots_from_start(cache_start.slots[l], layer_slots[l])
        nu = next_use_by_layer[l] if next_use_by_layer is not None else None
        lk, ht, sb, bp = simulate_belady_layer(lroutes, init_s, allow_bypass=allow_bypass, next_use_after=nu)
        layer_lookups[l] = lk
        layer_hits[l] = ht
        layer_ssd[l] = sb
        bypass_reads += bp

    temp_buf_bytes = compute_temp_buf_bytes(cache_start, layer_slots, max_k or 6)
    used_arena = sum(layer_slots[l] * cache_start.slot_bytes[l] for l in range(n_layers))
    return SimResult(
        name=name,
        lookups=sum(layer_lookups),
        hits=sum(layer_hits),
        misses=sum(layer_lookups) - sum(layer_hits),
        ssd_bytes=sum(layer_ssd),
        bypass_reads=bypass_reads,
        layer_lookups=layer_lookups,
        layer_hits=layer_hits,
        layer_ssd_bytes=layer_ssd,
        layer_slots=list(layer_slots),
        used_arena_bytes=used_arena,
        temp_buf_bytes=temp_buf_bytes,
        n_dec_toks=len(steps),
    )


def simulate_lrfu_ghost_full(
    cache_start: CacheStart,
    by_layer: List[List[RouteRec]],
    layer_slots: Sequence[int],
    decay: float,
    init_max: float,
    rec_w: float,
    allow_bypass: bool,
    name: str,
) -> SimResult:
    """
    Strictly causal fixed-slot Ghost-LRFU eviction (+ optional bypass admission):
      - Keeps 384-entry decayed frequency + last_seen per layer (~120 KiB total metadata).
      - Initialized strictly from cache_start.bin prefill hits (normalized to init_max).
      - Score(e) = freq[e] + rec_w / (step - last_seen[e] + 1).
      - Evicts lowest-score non-active slot; if allow_bypass, skips eviction when score(eid) < score(vic).
    """
    n_layers = cache_start.n_layers
    layer_lookups = [0] * n_layers
    layer_hits = [0] * n_layers
    layer_ssd = [0] * n_layers
    bypass_reads = 0
    max_k = 0
    n_steps = len(by_layer[0]) if by_layer else 0

    for l in range(n_layers):
        S = layer_slots[l]
        slots = _init_layer_slots_from_start(cache_start.slots[l], S)
        freq = [0.0] * 384
        last_seen = [-1000] * 384
        max_h = max((s.hits for s in slots if s.exp_id >= 0), default=1)
        for s in slots:
            if s.exp_id >= 0:
                freq[s.exp_id] = (float(s.hits) / max(1.0, float(max_h))) * init_max
                last_seen[s.exp_id] = -1
        tick = cache_start.global_tick

        for step, rr in enumerate(by_layer[l]):
            if rr.k_act > max_k:
                max_k = rr.k_act
            for e in range(384):
                freq[e] *= decay
            active_set = set(rr.eids)
            pending: List[Tuple[int, int]] = []
            for k in range(rr.k_act):
                eid = rr.eids[k]
                layer_lookups[l] += 1
                freq[eid] += 1.0
                last_seen[eid] = step
                found = -1
                for i in range(S):
                    if slots[i].exp_id == eid:
                        tick += 1
                        slots[i].last_use = tick
                        slots[i].hits += 1
                        found = i
                        break
                if found >= 0:
                    layer_hits[l] += 1
                    continue
                layer_ssd[l] += rr.al_bytes[k]
                vic = -1
                for i in range(S):
                    if slots[i].exp_id == -1:
                        vic = i
                        break
                if vic < 0:
                    ev = [i for i in range(S) if slots[i].exp_id >= 0 and slots[i].exp_id not in active_set]
                    if not ev:
                        bypass_reads += 1
                        continue
                    def sc(e: int) -> float:
                        return freq[e] + rec_w / float(step - last_seen[e] + 1)
                    vic = min(ev, key=lambda i: (sc(slots[i].exp_id), slots[i].last_use))
                    if allow_bypass and sc(eid) < sc(slots[vic].exp_id):
                        bypass_reads += 1
                        continue
                tick += 1
                slots[vic].exp_id = -2
                slots[vic].hits = 1
                slots[vic].last_use = tick
                pending.append((vic, eid))
            for vic, eid in pending:
                slots[vic].exp_id = eid

    temp_buf_bytes = (max_k or 6) * max(cache_start.slot_bytes) if allow_bypass else compute_temp_buf_bytes(cache_start, layer_slots, max_k or 6)
    used_arena = sum(layer_slots[l] * cache_start.slot_bytes[l] for l in range(n_layers))
    return SimResult(
        name=name,
        lookups=sum(layer_lookups),
        hits=sum(layer_hits),
        misses=sum(layer_lookups) - sum(layer_hits),
        ssd_bytes=sum(layer_ssd),
        bypass_reads=bypass_reads,
        layer_lookups=layer_lookups,
        layer_hits=layer_hits,
        layer_ssd_bytes=layer_ssd,
        layer_slots=list(layer_slots),
        used_arena_bytes=used_arena,
        temp_buf_bytes=temp_buf_bytes,
        n_dec_toks=n_steps,
    )


# ---------------------------------------------------------------------------
# Variable Per-Layer Slot Allocation (Delta bytes saved / slot_bytes)
# ---------------------------------------------------------------------------

def compute_temp_buf_bytes(cache_start: CacheStart, layer_slots: Sequence[int], max_active: int) -> int:
    """
    If any layer has slots < max_active, layers execute sequentially so ONE shared temporary
    bypass buffer holding up to max(max_active - S_l) worst-case slots suffices.
    """
    need = 0
    for l, s in enumerate(layer_slots):
        if s < max_active:
            need = max(need, (max_active - s) * cache_start.slot_bytes[l])
    return need


def allocate_slots_by_marginal_density(
    curves: List[List[int]],
    slot_bytes: List[int],
    budget_bytes: int,
    min_slots: int = 0,
) -> List[int]:
    """
    Greedy marginal-value allocator: maximize total bytes saved subject to
        sum(S_l * slot_bytes[l]) <= budget_bytes
    using steepest marginal efficiency:
        max_{s' > S_l} (curves[l][S_l] - curves[l][s']) / ((s' - S_l) * slot_bytes[l])
    where curves[l][s] = SSD bytes read by layer l at s slots.
    Taking max over s' > S_l handles any small non-convexity cleanly!
    """
    n_layers = len(curves)
    S = [min(min_slots, len(curves[l]) - 1) for l in range(n_layers)]
    rem = budget_bytes - sum(S[l] * slot_bytes[l] for l in range(n_layers))
    if rem < 0:
        raise ValueError(f"Budget {budget_bytes} insufficient for min_slots={min_slots}")

    while True:
        best_ratio = 0.0
        best_move = None  # (layer, next_s, cost)
        for l in range(n_layers):
            cur_s = S[l]
            cur_b = curves[l][cur_s]
            sb = slot_bytes[l]
            max_s = len(curves[l]) - 1
            if cur_s >= max_s or sb > rem:
                continue
            max_step_s = min(max_s, cur_s + rem // sb)
            # Search best marginal density step from cur_s -> ns
            for ns in range(cur_s + 1, max_step_s + 1):
                saved = cur_b - curves[l][ns]
                if saved <= 0:
                    continue
                cost = (ns - cur_s) * sb
                ratio = saved / cost
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_move = (l, ns, cost)
        if best_move is None:
            break
        l, ns, cost = best_move
        S[l] = ns
        rem -= cost

    return S


def build_oracle_curves(
    cache_start: CacheStart,
    by_layer: List[List[RouteRec]],
    policy: str,
    max_s: int = 96,
    next_use_by_layer: Optional[List[List[Dict[int, int]]]] = None,
) -> List[List[int]]:
    curves: List[List[int]] = []
    for l in range(cache_start.n_layers):
        lroutes = by_layer[l]
        uniq_eids = len({e for rr in lroutes for e in rr.eids})
        cap_s = min(max_s, max(26, uniq_eids + 2))
        c = []
        for s in range(cap_s + 1):
            init_s = _init_layer_slots_from_start(cache_start.slots[l], s)
            if policy == "belady_bypass":
                nu = next_use_by_layer[l] if next_use_by_layer else None
                _, _, sb, _ = simulate_belady_layer(lroutes, init_s, allow_bypass=True, next_use_after=nu)
            elif policy == "anchor_lru":
                _, _, sb, _, _, _ = simulate_anchor_lru_layer(lroutes, init_s, cache_start.global_tick, exact_engine_tiebreak=False)
            else:
                raise ValueError(f"Unknown policy {policy}")
            c.append(sb)
        curves.append(c)
    return curves


def allocate_causal_prefill_only(cache_start: CacheStart, budget_bytes: int, min_slots: int = 6) -> List[int]:
    """
    Zero-future-info allocator using ONLY post-prefill cache_start.bin hit counts & slot_bytes.
    Models marginal hit-bytes saved of the s-th hottest expert in layer l using its prefill hit weight.
    """
    n_layers = cache_start.n_layers
    # Estimate per-layer byte value of slot s (1-indexed) from sorted prefill hits * avg_exp_bytes
    curves: List[List[int]] = []
    for l in range(n_layers):
        valid_hits = sorted([s.hits for s in cache_start.slots[l] if s.exp_id >= 0], reverse=True)
        # Fit smooth Zipf tail beyond 26 using the last observed slots so high-concentration layers can grow > 26
        avg_read = sum(cache_start.exp_stride[l])
        tail_base = valid_hits[-1] if valid_hits else 1
        # Concentration ratio: top-6 hits / bottom-6 hits indicates heavy vs flat routing
        top_mean = sum(valid_hits[:6]) / max(1, len(valid_hits[:6]))
        bot_mean = sum(valid_hits[-6:]) / max(1, len(valid_hits[-6:]))
        # Flat layers have higher tail_base -> more benefit from extra slots? Actually:
        # An expert ranked s > 26 has marginal reuse ~ tail_base * (26 / s)^alpha
        ratio_tb = top_mean / max(1.0, bot_mean)
        alpha = max(0.35, min(2.0, math.log(max(1.1, ratio_tb)) / math.log(4.0)))
        weights = list(valid_hits)
        for s in range(len(weights) + 1, 65):
            weights.append(max(0.05, tail_base * ((26.0 / s) ** alpha)))
        # Convert to descending "remaining miss bytes" curve
        total_w = sum(weights) * avg_read
        c = [int(round(total_w))]
        acc = 0.0
        for w in weights:
            acc += w * avg_read
            c.append(int(round(max(0.0, total_w - acc))))
        curves.append(c)

    # Reserve temp buf if min_slots < 6
    max_k = 6
    if min_slots < max_k:
        worst_temp = (max_k - min_slots) * max(cache_start.slot_bytes)
        eff_budget = budget_bytes - worst_temp
    else:
        eff_budget = budget_bytes
    return allocate_slots_by_marginal_density(curves, cache_start.slot_bytes, eff_budget, min_slots=min_slots)


def simulate_causal_online_window(
    cache_start: CacheStart,
    by_layer: List[List[RouteRec]],
    window_tokens: int,
    policy: str,
    name: str,
    min_slots: int = 6,
) -> SimResult:
    """
    Strictly causal online window allocator (W = 16, 32, 64 tokens):
      - Window 0 ([0, W)): starts with uniform 26 slots/layer (exact cache_start.bin).
      - At every boundary t = W, 2W, ...: fits per-layer miss curves strictly on PAST window
        routes [t - W, t), solves marginal density allocation under exact arena_bytes budget
        (subtracting temp_buf_bytes if min_slots < 6), and migrates live resident slots
        (no free future preloading!) to run window [t, t + W).
    """
    n_layers = cache_start.n_layers
    n_steps = len(by_layer[0]) if by_layer else 0
    max_k = max((rr.k_act for l in range(n_layers) for rr in by_layer[l]), default=6)
    worst_temp = (max_k - min_slots) * max(cache_start.slot_bytes) if min_slots < max_k else 0
    eff_budget = cache_start.arena_bytes - worst_temp

    cur_slots = [cache_start.slots_per_layer] * n_layers
    live_state = [
        [SlotState(s.exp_id, s.hits, s.last_use) for s in cache_start.slots[l]]
        for l in range(n_layers)
    ]
    layer_ticks = [cache_start.global_tick] * n_layers

    layer_lookups = [0] * n_layers
    layer_hits = [0] * n_layers
    layer_ssd = [0] * n_layers
    bypass_reads = 0
    last_slots = list(cur_slots)

    t0 = 0
    while t0 < n_steps:
        t1 = min(n_steps, t0 + window_tokens)
        if t0 > 0:
            # Causal reallocation strictly from past window [max(0, t0 - window_tokens), t0)
            p0 = max(0, t0 - window_tokens)
            curves: List[List[int]] = []
            for l in range(n_layers):
                past_routes = by_layer[l][p0:t0]
                uniq = len({e for rr in past_routes for e in rr.eids})
                cap_s = min(80, max(min_slots, min(64, uniq + 2)))
                c = []
                # Evaluate marginal curve on past window starting from empty/cold-normalized
                # or frequency-ranked past state so every slot count is directly comparable!
                for s in range(cap_s + 1):
                    empty_init = [SlotState(-1, 0, 0) for _ in range(s)]
                    if policy == "belady_bypass":
                        _, _, sb, _ = simulate_belady_layer(past_routes, empty_init, allow_bypass=True)
                    else:
                        _, _, sb, _, _, _ = simulate_anchor_lru_layer(past_routes, empty_init, 0, exact_engine_tiebreak=False)
                    c.append(sb)
                curves.append(c)
            new_slots = allocate_slots_by_marginal_density(curves, cache_start.slot_bytes, eff_budget, min_slots=min_slots)
            # Migrate live resident experts from old capacity to new capacity
            for l in range(n_layers):
                live_state[l] = _init_layer_slots_from_start(live_state[l], new_slots[l])
            cur_slots = new_slots
            last_slots = list(cur_slots)

        # Simulate window [t0, t1)
        for l in range(n_layers):
            seg = by_layer[l][t0:t1]
            if policy == "belady_bypass":
                lk, ht, sb, bp = simulate_belady_layer(seg, live_state[l], allow_bypass=True)
                # Update live_state approximately via LRU for next boundary carry-over
                _, _, _, _, live_state[l], layer_ticks[l] = simulate_anchor_lru_layer(
                    seg, live_state[l], layer_ticks[l], exact_engine_tiebreak=False
                )
            else:
                lk, ht, sb, bp, live_state[l], layer_ticks[l] = simulate_anchor_lru_layer(
                    seg, live_state[l], layer_ticks[l], exact_engine_tiebreak=False
                )
            layer_lookups[l] += lk
            layer_hits[l] += ht
            layer_ssd[l] += sb
            bypass_reads += bp

        t0 = t1

    temp_buf_bytes = compute_temp_buf_bytes(cache_start, last_slots, max_k)
    used_arena = sum(last_slots[l] * cache_start.slot_bytes[l] for l in range(n_layers))
    return SimResult(
        name=name,
        lookups=sum(layer_lookups),
        hits=sum(layer_hits),
        misses=sum(layer_lookups) - sum(layer_hits),
        ssd_bytes=sum(layer_ssd),
        bypass_reads=bypass_reads,
        layer_lookups=layer_lookups,
        layer_hits=layer_hits,
        layer_ssd_bytes=layer_ssd,
        layer_slots=last_slots,
        used_arena_bytes=used_arena,
        temp_buf_bytes=temp_buf_bytes,
        n_dec_toks=n_steps,
    )


# ---------------------------------------------------------------------------
# Synthetic Unit Tests (Section 3.3 Requirements)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    def mk_route(step: int, eids: Sequence[int], b_each: int = 4096) -> RouteRec:
        k = len(eids)
        return RouteRec(
            step=step, pos=step, layer=0, k_act=k, qtype=(19, 19, 19),
            eids=tuple(eids), weights=tuple([1.0 / k] * k),
            al_bytes=tuple([b_each] * k), is_hit=tuple([0] * k), from_pref=tuple([0] * k),
        )

    # 1. All-hit trace
    init = [SlotState(10, 5, 1), SlotState(20, 4, 2), SlotState(30, 3, 3), SlotState(40, 2, 4)]
    routes = [mk_route(0, [10, 20]), mk_route(1, [30, 40]), mk_route(2, [10, 40])]
    lk, ht, sb, bp, _, _ = simulate_anchor_lru_layer(routes, init, 10)
    assert (lk, ht, sb, bp) == (6, 6, 0, 0), f"All-hit Anchor+LRU failed: {(lk, ht, sb, bp)}"
    lk, ht, sb, bp = simulate_belady_layer(routes, init, allow_bypass=True)
    assert (lk, ht, sb, bp) == (6, 6, 0, 0), f"All-hit Belady failed: {(lk, ht, sb, bp)}"

    # 2. All-cold trace (every expert distinct, never reused)
    init = [SlotState(-1, 0, 0) for _ in range(4)]
    routes = [mk_route(0, [1, 2], 8192), mk_route(1, [3, 4], 8192), mk_route(2, [5, 6], 8192)]
    lk, ht, sb, bp, _, _ = simulate_anchor_lru_layer(routes, init, 0)
    assert (lk, ht, sb) == (6, 0, 6 * 8192), f"All-cold Anchor+LRU failed: {(lk, ht, sb)}"
    lk, ht, sb, bp = simulate_belady_layer(routes, init, allow_bypass=True)
    assert (lk, ht, sb, bp) == (6, 0, 6 * 8192, 6), f"All-cold Belady bypass failed: {(lk, ht, sb, bp)}"

    # 3. Same-layer repeat + Anchor protection + tie-break
    # Anchor = slot 0 (hits=10), slot 1 (hits=2, last_use=2), slot 2 (hits=2, last_use=5)
    # Access [99, 10]: 99 misses -> evicts slot 1 (oldest non-anchor, non-active), NOT slot 0 (anchor), NOT active!
    init = [SlotState(10, 10, 1), SlotState(20, 2, 2), SlotState(30, 2, 5)]
    routes = [mk_route(0, [99, 10], 4096), mk_route(1, [10, 30, 99], 4096)]
    lk, ht, sb, bp, final_s, _ = simulate_anchor_lru_layer(routes, init, 10)
    assert (lk, ht, sb) == (5, 4, 4096), f"Same-layer repeat/anchor failed: {(lk, ht, sb)}"
    assert {s.exp_id for s in final_s} == {10, 30, 99}, f"Wrong final cache set: {final_s}"

    # 4. Concurrent reservation (multiple cold misses in same layer must NOT overwrite each other's -2 slot!)
    init = [SlotState(1, 9, 1), SlotState(2, 1, 2), SlotState(3, 1, 3), SlotState(4, 1, 4)]
    routes = [mk_route(0, [100, 101, 102], 4096), mk_route(1, [100, 101, 102], 4096)]
    lk, ht, sb, bp, final_s, _ = simulate_anchor_lru_layer(routes, init, 10)
    assert (lk, ht, sb) == (6, 3, 3 * 4096), f"Concurrent reservation failed: {(lk, ht, sb)}"
    assert {s.exp_id for s in final_s} == {1, 100, 101, 102}, f"Anchor or reserved slots clobbered: {final_s}"

    # 5. Insufficient capacity (slots=2 < k_act=4 -> active experts protected, surplus misses bypass!)
    init = [SlotState(1, 5, 1), SlotState(2, 4, 2)]
    routes = [mk_route(0, [1, 2, 3, 4], 4096), mk_route(1, [1, 2], 4096)]
    lk, ht, sb, bp, final_s, _ = simulate_anchor_lru_layer(routes, init, 10, exact_engine_tiebreak=False)
    assert (lk, ht, sb, bp) == (6, 4, 2 * 4096, 2), f"Insufficient-cap Anchor+LRU failed: {(lk, ht, sb, bp)}"
    assert {s.exp_id for s in final_s} == {1, 2}, f"Active slots overwritten under insufficient cap: {final_s}"
    lk, ht, sb, bp = simulate_belady_layer(routes, init, allow_bypass=True)
    assert (lk, ht, sb, bp) == (6, 4, 2 * 4096, 2), f"Insufficient-cap Belady failed: {(lk, ht, sb, bp)}"

    # 6. Bypass read benefit (Belady WITH bypass strictly beats Belady WITHOUT bypass!)
    # Cache capacity = 2, initially {1, 2}.
    # Step 0: [99] (99 never used again!), Step 1: [1, 2]
    # Without bypass: 99 evicts 1 or 2 -> Step 1 suffers 1 miss (total 2 misses).
    # With bypass: 99 is bypassed -> Step 1 gets 2 hits (total 1 miss)!
    init = [SlotState(1, 1, 1), SlotState(2, 1, 2)]
    routes = [mk_route(0, [99], 4096), mk_route(1, [1, 2], 4096)]
    _, ht_nb, sb_nb, bp_nb = simulate_belady_layer(routes, init, allow_bypass=False)
    _, ht_bp, sb_bp, bp_bp = simulate_belady_layer(routes, init, allow_bypass=True)
    assert (ht_nb, sb_nb, bp_nb) == (1, 2 * 4096, 0), f"No-bypass case unexpected: {(ht_nb, sb_nb, bp_nb)}"
    assert (ht_bp, sb_bp, bp_bp) == (2, 1 * 4096, 1), f"Bypass case failed: {(ht_bp, sb_bp, bp_bp)}"

    # 7. Marginal density allocator sanity: layer 0 has small slot_bytes & high reuse, layer 1 has large slot_bytes & zero reuse
    curves = [
        [10000, 6000, 3000, 1000, 0],  # L0: huge savings per slot
        [10000, 10000, 10000, 10000, 10000],  # L1: zero reuse
    ]
    alloc = allocate_slots_by_marginal_density(curves, [100, 300], budget_bytes=400, min_slots=0)
    assert alloc == [4, 0], f"Marginal density allocator failed: {alloc}"

    print("[SELF-TEST] ALL 7 synthetic cache unit tests PASSED!")


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="V9.1 Offline Cache Replay for DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--trace-dir", help="Directory containing cache_start.bin, routes.bin, io.bin, tokens.bin")
    ap.add_argument("--out-dir", help="Output directory for summary.csv and per_layer.csv (defaults to trace-dir)")
    ap.add_argument("--min-slots", type=int, default=6, help="Min slots/layer for variable-slot policies (default 6)")
    ap.add_argument("--verify-policy", choices=["alru", "lrfu"], default="alru",
                    help="Which engine cache policy produced this trace (for 0-error reconciliation)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        if not args.trace_dir:
            return 0

    if not args.trace_dir:
        ap.error("--trace-dir is required unless --self-test is used alone")

    td = args.trace_dir
    out_dir = args.out_dir or td
    os.makedirs(out_dir, exist_ok=True)

    cs_hdr, cs = load_cache_start(os.path.join(td, "cache_start.bin"))
    rt_hdr, routes = load_routes(os.path.join(td, "routes.bin"))
    io_hdr, ios = load_io(os.path.join(td, "io.bin"))
    tk_hdr, tmeta = load_tokens(os.path.join(td, "tokens.bin"))

    print(f"[LOAD] {td} | model={cs_hdr.model_id} top_k={rt_hdr.top_k} "
          f"n_prompt={tmeta.n_prompt} n_emitted={tmeta.n_emitted} steps={tmeta.n_steps} "
          f"routes={len(routes)} ios={len(ios)} arena={cs.arena_bytes / (1024**3):.3f} GiB")

    # Group routes by layer
    by_layer: List[List[RouteRec]] = [[] for _ in range(cs.n_layers)]
    for rr in routes:
        by_layer[rr.layer].append(rr)

    # 1. Exact baseline + 0-error reconciliation against whichever policy produced the trace!
    fixed26 = [cs.slots_per_layer] * cs.n_layers
    res_base = simulate_anchor_lru_full(
        cs, routes, fixed26, "anchor_lru_fixed26", check_reconcile=(args.verify_policy == "alru")
    )
    res_lrfu_nb = simulate_lrfu_ghost_full(cs, by_layer, fixed26, 0.98, 2.0, 1.0, False, "causal_lrfu_fixed26_nobypass")
    res_verify = res_lrfu_nb if args.verify_policy == "lrfu" else res_base

    # Reconcile against tokens.bin & io.bin
    io_demand = sum(r.req_bytes for r in ios if not r.is_prefetch)
    io_pref_iss = sum(r.req_bytes for r in ios if r.is_prefetch)
    io_pref_used = sum(r.req_bytes for r in ios if r.is_prefetch and (r.status & 1))
    io_pref_waste = sum(r.req_bytes for r in ios if r.is_prefetch and not (r.status & 1))
    io_short = sum(1 for r in ios if r.status & 2)

    d_lk = res_verify.lookups - tmeta.decode_lookups
    d_ht = res_verify.hits - tmeta.decode_hits
    d_sb = res_verify.ssd_bytes - tmeta.decode_ssd_bytes
    d_io = (io_demand + io_pref_used) - tmeta.decode_ssd_bytes
    print(f"[RECONCILE:{args.verify_policy}] lookups={res_verify.lookups} (diff={d_lk}) | hits={res_verify.hits} (diff={d_ht}) | "
          f"ssd_bytes={res_verify.ssd_bytes} (diff_eng={d_sb}, diff_io={d_io}) | "
          f"pref_issued={io_pref_iss} pref_wasted={io_pref_waste} short_reads={io_short}")
    if d_lk != 0 or d_ht != 0 or d_sb != 0 or d_io != 0 or io_short != 0:
        raise RuntimeError(f"0-error trace reconciliation FAILED for policy={args.verify_policy}! Stopping before evaluating new policies.")

    # Precompute next-use tables once per layer
    next_use_by_layer = [precompute_next_use(by_layer[l]) for l in range(cs.n_layers)]

    # 2. Fixed 26 slots/layer Belady (no-bypass and bypass) + Causal Ghost-LRFU bypass
    res_belady_nb = simulate_belady_full(cs, by_layer, fixed26, False, "belady_fixed26_nobypass", next_use_by_layer)
    res_belady_bp = simulate_belady_full(cs, by_layer, fixed26, True, "belady_fixed26_bypass", next_use_by_layer)
    res_lrfu_bp = simulate_lrfu_ghost_full(cs, by_layer, fixed26, 0.98, 2.0, 1.5, True, "causal_lrfu_fixed26_bypass")

    # 3. Variable per-layer slot allocation under EXACT arena_bytes budget
    max_k = max((rr.k_act for rr in routes), default=rt_hdr.top_k)
    min_s = args.min_slots
    worst_temp = (max_k - min_s) * max(cs.slot_bytes) if min_s < max_k else 0
    eff_budget = cs.arena_bytes - worst_temp

    # 3a. Oracle curves + Anchor+LRU
    curves_alru = build_oracle_curves(cs, by_layer, "anchor_lru", max_s=96)
    slots_ora_alru = allocate_slots_by_marginal_density(curves_alru, cs.slot_bytes, eff_budget, min_slots=min_s)
    res_ora_alru = simulate_anchor_lru_full(cs, routes, slots_ora_alru, f"var_oracle_alru_min{min_s}")

    # 3b. Oracle curves + Belady+Bypass (theoretical ceiling)
    curves_bel = build_oracle_curves(cs, by_layer, "belady_bypass", max_s=96, next_use_by_layer=next_use_by_layer)
    slots_ora_bel = allocate_slots_by_marginal_density(curves_bel, cs.slot_bytes, eff_budget, min_slots=min_s)
    res_ora_bel = simulate_belady_full(cs, by_layer, slots_ora_bel, True, f"var_oracle_belady_min{min_s}", next_use_by_layer)

    # 3b-0. Also check min_slots=0 Oracle Belady+Bypass (pure unconstrained theoretical floor!)
    worst_temp0 = max_k * max(cs.slot_bytes)
    slots_ora_bel0 = allocate_slots_by_marginal_density(curves_bel, cs.slot_bytes, cs.arena_bytes - worst_temp0, min_slots=0)
    res_ora_bel0 = simulate_belady_full(cs, by_layer, slots_ora_bel0, True, "var_oracle_belady_min0", next_use_by_layer)

    # 3c. Causal prefill-only variable slots + Anchor+LRU
    slots_pf = allocate_causal_prefill_only(cs, cs.arena_bytes, min_slots=min_s)
    res_pf_alru = simulate_anchor_lru_full(cs, routes, slots_pf, f"var_causal_prefill_alru_min{min_s}")

    # 3d. Causal online window variable slots (W = 16, 32, 64) + Anchor+LRU
    res_windows: List[SimResult] = []
    for W in (16, 32, 64):
        res_windows.append(simulate_causal_online_window(
            cs, by_layer, W, "anchor_lru", f"var_causal_w{W}_alru_min{min_s}", min_slots=min_s
        ))

    all_results = [
        res_base,
        res_lrfu_nb,
        res_lrfu_bp,
        res_belady_nb,
        res_belady_bp,
        res_ora_alru,
        res_ora_bel,
        res_ora_bel0,
        res_pf_alru,
        *res_windows,
    ]

    # Print summary table
    n_tok = max(1, res_base.n_dec_toks)
    base_bytes = res_base.ssd_bytes
    print("\n=== V9.1 Offline Cache Replay Summary (Budget: <=0.469 GB/tok @ 5 tok/s, <=0.781 GB/tok @ 3 tok/s) ===")
    hdr_line = f"{'Policy':<32} {'Hit%':>6} {'GB/tok':>7} {'dSSD%':>7} {'SSDms':>7} {'Bypass':>7} {'Slots[min..max]':>15} {'RAM(GiB)':>9}"
    print(hdr_line)
    print("-" * len(hdr_line))
    for r in all_results:
        hit_pct = 100.0 * r.hits / max(1, r.lookups)
        gb_tok = (r.ssd_bytes / 1e9) / n_tok
        d_ssd = 100.0 * (r.ssd_bytes - base_bytes) / max(1, base_bytes)
        ssd_ms = (gb_tok / SSD_BW_GBS) * 1000.0
        smin, smax = min(r.layer_slots), max(r.layer_slots)
        tot_gib = (r.used_arena_bytes + r.temp_buf_bytes) / (1024**3)
        print(f"{r.name:<32} {hit_pct:6.2f} {gb_tok:7.3f} {d_ssd:+7.2f} {ssd_ms:7.1f} {r.bypass_reads:7d} "
              f"{f'[{smin:2d}..{smax:2d}]':>15} {tot_gib:9.3f}")

    # Decision guidance per Section 3
    best_causal_var = min([res_pf_alru, *res_windows], key=lambda r: r.ssd_bytes)
    causal_var_red = 100.0 * (base_bytes - best_causal_var.ssd_bytes) / max(1, base_bytes)
    lrfu_red = 100.0 * (base_bytes - res_lrfu_nb.ssd_bytes) / max(1, base_bytes)
    ora_bel_gb = (res_ora_bel0.ssd_bytes / 1e9) / n_tok
    fix_bel_gb = (res_belady_bp.ssd_bytes / 1e9) / n_tok
    print("\n[DECISION]")
    print(f"  Baseline Anchor+LRU (26/L) : {(base_bytes / 1e9) / n_tok:.3f} GB/tok")
    print(f"  Fixed-26 Causal Ghost-LRFU : {(res_lrfu_nb.ssd_bytes / 1e9) / n_tok:.3f} GB/tok ({lrfu_red:+.2f}% SSD reduction, 0 extra arena RAM)")
    print(f"  Fixed-26 Belady+Bypass     : {fix_bel_gb:.3f} GB/tok ({'<= 3tps' if fix_bel_gb <= BUDGET_3TPS_GB else '> 3tps'}, {'<= 5tps' if fix_bel_gb <= BUDGET_5TPS_GB else '> 5tps'})")
    print(f"  Var-Oracle Belady (min0)   : {ora_bel_gb:.3f} GB/tok ({'<= 3tps' if ora_bel_gb <= BUDGET_3TPS_GB else '> 3tps'}, {'<= 5tps' if ora_bel_gb <= BUDGET_5TPS_GB else '> 5tps'})")
    print(f"  Best Causal Variable-Slot  : {best_causal_var.name} -> {causal_var_red:+.2f}% SSD read reduction "
          f"({'PASS >=10% -> proceed to board variable-slot' if causal_var_red >= 10.0 else 'BELOW 10% threshold -> skip on-board variable-slot'})")
    best_causal = best_causal_var

    # Write summary.csv
    sum_path = os.path.join(out_dir, "replay_summary.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "policy", "n_dec_toks", "lookups", "hits", "hit_pct", "misses",
            "ssd_bytes", "gb_per_tok", "delta_ssd_pct", "ssd_floor_ms",
            "bypass_reads", "min_slots", "max_slots", "used_arena_bytes", "temp_buf_bytes",
        ])
        for r in all_results:
            hit_pct = 100.0 * r.hits / max(1, r.lookups)
            gb_tok = (r.ssd_bytes / 1e9) / n_tok
            d_ssd = 100.0 * (r.ssd_bytes - base_bytes) / max(1, base_bytes)
            ssd_ms = (gb_tok / SSD_BW_GBS) * 1000.0
            w.writerow([
                r.name, n_tok, r.lookups, r.hits, f"{hit_pct:.3f}", r.misses,
                r.ssd_bytes, f"{gb_tok:.6f}", f"{d_ssd:.3f}", f"{ssd_ms:.2f}",
                r.bypass_reads, min(r.layer_slots), max(r.layer_slots),
                r.used_arena_bytes, r.temp_buf_bytes,
            ])

    # Write per_layer.csv
    pl_path = os.path.join(out_dir, "replay_per_layer.csv")
    with open(pl_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "layer", "qtype_g", "qtype_u", "qtype_d", "slot_bytes", "exp_stride_sum",
            "base_slots", "base_hit_pct", "base_mb_per_tok",
            "lrfu26_hit_pct", "lrfu26_mb_per_tok",
            "belady26_hit_pct", "belady26_mb_per_tok",
            "ora_alru_slots", "ora_alru_mb_per_tok",
            "ora_bel0_slots", "ora_bel0_mb_per_tok",
            "best_causal_slots", "best_causal_mb_per_tok",
        ])
        for l in range(cs.n_layers):
            qt = cs.exp_qtype[l]
            lk = max(1, res_base.layer_lookups[l])
            w.writerow([
                l, qt[0], qt[1], qt[2], cs.slot_bytes[l], sum(cs.exp_stride[l]),
                res_base.layer_slots[l], f"{100.0 * res_base.layer_hits[l] / lk:.2f}",
                f"{res_base.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
                f"{100.0 * res_lrfu_nb.layer_hits[l] / lk:.2f}",
                f"{res_lrfu_nb.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
                f"{100.0 * res_belady_bp.layer_hits[l] / lk:.2f}",
                f"{res_belady_bp.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
                res_ora_alru.layer_slots[l], f"{res_ora_alru.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
                res_ora_bel0.layer_slots[l], f"{res_ora_bel0.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
                best_causal.layer_slots[l], f"{best_causal.layer_ssd_bytes[l] / 1e6 / n_tok:.3f}",
            ])

    print(f"[WRITE] Saved {sum_path} and {pl_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
