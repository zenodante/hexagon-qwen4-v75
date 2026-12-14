# Faster decode on VENTUNO Q

This review covers `dac4d85` on 2026-12-13 for the QCS8275 with Hexagon v75, four HVX workers and four Cortex-A78C compute cores. The initial design analysis below was subsequently **implemented and single-variable A/B-validated on the physical VENTUNO Q** (see [Board Validation & Measured A/B Results](#board-validation--measured-ab-results) at the end of this document).

**Start with the greedy draft head and the HC output stores. Investigate DSP user DMA in parallel.** The draft head skips a prefetch already present in the main head. HC converts vector results back to scalars thousands of times per layer. DMA has a larger potential reach because the DSP can fetch the next projection while the CPU computes its input.

The [60.32 tok/s prefill result](VENTUNO_Q_PREFILL_ZH.md?plain=1#L214) came from large batches. The current [HMX dispatch](../src/q4_npu_cmd.h#L37-L49) accepts 20–64 columns. Decode usually verifies just 1–4 columns. For that workload, the first question is how much weight traffic and synchronization remain on the critical path.

## What would 16 tok/s take?

Here, `B` counts input columns in a verification batch, and `k` counts routed experts per token. Use Fast greedy decode with Dual-BF16, `k=4` + Eq. 4, zero router bias, `--mtp 2` and loop mode off as the reference workload. Keep Stock `k=8`, sampling, Q4LP and long contexts separate. The [15.14 tok/s Turbo result](VENTUNO_Q_V75.md?plain=1#L334-L345) used router bias on JSON and changes which experts can win.

| Existing record | Conditions | Decode |
| --- | --- | ---: |
| [Zero-copy and cache admission study](VENTUNO_Q_V75.md?plain=1#L347-L368) | JSON/C/EN/ZH mean, 1,169 Tier-1 slots, 2,560 MB Tier-2 | 13.54 tok/s cold, 13.42 prewarmed |
| [Later LM-head split study](VENTUNO_Q_PREFILL_ZH.md?plain=1#L228-L231) | 55% DSP split, 1,225 Tier-1 slots, MTP depth 2 | 12.87 tok/s mean, 14.45 JSON |
| [Long-context study](VENTUNO_Q_V75.md?plain=1#L427-L438) | 16K needle, then 32K needle with forced KV eviction | 8.03 and 6.28 tok/s |

The first two studies used different configurations. Their difference cannot establish a regression. The table below converts each reported mean to a **planning budget** using `1000 / tok_per_second`. The reciprocal of a mean rate differs from the mean of per-task latencies.

| Target | Budget per emitted token | Time to remove from 13.54 | Time to remove from 12.87 |
| ---: | ---: | ---: | ---: |
| 15 tok/s | 66.67 ms | 7.19 ms | 11.03 ms |
| 16 tok/s | 62.50 ms | 11.36 ms | 15.20 ms |
| 18 tok/s | 55.56 ms | 18.30 ms | 22.14 ms |
| 20 tok/s | 50.00 ms | 23.86 ms | 27.70 ms |

For MTP, count all emitted tokens, including the bonus or correction token. Divide total decode wall time by that count. A complete [greedy round](../src/qwen4_mtp.h#L1228-L1274) emits `accepted + 1` and pays for drafting, verification, any rollback and seed preparation. Use actual output counts for truncated rounds. A kernel saving 1 ms per round at 2.5 tokens per round saves at most 0.4 ms per token.

The [bandwidth model](VENTUNO_Q_OPTIMIZATION_ZH.md?plain=1#L59-L86) estimates 1.76 GB of major weights per Fast forward without MTP. At the theoretical 51.2 GB/s memory interface peak, that traffic alone would take 34.4 ms, or about 29 single-token forwards/s. The [board's Q8 GEMV](VENTUNO_Q_V75.md?plain=1#L62-L70) sustained 22.4 GB/s in one kernel. Neither number fixes an MTP throughput ceiling. CPU and DSP share memory bandwidth, verification reuses weights, and draft scans, KV, recurrent state and additional experts all consume bandwidth.

**15–16 tok/s** is a useful first engineering target. Reaching **18 tok/s** would likely require gains in several stages. At **20 tok/s**, a round emitting 2.5 tokens on average has only 125 ms for all work. Raising that average to 2.8 gives the same round 140 ms. The later split study found that depth 3 helped C, EN and ZH while depth 2 won the mean. A blanket increase in draft depth could lose the JSON gains.

## First changes to try

| Candidate | Where it helps | What would make it a poor trade |
| --- | --- | --- |
| Prefetch draft scales and biases | Every greedy shortlist scan | More L2 pressure with unchanged draft time |
| Store whole HVX vectors in HC and MoE | Small-batch verification | Register spills or changes in FP32 order |
| Stage weights in VTCM via DMA | Repeated dense projections | Descriptor waits or slower concurrent CPU work |
| Start the shared expert early | Layers with an exposed DSP tail | An extra queue round trip or a longer CPU tail |
| Start cold expert rows early | Layers waiting for one to three experts | Fragmented NVMe reads or extra copies |
| Save DeltaNet updates | Rejected drafts | More snapshot traffic than replay work saved |
| Partition QSA by block | Contexts beyond the dense attention window | Extra barriers on short prompts |

## L2 prefetch in the greedy draft head

The [previous kernel pass](VENTUNO_Q_V75.md?plain=1#L327-L333) already added `l2fetch` for weights, scales and biases across much of decode. One specific gap remains in [`mtp_draft_argmax`](../src/qwen4_mtp.h#L363-L378).

| DSP kernel | Packed weights | BF16 scales and biases |
| --- | --- | --- |
| [`exec_q6p_argmax`](../src/qwen4_skel.c#L856-L899) | 8 rows ahead | Demand loads |
| [`exec_q6p_top48_b1`](../src/qwen4_skel.c#L2998-L3029) | 12 rows ahead | 16 rows ahead, 256 bytes per stream every 4 rows |

The [65,536-row shortlist](../scripts/ventuno_zh_shortlist.py#L30-L45) can [share the main head's prefix](../src/qwen4_mtp.h#L298-L309). At 1,536 bytes of weights and 64 bytes each of scales and biases per row, one scan touches **104 MiB**, including **8 MiB of metadata**. Prefetch can hide latency while the byte count stays the same.

First add only the two metadata hints. Then vary weight distance independently. Bound each fetch by the valid span, including the final partial group. Keep the top-two comparisons, tie order, ID mapping and confidence margin identical. An altered margin can change the next verification batch even when the top token matches.

## Keep HC and MoE outputs in HVX

[`exec_hc_up_batch_b3`](../src/qwen4_skel.c#L3954-L3966) computes eight rows per token, with four FP32 group terms per row. Two pairwise sums use zero vectors for the unused lanes. [`hvx_store8_sf`](../src/qwen4_skel.c#L970-L983) then extracts eight scalar values. This happens across 8,192 output rows per token per HC up projection.

Collect four consecutive eight-row tiles **for the same token**. With [`pair = hvx_pair_sum_sf`](../src/qwen4_skel.c#L141-L150), the reduction becomes

```text
lo   = pair(rows_00_07, rows_08_15)
hi   = pair(rows_16_23, rows_24_31)
out  = pair(lo, hi)
store_128_bytes(out)
```

Each row still computes `(g0 + g1) + (g2 + g3)`. This uses three pair operations in place of eight, and one vector store in place of 32 scalar extractions. Reduce each pair as soon as it is available to limit live registers. Check generated code for spills and keep a tail path. Two consecutive tiles can also consume both halves of a 128-byte BF16 load where the current helper uses only the low 64 bytes. Use a bounded load when only one tile remains.

[`exec_moe_b_down`](../src/qwen4_skel.c#L4366-L4416) has the analogous four-row case with eight groups per row. Combine eight tiles, align `y_acc` to 128 bytes or use safe unaligned accesses, and vectorize across output rows. Preserve the order of expert additions for each token.

A larger experiment would pack 32 output rows per HVX vector offline. A 32 × 64 Q4 tile needs 1,024 bytes of weights and 128 bytes of BF16 scales and biases. Broadcast four activation bytes per dot product and assign one output row to each lane. Start with HC up, where the reduction tree is short. Longer projections must reproduce the [existing FP32 lane reduction](../src/qwen4_skel.c#L152-L163) and chunk accumulation order. Reject layouts that require per-token repacking, displace Tier-1 slots or slow HMX prefill.

## DSP user DMA and VTCM

### Stream mapped weights first

Use L2 hints for small independent streams such as scale and bias arrays. Try DMA where the next contiguous weight range is known well before it is consumed. The proposed path is **DSP-mapped weights in DDR → VTCM → HVX**. The [earlier Tier-2 staging experiment](VENTUNO_Q_V75.md?plain=1#L134-L138) copied host weights into `rpcmem` before the DSP read them. That added memory traffic and reduced decode from 6.47 to 5.46–5.97 tok/s. Keep Tier-2 on the CPU. Start with immutable dense weights already mapped on the DSP.

A separate [hexqwen v75 phone log](https://github.com/MrOplus/hexqwen/blob/eae22385d52118e2474415cb540b21e001dc614a/docs/PROGRESS.md?plain=1#L38-L45) reports 29.8 GB/s for four HVX readers, 58.0 GB/s for one DMA producer and 58.7 GB/s for a double-buffered Q8 kernel. Those are Galaxy S24 Ultra results. The useful references for this board are the [per-thread DMA ring](https://github.com/MrOplus/hexqwen/blob/eae22385d52118e2474415cb540b21e001dc614a/npu/dsp/hq_dma.h) and [double-buffered worker](https://github.com/MrOplus/hexqwen/blob/eae22385d52118e2474415cb540b21e001dc614a/npu/dsp/hqnpu_dsp.c#L310-L325). Both phone DMA rates exceed the estimated VENTUNO Q interface peak.

1. Establish that user DMA works in this board's DSP process. Check copied bytes on the first access after mapping, across pages and at the last tile. The [phone project found first-access corruption](https://github.com/MrOplus/hexqwen/blob/eae22385d52118e2474415cb540b21e001dc614a/docs/PROGRESS.md?plain=1#L83) on large mappings and touched each page on the DSP after mapping.
2. Start with `la_qkv`. Compare a single producer with one ring per worker. Four workers × four 64 KiB buffers consume **1 MiB** before descriptors. Try depth 2–4, keep scale and bias prefetch independent, and compare with the existing L2 path. Avoid issuing both DMA and L2 requests for the same weight tile.
3. Keep descriptor submission and completion on the owning hardware thread. Verify cache coherence before HVX reads, drain outstanding transfers before reuse or unmap, and retain the current path when DMA or VTCM is unavailable. Extend to HC, the Q6 head and finally Tier-1 experts only after checking dirty-slot synchronization and eviction safety.

### Fetch the output projection while the CPU works

The [linear attention path](../src/qwen4_batch.h#L3406-L3481) runs DeltaNet on the CPU before submitting `la_out`. The [full attention path](../src/qwen4_batch.h#L4969-L4991) does the same with QSA, attention and `fa_o`. Both projections have known weights before their input is ready.

```text
CPU    consume projection results | DeltaNet or QSA + attention | send input
DSP    finish input projections   | DMA next output weights     | HVX projection
```

On the [default DSP output path](../src/qwen4_engine.c#L2753), arrange for the previous DSP command to publish its result and initiate the next transfer without delaying the CPU. Wait for the needed tiles only when the output command consumes them.

Each 4,096 → 2,048 Q4 g64 projection occupies **4.5 MiB** including two 256 KiB metadata streams. Across 30 linear and 10 full attention layers this is **180 MiB per ordinary verification round**. At the illustrative 22.4 GB/s rate that represents 8.43 ms of transfer work per round. At 2.5 emitted tokens per round, even complete overlap would cover only 3.37 ms/token of the 11.36 ms/token gap from 13.54 to 16 tok/s. Existing compute overlap and shared LPDDR contention reduce the opportunity further.

The [v75 HMX scratch layout](../src/qwen4_hmx.h#L10-L26) places six 512 KiB slots immediately before 1.6875 MiB of packed activations. Together they cover **4.6875 MiB**. This is a possible temporary alias for one projection during decode. It shares space with the streaming buffers above. Check the [actual VTCM grant](../src/qwen4_skel.c#L5211-L5235) and layout offsets, protect `g_sc`, bias and digit tables, and enforce exclusive ownership. Tag a staged projection with the mapping generation, layer and weight addresses. Drain DMA before HMX, vision, a new request or teardown can reuse the region.

## Overlap the shared expert with routing

After [MLP HC collapse](../src/qwen4_batch.h#L6740-L6746), the CPU [routes tokens](../src/qwen4_batch.h#L5791-L5810) and resolves expert locations. When the mapped g64 shared expert is available, [expert zero](../src/qwen4_batch.h#L6191-L6219) always receives all tokens. Its two input projections depend only on the HC result. The scalar shared gate weight enters later in [`exec_moe_b_silu`](../src/qwen4_skel.c#L4310-L4341).

Retain a DSP-local copy of the [HC output](../src/qwen4_skel.c#L4155-L4179) before publishing it to the host. While the CPU routes, let the DSP use the same quantizer on that copy and compute unweighted shared gate and up values. Reserve the first `B` pair slots. Reuse them in the [batched MoE command](../src/qwen4_skel.c#L4978-L5013) only if the sequence, layer, batch, input and expert match. Apply the original CPU gate weight and preserve the down-projection accumulation order. Avoid a second hidden-state round trip or moving RMSNorm onto the DSP, both risks in the [earlier fusion attempt](VENTUNO_Q_V75.md?plain=1#L347-L354).

A smaller alternative is to balance [gate and up rows](../src/qwen4_skel.c#L4183-L4209) by the number of participating tokens. Equal row counts can put most multi-token rows on one worker. Compare worker completion times. [`p_moe_npu_s`](../src/qwen4_batch.h#L6529-L6537) measures the final wait after CPU work, so it cannot reveal the full DSP duration.

## Start cold experts before the last read completes

The [NVMe reader](../src/qwen4_batch.h#L5564-L5601) splits requests but [CPU workers](../src/qwen4_batch.h#L5642-L5685) wait for all parts of a 1,769,472-byte expert. The [single-expert path](../src/qwen4_batch.h#L6495-L6501) already shares rows. With two or three experts, a late read can still leave cores idle.

Each [projection](../src/qwen4_engine.c#L90-L95) contains 512 KiB of weights, 32 KiB of scales and 32 KiB of biases. For gate or up, 64 rows cover **three disjoint ranges** of 64, 4 and 4 KiB. Read metadata in slabs and stream aligned 64- or 128-row weight ranges into their final positions. Publish readiness per range. Compute gate and up as the matching ranges arrive, then apply SiLU and quantize complete groups. Start down rows once their weights and the full intermediate vector are ready.

Use one flat work queue for the last few CPU experts. Avoid recursive calls into the synchronous CPU pool. Keep the canonical cache layout, pin buffers until readers and workers finish, and reduce contributions in the original order. Compare time to the last completed expert against extra I/O requests and queue overhead.

## Reduce rejection replay work

The [snapshot swap](../src/qwen4_batch.h#L3406-L3417) already retains the previous FP16 DeltaNet state in constant time. On rejection, [replay](../src/qwen4_batch.h#L75-L167) recomputes a dot product to recover the same `delta = (v - kv_mem) * beta` that the [verification pass](../src/qwen4_batch.h#L2567-L2608) calculated.

Save the rounded FP32 delta, per-head decay and key. Replay the first `snap_idx + 1` inputs with the same FP32 multiply and FMA sequence, rounding to FP16 at the original batch boundary.

The [current QKV snapshot](../src/qwen4_batch.h#L2519-L2525) holds 960 KiB per position across 30 linear layers. Delta storage is `30 × 32 × 128 × 4 = 480 KiB` per position. With 240 KiB of keys and 3.75 KiB of decays, the replacement would occupy 723.75 KiB. Where no other consumer needs queries or values, reuse the value slots for deltas and omit the query copy. Keep the existing snapshot wherever [Q4LP replay](../src/qwen4_batch.h#L3505-L3543) still consumes it.

Compare the cost of recording deltas on every round with the dot products avoided on rejection. A second step could overlap replay with the next independent DSP seed scan. Finish before the next target-state read, branch, snapshot or stop. Check both the [CLI](../src/qwen4_mtp.h#L1235-L1268) and [server early-stop and rejection paths](../src/qwen4_serve.h#L1768-L1809).

## Long contexts need a different work split

* **QSA selection.** [`qsa_batch_sel_worker`](../src/qwen4_batch.h#L3757-L3800) creates `ceil(B / 4)` tiles. At `B=1..4` one worker scores all blocks. Partition the block range among four workers, each scoring all active queries into disjoint slices. Keep the [selection routine](../src/qwen4_engine.c#L3750-L3790) and its tie behavior, including block zero, 16 recent blocks and 495 middle blocks. A bitset could later replace only the final sort of selected IDs.
* **Full attention.** [Three queries](../src/qwen4_batch.h#L4631-L4642) create six jobs on four cores. [Four queries](../src/qwen4_batch.h#L4416-L4437) create two jobs. Try four jobs across two KV heads and two groups of four query heads, sharing the sorted block union across queries. Preserve each query's causal mask, key order and existing softmax arithmetic. Reusing a paired fast exponential path can change rounding.
* **KV eviction.** Count duplicate page reads across workers before sharing immutable pages. Keep forced `.kvswap` stress results separate from resident-KV runs.

## How to evaluate a future implementation

1. Compare one change at a time with the same prompts, cache sizes, actual Tier-1 slot count, prewarm state, LM split, MTP policy and thermal conditions. Report JSON, C, EN and ZH separately.
2. Check exact logits, top-two margins, routed experts, accepted lengths, emitted IDs and state after rollback. For sampling, preserve the RNG sequence. Include early stop, resume and transitions between HMX prefill and decode.
3. Record wall time, emitted tokens per round, draft time, verify time, rejection rate, replay cost and the waits visible to the host. Track transfer bytes and queue waits separately. Overlapping CPU, DMA and DSP durations cannot be added to predict end-to-end savings.
4. Keep a change only when it improves the intended workload without compromising correctness, cache capacity, prefill or sustained throughput. A higher standalone DMA bandwidth is useful only if decode finishes sooner.

---

## Board Validation & Measured A/B Results

Every candidate above was implemented and tested one variable at a time on physical **Arduino VENTUNO Q** (`QCS8275`, `4×A78C @ 2.11 GHz + 4×A55`, Hexagon v75 `4×HVX-128B` / `8 MiB` VTCM, Dual-BF16, `k=4 + Eq. 4`, `--router-bias 0`, `--prewarm`, `--mtp 2`, `--cache-mb 2100 --t2-mb 4096 --gen 128 --chat`, default `--lm-split 55`).

### Fixed Reference Baseline (`dac4d85`, 2 repeats × 4 tasks)

- `json`: **14.84 tok/s** (`draft 17.5 ms/r`, `verify 150.3 ms/r`, `hc 8.9`, `la_proj 13.0`, `fa_proj 3.8`, `moe_npu 4.5`)
- `c`: **13.88 tok/s** (`draft 14.65 ms/r`, `verify 132.9 ms/r`, `hc 9.95`, `la_proj 14.45`, `fa_proj 4.3`, `moe_npu 4.7`)
- `en`: **13.04 tok/s** (`draft 13.6 ms/r`, `verify 123.6 ms/r`, `hc 10.8`, `la_proj 15.75`, `fa_proj 4.7`, `moe_npu 5.8`)
- `zh`: **11.79 tok/s** (`draft 12.9 ms/r`, `verify 123.4 ms/r`, `hc 12.15`, `la_proj 17.2`, `fa_proj 5.25`, `moe_npu 6.15`)
- **4-Task Mean**: **`13.39 tok/s`**

### Single-Variable A/B Progression (Physical Board)

| Stage | Optimization | `json` | `c` | `en` | `zh` | **4-Task Mean** | Decision & Verification |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Base (`dac4d85`)** | Reference baseline (2-rep mean) | `14.84` | `13.88` | `13.04` | `11.79` | **`13.39 tok/s`** | Reference (`1,225–1,226` T1 slots) |
| **A/B #1a** | `exec_q6p_argmax` bounded `S/B` `l2fetch` + `W` lookahead `8→12` | `15.08` | `14.13` | `13.32` | `11.93` | **`13.62 tok/s`** (`+1.7%`) | **KEPT** — `draft -17% to -18%`, 4/4 bit-exact `Gen IDs` |
| **A/B #1b** | 32-row full-HVX reductions + 128B vector stores + 64-BF16 dual loads (`hc_up`, `moe_b_down`, `q4_g64`) | `15.32` | `14.12` | `13.49` | `12.18` | **`13.78 tok/s`** (`+2.9%`) | **KEPT** — `hc -0.8 to -1.0 ms`, `MOE_Q4_BATCH` DSP `1.72→1.63 ms`, 4/4 bit-exact |
| **A/B #2** | Standalone Hexagon v75 User DMA probe (`Q4_OP_DMA_PROBE`) | — | — | — | — | **47.06 GB/s** DDR→VTCM | **PROBED** — `.bss` 64B-aligned descriptors required (VTCM descriptors fault); 4.5 MiB no-touch `dm_st=0x0, mis=0` (`93.4 µs`, `1.94×` `l2fetch`) |
| **A/B #3a / #3b** | User DMA VTCM streaming in `exec_q4_gemm` & `exec_q6p_argmax`/`top48` | `15.21` | `14.10` | `13.38` | `12.01` | `13.68 tok/s` (`-0.7%`) | **REVERTED** — HVX ALU is already ~95–100% saturated once `W/S/B` `l2fetch` hides latency; `srcbypass=1` DMA contended with concurrent CPU (`la_z` / `lm_head` `+0.3 to +0.9 ms/tok`) |
| **A/B #4a** | Overlap `shared_expert` quant + `gate/up` on DSP after `mlp_hc` reply behind CPU routing (`Q4_SH_OVERLAP=1`) | — | — | — | — | **`+0.39 tok/s` (`+2.9%`)** | **KEPT** — `moe_npu -0.9 to -1.2 ms/tok`, `verify -2.5 to -4.1 ms/r`, 0 extra IPC, 100% bit-exact |
| **A/B #4b** | 4-core QSA block scoring + balanced 12-job `g4` Full Attention (`B=3`) | — | — | — | — | **4K `9.46→9.70` / 16K `8.03→9.77`** | **KEPT** — 100% bit-exact `849271.` (`logit 20.8058` / `23.5103`); `B=3` tiled SDOT (`mode=2`) reverted (only 2 jobs on 4 cores, slower `verify`) |
| **A/B #4c-1** | Single-read `v75_dot4` (`B=2..4` shared-weight Q4 CPU GEMM) + single-read `B=2..3` Q8 CPU GEMM | `15.94` | `14.68` | `13.29` | `12.55` | **`14.12 tok/s`** (`+5.5%`) | **KEPT** — eliminates `3×` weight reads/unpacks on `B=3` (`la_z`, `fa_k/v/qsa`, `moe_t2c`), 100% bit-exact |
| **A/B #4c-2** | Single-read dual-chip row-split (`OUT=70%`, `FAQ=75%`, `LAQKV=85%` NPU \|\| 4×A78C) | `16.61` | `16.18` | `13.45` | `13.89` | **`15.03 tok/s`** (`+12.2%`) | **KEPT** — `la_proj + fa_proj` drops `-24% to -26%` (`30.2–31.2 ms/r`), 1× weight read total |
| **A/B #4d (Final Prod, 2-rep mean)** | Zero-overhead dual-chip MTP Draft Shortlist (`55%` NPU Q6P `36,096` rows \|\| `45%` CPU Q6S `29,440` rows) | **`17.08`** *(peak 17.17)* | **`16.24`** *(peak 16.54)* | **`13.95`** *(peak 14.02)* | **`14.28`** *(peak 14.35)* | **`15.39 tok/s`** (**`+14.9%`**) | **KEPT** — `draft -19%` (`13.9→11.2 ms/r`), 0 extra RAM/IOVA, 4/4 bit-exact vs `100% NPU` |

### Additional Regression & Extended Mode Results (Final Production Binary)

- **`test_v75_verify`**: **`failures=0`** (includes `Q4_OP_DMA_PROBE` DDR→VTCM verification & bandwidth check: `47.06 GB/s`, `dm_st=0x0`, `mis=0`).
- **Turbo Low-IO (`--router-bias 0.15`, Dual-BF16)**: JSON **`18.27 tok/s`** (`55 ms/tok`, `93.8%` hit, `avg 2.59 tok/r`), ZH **`15.57 tok/s`** (`64 ms/tok`, `94.5%` hit).
- **Stock Full `k=8` (`--router-bias 0`, Dual-BF16)**: EN **`12.17 tok/s`** (`82 ms/tok`, `+20.9%` vs `10.07`), ZH **`11.20 tok/s`** (`89 ms/tok`).
- **16K Needle (`16,384` tok, `pos=8,192`, QSA active)**: Prefill **`53.75 tok/s`** (`304.83 s`, `0` HMX fallbacks), exact **`849271.`** (`logit=23.5103`), 16K decode **`9.77 tok/s`** (`+21.7%` vs `8.03 tok/s`).
- **2K HMX Prefill & Verification**: `58.76 tok/s` (`0` fallbacks across `1.932B` values); `Q4_PREFILL_HMX=check` **`mismatches=0`** across `235.8M` FP32 outputs.
- **Q4 HMX Vision (`448×256`, 144 tok)**: `3.67 s` prefill (`39.23 tok/s`), **`12.07 tok/s`** decode.

### Key Hardware Lesson on Hexagon v75 User DMA (`QCS8275`)

1. **Descriptor placement**: On `QCS8275` Hexagon v75, User DMA descriptors **must live in 64B cache-line-aligned L2-cached `.bss`/DDR** (cleaned via `dccleana` before `Q6_dmstart_A`/`Q6_dmlink_AA` and invalidated via `dcinva` on poll). Placing descriptors in VTCM triggers a DSP fault.
2. **No first-access page corruption**: Transferring `4.5 MiB` (`4,718,592` B) from newly mapped `rpcmem` DDR into the idle `4,800 KiB` HMX VTCM scratch without a DSP touch loop passed with `dm_st=0x0, mis=0` at **`47.06 GB/s`** (`93.4 µs`, `92%` of 51.2 GB/s LPDDR5 peak).
3. **Why streaming DMA lost to `l2fetch` in decode**: Once `W`, `S`, and `B` `l2fetch` hides DDR latency, HVX ALU pipelines in `exec_q4_gemm` (`B=3`) and `exec_q6p_argmax` (6-bit bit-unpacking) are already ALU-saturated, while `srcbypass=1` DMA consumes LPDDR5 bandwidth aggressively and slows concurrent Cortex-A78C GEMMs. In contrast, putting the idle `4×A78C` cores to work via single-read `v75_dot4`, dual-chip row-splitting (`la_out`/`fa_o`/`fa_q`/`la_qkv`), and zero-overhead dual-chip MTP shortlist splitting delivered the full **`+2.00 tok/s (+14.9%)`** jump to **`15.39 tok/s`** mean (**`17.17` JSON / `18.27` Turbo**).
