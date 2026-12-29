#ifndef DS41_TRACE_H
#define DS41_TRACE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/resource.h>

/*
 * V9.0 / V9.2 Binary Trace Capture & Replayable Token Loader
 *   - Zero allocation & zero disk I/O during timed decode loop (all buffers pre-allocated).
 *   - 4 self-describing little-endian binary files flushed AFTER decode timing ends:
 *       1. cache_start.bin : post-prefill cache snapshot + global tick + per-layer caps/strides
 *       2. routes.bin      : per-(step, layer) routing IDs, normalized weights, qtypes, exact 4KiB aligned slice lengths
 *       3. io.bin          : per-request submit/complete timestamps, req/ret bytes, prefetch/used/error status
 *       4. tokens.bin      : full prompt & output token IDs, EOS, per-step timing, committed count, batch size
 */

#define DS41_TRACE_VERSION 1u
#define DS41_TRACE_ENDIAN  0x01020304u

typedef struct {
    char     magic[8];     /* "DS41CS01", "DS41RT01", "DS41IO01", "DS41TK01" */
    uint32_t version;
    uint32_t endian;
    uint32_t n_layers;
    uint32_t top_k;
    uint32_t record_size;
    uint32_t reserved0;
    uint64_t count;
    uint64_t overflow;
    char     model_id[16];
} ds41_trace_hdr_t;
_Static_assert(sizeof(ds41_trace_hdr_t) == 64, "ds41_trace_hdr_t must be 64 bytes");

typedef struct {
    uint64_t global_tick;
    uint64_t arena_bytes;
    uint32_t slots_per_layer;
    uint32_t n_layers;
    uint64_t slice_cap[DS41_N_LAYERS][3];
    uint64_t exp_stride[DS41_N_LAYERS][3];
    uint32_t exp_qtype[DS41_N_LAYERS][3];
} ds41_cache_meta_t;

typedef struct {
    uint16_t layer;
    uint16_t slot;
    int32_t  exp_id;
    uint32_t hits;
    uint32_t lead[3];
    uint64_t last_use;
} ds41_cache_slot_rec_t;
_Static_assert(sizeof(ds41_cache_slot_rec_t) == 32, "ds41_cache_slot_rec_t must be 32 bytes");

typedef struct {
    uint32_t step;
    int32_t  pos;
    uint16_t layer;
    uint16_t k_act;
    uint8_t  qtype[3];
    uint8_t  pad0;
    int32_t  eids[8];
    float    weights[8];
    uint32_t al_len[8][3];
    uint8_t  is_hit[8];
    uint8_t  from_pref[8];
} ds41_route_rec_t;
_Static_assert(sizeof(ds41_route_rec_t) == 192, "ds41_route_rec_t must be 192 bytes");

/* status bitmask for ds41_io_rec_t:
 *   bit 0 (1): used (demand read always 1; prefetch starts 0 and sets bit 0 when claimed)
 *   bit 1 (2): error or short read (ret_bytes != req_bytes)
 *   bit 2 (4): completed (CQE received) */
typedef struct {
    uint32_t req_id;
    uint32_t step;
    int32_t  pos;
    uint16_t layer;
    uint16_t slice_idx;
    int32_t  eid;
    uint8_t  is_prefetch;
    uint8_t  status;
    uint16_t pad0;
    uint32_t req_bytes;
    int32_t  ret_bytes;
    double   submit_us;
    double   complete_us;
} ds41_io_rec_t;
_Static_assert(sizeof(ds41_io_rec_t) == 48, "ds41_io_rec_t must be 48 bytes");

typedef struct {
    uint32_t n_prompt;
    uint32_t n_emitted;
    uint32_t n_steps;
    int32_t  first_tok;
    int32_t  eos_id;
    uint32_t hit_eos;
    double   prefill_ms;
    double   decode_ms;
    uint64_t decode_lookups;
    uint64_t decode_hits;
    uint64_t decode_ssd_bytes;
    uint64_t io_demand_bytes;
    uint64_t io_pref_issued_bytes;
    uint64_t io_pref_used_bytes;
    uint64_t io_pref_wasted_bytes;
    uint64_t io_short_reads;
} ds41_tokens_meta_t;
_Static_assert(sizeof(ds41_tokens_meta_t) == 104, "ds41_tokens_meta_t must be 104 bytes");

typedef struct {
    uint32_t step;
    int32_t  pos;
    uint32_t batch_size;
    uint32_t n_committed;
    double   step_us;
    int32_t  out_toks[4];
} ds41_step_rec_t;
_Static_assert(sizeof(ds41_step_rec_t) == 40, "ds41_step_rec_t must be 40 bytes");

typedef struct {
    int enabled;
    int in_decode;
    const char *dir;
    double t_dec0;

    uint32_t cur_step;
    int32_t  cur_pos;

    /* Cache start snapshot */
    ds41_cache_meta_t      cache_meta;
    ds41_cache_slot_rec_t *cache_slots;
    uint64_t               cache_slot_cnt;

    /* Route records */
    ds41_route_rec_t *routes;
    uint64_t          route_cap;
    uint64_t          route_cnt;
    uint64_t          route_overflow;

    /* I/O records */
    ds41_io_rec_t *ios;
    uint64_t       io_cap;
    uint64_t       io_cnt;
    uint64_t       io_overflow;

    /* Step & token records */
    ds41_step_rec_t *steps;
    uint64_t         step_cap;
    uint64_t         step_cnt;
    uint64_t         step_overflow;

    int32_t *out_ids;
    uint64_t out_cap;
    uint64_t out_cnt;
} ds41_trace_ctx_t;

static inline double ds41_peak_rss_mb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    /* Linux reports ru_maxrss in KiB */
    return (double)ru.ru_maxrss / 1024.0;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline void ds41_trace_init(ds41_trace_ctx_t *tr, const char *dir, int max_steps, int slots_per_layer) {
    memset(tr, 0, sizeof(*tr));
    if (!dir || !dir[0]) return;
    if (max_steps < 512) max_steps = 512;
    tr->enabled   = 1;
    tr->dir       = dir;
    tr->cache_slots = (ds41_cache_slot_rec_t *)calloc((size_t)DS41_N_LAYERS * (size_t)slots_per_layer,
                                                      sizeof(ds41_cache_slot_rec_t));
    tr->route_cap = (uint64_t)max_steps * DS41_N_LAYERS;
    tr->routes    = (ds41_route_rec_t *)calloc((size_t)tr->route_cap, sizeof(ds41_route_rec_t));
    tr->io_cap    = (uint64_t)max_steps * DS41_N_LAYERS * 24u;
    if (tr->io_cap < 262144u) tr->io_cap = 262144u;
    tr->ios       = (ds41_io_rec_t *)calloc((size_t)tr->io_cap, sizeof(ds41_io_rec_t));
    tr->step_cap  = (uint64_t)max_steps;
    tr->steps     = (ds41_step_rec_t *)calloc((size_t)tr->step_cap, sizeof(ds41_step_rec_t));
    tr->out_cap   = (uint64_t)max_steps * 4u + 16u;
    tr->out_ids   = (int32_t *)calloc((size_t)tr->out_cap, sizeof(int32_t));
    if (!tr->cache_slots || !tr->routes || !tr->ios || !tr->steps || !tr->out_ids) {
        fprintf(stderr, "[TRACE] Pre-allocation failed; disabling trace\n");
        tr->enabled = 0;
    }
}

static inline void ds41_trace_free(ds41_trace_ctx_t *tr) {
    free(tr->cache_slots);
    free(tr->routes);
    free(tr->ios);
    free(tr->steps);
    free(tr->out_ids);
    memset(tr, 0, sizeof(*tr));
}

static inline int32_t ds41_trace_io_submit(ds41_trace_ctx_t *tr, int layer, int eid, int slice_idx,
                                           int is_prefetch, uint32_t req_bytes, double now_us_val) {
    if (!tr->enabled || !tr->in_decode) return -1;
    uint64_t idx = __atomic_fetch_add(&tr->io_cnt, 1u, __ATOMIC_RELAXED);
    if (idx >= tr->io_cap) {
        __atomic_fetch_add(&tr->io_overflow, 1u, __ATOMIC_RELAXED);
        return -1;
    }
    ds41_io_rec_t *r = &tr->ios[idx];
    r->req_id      = (uint32_t)idx;
    r->step        = tr->cur_step;
    r->pos         = tr->cur_pos;
    r->layer       = (uint16_t)layer;
    r->slice_idx   = (uint16_t)slice_idx;
    r->eid         = eid;
    r->is_prefetch = (uint8_t)(is_prefetch ? 1u : 0u);
    r->status      = (uint8_t)(is_prefetch ? 0u : 1u);
    r->pad0        = 0;
    r->req_bytes   = req_bytes;
    r->ret_bytes   = 0;
    r->submit_us   = now_us_val - tr->t_dec0;
    r->complete_us = 0.0;
    return (int32_t)idx;
}

static inline void ds41_trace_io_mark_used(ds41_trace_ctx_t *tr, int32_t req_id) {
    if (!tr->enabled || req_id < 0 || (uint64_t)req_id >= tr->io_cap) return;
    tr->ios[req_id].status |= 1u;
}

static inline void ds41_trace_io_complete(ds41_trace_ctx_t *tr, int32_t req_id, int32_t ret_bytes, double now_us_val) {
    if (!tr->enabled || req_id < 0 || (uint64_t)req_id >= tr->io_cap) return;
    ds41_io_rec_t *r = &tr->ios[req_id];
    r->ret_bytes   = ret_bytes;
    r->complete_us = now_us_val - tr->t_dec0;
    r->status     |= 4u;
    if (ret_bytes != (int32_t)r->req_bytes) r->status |= 2u;
}

static inline void ds41_trace_make_hdr(ds41_trace_hdr_t *h, const char magic8[8],
                                       uint32_t top_k, uint32_t rec_sz, uint64_t count, uint64_t overflow) {
    memset(h, 0, sizeof(*h));
    memcpy(h->magic, magic8, 8);
    h->version     = DS41_TRACE_VERSION;
    h->endian      = DS41_TRACE_ENDIAN;
    h->n_layers    = DS41_N_LAYERS;
    h->top_k       = top_k;
    h->record_size = rec_sz;
    h->count       = count;
    h->overflow    = overflow;
    snprintf(h->model_id, sizeof(h->model_id), "DS41-V4.1-IQ2");
}

static int ds41_trace_flush_all(const ds41_trace_ctx_t *tr, uint32_t top_k,
                                const int32_t *hist, uint32_t n_prompt,
                                int32_t first_tok, int32_t eos_id, uint32_t hit_eos,
                                double pf_ms, double dec_ms,
                                uint64_t dec_lookups, uint64_t dec_hits, uint64_t dec_ssd_bytes,
                                uint64_t io_short_reads) {
    if (!tr->enabled) return 0;
    mkdir(tr->dir, 0755);
    char path[512];
    ds41_trace_hdr_t hdr;

    /* 1. cache_start.bin */
    snprintf(path, sizeof(path), "%s/cache_start.bin", tr->dir);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "[TRACE] Cannot open %s\n", path); return -1; }
    ds41_trace_make_hdr(&hdr, "DS41CS01", top_k, (uint32_t)sizeof(ds41_cache_slot_rec_t), tr->cache_slot_cnt, 0);
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(&tr->cache_meta, sizeof(tr->cache_meta), 1, f);
    fwrite(tr->cache_slots, sizeof(ds41_cache_slot_rec_t), (size_t)tr->cache_slot_cnt, f);
    fclose(f);

    /* 2. routes.bin */
    uint64_t r_cnt = (tr->route_cnt < tr->route_cap) ? tr->route_cnt : tr->route_cap;
    snprintf(path, sizeof(path), "%s/routes.bin", tr->dir);
    f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "[TRACE] Cannot open %s\n", path); return -2; }
    ds41_trace_make_hdr(&hdr, "DS41RT01", top_k, (uint32_t)sizeof(ds41_route_rec_t), r_cnt, tr->route_overflow);
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(tr->routes, sizeof(ds41_route_rec_t), (size_t)r_cnt, f);
    fclose(f);

    /* 3. io.bin + exact byte breakdown */
    uint64_t i_cnt = (tr->io_cnt < tr->io_cap) ? tr->io_cnt : tr->io_cap;
    uint64_t demand_bytes = 0, pref_iss_bytes = 0, pref_used_bytes = 0, pref_waste_bytes = 0, trace_short = 0;
    for (uint64_t i = 0; i < i_cnt; i++) {
        const ds41_io_rec_t *r = &tr->ios[i];
        if (r->status & 2u) trace_short++;
        if (r->is_prefetch) {
            pref_iss_bytes += r->req_bytes;
            if (r->status & 1u) pref_used_bytes += r->req_bytes;
            else pref_waste_bytes += r->req_bytes;
        } else {
            demand_bytes += r->req_bytes;
        }
    }
    snprintf(path, sizeof(path), "%s/io.bin", tr->dir);
    f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "[TRACE] Cannot open %s\n", path); return -3; }
    ds41_trace_make_hdr(&hdr, "DS41IO01", top_k, (uint32_t)sizeof(ds41_io_rec_t), i_cnt, tr->io_overflow);
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(tr->ios, sizeof(ds41_io_rec_t), (size_t)i_cnt, f);
    fclose(f);

    /* 4. tokens.bin */
    uint64_t s_cnt = (tr->step_cnt < tr->step_cap) ? tr->step_cnt : tr->step_cap;
    ds41_tokens_meta_t tmeta;
    memset(&tmeta, 0, sizeof(tmeta));
    tmeta.n_prompt             = n_prompt;
    tmeta.n_emitted            = (uint32_t)tr->out_cnt;
    tmeta.n_steps              = (uint32_t)s_cnt;
    tmeta.first_tok            = first_tok;
    tmeta.eos_id               = eos_id;
    tmeta.hit_eos              = hit_eos;
    tmeta.prefill_ms           = pf_ms;
    tmeta.decode_ms            = dec_ms;
    tmeta.decode_lookups       = dec_lookups;
    tmeta.decode_hits          = dec_hits;
    tmeta.decode_ssd_bytes     = dec_ssd_bytes;
    tmeta.io_demand_bytes      = demand_bytes;
    tmeta.io_pref_issued_bytes = pref_iss_bytes;
    tmeta.io_pref_used_bytes   = pref_used_bytes;
    tmeta.io_pref_wasted_bytes = pref_waste_bytes;
    tmeta.io_short_reads       = io_short_reads;

    snprintf(path, sizeof(path), "%s/tokens.bin", tr->dir);
    f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "[TRACE] Cannot open %s\n", path); return -4; }
    ds41_trace_make_hdr(&hdr, "DS41TK01", top_k, (uint32_t)sizeof(ds41_step_rec_t), s_cnt, tr->step_overflow);
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(&tmeta, sizeof(tmeta), 1, f);
    fwrite(hist, sizeof(int32_t), (size_t)n_prompt, f);
    fwrite(tr->out_ids, sizeof(int32_t), (size_t)tr->out_cnt, f);
    fwrite(tr->steps, sizeof(ds41_step_rec_t), (size_t)s_cnt, f);
    fclose(f);

    /* Reconcile routes.bin vs engine telemetry immediately */
    uint64_t rt_lookups = 0, rt_hits = 0, rt_miss_bytes = 0;
    for (uint64_t i = 0; i < r_cnt; i++) {
        const ds41_route_rec_t *rr = &tr->routes[i];
        rt_lookups += rr->k_act;
        for (int k = 0; k < rr->k_act; k++) {
            if (rr->is_hit[k]) rt_hits++;
            else rt_miss_bytes += (uint64_t)rr->al_len[k][0] + rr->al_len[k][1] + rr->al_len[k][2];
        }
    }

    printf("[TRACE] Flushed to %s: slots=%llu routes=%llu(ovf=%llu) ios=%llu(ovf=%llu) steps=%llu(ovf=%llu)\n",
           tr->dir, (unsigned long long)tr->cache_slot_cnt,
           (unsigned long long)r_cnt, (unsigned long long)tr->route_overflow,
           (unsigned long long)i_cnt, (unsigned long long)tr->io_overflow,
           (unsigned long long)s_cnt, (unsigned long long)tr->step_overflow);
    printf("[TRACE-RECONCILE] lookups: eng=%llu rt=%llu (diff=%lld) | hits: eng=%llu rt=%llu (diff=%lld) | ssd_bytes: eng=%llu rt_miss=%llu io_used=%llu (diff_rt=%lld diff_io=%lld) | pref_wasted=%llu | short_reads=%llu(tr=%llu)\n",
           (unsigned long long)dec_lookups, (unsigned long long)rt_lookups, (long long)(dec_lookups - rt_lookups),
           (unsigned long long)dec_hits, (unsigned long long)rt_hits, (long long)(dec_hits - rt_hits),
           (unsigned long long)dec_ssd_bytes, (unsigned long long)rt_miss_bytes,
           (unsigned long long)(demand_bytes + pref_used_bytes),
           (long long)(dec_ssd_bytes - rt_miss_bytes),
           (long long)(dec_ssd_bytes - (demand_bytes + pref_used_bytes)),
           (unsigned long long)pref_waste_bytes,
           (unsigned long long)io_short_reads, (unsigned long long)trace_short);
    return 0;
}

typedef struct {
    ds41_tokens_meta_t meta;
    int32_t *prompt_ids;
    int32_t *output_ids;
} ds41_replay_tokens_t;

static int ds41_load_replay_tokens(const char *path, ds41_replay_tokens_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[REPLAY] Cannot open %s\n", path); return -1; }
    ds41_trace_hdr_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "DS41TK01", 8) != 0 ||
        hdr.version != DS41_TRACE_VERSION || hdr.endian != DS41_TRACE_ENDIAN) {
        fprintf(stderr, "[REPLAY] Invalid tokens.bin header in %s\n", path);
        fclose(f);
        return -2;
    }
    if (fread(&out->meta, sizeof(out->meta), 1, f) != 1) { fclose(f); return -3; }
    out->prompt_ids = (int32_t *)malloc((size_t)out->meta.n_prompt * sizeof(int32_t));
    out->output_ids = (int32_t *)malloc((size_t)out->meta.n_emitted * sizeof(int32_t));
    if (!out->prompt_ids || !out->output_ids ||
        fread(out->prompt_ids, sizeof(int32_t), (size_t)out->meta.n_prompt, f) != out->meta.n_prompt ||
        fread(out->output_ids, sizeof(int32_t), (size_t)out->meta.n_emitted, f) != out->meta.n_emitted) {
        fprintf(stderr, "[REPLAY] Truncated tokens.bin in %s\n", path);
        free(out->prompt_ids); free(out->output_ids);
        memset(out, 0, sizeof(*out));
        fclose(f);
        return -4;
    }
    fclose(f);
    return 0;
}

#endif /* DS41_TRACE_H */
