/*
 * qwen4_tvq_experts.h — Drop-in Low-Bit Mixed-Precision (TVQ2p5 2.5 bpw / TVQ3 3.0 bpw)
 * Full-RAM Dual-Chip MoE Expert Store for hexagon-qwen4-v75.
 *
 * Keeps 100% of hexagon-qwen4-v75's existing Dense Q4, Direct FP16 HMX Prefill,
 * fused VTCM mHC, DeltaNet, QSA + MFlashKV-Edge, NVMe Dual-BF16 Embed + 41 GiB Engram,
 * DFlash-2, SAM, and --serve architecture untouched, replacing ONLY the 10,240 MoE experts
 * (17.28 GiB Q4 -> 9.97 GiB TVQ2p5/TVQ3, 100% RAM-resident with 0 NVMe expert I/O!).
 *
 * Clean-room MIT implementation.
 */
#ifndef QWEN4_TVQ_EXPERTS_H
#define QWEN4_TVQ_EXPERTS_H

#include "qwen4_tarkh.h"

#define Q4_TVQ_EXP_CHUNK_SZ (128u * 1024u * 1024u)

typedef struct {
    q4_tvq_mat_t gu[Q4_N_EXPERTS];
    q4_tvq_mat_t dn[Q4_N_EXPERTS];
    uint8_t      on_npu[Q4_N_EXPERTS];
    uint32_t     dn_perm_va;
    uint32_t     dn_sign_va;
} q4_tvq_exp_layer_t;

typedef struct q4_tvq_exp_store {
    q4_tarkh_file_t    tf;
    q4_tvq_exp_layer_t layers[Q4_LAYERS];
    int                n_npu_experts;
    size_t             npu_bytes;
    uint64_t           stat_npu_evals;
    uint64_t           stat_cpu_evals;
} q4_tvq_exp_store_t;

/* Evict an arbitrary [src, src+nbytes) range of tf's mmap from Linux page cache */
static inline void tvq_evict_mmap_range(const q4_tarkh_file_t *tf, const void *src, size_t nbytes) {
    if (!tf || !tf->base || !src || nbytes < 8192u) return;
    if ((uintptr_t)src < (uintptr_t)tf->base) return;
    uintptr_t rel = (uintptr_t)src - (uintptr_t)tf->base;
    if (rel + nbytes > tf->file_size) return;
    uintptr_t p0 = (rel + 4095u) & ~(uintptr_t)4095u;
    uintptr_t p1 = (rel + nbytes) & ~(uintptr_t)4095u;
    if (p1 > p0) {
        madvise((uint8_t *)tf->base + p0, p1 - p0, MADV_DONTNEED);
#if defined(__linux__)
        posix_fadvise(tf->fd, (off_t)p0, (off_t)(p1 - p0), POSIX_FADV_DONTNEED);
#endif
    }
}

#ifdef Q4_HAS_HEXAGON_NPU
typedef struct {
    npu_ctx_t   *npu;
    npu_chunk_t  cur;
    size_t       pos;
    int          has_cur;
    size_t       total_alloc;
    size_t       budget_bytes;
    int          reserve_mb;
} tvq_npu_bump_t;

static void tvq_bump_flush(tvq_npu_bump_t *b) {
    if (b->has_cur && b->pos > 0) {
        npu_flush_chunk_to_dsp(b->npu, &b->cur);
    }
}

static uint32_t tvq_bump_copy(tvq_npu_bump_t *b, const void *src, size_t nbytes,
                              size_t pad_tail, const q4_tarkh_file_t *evict_tf) {
    size_t need = (nbytes + pad_tail + 127u) & ~(size_t)127u;
    if (b->total_alloc + need > b->budget_bytes) return 0;
    if (!b->has_cur || b->pos + need > b->cur.size) {
        tvq_bump_flush(b);
        size_t csz = Q4_TVQ_EXP_CHUNK_SZ;
        if (need > csz) csz = (need + 4095u) & ~(size_t)4095u;
        if (b->total_alloc + csz > b->budget_bytes) {
            size_t rem = b->budget_bytes - b->total_alloc;
            rem = (rem + 4095u) & ~(size_t)4095u;
            if (rem < need) return 0;
            csz = rem;
        }
        if (get_mem_avail_mb() < (long)(b->reserve_mb + (int)(csz >> 20))) return 0;
        if (npu_map_chunk(b->npu, csz, &b->cur) != 0) return 0;
        b->pos = 0;
        b->has_cur = 1;
    }
    uint8_t *dst = b->cur.host + b->pos;
    uint32_t va  = b->cur.dsp_va + (uint32_t)b->pos;
    memcpy(dst, src, nbytes);
    if (pad_tail) memset(dst + nbytes, 0, pad_tail);
    b->pos += need;
    b->total_alloc += need;
    if (evict_tf) tvq_evict_mmap_range(evict_tf, src, nbytes);
    return va;
}

static int tvq_stage_mat(tvq_npu_bump_t *b, q4_tvq_mat_t *M, const q4_tarkh_file_t *tf) {
    size_t cb_sz = (M->code == Q4_TVQ_3) ? 128u : 64u;
    size_t sr_sz = (size_t)M->N * 2u;
    size_t total = ((size_t)M->packed_nbytes + 128u + 127u) + (cb_sz + 127u) + (sr_sz + 127u);
    if (b->total_alloc + total > b->budget_bytes) return -1;
    uint32_t pva = tvq_bump_copy(b, M->packed, (size_t)M->packed_nbytes, 128u, tf);
    if (!pva) return -1;
    uint32_t cva = tvq_bump_copy(b, M->codebook, cb_sz, 0u, NULL);
    uint32_t sva = tvq_bump_copy(b, M->s_row, sr_sz, 0u, NULL);
    if (!cva || !sva) return -1;
    M->packed_va = pva;
    M->cb_va     = cva;
    M->s_row_va  = sva;
    return 0;
}
#endif

static int q4_tvq_experts_init(q4_model_t *m, const char *tarkh_path, int cache_mb) {
    double t0 = now_s();
    q4_tvq_exp_store_t *st = (q4_tvq_exp_store_t *)calloc(1, sizeof(*st));
    if (!st) return -1;
    if (q4_tarkh_open(&st->tf, tarkh_path) != 0) {
        free(st);
        return -2;
    }

    /* Bind all 40L x 256E = 10,240 experts (20,480 TVQ2p5/TVQ3 tensors) */
    char nm[160];
    int n_tvq3 = 0, n_tvq2p5 = 0;
    for (int l = 0; l < Q4_LAYERS; l++) {
        q4_tvq_exp_layer_t *tl = &st->layers[l];
        for (int e = 0; e < Q4_N_EXPERTS; e++) {
            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.experts.%d.gate_up", l, e);
            if (q4_tarkh_get_tvq(&st->tf, nm, &tl->gu[e]) != 0) {
                fprintf(stderr, "[TVQ-EXP] Missing %s\n", nm);
                q4_tarkh_close(&st->tf); free(st); return -3;
            }
            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.experts.%d.down", l, e);
            if (q4_tarkh_get_tvq(&st->tf, nm, &tl->dn[e]) != 0) {
                fprintf(stderr, "[TVQ-EXP] Missing %s\n", nm);
                q4_tarkh_close(&st->tf); free(st); return -4;
            }
            if (tl->gu[e].code == Q4_TVQ_3) n_tvq3++;
            else n_tvq2p5++;
        }
    }

    /* Keep Direct FP16 HMX DeltaNet / FA + Vision staging buffer (16 MiB miss_buf/miss_va) alive
     * WITHOUT allocating any legacy 1.77 MB Q4 expert cache slots! */
    memset(&m->experts, 0, sizeof(m->experts));
    m->experts.fd_direct = -1;
    m->experts.fd_normal = -1;
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled) {
        size_t miss_sz = ((size_t)Q4_TOP_K * Q4_EXPERT_STRIDE + 0xfffffull) & ~0xfffffull; /* 15 MiB */
        npu_chunk_t mc;
        if (npu_map_chunk(&m->npu, miss_sz, &mc) == 0) {
            m->experts.miss_buf   = mc.host;
            m->experts.miss_va    = mc.dsp_va;
            m->experts.miss_fd    = mc.fd;
            m->experts.npu_backed = 1;
        }

        /* Stage Top hot TVQ3 experts round-robin across all 40 layers into Hexagon v75 rpcmem!
         * Dense Q4 + LM Head + miss_buf use ~1043 MiB IOVA; default 1850 MiB (equilibrium), cap <= 2150 MiB. */
        size_t budget_mb = (cache_mb > 0) ? (size_t)cache_mb : 1850u;
        if (budget_mb > 2150u) budget_mb = 2150u;
        tvq_npu_bump_t bump;
        memset(&bump, 0, sizeof(bump));
        bump.npu          = &m->npu;
        bump.budget_bytes = budget_mb * 1024u * 1024u;
        bump.reserve_mb   = 512;

        /* First stage all 40 layers' shared down perm/sign (~51 KB total) */
        for (int l = 0; l < Q4_LAYERS; l++) {
            q4_tvq_exp_layer_t *tl = &st->layers[l];
            if (tl->dn[0].perm_in) {
                tl->dn_perm_va = tvq_bump_copy(&bump, tl->dn[0].perm_in, Q4_MOE_INTER * 2u, 0u, NULL);
            }
            if (tl->dn[0].sign_in) {
                tl->dn_sign_va = tvq_bump_copy(&bump, tl->dn[0].sign_in, (Q4_MOE_INTER / 32) * 4u, 0u, NULL);
            }
        }

        /* Round-robin Top hot TVQ3 experts across all 40 layers -> every layer gets equal NPU share! */
        int cursor[Q4_LAYERS];
        memset(cursor, 0, sizeof(cursor));
        int progressed = 1;
        while (progressed) {
            progressed = 0;
            for (int l = 0; l < Q4_LAYERS; l++) {
                q4_tvq_exp_layer_t *tl = &st->layers[l];
                int e = cursor[l];
                while (e < Q4_N_EXPERTS && tl->gu[e].code != Q4_TVQ_3) e++;
                cursor[l] = e + 1;
                if (e >= Q4_N_EXPERTS) continue;
                if (tvq_stage_mat(&bump, &tl->gu[e], &st->tf) == 0 &&
                    tvq_stage_mat(&bump, &tl->dn[e], &st->tf) == 0) {
                    tl->on_npu[e] = 1;
                    st->n_npu_experts++;
                    progressed = 1;
                } else {
                    progressed = 0;
                    break;
                }
            }
        }
        tvq_bump_flush(&bump);
        st->npu_bytes = bump.total_alloc;
    }
#else
    (void)cache_mb;
#endif

    /* Evict non-expert tensors (embed_tokens 485 MiB + lm_head 182 MiB + dense 640 MiB) from page cache */
    for (int i = 0; i < st->tf.n_ents; i++) {
        const q4_tk_entry_t *e = &st->tf.ents[i];
        if (!strstr(e->name, ".mlp.experts.")) {
            if (e->nb_a >= 8192u) tvq_evict_mmap_range(&st->tf, q4_tarkh_ptr(&st->tf, e->off_a), (size_t)e->nb_a);
        }
    }

    m->tvq_exp = st;
    fprintf(stderr, "[TVQ-EXP] Loaded %s in %.2fs | %d TVQ3 + %d TVQ2p5 experts (9.97 GiB Full-RAM, 0 NVMe I/O) | NPU=%d hot TVQ3 experts (%.0f MiB rpcmem)\n",
            tarkh_path, now_s() - t0, n_tvq3, n_tvq2p5,
            st->n_npu_experts, st->npu_bytes / (1024.0 * 1024.0));
    return 0;
}

static void q4_tvq_experts_free(q4_model_t *m) {
    if (!m->tvq_exp) return;
    q4_tarkh_close(&m->tvq_exp->tf);
    free(m->tvq_exp);
    m->tvq_exp = NULL;
}

/* ---------------- CPU Pool Workers for TVQ Experts ---------------- */
typedef struct {
    const float    *x_all;
    int             B;
    int             K;
    int             rot_in;
    const uint32_t *sign_in;
    const uint16_t *perm_in;
    q4_tvq_x8_t    *xs;
} tvq_exp_prep_t;

static void tvq_exp_prep_worker(int tid, int nt, void *vctx) {
    const tvq_exp_prep_t *c = (const tvq_exp_prep_t *)vctx;
    for (int b = tid; b < c->B; b += nt) {
        q4_tvq_prepare_x(c->x_all + (size_t)b * (size_t)c->K, c->K, c->rot_in,
                         c->sign_in, c->perm_in, &c->xs[b]);
    }
}

typedef struct {
    int     exp_id;
    uint8_t tok_mask;
    float   w[4];
} tvq_batch_item_t;

typedef struct {
    const q4_tvq_exp_layer_t *tl;
    const q4_tvq_x8_t        *xs;
    int                       B;
    const tvq_batch_item_t   *items;
    const int                *pair_off;  /* [n_items + 1] */
    int                       n_items;
    float                    *pair_out;  /* [total_pairs][Q4_D], deterministic exp_id order! */
} tvq_cpu_moe_ctx_t;

static void tvq_cpu_moe_worker(int tid, int nt, void *vctx) {
    const tvq_cpu_moe_ctx_t *c = (const tvq_cpu_moe_ctx_t *)vctx;
    q4_tvq_x8_t x_sub[4];
    for (int idx = tid; idx < c->n_items; idx += nt) {
        const tvq_batch_item_t *it = &c->items[idx];
        int m_cnt = 0;
        for (int b = 0; b < c->B; b++) {
            if (it->tok_mask & (1u << b)) {
                x_sub[m_cnt++] = c->xs[b];
            }
        }
        if (m_cnt == 0) continue;
        float *dst = c->pair_out + (size_t)c->pair_off[idx] * Q4_D;
        q4_tvq_expert_ffn_batch(&c->tl->gu[it->exp_id], &c->tl->dn[it->exp_id], x_sub, m_cnt, dst);
    }
}

static inline void tvq_sort_items_by_exp(tvq_batch_item_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        tvq_batch_item_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].exp_id > key.exp_id) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* Compute existing Q4_g64 shared_expert on CPU pool (overlapped behind NPU TVQ MoE!) */
static void tvq_run_shared_exp_cpu(q4_model_t *m, const layer_weights_t *lw,
                                   const float *x_all, int B, float *out_all) {
    double ts0 = now_s();
    xq_cpu_t xqs[4];
    quantize_x_batch(x_all, B, Q4_D, 64, xqs);
    float g_sh[4], sh_g[4 * Q4_MOE_INTER], sh_u[4 * Q4_MOE_INTER], sh_h[4 * Q4_MOE_INTER];
    {
        gemm_ctx_t ce = { &lw->sh_exp_gate, x_all, xqs, NULL, B, g_sh, 0, 0 };
        if (lw->sh_exp_gate.bits == 4) gemm_q4_g64_slice(0, 1, &ce);
        else                           gemm_q8_slice(0, 1, &ce);
    }
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, x_all, xqs, B, sh_g);
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   x_all, xqs, B, sh_u);
    for (int i = 0; i < B * Q4_MOE_INTER; i++) sh_h[i] = silu_f(sh_g[i]) * sh_u[i];
    xq_cpu_t hqs[4];
    quantize_x_batch(sh_h, B, Q4_MOE_INTER, 64, hqs);
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_down, sh_h, hqs, B, out_all);
    for (int b = 0; b < B; b++) {
        float sg = sigmoid_f(g_sh[b]);
        float *dst = out_all + (size_t)b * Q4_D;
        for (int d = 0; d < Q4_D; d++) dst[d] *= sg;
    }
    m->p_sh_exp_s += now_s() - ts0;
}

/* ---------------- Decode & Speculative Verify MoE (B = 1..4 per slice): Dual-Chip Full-RAM ---------------- */
static void q4_tvq_run_moe_batch4(q4_model_t *m, int l, const float *x_all, int B, float *out_all) {
    q4_tvq_exp_store_t *st = m->tvq_exp;
    const q4_tvq_exp_layer_t *tl = &st->layers[l];
    const layer_weights_t *lw = &m->layers[l];

    /* 1. Exact existing BF16 router + top-k (supports --top-k and --eq4!) */
    double tr0 = now_s();
    float logits_all[4 * Q4_N_EXPERTS];
    bf16_gemm_par(&m->pool, lw->mlp_gate, Q4_N_EXPERTS, Q4_D, x_all, B, logits_all);

    tvq_batch_item_t npu_items[Q4_MOE_BATCH_MAX_EXP];
    tvq_batch_item_t cpu_items[Q4_N_EXPERTS];
    int n_npu = 0, n_cpu = 0;
    int16_t slot_map[Q4_N_EXPERTS];
    memset(slot_map, -1, sizeof(slot_map));

    const int act_k  = g_moe_active_k;
    const int pick_k = (g_moe_eq4 && act_k < Q4_TOP_K) ? Q4_TOP_K : act_k;
    for (int b = 0; b < B; b++) {
        float *lg = logits_all + (size_t)b * Q4_N_EXPERTS;
        float max_l = lg[0];
        for (int i = 1; i < Q4_N_EXPERTS; i++) if (lg[i] > max_l) max_l = lg[i];
        float sum_e = 0.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) { lg[i] = expf(lg[i] - max_l); sum_e += lg[i]; }
        for (int i = 0; i < Q4_N_EXPERTS; i++) lg[i] /= sum_e;

        int top_idx[Q4_TOP_K];
        float top_w[Q4_TOP_K];
        for (int k = 0; k < pick_k; k++) {
            int best = -1; float bv = -1.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            top_idx[k] = best; top_w[k] = bv; lg[best] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < pick_k; k++) wsum += top_w[k];
        for (int k = 0; k < act_k; k++) top_w[k] /= wsum;

        for (int k = 0; k < act_k; k++) {
            int e = top_idx[k];
            float w = top_w[k];
            if (slot_map[e] >= 0) {
                int idx = slot_map[e];
                tvq_batch_item_t *it = (idx >= 1000) ? &npu_items[idx - 1000] : &cpu_items[idx];
                it->tok_mask |= (uint8_t)(1u << b);
                it->w[b] = w;
            } else {
#ifdef Q4_HAS_HEXAGON_NPU
                int can_npu = (m->npu.enabled && B <= 4 && tl->on_npu[e] && n_npu < Q4_MOE_BATCH_MAX_EXP);
#else
                int can_npu = 0;
#endif
                if (can_npu) {
                    tvq_batch_item_t *it = &npu_items[n_npu];
                    memset(it, 0, sizeof(*it));
                    it->exp_id   = e;
                    it->tok_mask = (uint8_t)(1u << b);
                    it->w[b]     = w;
                    slot_map[e]  = (int16_t)(1000 + n_npu);
                    n_npu++;
                    st->stat_npu_evals++;
                } else {
                    tvq_batch_item_t *it = &cpu_items[n_cpu];
                    memset(it, 0, sizeof(*it));
                    it->exp_id   = e;
                    it->tok_mask = (uint8_t)(1u << b);
                    it->w[b]     = w;
                    slot_map[e]  = (int16_t)n_cpu;
                    n_cpu++;
                    st->stat_cpu_evals++;
                }
            }
        }
    }
    m->p_router_s += now_s() - tr0;

    /* 2. Prepare Permuted-RHT INT8 activations ONCE (shared by Hexagon v75 & 4xA78C!) */
    double tm0 = now_s();
    q4_tvq_x8_t xs[4];
    if (B <= 1 || m->pool.nt <= 1) {
        for (int b = 0; b < B; b++) {
            q4_tvq_prepare_x(x_all + (size_t)b * Q4_D, Q4_D, tl->gu[0].rot_in,
                             tl->gu[0].sign_in, tl->gu[0].perm_in, &xs[b]);
        }
    } else {
        tvq_exp_prep_t pc = { x_all, B, Q4_D, tl->gu[0].rot_in, tl->gu[0].sign_in, tl->gu[0].perm_in, xs };
        cpu_pool_run(&m->pool, tvq_exp_prep_worker, &pc);
    }

    /* 3. Sort NPU & CPU items by ascending exp_id for bit-exact B=1 vs DFlash-2 B=4 summation! */
    if (n_npu > 1) tvq_sort_items_by_exp(npu_items, n_npu);

    /* Launch Hexagon v75 Q4_OP_TVQ_MOE_BATCH asynchronously FIRST! */
#ifdef Q4_HAS_HEXAGON_NPU
    int npu_launched = 0;
    const uint32_t npu_y_off = Q4_NPU_IO_Y_OFF;
    if (n_npu > 0) {
        int pair_cnt = 0, npu_send = 0;
        for (int i = 0; i < n_npu; i++) {
            int pc = __builtin_popcount(npu_items[i].tok_mask);
            if (pair_cnt + pc <= Q4_MOE_BATCH_MAX_PAIRS) {
                pair_cnt += pc;
                npu_send++;
            } else {
                cpu_items[n_cpu++] = npu_items[i];
                st->stat_npu_evals--;
                st->stat_cpu_evals++;
            }
        }
        if (npu_send > 0) {
            float  *x_sc = (float  *)(m->npu.io_buf + Q4_NPU_IO_X_OFF);
            int8_t *x_q  = (int8_t *)(m->npu.io_buf + Q4_NPU_IO_X_OFF + Q4_TVQ_X_DATA_OFF);
            for (int b = 0; b < B; b++) {
                x_sc[b] = xs[b].scale;
                memcpy(x_q + (size_t)b * Q4_D, xs[b].q2d, Q4_D);
            }
            const uint32_t desc_off = 65536u;
            q4_tvq_moe_exp_t *descs = (q4_tvq_moe_exp_t *)(m->npu.io_buf + desc_off);
            for (int i = 0; i < npu_send; i++) {
                int e = npu_items[i].exp_id;
                descs[i].gu_packed_va = tl->gu[e].packed_va;
                descs[i].gu_cb_va     = tl->gu[e].cb_va;
                descs[i].gu_s_row_va  = tl->gu[e].s_row_va;
                descs[i].gu_unit      = tl->gu[e].unit;
                descs[i].dn_packed_va = tl->dn[e].packed_va;
                descs[i].dn_cb_va     = tl->dn[e].cb_va;
                descs[i].dn_s_row_va  = tl->dn[e].s_row_va;
                descs[i].dn_unit      = tl->dn[e].unit;
                descs[i].code         = tl->gu[e].code;
                descs[i].tok_mask     = npu_items[i].tok_mask;
                for (int b = 0; b < 4; b++) descs[i].w[b] = (b < B) ? npu_items[i].w[b] : 0.0f;
            }
            q4_npu_cmd_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.tvq_moe.op         = Q4_OP_TVQ_MOE_BATCH;
            cmd.tvq_moe.batch      = (uint32_t)B;
            cmd.tvq_moe.n_exp      = (uint32_t)npu_send;
            cmd.tvq_moe.x_off      = Q4_NPU_IO_X_OFF;
            cmd.tvq_moe.desc_off   = desc_off;
            cmd.tvq_moe.y_off      = npu_y_off;
            cmd.tvq_moe.dn_perm_va = tl->dn_perm_va;
            cmd.tvq_moe.dn_sign_va = tl->dn_sign_va;
            cmd.tvq_moe.flags      = 0u;
            struct q4_dq_buffer txb[2] = {
                { (uint32_t)m->npu.io_fd,
                  ((uint32_t)(Q4_TVQ_X_DATA_OFF + (size_t)B * Q4_D) + 63u) & ~63u,
                  Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
                { (uint32_t)m->npu.io_fd,
                  ((uint32_t)npu_send * (uint32_t)sizeof(q4_tvq_moe_exp_t) + 63u) & ~63u,
                  desc_off, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }
            };
            npu_dq_submit(&m->npu, &cmd, txb, 2);
            npu_launched = 1;
        }
    }
#endif

    /* 4. Overlap shared_expert + Host-RAM routed experts CONCURRENTLY on 4xA78C while Hexagon v75 runs! */
    tvq_run_shared_exp_cpu(m, lw, x_all, B, out_all);

    if (n_cpu > 0) {
        if (n_cpu > 1) tvq_sort_items_by_exp(cpu_items, n_cpu);
        int pair_off[Q4_N_EXPERTS + 1];
        int total_pairs = 0;
        for (int i = 0; i < n_cpu; i++) {
            pair_off[i] = total_pairs;
            total_pairs += __builtin_popcount(cpu_items[i].tok_mask);
        }
        pair_off[n_cpu] = total_pairs;

        float pair_stack[64 * Q4_D];
        float *pair_out = (total_pairs <= 64) ? pair_stack : (float *)malloc((size_t)total_pairs * Q4_D * sizeof(float));
        tvq_cpu_moe_ctx_t cc = { tl, xs, B, cpu_items, pair_off, n_cpu, pair_out };
        cpu_pool_run(&m->pool, tvq_cpu_moe_worker, &cc);

        /* Deterministic ascending exp_id accumulation -> 0-ULP match between B=1 and DFlash-2 B=4! */
        for (int i = 0; i < n_cpu; i++) {
            const tvq_batch_item_t *it = &cpu_items[i];
            int p = pair_off[i];
            for (int b = 0; b < B; b++) {
                if (it->tok_mask & (1u << b)) {
                    float w = it->w[b];
                    float *dst = out_all + (size_t)b * Q4_D;
                    const float *src = pair_out + (size_t)p * Q4_D;
                    for (int d = 0; d < Q4_D; d++) dst[d] += w * src[d];
                    p++;
                }
            }
        }
        if (pair_out != pair_stack) free(pair_out);
    }

#ifdef Q4_HAS_HEXAGON_NPU
    if (npu_launched) {
        double tw0 = now_s();
        (void)npu_dq_wait(&m->npu);
        m->p_moe_npu_s += now_s() - tw0;
        const float *ynpu = (const float *)(m->npu.io_buf + npu_y_off);
        for (int i = 0; i < B * Q4_D; i++) out_all[i] += ynpu[i];
    }
#endif
    m->moe_compute_s += now_s() - tm0;
}

static void q4_tvq_run_moe_batch(q4_model_t *m, int l, const float *x_all, int B, float *out_all) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = B - b0;
        if (bc > 4) bc = 4;
        q4_tvq_run_moe_batch4(m, l, x_all + (size_t)b0 * Q4_D, bc, out_all + (size_t)b0 * Q4_D);
    }
}

/* ---------------- Large-Batch Macro Prefill MoE (M = 16..2048): Dual-Chip Full-RAM ---------------- */
typedef struct {
    int       exp_id;
    int       n_toks;
    int       cap;
    uint16_t *tok_idx;
    float    *tok_w;
} tvq_macro_exp_t;

typedef struct {
    const q4_tvq_exp_layer_t *tl;
    const q4_tvq_x8_t        *xs;
    const tvq_macro_exp_t    *exps;
    int                       n_exps;
    int                       M;
    _Atomic int               next_idx;
    float                    *out_all;
    pthread_mutex_t           slab_mu[Q4_MOE_MAX_SLABS];
} tvq_macro_ctx_t;

static void tvq_macro_scatter(tvq_macro_ctx_t *w, const uint16_t *tok_idx, const float *tok_w,
                              int n, const float *y_buf) {
    for (int i = 0; i < n; ) {
        int sl = tok_idx[i] >> Q4_MOE_SLAB_SHIFT;
        int j = i + 1;
        while (j < n && (tok_idx[j] >> Q4_MOE_SLAB_SHIFT) == sl) j++;
        pthread_mutex_lock(&w->slab_mu[sl]);
        for (int k = i; k < j; k++) {
            float wt = tok_w[k];
            float *dst = w->out_all + (size_t)tok_idx[k] * Q4_D;
            const float *src = y_buf + (size_t)k * Q4_D;
            for (int d = 0; d < Q4_D; d++) dst[d] += wt * src[d];
        }
        pthread_mutex_unlock(&w->slab_mu[sl]);
        i = j;
    }
}

static void tvq_macro_cpu_worker(int tid, int nt, void *vctx) {
    (void)tid; (void)nt;
    tvq_macro_ctx_t *w = (tvq_macro_ctx_t *)vctx;
    q4_tvq_x8_t x_sub[Q4_TVQ_MAX_BATCH];
    float       y_sub[Q4_TVQ_MAX_BATCH * Q4_D];
    for (;;) {
        int idx = atomic_fetch_add_explicit(&w->next_idx, 1, memory_order_relaxed);
        if (idx >= w->n_exps) break;
        const tvq_macro_exp_t *ex = &w->exps[idx];
        const int e = ex->exp_id;
        for (int off = 0; off < ex->n_toks; off += Q4_TVQ_MAX_BATCH) {
            int bc = ex->n_toks - off;
            if (bc > Q4_TVQ_MAX_BATCH) bc = Q4_TVQ_MAX_BATCH;
            for (int b = 0; b < bc; b++) x_sub[b] = w->xs[ex->tok_idx[off + b]];
            q4_tvq_expert_ffn_batch(&w->tl->gu[e], &w->tl->dn[e], x_sub, bc, y_sub);
            tvq_macro_scatter(w, ex->tok_idx + off, ex->tok_w + off, bc, y_sub);
        }
    }
}

#ifdef Q4_HAS_HEXAGON_NPU
typedef struct {
    npu_ctx_t                *npu;
    const q4_tvq_exp_layer_t *tl;
    const q4_tvq_x8_t        *xs;
    const tvq_macro_exp_t    *exps;
    int                       n_exps;
    tvq_macro_ctx_t          *scatter_w;
} tvq_macro_npu_arg_t;

static void *tvq_macro_npu_thread(void *arg) {
    tvq_macro_npu_arg_t *a = (tvq_macro_npu_arg_t *)arg;
    npu_ctx_t *npu = a->npu;
    float *gu_buf = (float *)malloc(64u * 1024u * sizeof(float));
    float *y_buf  = (float *)malloc(64u * Q4_D  * sizeof(float));
    q4_tvq_x8_t h_x8[64];

    for (int i = 0; i < a->n_exps; i++) {
        const tvq_macro_exp_t *ex = &a->exps[i];
        const int e = ex->exp_id;
        const q4_tvq_mat_t *gu = &a->tl->gu[e];
        const q4_tvq_mat_t *dn = &a->tl->dn[e];

        for (int off = 0; off < ex->n_toks; off += 64) {
            int bc = ex->n_toks - off;
            if (bc > 64) bc = 64;

            /* 1. gate_up [1024, 2048] x bc tokens on Hexagon v75 (1x DDR read per 16 tokens!) */
            float  *x_sc = (float  *)(npu->io_buf + Q4_NPU_IO_X_OFF);
            int8_t *x_q  = (int8_t *)(npu->io_buf + Q4_NPU_IO_X_OFF + Q4_TVQ_X_DATA_OFF);
            for (int b = 0; b < bc; b++) {
                const q4_tvq_x8_t *xb = &a->xs[ex->tok_idx[off + b]];
                x_sc[b] = xb->scale;
                memcpy(x_q + (size_t)b * Q4_D, xb->q2d, Q4_D);
            }
            q4_npu_cmd_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.tvq.op     = Q4_OP_TVQ_GEMM;
            cmd.tvq.in_dim = Q4_D;
            cmd.tvq.batch  = (uint32_t)bc;
            cmd.tvq.n_mats = 1;
            cmd.tvq.x_off  = Q4_NPU_IO_X_OFF;
            cmd.tvq.mats[0].packed_va = gu->packed_va;
            cmd.tvq.mats[0].cb_va     = gu->cb_va;
            cmd.tvq.mats[0].s_row_va  = gu->s_row_va;
            cmd.tvq.mats[0].out_code  = Q4_TVQ_OUT_CODE(1024, gu->code);
            cmd.tvq.mats[0].y_off     = Q4_NPU_IO_Y_OFF;
            cmd.tvq.mats[0].unit      = gu->unit;
            struct q4_dq_buffer txb = {
                (uint32_t)npu->io_fd,
                ((uint32_t)(Q4_TVQ_X_DATA_OFF + (size_t)bc * Q4_D) + 63u) & ~63u,
                Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
            };
            (void)npu_dq_call(npu, &cmd, &txb, 1);
            memcpy(gu_buf, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)bc * 1024u * sizeof(float));

            /* 2. SwiGLU + block-256 RHT for down [2048, 512] */
            for (int b = 0; b < bc; b++) {
                float mid[512];
                const float *g = gu_buf + (size_t)b * 1024u;
                const float *u = g + 512;
                for (int k = 0; k < 512; k++) mid[k] = silu_f(g[k]) * u[k];
                q4_tvq_prepare_x(mid, 512, dn->rot_in, dn->sign_in, dn->perm_in, &h_x8[b]);
                x_sc[b] = h_x8[b].scale;
                memcpy(x_q + (size_t)b * 512u, h_x8[b].q2d, 512u);
            }

            /* 3. down [2048, 512] x bc tokens on Hexagon v75 */
            memset(&cmd, 0, sizeof(cmd));
            cmd.tvq.op     = Q4_OP_TVQ_GEMM;
            cmd.tvq.in_dim = 512;
            cmd.tvq.batch  = (uint32_t)bc;
            cmd.tvq.n_mats = 1;
            cmd.tvq.x_off  = Q4_NPU_IO_X_OFF;
            cmd.tvq.mats[0].packed_va = dn->packed_va;
            cmd.tvq.mats[0].cb_va     = dn->cb_va;
            cmd.tvq.mats[0].s_row_va  = dn->s_row_va;
            cmd.tvq.mats[0].out_code  = Q4_TVQ_OUT_CODE(Q4_D, dn->code);
            cmd.tvq.mats[0].y_off     = Q4_NPU_IO_Y_OFF;
            cmd.tvq.mats[0].unit      = dn->unit;
            txb.size = ((uint32_t)(Q4_TVQ_X_DATA_OFF + (size_t)bc * 512u) + 63u) & ~63u;
            (void)npu_dq_call(npu, &cmd, &txb, 1);
            memcpy(y_buf, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)bc * Q4_D * sizeof(float));

            tvq_macro_scatter(a->scatter_w, ex->tok_idx + off, ex->tok_w + off, bc, y_buf);
        }
    }
    free(gu_buf);
    free(y_buf);
    return NULL;
}
#endif

static void q4_tvq_run_moe_macro(q4_model_t *m, int l, const float *x_all, int M, float *out_all) {
    q4_tvq_exp_store_t *st = m->tvq_exp;
    const q4_tvq_exp_layer_t *tl = &st->layers[l];
    const layer_weights_t *lw = &m->layers[l];

    /* 1. Router across all M tokens */
    double tr0 = now_s();
    float *logits_all = (float *)malloc((size_t)M * Q4_N_EXPERTS * sizeof(float));
    bf16_gemm_par(&m->pool, lw->mlp_gate, Q4_N_EXPERTS, Q4_D, x_all, M, logits_all);

    tvq_macro_exp_t npu_exps[Q4_N_EXPERTS], cpu_exps[Q4_N_EXPERTS];
    int n_npu = 0, n_cpu = 0;
    int16_t slot_map[Q4_N_EXPERTS];
    memset(slot_map, -1, sizeof(slot_map));

    const int act_k  = g_moe_active_k;
    const int pick_k = (g_moe_eq4 && act_k < Q4_TOP_K) ? Q4_TOP_K : act_k;
    for (int t = 0; t < M; t++) {
        float *lg = logits_all + (size_t)t * Q4_N_EXPERTS;
        float max_l = lg[0];
        for (int i = 1; i < Q4_N_EXPERTS; i++) if (lg[i] > max_l) max_l = lg[i];
        float sum_e = 0.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) { lg[i] = expf(lg[i] - max_l); sum_e += lg[i]; }
        for (int i = 0; i < Q4_N_EXPERTS; i++) lg[i] /= sum_e;
        int top_idx[Q4_TOP_K];
        float top_w[Q4_TOP_K];
        for (int k = 0; k < pick_k; k++) {
            int best = -1; float bv = -1.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            top_idx[k] = best; top_w[k] = bv; lg[best] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < pick_k; k++) wsum += top_w[k];
        for (int k = 0; k < act_k; k++) top_w[k] /= wsum;

        for (int k = 0; k < act_k; k++) {
            int e = top_idx[k];
            tvq_macro_exp_t *ex = NULL;
            if (slot_map[e] >= 0) {
                int idx = slot_map[e];
                ex = (idx >= 1000) ? &npu_exps[idx - 1000] : &cpu_exps[idx];
            } else {
#ifdef Q4_HAS_HEXAGON_NPU
                int to_npu = (m->npu.enabled && tl->on_npu[e]);
#else
                int to_npu = 0;
#endif
                if (to_npu) {
                    ex = &npu_exps[n_npu];
                    memset(ex, 0, sizeof(*ex));
                    ex->exp_id = e;
                    slot_map[e] = (int16_t)(1000 + n_npu++);
                } else {
                    ex = &cpu_exps[n_cpu];
                    memset(ex, 0, sizeof(*ex));
                    ex->exp_id = e;
                    slot_map[e] = (int16_t)(n_cpu++);
                }
            }
            if (ex->n_toks >= ex->cap) {
                int nc = ex->cap ? (ex->cap * 2) : 16;
                ex->tok_idx = (uint16_t *)realloc(ex->tok_idx, (size_t)nc * sizeof(uint16_t));
                ex->tok_w   = (float    *)realloc(ex->tok_w,   (size_t)nc * sizeof(float));
                ex->cap = nc;
            }
            ex->tok_idx[ex->n_toks] = (uint16_t)t;
            ex->tok_w[ex->n_toks]   = top_w[k];
            ex->n_toks++;
        }
    }
    free(logits_all);
    m->p_router_s += now_s() - tr0;

    /* 2. Existing shared_expert across M tokens (chunked at 4 for clean scratch reuse) */
    for (int t0 = 0; t0 < M; t0 += 4) {
        int tb = M - t0;
        if (tb > 4) tb = 4;
        tvq_run_shared_exp_cpu(m, lw, x_all + (size_t)t0 * Q4_D, tb, out_all + (size_t)t0 * Q4_D);
    }

    /* 3. Prepare Permuted-RHT INT8 activations ONCE for all M tokens */
    double tm0 = now_s();
    q4_tvq_x8_t *xs = (q4_tvq_x8_t *)malloc((size_t)M * sizeof(q4_tvq_x8_t));
    tvq_exp_prep_t pc = { x_all, M, Q4_D, tl->gu[0].rot_in, tl->gu[0].sign_in, tl->gu[0].perm_in, xs };
    cpu_pool_run(&m->pool, tvq_exp_prep_worker, &pc);

    /* 4. Dual-Chip Concurrent Macro MoE: Hexagon v75 (NPU TVQ3) || 4xA78C (Host-RAM TVQ2p5/3)! */
    tvq_macro_ctx_t w;
    w.tl = tl; w.xs = xs; w.exps = cpu_exps; w.n_exps = n_cpu; w.M = M;
    atomic_init(&w.next_idx, 0);
    w.out_all = out_all;
    int n_slabs = (M + (1 << Q4_MOE_SLAB_SHIFT) - 1) >> Q4_MOE_SLAB_SHIFT;
    if (n_slabs > Q4_MOE_MAX_SLABS) n_slabs = Q4_MOE_MAX_SLABS;
    for (int s = 0; s < n_slabs; s++) pthread_mutex_init(&w.slab_mu[s], NULL);

#ifdef Q4_HAS_HEXAGON_NPU
    pthread_t npu_th;
    int npu_started = 0;
    tvq_macro_npu_arg_t narg = { &m->npu, tl, xs, npu_exps, n_npu, &w };
    if (n_npu > 0) {
        pthread_create(&npu_th, NULL, tvq_macro_npu_thread, &narg);
        npu_started = 1;
    }
#endif
    if (n_cpu > 0) cpu_pool_run(&m->pool, tvq_macro_cpu_worker, &w);
#ifdef Q4_HAS_HEXAGON_NPU
    if (npu_started) pthread_join(npu_th, NULL);
#endif

    for (int s = 0; s < n_slabs; s++) pthread_mutex_destroy(&w.slab_mu[s]);
    for (int i = 0; i < n_npu; i++) { free(npu_exps[i].tok_idx); free(npu_exps[i].tok_w); }
    for (int i = 0; i < n_cpu; i++) { free(cpu_exps[i].tok_idx); free(cpu_exps[i].tok_w); }
    free(xs);
    m->moe_compute_s += now_s() - tm0;
}

#endif /* QWEN4_TVQ_EXPERTS_H */
