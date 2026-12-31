#ifndef DS41_PREFILL_MACRO_H
#define DS41_PREFILL_MACRO_H

/*
 * V8b Layer-by-Layer Macro-Batch Prefill Engine for DeepSeek-V4.1-Flash-1214 (2-bit)
 * on Arduino VENTUNO Q (4x Cortex-A78C + 4x Cortex-A55 + Hexagon v75 HMX + PCIe Gen4 NVMe)
 *
 * Architecture:
 *   1. Exact Single-Pass mHC (pre_prev carried across L0..L39 -> final lm_head) + CED L20 pruning.
 *   2. Direct FP16 HMX Dense Projections (Q4_OP_HMX_FP16_GEMM, w_tile32=1, B=64/128).
 *   3. 3-Way Heterogeneous Macro-MoE (Hexagon v75 Direct FP16 HMX IQ1_M/IQ2_XXS/IQ2_XS w_bits=1..3
 *      + 4xA78C L2-resident B=8 NEON DOTPROD + 4xA55 async) overlapped with offset-sorted QD=4
 *      O_DIRECT NVMe cold streaming + zero-copy Top-26 LRU prewarm into E->cache.
 *   4. ARMv8.2 Native FP16 NEON 8-Head L1D-Tiled MQA FlashAttention (2x FLOP/s & 2x less KV BW)
 *      + Batched 4-Token NEON BF16 GEMM for Router / CSA2 / Lightning Indexer.
 */

typedef struct {
    int eid;
    int shard;
    uint64_t off;
    int cnt;
    int promote_slot; /* >= 0: read directly into E->cache slot on last chunk (0-copy prewarm!) */
} macro_cold_ent_t;

static int cmp_macro_cold_off(const void *a, const void *b) {
    const macro_cold_ent_t *ea = (const macro_cold_ent_t *)a;
    const macro_cold_ent_t *eb = (const macro_cold_ent_t *)b;
    if (ea->shard != eb->shard) return (ea->shard < eb->shard) ? -1 : 1;
    if (ea->off != eb->off)     return (ea->off < eb->off) ? -1 : 1;
    return ea->eid - eb->eid;
}

typedef struct {
    int eid;
    int cnt;
} macro_cnt_ent_t;

static int cmp_macro_cnt_desc(const void *a, const void *b) {
    const macro_cnt_ent_t *ea = (const macro_cnt_ent_t *)a;
    const macro_cnt_ent_t *eb = (const macro_cnt_ent_t *)b;
    if (ea->cnt != eb->cnt) return eb->cnt - ea->cnt;
    return ea->eid - eb->eid;
}

typedef struct {
    uint64_t row_id;
    int tok_idx;
    int chunk_idx; /* 0..23 */
} macro_eng_req_t;

static int cmp_macro_eng_row(const void *a, const void *b) {
    const macro_eng_req_t *ea = (const macro_eng_req_t *)a;
    const macro_eng_req_t *eb = (const macro_eng_req_t *)b;
    if (ea->row_id != eb->row_id) return (ea->row_id < eb->row_id) ? -1 : 1;
    return ea->tok_idx - eb->tok_idx;
}

/* Single-token mHC mix computation (no inner pool barrier -> 4xA78C parallelizes across M tokens!) */
static void compute_hc_mixes_st(const float *H,
                                const float *hc_fn, const float *hc_scale, const float *hc_base,
                                float pre[4], float post[4], float comb[4][4]) {
    double ss = 0.0;
#if defined(__ARM_NEON)
    float32x4_t v0 = vdupq_n_f32(0), v1 = vdupq_n_f32(0), v2 = vdupq_n_f32(0), v3 = vdupq_n_f32(0);
    for (int i = 0; i < DS41_HC_DIM; i += 16) {
        float32x4_t a0 = vld1q_f32(H + i),      a1 = vld1q_f32(H + i + 4);
        float32x4_t a2 = vld1q_f32(H + i + 8),  a3 = vld1q_f32(H + i + 12);
        v0 = vfmaq_f32(v0, a0, a0); v1 = vfmaq_f32(v1, a1, a1);
        v2 = vfmaq_f32(v2, a2, a2); v3 = vfmaq_f32(v3, a3, a3);
    }
    ss = (double)vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
#else
    for (int i = 0; i < DS41_HC_DIM; i++) ss += (double)H[i] * (double)H[i];
#endif
    float rsqrt_v = (float)(1.0 / sqrt(ss / (double)DS41_HC_DIM + (double)DS41_NORM_EPS));

    float mixes[DS41_HC_MIX_DIM];
    f32_matvec_rows(hc_fn, H, mixes, 0, DS41_HC_MIX_DIM, DS41_HC_DIM);
    for (int i = 0; i < DS41_HC_MIX_DIM; i++) mixes[i] *= rsqrt_v;

    for (int k = 0; k < 4; k++) {
        pre[k]  = 1.0f / (1.0f + expf(-(mixes[k] * hc_scale[0] + hc_base[k]))) + DS41_HC_EPS;
        post[k] = 2.0f / (1.0f + expf(-(mixes[4 + k] * hc_scale[1] + hc_base[4 + k])));
    }
    for (int r = 0; r < 4; r++) {
        float rmax = -1e30f;
        for (int c = 0; c < 4; c++) {
            float v = mixes[8 + r * 4 + c] * hc_scale[2] + hc_base[8 + r * 4 + c];
            comb[r][c] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (int c = 0; c < 4; c++) { comb[r][c] = expf(comb[r][c] - rmax); rsum += comb[r][c]; }
        for (int c = 0; c < 4; c++) comb[r][c] = comb[r][c] / rsum + DS41_HC_EPS;
    }
    for (int c = 0; c < 4; c++) {
        float cs = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + DS41_HC_EPS;
        for (int r = 0; r < 4; r++) comb[r][c] /= cs;
    }
    for (int it = 0; it < 19; it++) {
        for (int r = 0; r < 4; r++) {
            float rs = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + DS41_HC_EPS;
            for (int c = 0; c < 4; c++) comb[r][c] /= rs;
        }
        for (int c = 0; c < 4; c++) {
            float cs = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + DS41_HC_EPS;
            for (int r = 0; r < 4; r++) comb[r][c] /= cs;
        }
    }
}

/* ---- Parallel callback contexts for 4xA78C macro loops ---- */
typedef struct {
    int M;
    const float *H;
    const float *hc_fn, *hc_scale, *hc_base, *norm_w;
    const float *pre_in;  /* [M][4] Single-Pass mHC: collapse H with pre_in[m] (from previous sublayer!) */
    float *pre_out;       /* [M][4] saves newly computed pre[4] for the NEXT sublayer! */
    float *post_out;      /* [M][4] */
    float *comb_out;      /* [M][16] */
    float *x_norm;        /* [M][5120] */
    ds41_block_q8_k_t *xq_h; /* optional: also quantize x_norm -> xq_h in same L1 pass! */
} par_mhc_pre_ctx_t;

static void par_mhc_pre_fn(void *vctx, int tid, int nt) {
    par_mhc_pre_ctx_t *c = (par_mhc_pre_ctx_t *)vctx;
    int m0 = (c->M * tid) / nt;
    int m1 = (c->M * (tid + 1)) / nt;
    float pre_new[4], comb[4][4], tmp[DS41_H];
    for (int m = m0; m < m1; m++) {
        const float *Hm = c->H + (size_t)m * DS41_HC_DIM;
        float *pm = c->post_out + (size_t)m * 4u;
        compute_hc_mixes_st(Hm, c->hc_fn, c->hc_scale, c->hc_base, pre_new, pm, comb);
        /* Collapse using pre_in[m] (exact Single-Pass mHC!), then store pre_new into pre_out[m]! */
        hc_pre_collapse(Hm, c->pre_in + (size_t)m * 4u, tmp);
        memcpy(c->pre_out + (size_t)m * 4u, pre_new, 4u * sizeof(float));
        memcpy(c->comb_out + (size_t)m * 16u, comb, 16u * sizeof(float));
        float *xn = c->x_norm + (size_t)m * DS41_H;
        rms_norm(tmp, c->norm_w, xn, DS41_H, DS41_NORM_EPS);
        if (c->xq_h) quantize_q8_k_fast(xn, c->xq_h + (size_t)m * (DS41_H / DS41_QK_K), DS41_H);
    }
}

typedef struct {
    int M;
    const float *delta;    /* [M][5120] */
    const float *post_in;  /* [M][4] */
    const float *comb_in;  /* [M][16] */
    float *H;              /* [M][20480] updated in-place via stack tmp */
} par_mhc_post_ctx_t;

static void par_mhc_post_fn(void *vctx, int tid, int nt) {
    par_mhc_post_ctx_t *c = (par_mhc_post_ctx_t *)vctx;
    int m0 = (c->M * tid) / nt;
    int m1 = (c->M * (tid + 1)) / nt;
    float htmp[DS41_HC_DIM];
    for (int m = m0; m < m1; m++) {
        float *Hm = c->H + (size_t)m * DS41_HC_DIM;
        float comb[4][4];
        memcpy(comb, c->comb_in + (size_t)m * 16u, 16u * sizeof(float));
        hc_post_expand(c->delta + (size_t)m * DS41_H, Hm, c->post_in + (size_t)m * 4u, comb, htmp);
        memcpy(Hm, htmp, DS41_HC_DIM * sizeof(float));
    }
}

typedef struct {
    int M, K, N;
    const uint16_t *W; /* [N][K] BF16 */
    const float *X;    /* [M][K] F32 */
    float *Y;          /* [M][N] F32 */
} par_bf16_gemm_ctx_t;

static void par_bf16_gemm_fn(void *vctx, int tid, int nt) {
    par_bf16_gemm_ctx_t *c = (par_bf16_gemm_ctx_t *)vctx;
    int r0 = (c->N * tid) / nt;
    int r1 = (c->N * (tid + 1)) / nt;
    for (int m = 0; m < c->M; m += 4) {
        int cb = (m + 4 <= c->M) ? 4 : (c->M - m);
        bf16_gemm_rows_b4(c->W, c->X + (size_t)m * (size_t)c->K,
                          c->Y + (size_t)m * (size_t)c->N, r0, r1, c->K, cb, c->N);
    }
}

typedef struct {
    int B, M, K;
    const uint8_t *W; /* Q4_TILE32 in RAM */
    const float *X;   /* [B][K] */
    float *Y;         /* [B][M] */
} par_q4t32_cpu_ctx_t;

static void par_q4t32_cpu_fn(void *vctx, int tid, int nt) {
    par_q4t32_cpu_ctx_t *c = (par_q4t32_cpu_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt;
    int b1 = (c->B * (tid + 1)) / nt;
    q4_t32_cpu_xg_t xg[128];
    int ntiles = c->M >> 5;
    for (int b = b0; b < b1; b++) {
        quant_x_t32_cpu(c->X + (size_t)b * (size_t)c->K, c->K, xg);
        gemv_q4_t32_cpu_tiles(c->W, 0, ntiles, c->K, xg, c->Y + (size_t)b * (size_t)c->M);
    }
}

typedef struct {
    int B;
    const float *gu; /* [B][2 * DS41_MOE_INTER] */
    float *h;        /* [B][DS41_MOE_INTER] */
} par_shexp_silu_ctx_t;

static void par_shexp_silu_fn(void *vctx, int tid, int nt) {
    par_shexp_silu_ctx_t *c = (par_shexp_silu_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt;
    int b1 = (c->B * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        const float *g = c->gu + (size_t)b * (DS41_MOE_INTER * 2u);
        const float *u = g + DS41_MOE_INTER;
        float *o = c->h + (size_t)b * DS41_MOE_INTER;
        for (int i = 0; i < DS41_MOE_INTER; i++) o[i] = silu_limit10(g[i], u[i]);
    }
}

typedef struct {
    int M, chunk_start, ratio;
    const float *kv_norm, *qa_norm;
    const float *cos_tab, *sin_tab;
    float *kv_vec;      /* [M][512] FP32 */
    uint16_t *kv_f16;   /* [M][512] FP16 (exact post-RoPE KV matching win_kv!) */
    float *qr;          /* [M][1280] */
} par_kv_qr_norm_ctx_t;

static void par_kv_qr_norm_fn(void *vctx, int tid, int nt) {
    par_kv_qr_norm_ctx_t *c = (par_kv_qr_norm_ctx_t *)vctx;
    int m0 = (c->M * tid) / nt;
    int m1 = (c->M * (tid + 1)) / nt;
    const int half = DS41_ROPE_DIM / 2;
    for (int m = m0; m < m1; m++) {
        int pos = c->chunk_start + m;
        float *kv = c->kv_vec + (size_t)m * DS41_HEAD_DIM;
        rms_norm(kv, c->kv_norm, kv, DS41_HEAD_DIM, DS41_NORM_EPS);
        apply_rope_vec(kv + DS41_NOPE_DIM, c->cos_tab + (size_t)pos * half, c->sin_tab + (size_t)pos * half, 0);
        f32_to_fp16_buf(kv, c->kv_f16 + (size_t)m * DS41_HEAD_DIM, DS41_HEAD_DIM);
        float *q = c->qr + (size_t)m * DS41_Q_LORA;
        rms_norm(q, c->qa_norm, q, DS41_Q_LORA, DS41_NORM_EPS);
    }
}

typedef struct {
    uint8_t *ptr;
    size_t len;
} par_prefault_ctx_t;

static void par_prefault_fn(void *vctx, int tid, int nt) {
    par_prefault_ctx_t *c = (par_prefault_ctx_t *)vctx;
    size_t p0 = ((c->len * (size_t)tid) / (size_t)nt) & ~(size_t)4095u;
    size_t p1 = (tid + 1 == nt) ? c->len : (((c->len * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)4095u);
    volatile uint8_t *vp = (volatile uint8_t *)c->ptr;
    for (size_t p = p0; p < p1; p += 4096u) vp[p] = 0;
}

typedef struct {
    float *dst;
    const float *src;
    size_t n;
} par_add_f32_ctx_t;

static void par_add_f32_fn(void *vctx, int tid, int nt) {
    par_add_f32_ctx_t *c = (par_add_f32_ctx_t *)vctx;
    size_t i0 = ((c->n * (size_t)tid) / (size_t)nt) & ~(size_t)15u;
    size_t i1 = (tid + 1 == nt) ? c->n : (((c->n * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)15u);
    size_t i = i0;
#if defined(__ARM_NEON)
    for (; i + 16 <= i1; i += 16) {
        vst1q_f32(c->dst + i,      vaddq_f32(vld1q_f32(c->dst + i),      vld1q_f32(c->src + i)));
        vst1q_f32(c->dst + i + 4,  vaddq_f32(vld1q_f32(c->dst + i + 4),  vld1q_f32(c->src + i + 4)));
        vst1q_f32(c->dst + i + 8,  vaddq_f32(vld1q_f32(c->dst + i + 8),  vld1q_f32(c->src + i + 8)));
        vst1q_f32(c->dst + i + 12, vaddq_f32(vld1q_f32(c->dst + i + 12), vld1q_f32(c->src + i + 12)));
    }
#endif
    for (; i < i1; i++) c->dst[i] += c->src[i];
}

/* Vectorized NEON silu_limit10(g, u) = (g / (1 + exp(-g))) * clamp(u, -10, 10) (<2e-7 rel err, 8x faster!) */
static inline void silu_limit10_buf(const float *g, const float *u, float *out, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    const float32x4_t v_lo   = vdupq_n_f32(-88.0f);
    const float32x4_t v_hi   = vdupq_n_f32(88.0f);
    const float32x4_t v_l2e  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2  = vdupq_n_f32(0.6931471805599453f);
    const float32x4_t v_c1   = vdupq_n_f32(1.0f);
    const float32x4_t v_c2   = vdupq_n_f32(0.5f);
    const float32x4_t v_c3   = vdupq_n_f32(0.16666667f);
    const float32x4_t v_c4   = vdupq_n_f32(0.041666668f);
    const float32x4_t v_c5   = vdupq_n_f32(0.008333334f);
    const float32x4_t v_c6   = vdupq_n_f32(0.0013888889f);
    const float32x4_t v_m10  = vdupq_n_f32(-10.0f);
    const float32x4_t v_p10  = vdupq_n_f32(10.0f);
    const int32x4_t   v_127  = vdupq_n_s32(127);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vg = vld1q_f32(g + i);
        float32x4_t vu = vminq_f32(vmaxq_f32(vld1q_f32(u + i), v_m10), v_p10);
        float32x4_t nx = vminq_f32(vmaxq_f32(vnegq_f32(vg), v_lo), v_hi);
        float32x4_t fx = vrndnq_f32(vmulq_f32(nx, v_l2e));
        float32x4_t r  = vmlsq_f32(nx, fx, v_ln2);
        float32x4_t p  = vfmaq_f32(v_c5, v_c6, r);
        p = vfmaq_f32(v_c4, p, r);
        p = vfmaq_f32(v_c3, p, r);
        p = vfmaq_f32(v_c2, p, r);
        p = vfmaq_f32(v_c1, p, r);
        p = vfmaq_f32(v_c1, p, r);
        int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), v_127), 23);
        float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(ki));
        float32x4_t sg = vdivq_f32(vg, vaddq_f32(v_c1, ex));
        vst1q_f32(out + i, vmulq_f32(sg, vu));
    }
#endif
    for (; i < n; i++) out[i] = silu_limit10(g[i], u[i]);
}

typedef struct {
    const uint8_t *src[3];
    uint8_t *dst[3];
    size_t sz[3];
} par_copy3_ctx_t;

static void par_copy3_fn(void *vctx, int tid, int nt) {
    par_copy3_ctx_t *c = (par_copy3_ctx_t *)vctx;
    for (int s = 0; s < 3; s++) {
        size_t tot = c->sz[s];
        size_t c0 = ((tot * (size_t)tid) / (size_t)nt) & ~(size_t)63u;
        size_t c1 = (tid + 1 == nt) ? tot : (((tot * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)63u);
        if (c1 > c0) memcpy(c->dst[s] + c0, c->src[s] + c0, c1 - c0);
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

/* ARMv8.2 Native FP16 NEON 8-Head L1D-Tiled Online-Softmax MQA FlashAttention!
 * 32-key L1D tile (32 KiB) + un-nested Pass 1 QK^T + 16-wide vfmaq_laneq_f16 Pass 2 P*V + exact FP32 O acc! */
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static void attn_mqa_block8_f16(const float *q_all, const uint16_t *kv_f16, const float *sinks,
                                const float *c_pos, const float *s_pos, float *attn_o,
                                int hb, int n_tot, float scale) {
    __fp16 qf[8][DS41_HEAD_DIM] __attribute__((aligned(64)));
    float *oh[8];
    float mx[8], sum_e[8];
    float32x4_t vsc = vdupq_n_f32(scale);

    for (int k = 0; k < 8; k++) {
        float *qk = (float *)q_all + (size_t)(hb + k) * DS41_HEAD_DIM;
        apply_rope_vec(qk + DS41_NOPE_DIM, c_pos, s_pos, 0);
        for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
            float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(qk + d),     vsc));
            float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(qk + d + 4), vsc));
            vst1q_f16(qf[k] + d, vcombine_f16(lo, hi));
        }
        oh[k] = attn_o + (size_t)(hb + k) * DS41_HEAD_DIM;
        memset(oh[k], 0, DS41_HEAD_DIM * sizeof(float));
        mx[k]    = sinks[hb + k];
        sum_e[k] = 1.0f;
    }

    float sc_tile[8][32];
    __fp16 p_tile_t[32][8] __attribute__((aligned(16)));
    const __fp16 *q0 = qf[0], *q1 = qf[1], *q2 = qf[2], *q3 = qf[3];
    const __fp16 *q4 = qf[4], *q5 = qf[5], *q6 = qf[6], *q7 = qf[7];

    for (int i0 = 0; i0 < n_tot; i0 += 32) {
        int nt = (i0 + 32 < n_tot) ? 32 : (n_tot - i0);
        /* Pass 1: 8-Head FP16 QK^T (un-nested 8-way FMA schedule -> 0 latency stalls!) */
        for (int t = 0; t < nt; t++) {
            const __fp16 *ki = (const __fp16 *)(kv_f16 + (size_t)(i0 + t) * DS41_HEAD_DIM);
            if (t + 2 < nt) __builtin_prefetch(ki + 2 * DS41_HEAD_DIM, 0, 1);
            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
            float16x8_t a4 = vdupq_n_f16(0), a5 = vdupq_n_f16(0), a6 = vdupq_n_f16(0), a7 = vdupq_n_f16(0);
            for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                float16x8_t k0 = vld1q_f16(ki + d);
                float16x8_t k1 = vld1q_f16(ki + d + 8);
                a0 = vfmaq_f16(a0, vld1q_f16(q0 + d), k0);
                a1 = vfmaq_f16(a1, vld1q_f16(q1 + d), k0);
                a2 = vfmaq_f16(a2, vld1q_f16(q2 + d), k0);
                a3 = vfmaq_f16(a3, vld1q_f16(q3 + d), k0);
                a4 = vfmaq_f16(a4, vld1q_f16(q4 + d), k0);
                a5 = vfmaq_f16(a5, vld1q_f16(q5 + d), k0);
                a6 = vfmaq_f16(a6, vld1q_f16(q6 + d), k0);
                a7 = vfmaq_f16(a7, vld1q_f16(q7 + d), k0);
                a0 = vfmaq_f16(a0, vld1q_f16(q0 + d + 8), k1);
                a1 = vfmaq_f16(a1, vld1q_f16(q1 + d + 8), k1);
                a2 = vfmaq_f16(a2, vld1q_f16(q2 + d + 8), k1);
                a3 = vfmaq_f16(a3, vld1q_f16(q3 + d + 8), k1);
                a4 = vfmaq_f16(a4, vld1q_f16(q4 + d + 8), k1);
                a5 = vfmaq_f16(a5, vld1q_f16(q5 + d + 8), k1);
                a6 = vfmaq_f16(a6, vld1q_f16(q6 + d + 8), k1);
                a7 = vfmaq_f16(a7, vld1q_f16(q7 + d + 8), k1);
            }
            sc_tile[0][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0))));
            sc_tile[1][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1))));
            sc_tile[2][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2))));
            sc_tile[3][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3))));
            sc_tile[4][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a4)), vcvt_f32_f16(vget_high_f16(a4))));
            sc_tile[5][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a5)), vcvt_f32_f16(vget_high_f16(a5))));
            sc_tile[6][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a6)), vcvt_f32_f16(vget_high_f16(a6))));
            sc_tile[7][t] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a7)), vcvt_f32_f16(vget_high_f16(a7))));
        }

        /* Exact FP32 Online Softmax rescale per head + transpose into p_tile_t[t][0..7] */
        for (int k = 0; k < 8; k++) {
            float m_new = mx[k];
            for (int t = 0; t < nt; t++) if (sc_tile[k][t] > m_new) m_new = sc_tile[k][t];
            if (m_new > mx[k]) {
                float alpha = expf(mx[k] - m_new);
                sum_e[k] *= alpha;
                if (i0 > 0) {
                    float *ok = oh[k];
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                        vst1q_f32(ok + d,      vmulq_f32(vld1q_f32(ok + d),      va));
                        vst1q_f32(ok + d + 4,  vmulq_f32(vld1q_f32(ok + d + 4),  va));
                        vst1q_f32(ok + d + 8,  vmulq_f32(vld1q_f32(ok + d + 8),  va));
                        vst1q_f32(ok + d + 12, vmulq_f32(vld1q_f32(ok + d + 12), va));
                    }
                }
                mx[k] = m_new;
            }
            for (int t = 0; t < nt; t++) {
                float e = expf(sc_tile[k][t] - mx[k]);
                p_tile_t[t][k] = (__fp16)e;
                sum_e[k] += e;
            }
        }

        /* Pass 2: 16-wide Register-Tiled FP16 vfmaq_laneq_f16 P*V -> exact FP32 acc into oh[0..7]! */
        float *o0 = oh[0], *o1 = oh[1], *o2 = oh[2], *o3 = oh[3];
        float *o4 = oh[4], *o5 = oh[5], *o6 = oh[6], *o7 = oh[7];
        for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
            float16x8_t r0a = vdupq_n_f16(0), r1a = vdupq_n_f16(0), r2a = vdupq_n_f16(0), r3a = vdupq_n_f16(0);
            float16x8_t r4a = vdupq_n_f16(0), r5a = vdupq_n_f16(0), r6a = vdupq_n_f16(0), r7a = vdupq_n_f16(0);
            float16x8_t r0b = vdupq_n_f16(0), r1b = vdupq_n_f16(0), r2b = vdupq_n_f16(0), r3b = vdupq_n_f16(0);
            float16x8_t r4b = vdupq_n_f16(0), r5b = vdupq_n_f16(0), r6b = vdupq_n_f16(0), r7b = vdupq_n_f16(0);
            const __fp16 *vp = (const __fp16 *)(kv_f16 + (size_t)i0 * DS41_HEAD_DIM + d);
            for (int t = 0; t < nt; t++, vp += DS41_HEAD_DIM) {
                float16x8_t v0 = vld1q_f16(vp);
                float16x8_t v1 = vld1q_f16(vp + 8);
                float16x8_t pt = vld1q_f16(p_tile_t[t]);
                r0a = vfmaq_laneq_f16(r0a, v0, pt, 0); r0b = vfmaq_laneq_f16(r0b, v1, pt, 0);
                r1a = vfmaq_laneq_f16(r1a, v0, pt, 1); r1b = vfmaq_laneq_f16(r1b, v1, pt, 1);
                r2a = vfmaq_laneq_f16(r2a, v0, pt, 2); r2b = vfmaq_laneq_f16(r2b, v1, pt, 2);
                r3a = vfmaq_laneq_f16(r3a, v0, pt, 3); r3b = vfmaq_laneq_f16(r3b, v1, pt, 3);
                r4a = vfmaq_laneq_f16(r4a, v0, pt, 4); r4b = vfmaq_laneq_f16(r4b, v1, pt, 4);
                r5a = vfmaq_laneq_f16(r5a, v0, pt, 5); r5b = vfmaq_laneq_f16(r5b, v1, pt, 5);
                r6a = vfmaq_laneq_f16(r6a, v0, pt, 6); r6b = vfmaq_laneq_f16(r6b, v1, pt, 6);
                r7a = vfmaq_laneq_f16(r7a, v0, pt, 7); r7b = vfmaq_laneq_f16(r7b, v1, pt, 7);
            }
            #define ADD_O16(OP, RA, RB) do { \
                vst1q_f32((OP) + d,      vaddq_f32(vld1q_f32((OP) + d),      vcvt_f32_f16(vget_low_f16(RA)))); \
                vst1q_f32((OP) + d + 4,  vaddq_f32(vld1q_f32((OP) + d + 4),  vcvt_f32_f16(vget_high_f16(RA)))); \
                vst1q_f32((OP) + d + 8,  vaddq_f32(vld1q_f32((OP) + d + 8),  vcvt_f32_f16(vget_low_f16(RB)))); \
                vst1q_f32((OP) + d + 12, vaddq_f32(vld1q_f32((OP) + d + 12), vcvt_f32_f16(vget_high_f16(RB)))); \
            } while (0)
            ADD_O16(o0, r0a, r0b); ADD_O16(o1, r1a, r1b);
            ADD_O16(o2, r2a, r2b); ADD_O16(o3, r3a, r3b);
            ADD_O16(o4, r4a, r4b); ADD_O16(o5, r5a, r5b);
            ADD_O16(o6, r6a, r6b); ADD_O16(o7, r7a, r7b);
            #undef ADD_O16
        }
    }

    for (int k = 0; k < 8; k++) {
        float inv = 1.0f / sum_e[k];
        float *ok = oh[k];
        float32x4_t vi = vdupq_n_f32(inv);
        for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
            vst1q_f32(ok + d,      vmulq_f32(vld1q_f32(ok + d),      vi));
            vst1q_f32(ok + d + 4,  vmulq_f32(vld1q_f32(ok + d + 4),  vi));
            vst1q_f32(ok + d + 8,  vmulq_f32(vld1q_f32(ok + d + 8),  vi));
            vst1q_f32(ok + d + 12, vmulq_f32(vld1q_f32(ok + d + 12), vi));
        }
        apply_rope_vec(ok + DS41_NOPE_DIM, c_pos, s_pos, 1);
    }
}
#endif

typedef struct {
    int T, chunk_start, m_off, ratio;
    float scale;
    const ds41_engine_t *E;
    float *q_all_s;      /* [T][64*512] FP32 (forward RoPE in-place) */
    uint16_t *q_io_f16;  /* [T][64*512] FP16 output in io_buf */
} par_q_rope_f16_ctx_t;

static void par_q_rope_f16_fn(void *vctx, int tid, int nt) {
    par_q_rope_f16_ctx_t *c = (par_q_rope_f16_ctx_t *)vctx;
    const ds41_engine_t *E = c->E;
    const int half = DS41_ROPE_DIM / 2;
    const int tot_h = c->T * DS41_N_HEADS;
    int i0 = (tot_h * tid) / nt;
    int i1 = (tot_h * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        int t = idx / DS41_N_HEADS;
        int pos = c->chunk_start + c->m_off + t;
        const float *c_pos = (c->ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
        const float *s_pos = (c->ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
        float *qh = c->q_all_s + (size_t)idx * DS41_HEAD_DIM;
        uint16_t *qd = c->q_io_f16 + (size_t)idx * DS41_HEAD_DIM;
        apply_rope_vec(qh + DS41_NOPE_DIM, c_pos, s_pos, 0);
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        float32x4_t vsc = vdupq_n_f32(c->scale);
        for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
            float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(qh + d),     vsc));
            float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(qh + d + 4), vsc));
            vst1q_f16((__fp16 *)(qd + d), vcombine_f16(lo, hi));
        }
#else
        for (int d = 0; d < DS41_HEAD_DIM; d++) qd[d] = f32_to_fp16(qh[d] * c->scale);
#endif
    }
}

typedef struct {
    int T, chunk_start, m_off, ratio;
    const ds41_engine_t *E;
    const uint16_t *o_io_f16; /* [T][64*512] FP16 from io_buf */
    float *attn_o_s;          /* [T][64*512] FP32 output (inverse RoPE applied) */
} par_o_f16_invrope_ctx_t;

static void par_o_f16_invrope_fn(void *vctx, int tid, int nt) {
    par_o_f16_invrope_ctx_t *c = (par_o_f16_invrope_ctx_t *)vctx;
    const ds41_engine_t *E = c->E;
    const int half = DS41_ROPE_DIM / 2;
    const int tot_h = c->T * DS41_N_HEADS;
    int i0 = (tot_h * tid) / nt;
    int i1 = (tot_h * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        int t = idx / DS41_N_HEADS;
        int pos = c->chunk_start + c->m_off + t;
        const float *c_pos = (c->ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
        const float *s_pos = (c->ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
        const uint16_t *os = c->o_io_f16 + (size_t)idx * DS41_HEAD_DIM;
        float *od = c->attn_o_s + (size_t)idx * DS41_HEAD_DIM;
        fp16_to_f32_buf(os, od, DS41_HEAD_DIM);
        apply_rope_vec(od + DS41_NOPE_DIM, c_pos, s_pos, 1);
    }
}

typedef struct {
    int l, chunk_start, m_off, S, ratio, bank, use_f16;
    const ds41_engine_t *E;
    const uint16_t *kv_f16_m;   /* [M_act][512] in-chunk exact FP16 post-RoPE KV */
    const float *q_all_s;       /* [S][64*512] */
    float *attn_o_s;            /* [S][64*512] */
    const int16_t *topk_idxs_m; /* [M_act][512] */
    const int *topk_cnt_m;      /* [M_act] */
    float *kv_act_t[4];         /* per-thread [(SWA_WIN+IDX_TOPK)*512] FP32 (also holds FP16!) */
    volatile int next_tok;
} par_attn_macro_ctx_t;

static void par_attn_macro_fn(void *vctx, int tid, int nt) {
    (void)nt;
    par_attn_macro_ctx_t *c = (par_attn_macro_ctx_t *)vctx;
    const ds41_engine_t *E = c->E;
    const ds41_layer_w_t *lw = &E->W.L[c->l];
    const int half = DS41_ROPE_DIM / 2;
    const float scale = 1.0f / sqrtf((float)DS41_HEAD_DIM);
    const uint16_t *win_base  = E->kv.win_kv + (size_t)c->l * DS41_SWA_WIN * DS41_HEAD_DIM;
    const uint16_t *comp_base = (c->ratio > 0) ? (E->kv.comp_kv + (size_t)c->bank * (size_t)E->kv.max_ctx * DS41_HEAD_DIM) : NULL;
    float *kv_act = c->kv_act_t[tid];
    uint16_t *kv_act_f16 = (uint16_t *)kv_act;

    for (;;) {
        int s = __atomic_fetch_add(&c->next_tok, 1, __ATOMIC_RELAXED);
        if (s >= c->S) break;
        int m   = c->m_off + s;
        int pos = c->chunk_start + m;
        int p0  = (pos + 1 > DS41_SWA_WIN) ? (pos + 1 - DS41_SWA_WIN) : 0;
        int n_win = pos + 1 - p0;
        int n_comp = (c->ratio > 0) ? c->topk_cnt_m[m] : 0;
        const int16_t *tids = (n_comp > 0) ? (c->topk_idxs_m + (size_t)m * DS41_IDX_TOPK) : NULL;
        const float *c_pos = (c->ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
        const float *s_pos = (c->ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (c->use_f16) {
            /* Zero-dequant FP16 KV gather + 8-lane native FP16 MQA FlashAttention! */
            for (int i = 0; i < n_win; i++) {
                int p = p0 + i;
                const uint16_t *src = (p >= c->chunk_start)
                    ? (c->kv_f16_m + (size_t)(p - c->chunk_start) * DS41_HEAD_DIM)
                    : (win_base + (size_t)(p % DS41_SWA_WIN) * DS41_HEAD_DIM);
                memcpy(kv_act_f16 + (size_t)i * DS41_HEAD_DIM, src, DS41_HEAD_DIM * sizeof(uint16_t));
            }
            for (int i = 0; i < n_comp; i++) {
                memcpy(kv_act_f16 + (size_t)(n_win + i) * DS41_HEAD_DIM,
                       comp_base + (size_t)tids[i] * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
            }
            for (int hb = 0; hb < DS41_N_HEADS; hb += 8) {
                attn_mqa_block8_f16(c->q_all_s + (size_t)s * DS41_N_HEADS * DS41_HEAD_DIM,
                                    kv_act_f16, lw->attn_sinks, c_pos, s_pos,
                                    c->attn_o_s + (size_t)s * DS41_N_HEADS * DS41_HEAD_DIM,
                                    hb, n_win + n_comp, scale);
            }
            continue;
        }
#endif
        for (int i = 0; i < n_win; i++) {
            int p = p0 + i;
            const uint16_t *src = (p >= c->chunk_start)
                ? (c->kv_f16_m + (size_t)(p - c->chunk_start) * DS41_HEAD_DIM)
                : (win_base + (size_t)(p % DS41_SWA_WIN) * DS41_HEAD_DIM);
            fp16_to_f32_buf(src, kv_act + (size_t)i * DS41_HEAD_DIM, DS41_HEAD_DIM);
        }
        for (int i = 0; i < n_comp; i++) {
            fp16_to_f32_buf(comp_base + (size_t)tids[i] * DS41_HEAD_DIM,
                            kv_act + (size_t)(n_win + i) * DS41_HEAD_DIM, DS41_HEAD_DIM);
        }
        attn_job_t aj = {
            (float *)c->q_all_s + (size_t)s * DS41_N_HEADS * DS41_HEAD_DIM,
            kv_act, lw->attn_sinks, c_pos, s_pos,
            c->attn_o_s + (size_t)s * DS41_N_HEADS * DS41_HEAD_DIM,
            0, n_win + n_comp, 1, scale
        };
        attn_heads_range(&aj, 0, DS41_N_HEADS);
    }
}

typedef struct {
    int l, bank, chunk_start, M_act, m_base;
    const ds41_engine_t *E;
    const float *idx_q_m;    /* [M_act][32*128] */
    const float *idx_w_m;    /* [M_act][32] */
    int16_t *topk_idxs_m;    /* [M_act][512] */
    int *topk_cnt_m;         /* [M_act] */
    uint8_t *cand_mask_m;    /* [cand_cap][max_ctx] */
    int ced_m0;
    int cand_cap;
    volatile int next_m;
} par_idx_macro_ctx_t;

static void par_idx_macro_fn(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    par_idx_macro_ctx_t *c = (par_idx_macro_ctx_t *)vctx;
    const ds41_engine_t *E = c->E;
    const int ratio = DS41_COMPRESS_RATIO[c->l];
    const int half = DS41_ROPE_DIM / 2;
    const float iw_scale = 1.0f / sqrtf((float)(DS41_IDX_DIM * DS41_IDX_HEADS));
    const uint16_t *ik_bank = E->kv.idx_k + (size_t)c->bank * (size_t)E->kv.max_ctx * DS41_IDX_DIM;
    float *scores = (float *)malloc((size_t)E->kv.max_ctx * sizeof(float));
    float iq_buf[DS41_IDX_HEADS * DS41_IDX_DIM];
    float iw_buf[DS41_IDX_HEADS];

    for (;;) {
        int m = __atomic_fetch_add(&c->next_m, 1, __ATOMIC_RELAXED);
        if (m >= c->M_act) break;
        int pos = c->chunk_start + c->m_base + m;
        int compress_len = (pos + 1) / ratio;
        int16_t *tids = c->topk_idxs_m + (size_t)(c->m_base + m) * DS41_IDX_TOPK;
        if (compress_len <= DS41_IDX_TOPK) {
            c->topk_cnt_m[c->m_base + m] = compress_len;
            for (int t = 0; t < compress_len; t++) tids[t] = (int16_t)t;
            if (c->l == DS41_CAND_SRC && (c->m_base + m) >= c->ced_m0) {
                int dm = (c->m_base + m) - c->ced_m0;
                if (dm >= 0 && dm < c->cand_cap)
                    memset(c->cand_mask_m + (size_t)dm * (size_t)E->kv.max_ctx, 1, (size_t)compress_len);
            }
            continue;
        }
        memcpy(iq_buf, c->idx_q_m + (size_t)m * (DS41_IDX_HEADS * DS41_IDX_DIM), sizeof(iq_buf));
        const float *c_pos = E->kv.cos_comp + (size_t)pos * half;
        const float *s_pos = E->kv.sin_comp + (size_t)pos * half;
        for (int h = 0; h < DS41_IDX_HEADS; h++) {
            iw_buf[h] = c->idx_w_m[(size_t)m * DS41_IDX_HEADS + h] * iw_scale;
            apply_rope_vec(iq_buf + (size_t)h * DS41_IDX_DIM + (DS41_IDX_DIM - DS41_ROPE_DIM), c_pos, s_pos, 0);
        }
        const uint8_t *cm = NULL;
        int use_cand = 0;
        if (c->l > DS41_CAND_SRC) {
            int dm = (c->m_base + m) - c->ced_m0;
            if (dm >= 0 && dm < c->cand_cap) {
                cm = c->cand_mask_m + (size_t)dm * (size_t)E->kv.max_ctx;
                use_cand = 1;
            }
        }
        idx_job_t ij = { ik_bank, iq_buf, iw_buf, cm, scores, compress_len, use_cand };
        idx_scores_range(&ij, 0, compress_len);

        if (c->l == DS41_CAND_SRC && (c->m_base + m) >= c->ced_m0) {
            int dm = (c->m_base + m) - c->ced_m0;
            if (dm >= 0 && dm < c->cand_cap) {
                uint8_t *dst_cm = c->cand_mask_m + (size_t)dm * (size_t)E->kv.max_ctx;
                int n_blk = (compress_len + DS41_CAND_BLK - 1) / DS41_CAND_BLK;
                if (n_blk <= DS41_CAND_TOPK) {
                    memset(dst_cm, 1, (size_t)compress_len);
                } else {
                    memset(dst_cm, 0, (size_t)compress_len);
                    float *bmax = (float *)malloc((size_t)n_blk * sizeof(float));
                    for (int b = 0; b < n_blk; b++) {
                        float mx = -1e30f;
                        int t1 = (b + 1) * DS41_CAND_BLK;
                        if (t1 > compress_len) t1 = compress_len;
                        for (int t = b * DS41_CAND_BLK; t < t1; t++) if (scores[t] > mx) mx = scores[t];
                        bmax[b] = mx;
                    }
                    bmax[(compress_len - 1) / DS41_CAND_BLK] = 1e30f;
                    for (int k = 0; k < DS41_CAND_TOPK; k++) {
                        int bi = -1; float bv = -1e29f;
                        for (int b = 0; b < n_blk; b++) if (bmax[b] > bv) { bv = bmax[b]; bi = b; }
                        if (bi < 0) break;
                        bmax[bi] = -1e30f;
                        int t1 = (bi + 1) * DS41_CAND_BLK;
                        if (t1 > compress_len) t1 = compress_len;
                        for (int t = bi * DS41_CAND_BLK; t < t1; t++) dst_cm[t] = 1;
                    }
                    free(bmax);
                }
            }
        }

        int tmp_ids[DS41_IDX_TOPK];
        for (int k = 0; k < DS41_IDX_TOPK; k++) {
            int bi = 0; float bv = scores[0];
            for (int t = 1; t < compress_len; t++) if (scores[t] > bv) { bv = scores[t]; bi = t; }
            tmp_ids[k] = bi;
            scores[bi] = -1e30f;
        }
        qsort(tmp_ids, DS41_IDX_TOPK, sizeof(int), cmp_int_asc);
        for (int k = 0; k < DS41_IDX_TOPK; k++) tids[k] = (int16_t)tmp_ids[k];
        c->topk_cnt_m[c->m_base + m] = DS41_IDX_TOPK;
    }
    free(scores);
}

/* Dense Q4_TILE32 projection for Macro-Batch: uses Direct FP16 HMX (B<=128) on NPU, else HVX/CPU! */
static void proj_macro_q4_t32(ds41_engine_t *E, int on_npu, uint32_t w_va, const uint8_t *cpu_w,
                              uint32_t M_out, uint32_t K, int B, const float *X, float *Y) {
    if (on_npu && w_va) {
        if (E->npu.hmx_fp16 && E->use_hmx_prefill && B >= 16) {
            if (npu_hmx_q4_t32_1mat(&E->npu, w_va, M_out, K, B, X, Y) == 0) return;
            fprintf(stderr, "[WARN] HMX 1mat failed (M=%u K=%u B=%d), fallback HVX\n", M_out, K, B);
        }
        for (int b = 0; b < B; b += 4) {
            int cb = (b + 4 <= B) ? 4 : (B - b);
            proj_q4_t32_b(E, cb, 1, w_va, NULL, M_out, K, X + (size_t)b * K, Y + (size_t)b * M_out);
        }
    } else {
        if (B >= 4) {
            par_q4t32_cpu_ctx_t ctx = { B, (int)M_out, (int)K, cpu_w, X, Y };
            cpu_job_t j = { CJOB_PARALLEL_FN, 0, (const void *)par_q4t32_cpu_fn, &ctx, NULL, 0, 0 };
            a78_pool_run(&E->pool, &j);
        } else {
            proj_q4_t32_b(E, B, 0, 0u, cpu_w, M_out, K, X, Y);
        }
    }
}

static void proj_macro_q4_t32_2mat(ds41_engine_t *E, int on_npu,
                                   uint32_t w0_va, const uint8_t *cpu_w0, uint32_t M0,
                                   uint32_t w1_va, const uint8_t *cpu_w1, uint32_t M1,
                                   uint32_t K, int B, const float *X, float *Y0, float *Y1) {
    if (on_npu && w0_va && w1_va) {
        if (E->npu.hmx_fp16 && E->use_hmx_prefill && B >= 16) {
            if (npu_hmx_q4_t32_2mat(&E->npu, w0_va, M0, w1_va, M1, K, B, X, Y0, Y1) == 0) return;
            fprintf(stderr, "[WARN] HMX 2mat failed (M0=%u M1=%u K=%u B=%d), fallback HVX\n", M0, M1, K, B);
        }
        for (int b = 0; b < B; b += 4) {
            int cb = (b + 4 <= B) ? 4 : (B - b);
            npu_q4_t32_2mat_b(&E->npu, (uint32_t)cb, w0_va, M0, w1_va, M1, K,
                              X + (size_t)b * K, Y0 + (size_t)b * M0, Y1 + (size_t)b * M1);
        }
    } else {
        proj_macro_q4_t32(E, 0, 0u, cpu_w0, M0, K, B, X, Y0);
        proj_macro_q4_t32(E, 0, 0u, cpu_w1, M1, K, B, X, Y1);
    }
}

/* Compute one routed expert for T_e tokens on 4xA78C (L2-hot waves <=64 tokens, 8-tok NEON chunks!)
 * When flush_ring_moe != 0, CPU 3 executes ds41_uring_submit(&E->ring_moe, 0) in parallel with CPUs 0..2! */
static void run_macro_expert_a78(ds41_engine_t *E, int qt_g, int qt_u, int qt_d,
                                 const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
                                 int T_e, const int *toks, const float *ws,
                                 const ds41_block_q8_k_t *xq_h_m, float *delta_m,
                                 float *g_buf, float *u_buf, float *d_buf, ds41_block_q8_k_t *xq_mid,
                                 int flush_ring_moe) {
    const int nblk_h = DS41_H / DS41_QK_K;
    const int nblk_m = DS41_MOE_INTER / DS41_QK_K;
    const ds41_block_q8_k_t *xqs_h[64], *xqs_m[64];
    float *ys_g[64], *ys_u[64], *ys_d[64];

    for (int t0 = 0; t0 < T_e; t0 += 64) {
        int cw = (t0 + 64 <= T_e) ? 64 : (T_e - t0);
        if (cw == 1) {
            int tm = toks[t0];
            iq_gu_job_t gj;
            memset(&gj, 0, sizeof(gj));
            gj.qt_g = qt_g; gj.qt_u = qt_u; gj.wg = wg; gj.wu = wu;
            gj.xq_h = xq_h_m + (size_t)tm * (size_t)nblk_h;
            gj.g_buf = g_buf; gj.u_buf = u_buf; gj.xq_mid = xq_mid;
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gj, NULL, NULL, DS41_MOE_INTER, DS41_H };
            if (t0 == 0 && flush_ring_moe) {
                a78_pool_launch_async(&E->pool, &jgu);
                ds41_uring_submit(&E->ring_moe, 0u);
                a78_pool_join(&E->pool);
            } else {
                a78_pool_run(&E->pool, &jgu);
            }
            cpu_job_t jd = { CJOB_IQ, qt_d, wd, xq_mid, d_buf, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            vec_axpy_f32(delta_m + (size_t)tm * DS41_H, d_buf, ws[t0], DS41_H);
            continue;
        }
        for (int i = 0; i < cw; i++) {
            xqs_h[i] = xq_h_m + (size_t)toks[t0 + i] * (size_t)nblk_h;
            ys_g[i]  = g_buf + (size_t)i * DS41_MOE_INTER;
            ys_u[i]  = u_buf + (size_t)i * DS41_MOE_INTER;
            xqs_m[i] = xq_mid + (size_t)i * (size_t)nblk_m;
            ys_d[i]  = d_buf + (size_t)i * DS41_H;
        }
        iq_macro_job_t jg = { qt_g, cw, wg, xqs_h, ys_g, DS41_MOE_INTER, DS41_H };
        cpu_job_t cg = { CJOB_IQ_MACRO, 0, &jg, NULL, NULL, 0, 0 };
        if (t0 == 0 && flush_ring_moe) {
            a78_pool_launch_async(&E->pool, &cg);
            ds41_uring_submit(&E->ring_moe, 0u);
            a78_pool_join(&E->pool);
        } else {
            a78_pool_run(&E->pool, &cg);
        }

        iq_macro_job_t ju = { qt_u, cw, wu, xqs_h, ys_u, DS41_MOE_INTER, DS41_H };
        cpu_job_t cu = { CJOB_IQ_MACRO, 0, &ju, NULL, NULL, 0, 0 };
        a78_pool_run(&E->pool, &cu);

        float htmp[DS41_MOE_INTER];
        for (int i = 0; i < cw; i++) {
            silu_limit10_buf(ys_g[i], ys_u[i], htmp, DS41_MOE_INTER);
            quantize_q8_k_fast(htmp, xq_mid + (size_t)i * (size_t)nblk_m, DS41_MOE_INTER);
        }

        iq_macro_job_t jd = { qt_d, cw, wd, xqs_m, ys_d, DS41_H, DS41_MOE_INTER };
        cpu_job_t cd = { CJOB_IQ_MACRO, 0, &jd, NULL, NULL, 0, 0 };
        a78_pool_run(&E->pool, &cd);

        for (int i = 0; i < cw; i++) {
            vec_axpy_f32(delta_m + (size_t)toks[t0 + i] * DS41_H, ys_d[i], ws[t0 + i], DS41_H);
        }
    }
}

/* Dedicated Async Hexagon v75 Direct FP16 HMX Macro-MoE Driver Thread (pinned to Cortex-A55 CPU 7).
 * Completely decouples Hexagon v75 HMX from 4xA78C CPU experts: zero HMX starvation between GU->SiLU->DN
 * and multi-wave (T_e > 128) transitions, zero 4xA78C weight-copy stall, and lock-free private delta_npu_m! */
typedef struct {
    int eid;
    int pool_p; /* >= 0: cold_pool slot index to release right after weight copy; < 0: RAM cache hit */
    const uint8_t *wg, *wu, *wd;
} macro_hmx_job_t;

typedef struct {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    pthread_cond_t  cv_done;
    int active;
    int stop;

    /* Per-layer read-only configuration (updated by main thread only while driver is drained/idle) */
    ds41_engine_t *E;
    int layer, M_act, qt_g, qt_u, qt_d;
    size_t sz_g, sz_u, sz_d;
    uint32_t off_g, off_u, off_d;
    const float *x_norm_m;
    const int   *inv_toks;
    const float *inv_ws;
    const int   *exp_off;
    const int   *exp_cnt;
    float *delta_npu_m;
    float *npu_x_m, *npu_g_m, *npu_u_m, *npu_h_m, *npu_d_m;

    /* 4-slot SPSC ring (max 3 in-flight = 1 active + 2 queued -> zero wrap, zero starvation!) */
    macro_hmx_job_t q[4];
    uint32_t q_head;
    volatile uint32_t q_tail;
    volatile uint32_t q_done;
    volatile uint32_t freed_pool_mask;

    int layer_exps;
    uint64_t total_exps;
    double ms_copy;
    double ms_hmx;
} macro_hmx_drv_t;

static void *macro_hmx_drv_fn(void *arg) {
    macro_hmx_drv_t *d = (macro_hmx_drv_t *)arg;
    pin_cpu(7); /* Cortex-A55 core 7: zero contention with 4xA78C (CPUs 0..3)! */
    ds41_engine_t *E = d->E;
    const uint32_t slot_stride = (E->npu.exp_sz >= 20u * 1024u * 1024u) ? (10u * 1024u * 1024u) : 0u;
    int cur_slot = 0;
    int has_next = 0;
    macro_hmx_job_t next_job = {0};

    for (;;) {
        macro_hmx_job_t job;
        if (has_next) {
            job = next_job;
            has_next = 0;
        } else {
            pthread_mutex_lock(&d->mu);
            while (!d->stop && d->q_head == d->q_tail) {
                pthread_cond_wait(&d->cv, &d->mu);
            }
            if (d->stop) {
                pthread_mutex_unlock(&d->mu);
                break;
            }
            job = d->q[d->q_head & 3u];
            d->q_head++;
            pthread_mutex_unlock(&d->mu);

            /* Cold start of queue: copy weights into cur_slot and immediately free cold_pool slot */
            uint32_t s_off = (uint32_t)cur_slot * slot_stride;
            double tc0 = now_us();
            memcpy(E->npu.exp_buf + s_off + d->off_g, job.wg, d->sz_g);
            memcpy(E->npu.exp_buf + s_off + d->off_u, job.wu, d->sz_u);
            memcpy(E->npu.exp_buf + s_off + d->off_d, job.wd, d->sz_d);
            __asm__ volatile("dsb sy" ::: "memory");
            d->ms_copy += (now_us() - tc0) / 1000.0;
            if (job.pool_p >= 0) {
                __atomic_fetch_or(&d->freed_pool_mask, 1u << (unsigned)job.pool_p, __ATOMIC_RELEASE);
            }
        }

        const uint32_t slot_off = (uint32_t)cur_slot * slot_stride;
        const uint32_t va_base  = E->npu.exp_va + slot_off;

        /* Zero private delta_npu_m lazily on the first NPU expert of this layer (0 ms on 4xA78C!) */
        if (d->layer_exps == 0) {
            memset(d->delta_npu_m, 0, (size_t)d->M_act * DS41_H * sizeof(float));
        }

        /* Execute all <=128-token waves on Hexagon v75 Direct FP16 HMX, overlapping next expert's copy behind GU! */
        double th0 = now_us();
        const int te = d->exp_cnt[job.eid];
        const int o_base = d->exp_off[job.eid];
        for (int w0 = 0; w0 < te; w0 += 128) {
            int cw = (w0 + 128 <= te) ? 128 : (te - w0);
            const int *tks = d->inv_toks + o_base + w0;
            for (int i = 0; i < cw; i++) {
                memcpy(d->npu_x_m + (size_t)i * DS41_H,
                       d->x_norm_m + (size_t)tks[i] * DS41_H, DS41_H * sizeof(float));
            }
            uint32_t inv_sz = (w0 == 0) ? (uint32_t)(d->off_d + d->sz_d) : 0u;
            uint32_t y0_off = 0, y1_off = 0;
            if (d->qt_g == d->qt_u) {
                npu_hmx_iq_submit_2mat(&E->npu, d->qt_g, va_base + d->off_g, va_base + d->off_u,
                                       DS41_MOE_INTER, DS41_H, cw, d->npu_x_m, slot_off, inv_sz, &y0_off, &y1_off);
                /* Overlap next queued expert's weight copy into (cur_slot ^ 1) WHILE Hexagon v75 executes GU! */
                if (slot_stride > 0u && !has_next) {
                    pthread_mutex_lock(&d->mu);
                    if (!d->stop && d->q_head != d->q_tail) {
                        next_job = d->q[d->q_head & 3u];
                        d->q_head++;
                        has_next = 1;
                    }
                    pthread_mutex_unlock(&d->mu);
                    if (has_next) {
                        uint32_t n_off = (uint32_t)(cur_slot ^ 1) * slot_stride;
                        memcpy(E->npu.exp_buf + n_off + d->off_g, next_job.wg, d->sz_g);
                        memcpy(E->npu.exp_buf + n_off + d->off_u, next_job.wu, d->sz_u);
                        memcpy(E->npu.exp_buf + n_off + d->off_d, next_job.wd, d->sz_d);
                        __asm__ volatile("dsb sy" ::: "memory");
                        if (next_job.pool_p >= 0) {
                            __atomic_fetch_or(&d->freed_pool_mask, 1u << (unsigned)next_job.pool_p, __ATOMIC_RELEASE);
                        }
                    }
                }
                q4_npu_resp_t r = npu_wait(&E->npu);
                if (r.status != 0) fprintf(stderr, "[ERR] HMX IQ MoE L%d e%d gu rc=%d\n", d->layer, job.eid, r.status);
                fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + y0_off), d->npu_g_m, (size_t)cw * DS41_MOE_INTER);
                fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + y1_off), d->npu_u_m, (size_t)cw * DS41_MOE_INTER);
            } else {
                npu_hmx_iq_submit_1mat(&E->npu, d->qt_g, va_base + d->off_g,
                                       DS41_MOE_INTER, DS41_H, cw, d->npu_x_m, slot_off, inv_sz, &y0_off);
                if (slot_stride > 0u && !has_next) {
                    pthread_mutex_lock(&d->mu);
                    if (!d->stop && d->q_head != d->q_tail) {
                        next_job = d->q[d->q_head & 3u];
                        d->q_head++;
                        has_next = 1;
                    }
                    pthread_mutex_unlock(&d->mu);
                    if (has_next) {
                        uint32_t n_off = (uint32_t)(cur_slot ^ 1) * slot_stride;
                        memcpy(E->npu.exp_buf + n_off + d->off_g, next_job.wg, d->sz_g);
                        memcpy(E->npu.exp_buf + n_off + d->off_u, next_job.wu, d->sz_u);
                        memcpy(E->npu.exp_buf + n_off + d->off_d, next_job.wd, d->sz_d);
                        __asm__ volatile("dsb sy" ::: "memory");
                        if (next_job.pool_p >= 0) {
                            __atomic_fetch_or(&d->freed_pool_mask, 1u << (unsigned)next_job.pool_p, __ATOMIC_RELEASE);
                        }
                    }
                }
                q4_npu_resp_t r0 = npu_wait(&E->npu);
                if (r0.status != 0) fprintf(stderr, "[ERR] HMX IQ MoE L%d e%d g rc=%d\n", d->layer, job.eid, r0.status);
                fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + y0_off), d->npu_g_m, (size_t)cw * DS41_MOE_INTER);
                npu_hmx_iq_submit_1mat(&E->npu, d->qt_u, va_base + d->off_u,
                                       DS41_MOE_INTER, DS41_H, cw, d->npu_x_m, 0u, 0u, &y1_off);
                q4_npu_resp_t r1 = npu_wait(&E->npu);
                if (r1.status != 0) fprintf(stderr, "[ERR] HMX IQ MoE L%d e%d u rc=%d\n", d->layer, job.eid, r1.status);
                fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + y1_off), d->npu_u_m, (size_t)cw * DS41_MOE_INTER);
            }
            silu_limit10_buf(d->npu_g_m, d->npu_u_m, d->npu_h_m, cw * DS41_MOE_INTER);
            npu_hmx_iq_submit_1mat(&E->npu, d->qt_d, va_base + d->off_d,
                                   DS41_H, DS41_MOE_INTER, cw, d->npu_h_m, 0u, 0u, &y0_off);
            q4_npu_resp_t rd = npu_wait(&E->npu);
            if (rd.status != 0) fprintf(stderr, "[ERR] HMX IQ MoE L%d e%d dn rc=%d\n", d->layer, job.eid, rd.status);
            fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + y0_off), d->npu_d_m, (size_t)cw * DS41_H);
            for (int i = 0; i < cw; i++) {
                vec_axpy_f32(d->delta_npu_m + (size_t)tks[i] * DS41_H,
                             d->npu_d_m + (size_t)i * DS41_H, d->inv_ws[o_base + w0 + i], DS41_H);
            }
        }
        d->ms_hmx += (now_us() - th0) / 1000.0;
        d->layer_exps++;
        d->total_exps++;
        if (has_next) cur_slot ^= 1;

        pthread_mutex_lock(&d->mu);
        uint32_t done = __atomic_add_fetch(&d->q_done, 1u, __ATOMIC_RELEASE);
        if (done == d->q_tail) pthread_cond_signal(&d->cv_done);
        pthread_mutex_unlock(&d->mu);
    }
    return NULL;
}

static void macro_hmx_drv_init(macro_hmx_drv_t *d, ds41_engine_t *E,
                               const float *x_norm_m, const int *inv_toks, const float *inv_ws,
                               float *delta_npu_m, float *npu_x_m, float *npu_g_m,
                               float *npu_u_m, float *npu_h_m, float *npu_d_m) {
    memset(d, 0, sizeof(*d));
    d->E           = E;
    d->x_norm_m    = x_norm_m;
    d->inv_toks    = inv_toks;
    d->inv_ws      = inv_ws;
    d->delta_npu_m = delta_npu_m;
    d->npu_x_m     = npu_x_m;
    d->npu_g_m     = npu_g_m;
    d->npu_u_m     = npu_u_m;
    d->npu_h_m     = npu_h_m;
    d->npu_d_m     = npu_d_m;
    pthread_mutex_init(&d->mu, NULL);
    pthread_cond_init(&d->cv, NULL);
    pthread_cond_init(&d->cv_done, NULL);
    pthread_create(&d->th, NULL, macro_hmx_drv_fn, d);
    d->active = 1;
}

static inline uint32_t macro_hmx_drv_inflight(const macro_hmx_drv_t *d) {
    return __atomic_load_n(&d->q_tail, __ATOMIC_RELAXED) - __atomic_load_n(&d->q_done, __ATOMIC_ACQUIRE);
}

static inline void macro_hmx_drv_push(macro_hmx_drv_t *d, int eid, int pool_p,
                                      const uint8_t *wg, const uint8_t *wu, const uint8_t *wd) {
    pthread_mutex_lock(&d->mu);
    uint32_t t = d->q_tail;
    d->q[t & 3u] = (macro_hmx_job_t){ eid, pool_p, wg, wu, wd };
    __atomic_store_n(&d->q_tail, t + 1u, __ATOMIC_RELEASE);
    pthread_cond_signal(&d->cv);
    pthread_mutex_unlock(&d->mu);
}

static inline void macro_hmx_drv_drain(macro_hmx_drv_t *d) {
    if (__atomic_load_n(&d->q_done, __ATOMIC_ACQUIRE) == d->q_tail) return;
    pthread_mutex_lock(&d->mu);
    while (__atomic_load_n(&d->q_done, __ATOMIC_ACQUIRE) != d->q_tail) {
        pthread_cond_wait(&d->cv_done, &d->mu);
    }
    pthread_mutex_unlock(&d->mu);
}

static void macro_hmx_drv_destroy(macro_hmx_drv_t *d) {
    if (!d->active) return;
    pthread_mutex_lock(&d->mu);
    d->stop = 1;
    pthread_cond_signal(&d->cv);
    pthread_mutex_unlock(&d->mu);
    pthread_join(d->th, NULL);
    pthread_cond_destroy(&d->cv_done);
    pthread_cond_destroy(&d->cv);
    pthread_mutex_destroy(&d->mu);
    d->active = 0;
}

/* Main Layer-by-Layer Macro-Batch Prefill entry point (V13: supports suffix start_pos >= 0!) */
static void ds41_prefill_macro_ex(ds41_engine_t *E, const int32_t *hist, int n_prompt,
                                  int start_pos, int macro_max, int32_t *out_next_tok) {
    if (start_pos < 0) start_pos = 0;
    if (start_pos >= n_prompt) return;
    if (macro_max < 64) macro_max = 64;
    if (macro_max > 2048) macro_max = 2048;
    int n_suffix = n_prompt - start_pos;
    int M_cap = (n_suffix < macro_max) ? n_suffix : macro_max;
    /* When start_pos > 0 (suffix macro-prefill), disable CED pruning so all suffix tokens update L0..L39 KV identically to incremental B<=4! */
    const int ced_end = (start_pos > 0) ? 0 : ((n_prompt > DS41_SWA_WIN) ? (n_prompt - DS41_SWA_WIN) : 0);
    const int cand_cap = (start_pos > 0) ? M_cap : DS41_SWA_WIN;

    /* Allocate temporary Macro-Batch buffers (~220 MiB @ 439 tok, ~40 MiB @ 78-tok suffix; freed on return!) */
    float *H_m        = (float *)alloc_4k((size_t)M_cap * DS41_HC_DIM * sizeof(float));
    float *x_norm_m   = (float *)alloc_4k((size_t)M_cap * DS41_H * sizeof(float));
    float *delta_m    = (float *)alloc_4k((size_t)M_cap * DS41_H * sizeof(float));
    float *delta_npu_m= (float *)alloc_4k((size_t)M_cap * DS41_H * sizeof(float));
    float *kv_vec_m   = (float *)alloc_4k((size_t)M_cap * DS41_HEAD_DIM * sizeof(float));
    uint16_t *kv_f16_m= (uint16_t *)alloc_4k((size_t)M_cap * DS41_HEAD_DIM * sizeof(uint16_t));
    float *qr_m       = (float *)alloc_4k((size_t)M_cap * DS41_Q_LORA * sizeof(float));
    float *mhc_pre_a  = (float *)alloc_4k((size_t)M_cap * 4u * sizeof(float)); /* pre_prev carried across layers! */
    float *mhc_pre_b  = (float *)alloc_4k((size_t)M_cap * 4u * sizeof(float)); /* ap saved from Attn -> FFN! */
    float *mhc_post_m = (float *)alloc_4k((size_t)M_cap * 4u * sizeof(float));
    float *mhc_comb_m = (float *)alloc_4k((size_t)M_cap * 16u * sizeof(float));
    float *rlogits_m  = (float *)alloc_4k((size_t)M_cap * DS41_N_EXPERTS * sizeof(float));
    ds41_block_q8_k_t *xq_h_m = (ds41_block_q8_k_t *)alloc_4k((size_t)M_cap * (DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    int16_t *topk_idxs_m = (int16_t *)calloc((size_t)M_cap * DS41_IDX_TOPK, sizeof(int16_t));
    int     *topk_cnt_m  = (int *)calloc((size_t)M_cap, sizeof(int));
    uint8_t *cand_mask_m = (uint8_t *)calloc((size_t)cand_cap * (size_t)E->kv.max_ctx, 1);

    /* Sub-batch S=64 / S=128 dense & attention scratch */
    const int S_ATTN = 64;
    float *q_all_s    = (float *)alloc_4k((size_t)S_ATTN * DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    float *attn_o_s   = (float *)alloc_4k((size_t)S_ATTN * DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    float *oa_buf_s   = (float *)alloc_4k((size_t)S_ATTN * 8192u * sizeof(float));
    float *oa_in_s    = (float *)alloc_4k((size_t)S_ATTN * 4096u * sizeof(float));
    float *oa_out_s   = (float *)alloc_4k((size_t)S_ATTN * DS41_O_LORA * sizeof(float));
    float *shexp_gu_s = (float *)alloc_4k(128u * DS41_MOE_INTER * 2u * sizeof(float));
    float *shexp_h_s  = (float *)alloc_4k(128u * DS41_MOE_INTER * sizeof(float));
    float *kv_act_t[4];
    for (int t = 0; t < 4; t++)
        kv_act_t[t] = (float *)alloc_4k((size_t)(DS41_SWA_WIN + DS41_IDX_TOPK) * DS41_HEAD_DIM * sizeof(float));

    /* CSA2 & Indexer temp buffers */
    float *comp_kv_m   = (float *)alloc_4k((size_t)M_cap * DS41_HEAD_DIM * sizeof(float));
    float *comp_gate_m = (float *)alloc_4k((size_t)M_cap * DS41_HEAD_DIM * sizeof(float));
    float *idx_q_m     = (float *)alloc_4k((size_t)M_cap * DS41_IDX_HEADS * DS41_IDX_DIM * sizeof(float));
    float *idx_w_m     = (float *)alloc_4k((size_t)M_cap * DS41_IDX_HEADS * sizeof(float));

    /* Engram S=64 sub-batch buffers */
    float *eng_rows_s   = (float *)alloc_4k(64u * 6144u * sizeof(float));
    float *eng_kv_out_s = (float *)alloc_4k(64u * 25600u * sizeof(float));
    uint8_t *eng_io_s   = (uint8_t *)alloc_4k(128u * 8192u);
    float *eng_uniq_s   = (float *)alloc_4k(64u * 24u * 256u * sizeof(float));

    /* Macro-MoE work buffers: A78C (<=64), A55 (<=16), Hexagon v75 HMX (<=128) */
    float *exp_g_m = (float *)alloc_4k(64u * DS41_MOE_INTER * sizeof(float));
    float *exp_u_m = (float *)alloc_4k(64u * DS41_MOE_INTER * sizeof(float));
    float *exp_d_m = (float *)alloc_4k(64u * DS41_H * sizeof(float));
    ds41_block_q8_k_t *exp_xqm = (ds41_block_q8_k_t *)alloc_4k(64u * (DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    float *a55_g_m = (float *)alloc_4k(16u * DS41_MOE_INTER * sizeof(float));
    float *a55_u_m = (float *)alloc_4k(16u * DS41_MOE_INTER * sizeof(float));
    float *a55_d_m = (float *)alloc_4k(16u * DS41_H * sizeof(float));
    ds41_block_q8_k_t *a55_xqm = (ds41_block_q8_k_t *)alloc_4k(16u * (DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    float *npu_x_m = (float *)alloc_4k(128u * DS41_H * sizeof(float));
    float *npu_g_m = (float *)alloc_4k(128u * DS41_MOE_INTER * sizeof(float));
    float *npu_u_m = (float *)alloc_4k(128u * DS41_MOE_INTER * sizeof(float));
    float *npu_h_m = (float *)alloc_4k(128u * DS41_MOE_INTER * sizeof(float));
    float *npu_d_m = (float *)alloc_4k(128u * DS41_H * sizeof(float));

    /* Inverted routing table [M_cap * top_k] */
    int *inv_toks = (int *)malloc((size_t)M_cap * (size_t)E->top_k * sizeof(int));
    float *inv_ws = (float *)malloc((size_t)M_cap * (size_t)E->top_k * sizeof(float));
    int *tok_eids = (int *)malloc((size_t)M_cap * (size_t)E->top_k * sizeof(int));
    float *tok_ews = (float *)malloc((size_t)M_cap * (size_t)E->top_k * sizeof(float));

    /* 16-slot Double-Buffered Cold Expert Streaming Pool (~136 MiB, configurable QD=4..10, default 6!) */
    enum { COLD_SLOTS = 16 };
    const int cold_qd = (E->prefill_qd >= 2 && E->prefill_qd <= 10) ? E->prefill_qd : 6;
    size_t max_sl_cap[3] = {0, 0, 0};
    for (int l = 0; l < DS41_N_LAYERS; l++)
        for (int s = 0; s < 3; s++)
            if (E->cache.slice_cap[l][s] > max_sl_cap[s]) max_sl_cap[s] = E->cache.slice_cap[l][s];
    uint8_t *cold_pool[COLD_SLOTS][3];
    for (int p = 0; p < COLD_SLOTS; p++)
        for (int s = 0; s < 3; s++)
            cold_pool[p][s] = (uint8_t *)alloc_4k(max_sl_cap[s]);

    /* Prefill stage telemetry */
    double pf_dense = 0, pf_attn = 0, pf_mhc = 0, pf_eng = 0, pf_rtr = 0, pf_shexp = 0;
    double pf_moe_hit = 0, pf_moe_cold = 0, pf_io_wait = 0, pf_npu_wait = 0, pf_a55_wait = 0, pf_head = 0;
    double pf_io_sub = 0;
    uint64_t pf_uniq_cold = 0, pf_a55_exps = 0, pf_rq_empty = 0;
    uint64_t pf_a78_b1 = 0, pf_a78_b23 = 0, pf_a78_b4p = 0;
    double pf_a78_b1_ms = 0, pf_a78_b23_ms = 0, pf_a78_b4p_ms = 0;
    /* V14-D per-layer prefill/suffix profiling */
    uint64_t pf_l_hit[DS41_N_LAYERS] = {0}, pf_l_cold[DS41_N_LAYERS] = {0};
    uint64_t pf_l_rq_empty[DS41_N_LAYERS] = {0}, pf_l_ssd_bytes[DS41_N_LAYERS] = {0};
    double   pf_l_io_wait[DS41_N_LAYERS] = {0}, pf_l_io_sub[DS41_N_LAYERS] = {0};
    double   pf_l_cold_ms[DS41_N_LAYERS] = {0}, pf_l_npu_wait[DS41_N_LAYERS] = {0}, pf_l_a55_wait[DS41_N_LAYERS] = {0};

    const int use_hmx_moe = (E->npu.hmx_fp16 && E->use_hmx_prefill && E->npu.exp_buf != NULL && E->npu.exp_va != 0u);
    macro_hmx_drv_t hmx_drv;
    memset(&hmx_drv, 0, sizeof(hmx_drv));
    if (use_hmx_moe) {
        macro_hmx_drv_init(&hmx_drv, E, x_norm_m, inv_toks, inv_ws,
                           delta_npu_m, npu_x_m, npu_g_m, npu_u_m, npu_h_m, npu_d_m);
    }

    for (int chunk_start = start_pos; chunk_start < n_prompt; chunk_start += macro_max) {
        int M = (chunk_start + macro_max <= n_prompt) ? macro_max : (n_prompt - chunk_start);
        int is_last_chunk = (chunk_start + M == n_prompt);
        int ced_m0 = ced_end - chunk_start;
        if (ced_m0 < 0) ced_m0 = 0;
        if (ced_m0 > M) ced_m0 = M;

        /* 0. Token embeddings -> 4-stream H_m + Single-Pass mHC initial pre_prev = {1, 0, 0, 0}! */
        uint8_t emb_raw[20480];
        for (int m = 0; m < M; m++) {
            float *Hm = H_m + (size_t)m * DS41_HC_DIM;
            pread_all(E->embd_fd, emb_raw, E->embd_row_bytes,
                      E->embd_off + (uint64_t)hist[chunk_start + m] * E->embd_row_bytes);
            ds41_dequant_q8_0(emb_raw, Hm, DS41_H);
            for (int c = 1; c < 4; c++) memcpy(Hm + (size_t)c * DS41_H, Hm, DS41_H * sizeof(float));
            mhc_pre_a[(size_t)m * 4u + 0u] = 1.0f;
            mhc_pre_a[(size_t)m * 4u + 1u] = 0.0f;
            mhc_pre_a[(size_t)m * 4u + 2u] = 0.0f;
            mhc_pre_a[(size_t)m * 4u + 3u] = 0.0f;
        }

        /* 1. Layer-by-Layer Macro-Batch Loop (l = 0 .. 39) */
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            int m_base = (l > DS41_CAND_SRC) ? ced_m0 : 0;
            int M_act  = M - m_base;
            if (M_act <= 0) break;

            const ds41_layer_w_t *lw = &E->W.L[l];
            float *H_act   = H_m + (size_t)m_base * DS41_HC_DIM;
            float *pre_act = mhc_pre_a + (size_t)m_base * 4u;

            /* 1a. Engram at L1 and L14 (batched deduplicated sorted O_DIRECT + B=64 HMX engram_kv!) */
            if (E->use_engram && lw->engram_mod >= 0 && E->meta.has_engram && E->gguf.engram_fd_direct >= 0) {
                double te0 = now_us();
                int em = lw->engram_mod;
                macro_eng_req_t reqs[64 * 24];
                uint64_t u_rows[64 * 24];
                uint32_t u_leads[128];
                const float inv_sq = 1.0f / sqrtf((float)DS41_H);

                for (int s0 = 0; s0 < M_act; s0 += 64) {
                    int sb = (s0 + 64 <= M_act) ? 64 : (M_act - s0);
                    int nr = 0;
                    for (int b = 0; b < sb; b++) {
                        uint64_t r24[24];
                        ds41_engram_hash_pos(&E->meta, em, hist, chunk_start + m_base + s0 + b, r24);
                        for (int c = 0; c < 24; c++) reqs[nr++] = (macro_eng_req_t){ r24[c], b, c };
                    }
                    qsort(reqs, (size_t)nr, sizeof(macro_eng_req_t), cmp_macro_eng_row);
                    int nu = 0;
                    for (int i = 0; i < nr; i++) {
                        if (nu == 0 || reqs[i].row_id != u_rows[nu - 1]) u_rows[nu++] = reqs[i].row_id;
                    }
                    for (int u0 = 0; u0 < nu; u0 += 128) {
                        int ub = (u0 + 128 <= nu) ? 128 : (nu - u0);
                        for (int j = 0; j < ub; j++) {
                            uint64_t raw_off = E->gguf.engram_data_off + u_rows[u0 + j] * 144ull;
                            uint64_t al_off  = raw_off & ~(uint64_t)4095u;
                            u_leads[j] = (uint32_t)(raw_off - al_off);
                            uint32_t al_len = (u_leads[j] + 144u <= 4096u) ? 4096u : 8192u;
                            ds41_uring_prep_read(&E->ring, E->gguf.engram_fd_direct,
                                                 eng_io_s + (size_t)j * 8192u, al_len, al_off, (uint64_t)j);
                        }
                        ds41_uring_submit(&E->ring, 0u);
                        int rem = ub;
                        while (rem > 0) {
                            uint64_t ud = 0; int32_t res = 0; int got = 0;
                            while (ds41_uring_peek_cqe(&E->ring, &ud, &res)) { rem--; got++; }
                            if (rem > 0 && got == 0) ds41_uring_submit(&E->ring, 1u);
                        }
                        for (int j = 0; j < ub; j++) {
                            ds41_dequant_iq4_nl(eng_io_s + (size_t)j * 8192u + u_leads[j],
                                                eng_uniq_s + (size_t)(u0 + j) * 256u, 256);
                        }
                    }
                    int ui = 0;
                    for (int i = 0; i < nr; i++) {
                        while (u_rows[ui] < reqs[i].row_id) ui++;
                        memcpy(eng_rows_s + (size_t)reqs[i].tok_idx * 6144u + (size_t)reqs[i].chunk_idx * 256u,
                               eng_uniq_s + (size_t)ui * 256u, 256u * sizeof(float));
                    }
                    proj_macro_q4_t32(E, lw->va_engram_kv != 0, lw->va_engram_kv, lw->cpu_engram_kv,
                                      25600u, 6144u, sb, eng_rows_s, eng_kv_out_s);
                    for (int b = 0; b < sb; b++) {
                        float *Hb = H_act + (size_t)(s0 + b) * DS41_HC_DIM;
                        const float *keys = eng_kv_out_s + (size_t)b * 25600u;
                        const float *val  = keys + 4 * DS41_H;
                        for (int c = 0; c < 4; c++) {
                            float *hc = Hb + c * DS41_H;
                            const float *kc = keys + c * DS41_H;
                            const float *gw = lw->engram_gate + c * DS41_H;
                            double sh = 0.0, sk = 0.0, dot = 0.0;
                            for (int d = 0; d < DS41_H; d++) {
                                sh  += (double)hc[d] * hc[d];
                                sk  += (double)kc[d] * kc[d];
                                dot += (double)hc[d] * (double)gw[d] * (double)kc[d];
                            }
                            double rstd = (1.0 / sqrt(sh / DS41_H + DS41_NORM_EPS)) *
                                          (1.0 / sqrt(sk / DS41_H + DS41_NORM_EPS));
                            float sc_dot = (float)(dot * rstd * (double)inv_sq);
                            float mag = sqrtf(fmaxf(fabsf(sc_dot), 1e-6f));
                            float sg = (sc_dot < 0.0f) ? -mag : mag;
                            float gate = 1.0f / (1.0f + expf(-sg));
                            for (int d = 0; d < DS41_H; d++) hc[d] += gate * val[d];
                        }
                    }
                }
                pf_eng += (now_us() - te0) / 1000.0;
            }

            /* 1b. Single-Pass Pre-Attention mHC (collapse with pre_act=pre_prev, save ap -> mhc_pre_b!) */
            double tm0 = now_us();
            {
                par_mhc_pre_ctx_t mc = {
                    M_act, H_act, lw->hc_attn_fn, lw->hc_attn_scale, lw->hc_attn_base,
                    lw->attn_norm, pre_act, mhc_pre_b, mhc_post_m, mhc_comb_m, x_norm_m, NULL
                };
                cpu_job_t j = { CJOB_PARALLEL_FN, 0, (const void *)par_mhc_pre_fn, &mc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &j);
            }
            pf_mhc += (now_us() - tm0) / 1000.0;

            /* 1c. Batched q_a + kv (Direct FP16 HMX 2-mat B=128!) */
            double td0 = now_us();
            proj_macro_q4_t32_2mat(E, lw->on_npu,
                                   lw->va_qa, lw->cpu_qa, DS41_Q_LORA,
                                   lw->va_kv, lw->cpu_kv, DS41_HEAD_DIM,
                                   DS41_H, M_act, x_norm_m, qr_m, kv_vec_m);
            pf_dense += (now_us() - td0) / 1000.0;

            /* 1d. Parallel KV norm + RoPE (exact FP16 store) & q_a norm, CSA2 Compression, Lightning Indexer */
            double ta0 = now_us();
            const int ratio = DS41_COMPRESS_RATIO[l];
            const int bank  = DS41_KV_BANK[l];
            const int half  = DS41_ROPE_DIM / 2;
            {
                par_kv_qr_norm_ctx_t nc = {
                    M_act, chunk_start + m_base, ratio, lw->kv_norm, lw->q_a_norm,
                    ratio ? E->kv.cos_comp : E->kv.cos_raw,
                    ratio ? E->kv.sin_comp : E->kv.sin_raw,
                    kv_vec_m, kv_f16_m, qr_m
                };
                cpu_job_t j = { CJOB_PARALLEL_FN, 0, (const void *)par_kv_qr_norm_fn, &nc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &j);
            }

            if (ratio > 0 && DS41_KV_SRC[l] == l) {
                par_bf16_gemm_ctx_t ck = { M_act, DS41_H, DS41_HEAD_DIM, lw->comp_kv, x_norm_m, comp_kv_m };
                cpu_job_t jk = { CJOB_PARALLEL_FN, 0, (const void *)par_bf16_gemm_fn, &ck, NULL, 0, 0 };
                a78_pool_run(&E->pool, &jk);
                if (ratio == 2) {
                    par_bf16_gemm_ctx_t cg = { M_act, DS41_H, DS41_HEAD_DIM, lw->comp_gate, x_norm_m, comp_gate_m };
                    cpu_job_t jg = { CJOB_PARALLEL_FN, 0, (const void *)par_bf16_gemm_fn, &cg, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &jg);
                }
                float lat[DS41_HEAD_DIM], ik_f[DS41_IDX_DIM];
                for (int m = 0; m < M_act; m++) {
                    int pos = chunk_start + m_base + m;
                    int has_latent = 0;
                    if (ratio == 1) {
                        rms_norm(comp_kv_m + (size_t)m * DS41_HEAD_DIM, lw->comp_norm, lat, DS41_HEAD_DIM, DS41_NORM_EPS);
                        has_latent = 1;
                    } else {
                        int slot = pos % ratio;
                        float *st_kv = E->kv.comp_st_kv + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
                        float *st_sc = E->kv.comp_st_sc + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
                        memcpy(st_kv, comp_kv_m   + (size_t)m * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(float));
                        memcpy(st_sc, comp_gate_m + (size_t)m * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(float));
                        if ((pos + 1) % ratio == 0) {
                            const float *k0 = E->kv.comp_st_kv + ((size_t)bank * 2u + 0u) * DS41_HEAD_DIM;
                            const float *k1 = E->kv.comp_st_kv + ((size_t)bank * 2u + 1u) * DS41_HEAD_DIM;
                            const float *s0 = E->kv.comp_st_sc + ((size_t)bank * 2u + 0u) * DS41_HEAD_DIM;
                            const float *s1 = E->kv.comp_st_sc + ((size_t)bank * 2u + 1u) * DS41_HEAD_DIM;
                            for (int d = 0; d < DS41_HEAD_DIM; d++) {
                                float mx = (s0[d] > s1[d]) ? s0[d] : s1[d];
                                float e0 = expf(s0[d] - mx), e1 = expf(s1[d] - mx);
                                lat[d] = (e0 * k0[d] + e1 * k1[d]) / (e0 + e1);
                            }
                            rms_norm(lat, lw->comp_norm, lat, DS41_HEAD_DIM, DS41_NORM_EPS);
                            has_latent = 1;
                        }
                    }
                    if (has_latent) {
                        int gpos = pos + 1 - ratio;
                        int cidx = pos / ratio;
                        const float *cg_r = E->kv.cos_comp + (size_t)gpos * half;
                        const float *sg_r = E->kv.sin_comp + (size_t)gpos * half;
                        bf16_matvec_rows(lw->idx_k, lat, ik_f, 0, DS41_IDX_DIM, DS41_HEAD_DIM);
                        rms_norm(ik_f, lw->idx_k_norm, ik_f, DS41_IDX_DIM, DS41_NORM_EPS);
                        apply_rope_vec(ik_f + (DS41_IDX_DIM - DS41_ROPE_DIM), cg_r, sg_r, 0);
                        uint16_t *ik_dst = E->kv.idx_k + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_IDX_DIM;
                        for (int d = 0; d < DS41_IDX_DIM; d++) ik_dst[d] = f32_to_fp16(ik_f[d]);

                        apply_rope_vec(lat + DS41_NOPE_DIM, cg_r, sg_r, 0);
                        uint16_t *ck_dst = E->kv.comp_kv + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_HEAD_DIM;
                        for (int d = 0; d < DS41_HEAD_DIM; d++) ck_dst[d] = f32_to_fp16(lat[d]);
                    }
                }
            }

            if (ratio > 0 && DS41_IS_IDX_SRC[l]) {
                int max_pos  = chunk_start + m_base + M_act - 1;
                int max_clen = (max_pos + 1) / ratio;
                if (max_clen <= DS41_IDX_TOPK) {
                    for (int m = 0; m < M_act; m++) {
                        int cl = (chunk_start + m_base + m + 1) / ratio;
                        topk_cnt_m[m_base + m] = cl;
                        int16_t *tids = topk_idxs_m + (size_t)(m_base + m) * DS41_IDX_TOPK;
                        for (int t = 0; t < cl; t++) tids[t] = (int16_t)t;
                        if (l == DS41_CAND_SRC && (m_base + m) >= ced_m0) {
                            int dm = (m_base + m) - ced_m0;
                            if (dm >= 0 && dm < cand_cap)
                                memset(cand_mask_m + (size_t)dm * (size_t)E->kv.max_ctx, 1, (size_t)cl);
                        }
                    }
                } else {
                    par_bf16_gemm_ctx_t cq = { M_act, DS41_Q_LORA, DS41_IDX_HEADS * DS41_IDX_DIM, lw->idx_q_b, qr_m, idx_q_m };
                    cpu_job_t jq = { CJOB_PARALLEL_FN, 0, (const void *)par_bf16_gemm_fn, &cq, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &jq);
                    par_bf16_gemm_ctx_t cw = { M_act, DS41_H, DS41_IDX_HEADS, lw->idx_proj, x_norm_m, idx_w_m };
                    cpu_job_t jw = { CJOB_PARALLEL_FN, 0, (const void *)par_bf16_gemm_fn, &cw, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &jw);

                    par_idx_macro_ctx_t ic = {
                        l, bank, chunk_start, M_act, m_base, E, idx_q_m, idx_w_m,
                        topk_idxs_m, topk_cnt_m, cand_mask_m, ced_m0, cand_cap, 0
                    };
                    cpu_job_t ji = { CJOB_PARALLEL_FN, 0, (const void *)par_idx_macro_fn, &ic, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &ji);
                }
            }
            pf_attn += (now_us() - ta0) / 1000.0;

            /* 1e. Sub-batched S=64: q_b (HMX B=64) -> 4-Core Native FP16 MQA FlashAttention -> wo_a + wo_b (HMX B=64) */
            const size_t oa_grp_sz = q4_tile32_mat_bytes(DS41_O_LORA, 4096u);
            for (int s0 = 0; s0 < M_act; s0 += S_ATTN) {
                int sb = (s0 + S_ATTN <= M_act) ? S_ATTN : (M_act - s0);

                double tqb0 = now_us();
                proj_macro_q4_t32(E, lw->on_npu, lw->va_qb, lw->cpu_qb,
                                  DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, sb,
                                  qr_m + (size_t)s0 * DS41_Q_LORA, q_all_s);
                pf_dense += (now_us() - tqb0) / 1000.0;

                double tfa0 = now_us();
                int did_hmx_mqa = 0;
                if (E->npu.hmx_fp16 && E->use_hmx_prefill) {
                    /* V8d: Batched T=16 Direct FP16 HMX 64-Head MQA FlashAttention sharing win_kv + comp_kv! */
                    const float mqa_scale = 1.0f / sqrtf((float)DS41_HEAD_DIM);
                    const uint16_t *win_base_l  = E->kv.win_kv + (size_t)l * DS41_SWA_WIN * DS41_HEAD_DIM;
                    const uint16_t *comp_base_l = (ratio > 0) ? (E->kv.comp_kv + (size_t)bank * (size_t)E->kv.max_ctx * DS41_HEAD_DIM) : NULL;
                    const int16_t  *tk_ids_l    = topk_idxs_m + (size_t)m_base * DS41_IDX_TOPK;
                    const int      *tk_cnt_l    = topk_cnt_m + m_base;
                    did_hmx_mqa = 1;
                    for (int t0 = 0; t0 < sb; t0 += 16) {
                        int T = (t0 + 16 <= sb) ? 16 : (sb - t0);
                        int pos_first = chunk_start + m_base + s0 + t0;
                        int pos_last  = pos_first + T - 1;
                        int win_p0    = (pos_first + 1 > DS41_SWA_WIN) ? (pos_first + 1 - DS41_SWA_WIN) : 0;
                        int n_win_u   = pos_last - win_p0 + 1;
                        int max_cidx  = -1;
                        if (ratio > 0) {
                            for (int t = 0; t < T; t++) {
                                int mm = s0 + t0 + t;
                                int nc = tk_cnt_l[mm];
                                if (nc > 0) {
                                    int last_c = (int)tk_ids_l[(size_t)mm * DS41_IDX_TOPK + (nc - 1)];
                                    if (last_c > max_cidx) max_cidx = last_c;
                                }
                            }
                        }
                        int n_comp_u = (max_cidx >= 0) ? (max_cidx + 1) : 0;
                        int kv_len   = n_win_u + n_comp_u;
                        int n_blk    = (kv_len + 63) >> 6;
                        uint32_t q_bytes   = (uint32_t)T * 65536u;
                        uint32_t sinks_off = q_bytes;
                        uint32_t mask_off  = (sinks_off + 256u + 63u) & ~63u;
                        uint32_t mask_sz   = (uint32_t)T * (uint32_t)n_blk * 8u;
                        uint32_t k_off     = (mask_off + mask_sz + 127u) & ~127u;
                        uint32_t k_bytes   = (uint32_t)kv_len * 1024u;
                        if (kv_len > 4096 || k_off + k_bytes > Q4_NPU_IO_TOTAL) {
                            /* Fallback to ARMv8.2 FP16 MQA for this slice if ultra-long context exceeds io_buf */
                            par_attn_macro_ctx_t ac = {
                                l, chunk_start + m_base, s0 + t0, T, ratio, bank, 1,
                                E, kv_f16_m, q_all_s + (size_t)t0 * DS41_N_HEADS * DS41_HEAD_DIM,
                                attn_o_s + (size_t)t0 * DS41_N_HEADS * DS41_HEAD_DIM,
                                tk_ids_l, tk_cnt_l,
                                { kv_act_t[0], kv_act_t[1], kv_act_t[2], kv_act_t[3] }, 0
                            };
                            cpu_job_t ja = { CJOB_PARALLEL_FN, 0, (const void *)par_attn_macro_fn, &ac, NULL, 0, 0 };
                            a78_pool_run(&E->pool, &ja);
                            continue;
                        }

                        /* 1. Parallel 4xA78C forward-RoPE + 1/sqrt(512) scale + FP16 pack Q -> io_buf[0] */
                        par_q_rope_f16_ctx_t qc = {
                            T, chunk_start + m_base, s0 + t0, ratio, mqa_scale, E,
                            q_all_s + (size_t)t0 * DS41_N_HEADS * DS41_HEAD_DIM,
                            (uint16_t *)(E->npu.io_buf + 0u)
                        };
                        cpu_job_t jq_r = { CJOB_PARALLEL_FN, 0, (const void *)par_q_rope_f16_fn, &qc, NULL, 0, 0 };
                        a78_pool_run(&E->pool, &jq_r);

                        /* 2. Pack sinks, exact 1-bit per-token KV mask, and shared win_kv + comp_kv into io_buf */
                        memcpy(E->npu.io_buf + sinks_off, lw->attn_sinks, DS41_N_HEADS * sizeof(float));
                        uint32_t *m_io = (uint32_t *)(E->npu.io_buf + mask_off);
                        memset(m_io, 0, mask_sz);
                        for (int t = 0; t < T; t++) {
                            int mm  = s0 + t0 + t;
                            int pos = chunk_start + m_base + mm;
                            int p0  = (pos + 1 > DS41_SWA_WIN) ? (pos + 1 - DS41_SWA_WIN) : 0;
                            uint32_t *mt = m_io + (size_t)t * (size_t)(n_blk * 2);
                            for (int p = p0; p <= pos; p++) {
                                int idx = p - win_p0;
                                mt[idx >> 5] |= (1u << (idx & 31));
                            }
                            if (ratio > 0) {
                                int nc = tk_cnt_l[mm];
                                const int16_t *tids = tk_ids_l + (size_t)mm * DS41_IDX_TOPK;
                                for (int k = 0; k < nc; k++) {
                                    int idx = n_win_u + (int)tids[k];
                                    mt[idx >> 5] |= (1u << (idx & 31));
                                }
                            }
                        }
                        uint16_t *kv_io = (uint16_t *)(E->npu.io_buf + k_off);
                        for (int i = 0; i < n_win_u; i++) {
                            int p = win_p0 + i;
                            const uint16_t *src = (p >= chunk_start + m_base)
                                ? (kv_f16_m + (size_t)(p - (chunk_start + m_base)) * DS41_HEAD_DIM)
                                : (win_base_l + (size_t)(p % DS41_SWA_WIN) * DS41_HEAD_DIM);
                            memcpy(kv_io + (size_t)i * DS41_HEAD_DIM, src, DS41_HEAD_DIM * sizeof(uint16_t));
                        }
                        if (n_comp_u > 0) {
                            memcpy(kv_io + (size_t)n_win_u * DS41_HEAD_DIM, comp_base_l,
                                   (size_t)n_comp_u * DS41_HEAD_DIM * sizeof(uint16_t));
                        }

                        /* 3. Execute Direct FP16 HMX 64-Head MQA FlashAttention on Hexagon v75! */
                        int mqa_rc = npu_hmx_ds41_mqa_exec(&E->npu, T, kv_len, 0u, sinks_off, mask_off,
                                                           k_off, 1, k_off + k_bytes);
                        if (mqa_rc != 0) fprintf(stderr, "[ERR] HMX MQA prefill L%d s=%d rc=%d\n", l, s0 + t0, mqa_rc);

                        /* 4. Parallel 4xA78C FP16 -> FP32 + inverse RoPE -> attn_o_s */
                        par_o_f16_invrope_ctx_t oc = {
                            T, chunk_start + m_base, s0 + t0, ratio, E,
                            (const uint16_t *)(E->npu.io_buf + 0u),
                            attn_o_s + (size_t)t0 * DS41_N_HEADS * DS41_HEAD_DIM
                        };
                        cpu_job_t jo_r = { CJOB_PARALLEL_FN, 0, (const void *)par_o_f16_invrope_fn, &oc, NULL, 0, 0 };
                        a78_pool_run(&E->pool, &jo_r);
                    }
                }
                if (!did_hmx_mqa) {
                    par_attn_macro_ctx_t ac = {
                        l, chunk_start + m_base, s0, sb, ratio, bank, E->use_hmx_prefill,
                        E, kv_f16_m, q_all_s, attn_o_s,
                        topk_idxs_m + (size_t)m_base * DS41_IDX_TOPK, topk_cnt_m + m_base,
                        { kv_act_t[0], kv_act_t[1], kv_act_t[2], kv_act_t[3] }, 0
                    };
                    cpu_job_t ja = { CJOB_PARALLEL_FN, 0, (const void *)par_attn_macro_fn, &ac, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &ja);
                }
                pf_attn += (now_us() - tfa0) / 1000.0;

                double two0 = now_us();
                for (int g = 0; g < DS41_O_GROUPS; g++) {
                    for (int b = 0; b < sb; b++) {
                        memcpy(oa_in_s + (size_t)b * 4096u,
                               attn_o_s + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM + (size_t)g * 4096u,
                               4096u * sizeof(float));
                    }
                    proj_macro_q4_t32(E, lw->on_npu,
                                      lw->on_npu ? (lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz)) : 0u,
                                      lw->on_npu ? NULL : (lw->cpu_oa + (size_t)g * oa_grp_sz),
                                      DS41_O_LORA, 4096u, sb, oa_in_s, oa_out_s);
                    for (int b = 0; b < sb; b++) {
                        memcpy(oa_buf_s + (size_t)b * 8192u + (size_t)g * DS41_O_LORA,
                               oa_out_s + (size_t)b * DS41_O_LORA, DS41_O_LORA * sizeof(float));
                    }
                }
                proj_macro_q4_t32(E, lw->on_npu, lw->va_ob, lw->cpu_ob,
                                  DS41_H, 8192u, sb, oa_buf_s, delta_m + (size_t)s0 * DS41_H);
                pf_dense += (now_us() - two0) / 1000.0;
            }

            /* Commit tail <=128 post-RoPE FP16 KV slots of layer l into E->kv.win_kv ring buffer! */
            {
                int tail0 = (M_act > DS41_SWA_WIN) ? (M_act - DS41_SWA_WIN) : 0;
                for (int m = tail0; m < M_act; m++) {
                    int pos = chunk_start + m_base + m;
                    uint16_t *wslot = E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)(pos % DS41_SWA_WIN)) * DS41_HEAD_DIM;
                    memcpy(wslot, kv_f16_m + (size_t)m * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
                }
            }

            /* 1f. Single-Pass mHC Post-Attn + Pre-FFN (collapse with ap=mhc_pre_b, save fp -> pre_act for L+1!) */
            double tm1 = now_us();
            {
                par_mhc_post_ctx_t pc = { M_act, delta_m, mhc_post_m, mhc_comb_m, H_act };
                cpu_job_t jp = { CJOB_PARALLEL_FN, 0, (const void *)par_mhc_post_fn, &pc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &jp);

                par_mhc_pre_ctx_t mc = {
                    M_act, H_act, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base,
                    lw->ffn_norm, mhc_pre_b, pre_act, mhc_post_m, mhc_comb_m, x_norm_m, xq_h_m
                };
                cpu_job_t jm = { CJOB_PARALLEL_FN, 0, (const void *)par_mhc_pre_fn, &mc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &jm);
            }
            pf_mhc += (now_us() - tm1) / 1000.0;

            /* 1g. Batched Router (4-tok NEON BF16 GEMM) -> Inverted Expert Table */
            double tr0 = now_us();
            {
                par_bf16_gemm_ctx_t rc = { M_act, DS41_H, DS41_N_EXPERTS, lw->gate_inp, x_norm_m, rlogits_m };
                cpu_job_t jr = { CJOB_PARALLEL_FN, 0, (const void *)par_bf16_gemm_fn, &rc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &jr);
            }
            int exp_cnt[DS41_N_EXPERTS] = {0};
            int exp_off[DS41_N_EXPERTS + 1];
            const int k_act = E->top_k;
            for (int m = 0; m < M_act; m++) {
                const float *rl = rlogits_m + (size_t)m * DS41_N_EXPERTS;
                float rsc[DS41_N_EXPERTS];
                for (int e = 0; e < DS41_N_EXPERTS; e++) {
                    float z = rl[e];
                    rsc[e] = sqrtf((z > 20.0f) ? z : log1pf(expf(z)));
                }
                uint8_t chosen[DS41_N_EXPERTS] = {0};
                float w_sum = 0.0f;
                int *te = tok_eids + (size_t)m * (size_t)k_act;
                float *tw = tok_ews + (size_t)m * (size_t)k_act;
                for (int k = 0; k < k_act; k++) {
                    int best = 0; float bv = -1e30f;
                    for (int e = 0; e < DS41_N_EXPERTS; e++) {
                        if (chosen[e]) continue;
                        float v = rsc[e] + lw->exp_probs_b[e];
                        if (v > bv) { bv = v; best = e; }
                    }
                    chosen[best] = 1;
                    te[k] = best;
                    tw[k] = rsc[best];
                    w_sum += rsc[best];
                    exp_cnt[best]++;
                }
                float inv_w = (w_sum > 1e-20f) ? (DS41_ROUTE_SCALE / w_sum) : 0.0f;
                for (int k = 0; k < k_act; k++) tw[k] *= inv_w;
            }
            exp_off[0] = 0;
            for (int e = 0; e < DS41_N_EXPERTS; e++) exp_off[e + 1] = exp_off[e] + exp_cnt[e];
            int exp_cur[DS41_N_EXPERTS];
            memcpy(exp_cur, exp_off, DS41_N_EXPERTS * sizeof(int));
            for (int m = 0; m < M_act; m++) {
                const int *te = tok_eids + (size_t)m * (size_t)k_act;
                const float *tw = tok_ews + (size_t)m * (size_t)k_act;
                for (int k = 0; k < k_act; k++) {
                    int idx = exp_cur[te[k]]++;
                    inv_toks[idx] = m;
                    inv_ws[idx]   = tw[k];
                }
            }
            pf_rtr += (now_us() - tr0) / 1000.0;

            /* V14-D Suffix LRFU Mode 2 (causal token-by-token replay): preserve existing LRFU history
             * and decay/increment strictly using each suffix prompt token's routed experts (0 future info!). */
            if (start_pos > 0 && E->cache.policy == 1 && E->cache.lrfu_ready && E->suffix_lrfu_mode == 2) {
                for (int m = 0; m < M_act; m++) {
                    exp_cache_lrfu_begin_layer(&E->cache, l, tok_eids + (size_t)m * (size_t)k_act, k_act);
                }
            }

            /* 1h. Batched Shared Expert (Direct FP16 HMX B=128!) -> initializes delta_m */
            double tsh0 = now_us();
            for (int s0 = 0; s0 < M_act; s0 += 128) {
                int sb = (s0 + 128 <= M_act) ? 128 : (M_act - s0);
                proj_macro_q4_t32(E, lw->on_npu, lw->va_shexp_gu, lw->cpu_shexp_gu,
                                  DS41_MOE_INTER * 2u, DS41_H, sb,
                                  x_norm_m + (size_t)s0 * DS41_H, shexp_gu_s);
                par_shexp_silu_ctx_t sc = { sb, shexp_gu_s, shexp_h_s };
                cpu_job_t js = { CJOB_PARALLEL_FN, 0, (const void *)par_shexp_silu_fn, &sc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &js);
                proj_macro_q4_t32(E, lw->on_npu, lw->va_shexp_dn, lw->cpu_shexp_dn,
                                  DS41_H, DS41_MOE_INTER, sb, shexp_h_s, delta_m + (size_t)s0 * DS41_H);
            }
            pf_shexp += (now_us() - tsh0) / 1000.0;

            /* 1i. 3-Way Heterogeneous Macro-MoE: Hexagon v75 HMX IQ || 4xA78C B=8 || 4xA55 || NVMe QD=4! */
            int hit_eids[DS41_N_EXPERTS], n_hit = 0;
            exp_slot_t *hit_slots[DS41_N_EXPERTS];
            macro_cold_ent_t cold[DS41_N_EXPERTS];
            int n_cold = 0;
            uint8_t is_hit_e[DS41_N_EXPERTS] = {0};

            for (int e = 0; e < DS41_N_EXPERTS; e++) {
                if (exp_cnt[e] == 0) continue;
                E->cache.total_lookups += (uint64_t)exp_cnt[e];
                exp_slot_t *sl = exp_cache_find(&E->cache, l, e);
                if (sl) {
                    E->cache.total_hits += (uint64_t)exp_cnt[e];
                    hit_eids[n_hit]  = e;
                    hit_slots[n_hit] = sl;
                    n_hit++;
                    is_hit_e[e] = 1;
                } else {
                    const ds41_exp_bank_t *eb0 = &E->gguf.exp_banks[l][0];
                    cold[n_cold++] = (macro_cold_ent_t){
                        e, eb0->shard_idx, eb0->base_offset + (uint64_t)e * eb0->exp_stride,
                        exp_cnt[e], -1
                    };
                }
            }

            /* Zero-copy Top-26 LRU promotion slots for cold experts on LAST macro-chunk */
            int n_slots_l = E->cache.slots_per_layer;
            exp_slot_t *l_slots = E->cache.slots + (size_t)l * (size_t)n_slots_l;
            if (is_last_chunk && n_cold > 0) {
                macro_cnt_ent_t ranked[DS41_N_EXPERTS];
                int nrk = 0;
                for (int e = 0; e < DS41_N_EXPERTS; e++)
                    if (exp_cnt[e] > 0) ranked[nrk++] = (macro_cnt_ent_t){ e, exp_cnt[e] };
                qsort(ranked, (size_t)nrk, sizeof(macro_cnt_ent_t), cmp_macro_cnt_desc);
                uint8_t keep_in_top[DS41_N_EXPERTS] = {0};
                int top_lim = (nrk < n_slots_l) ? nrk : n_slots_l;
                for (int i = 0; i < top_lim; i++) keep_in_top[ranked[i].eid] = 1;

                int free_slots[64], n_free = 0;
                for (int i = 0; i < n_slots_l && n_free < 64; i++) {
                    if (l_slots[i].exp_id < 0 || (!is_hit_e[l_slots[i].exp_id] && !keep_in_top[l_slots[i].exp_id])) {
                        free_slots[n_free++] = i;
                    }
                }
                int fi = 0;
                for (int i = 0; i < top_lim && fi < n_free; i++) {
                    int e = ranked[i].eid;
                    if (is_hit_e[e]) continue;
                    for (int ci = 0; ci < n_cold; ci++) {
                        if (cold[ci].eid == e) {
                            cold[ci].promote_slot = free_slots[fi++];
                            l_slots[cold[ci].promote_slot].exp_id = -2;
                            break;
                        }
                    }
                }
            }

            if (n_cold > 1) qsort(cold, (size_t)n_cold, sizeof(macro_cold_ent_t), cmp_macro_cold_off);
            pf_uniq_cold += (uint64_t)n_cold;
            pf_l_hit[l]  += (uint64_t)n_hit;
            pf_l_cold[l] += (uint64_t)n_cold;
            const double l_io_w0 = pf_io_wait, l_io_s0 = pf_io_sub, l_cm0 = pf_moe_cold;
            const double l_nw0 = pf_npu_wait, l_aw0 = pf_a55_wait;
            const uint64_t l_rq0 = pf_rq_empty;
            const uint64_t l_ssd0 = E->cache.total_ssd_bytes;

            const int qt_g = (int)E->gguf.exp_banks[l][0].qtype;
            const int qt_u = (int)E->gguf.exp_banks[l][1].qtype;
            const int qt_d = (int)E->gguf.exp_banks[l][2].qtype;
            const size_t sz_g = ds41_type_row_bytes(qt_g, DS41_H) * DS41_MOE_INTER;
            const size_t sz_u = ds41_type_row_bytes(qt_u, DS41_H) * DS41_MOE_INTER;
            const size_t sz_d = ds41_type_row_bytes(qt_d, DS41_MOE_INTER) * DS41_H;
            const uint32_t off_g = 0u;
            const uint32_t off_u = (uint32_t)((sz_g + 4095u) & ~(size_t)4095u);
            const uint32_t off_d = (uint32_t)((off_u + sz_u + 4095u) & ~(size_t)4095u);
            const int hmx_layer_ok = use_hmx_moe &&
                ds41_qtype_to_hmx_wbits(qt_g) && ds41_qtype_to_hmx_wbits(qt_u) && ds41_qtype_to_hmx_wbits(qt_d) &&
                ((size_t)off_d + sz_d + 4096u <= E->npu.exp_sz);
            int hmx_min_te = (M_act >= 128) ? 4 : 6;
            if (E->prefill_hmx_qfix && n_cold > 8) {
                /* Dynamic Top-25% heavy-expert cutoff per layer: reserves HMX strictly for true heavy experts! */
                int cnts[DS41_N_EXPERTS];
                for (int ci = 0; ci < n_cold; ci++) cnts[ci] = cold[ci].cnt;
                qsort(cnts, (size_t)n_cold, sizeof(int), cmp_int_asc);
                int q75 = cnts[(n_cold * 3) / 4];
                int lo = (M_act >= 64) ? 4 : 6;
                int hi = (M_act >= 200) ? 14 : 8;
                if (q75 < lo) q75 = lo;
                if (q75 > hi) q75 = hi;
                hmx_min_te = q75;
            }

            if (hmx_layer_ok) {
                hmx_drv.layer      = l;
                hmx_drv.M_act      = M_act;
                hmx_drv.qt_g       = qt_g; hmx_drv.qt_u = qt_u; hmx_drv.qt_d = qt_d;
                hmx_drv.sz_g       = sz_g; hmx_drv.sz_u = sz_u; hmx_drv.sz_d = sz_d;
                hmx_drv.off_g      = off_g; hmx_drv.off_u = off_u; hmx_drv.off_d = off_d;
                hmx_drv.exp_off    = exp_off;
                hmx_drv.exp_cnt    = exp_cnt;
                hmx_drv.layer_exps = 0;
                __atomic_store_n(&hmx_drv.freed_pool_mask, 0u, __ATOMIC_RELEASE);
            }

            int pool_state[COLD_SLOTS] = {0}; /* 0=free, 1=reading, 2=ready, 3=a55_running, 4=npu_copying */
            int pool_ci[COLD_SLOTS]    = {0};
            int pool_mask[COLD_SLOTS]  = {0};
            uint8_t *pool_ptr[COLD_SLOTS][3];
            uint32_t pool_lead[COLD_SLOTS][3];
            int      pool_fd[COLD_SLOTS][3];
            uint64_t pool_off[COLD_SLOTS][3];
            uint32_t pool_len[COLD_SLOTS][3];
            int ready_q[16], rq_head = 0, rq_tail = 0;
            int next_cold = 0, inflight_exp = 0, inflight_cqe = 0, pending_sqes = 0;

            int a55_busy = 0, a55_eid = -1, a55_pool_p = -1, a55_cnt = 0;

            #define RECLAIM_NPU_POOLS() do { \
                if (hmx_layer_ok) { \
                    uint32_t _fm = __atomic_exchange_n(&hmx_drv.freed_pool_mask, 0u, __ATOMIC_ACQ_REL); \
                    while (_fm) { \
                        int _fp = __builtin_ctz(_fm); \
                        _fm &= (_fm - 1u); \
                        if (_fp < COLD_SLOTS && pool_state[_fp] == 4) pool_state[_fp] = 0; \
                    } \
                } \
            } while (0)

            #define SUBMIT_COLD_UPTO_QD(DO_FLUSH) do { \
                RECLAIM_NPU_POOLS(); \
                double _tsub0 = E->profile_prefill ? now_us() : 0.0; \
                while (inflight_exp < cold_qd && next_cold < n_cold) { \
                    int _p = -1; \
                    for (int _k = 0; _k < COLD_SLOTS; _k++) if (pool_state[_k] == 0) { _p = _k; break; } \
                    if (_p < 0) break; \
                    int _ci = next_cold++; \
                    int _eid = cold[_ci].eid; \
                    int _psl = cold[_ci].promote_slot; \
                    pool_state[_p] = 1; \
                    pool_ci[_p]    = _ci; \
                    pool_mask[_p]  = 0; \
                    for (int _s = 0; _s < 3; _s++) { \
                        const ds41_exp_bank_t *_eb = &E->gguf.exp_banks[l][_s]; \
                        uint64_t _raw = _eb->base_offset + (uint64_t)_eid * _eb->exp_stride; \
                        uint64_t _al  = _raw & ~(uint64_t)4095u; \
                        uint32_t _ld  = (uint32_t)(_raw - _al); \
                        uint32_t _len = (uint32_t)((_ld + _eb->exp_stride + 4095u) & ~(uint64_t)4095u); \
                        uint8_t *_dst = (_psl >= 0) ? l_slots[_psl].buf[_s] : cold_pool[_p][_s]; \
                        pool_ptr[_p][_s]  = _dst; \
                        pool_lead[_p][_s] = _ld; \
                        pool_fd[_p][_s]   = E->gguf.fds_direct[_eb->shard_idx]; \
                        pool_off[_p][_s]  = _al; \
                        pool_len[_p][_s]  = _len; \
                        if (_psl >= 0) l_slots[_psl].lead[_s] = _ld; \
                        E->cache.total_ssd_bytes += _len; \
                        ds41_uring_prep_read(&E->ring_moe, E->gguf.fds_direct[_eb->shard_idx], \
                                             _dst, _len, _al, (uint64_t)((_p << 2) | _s)); \
                    } \
                    inflight_exp++; \
                    inflight_cqe += 3; \
                    pending_sqes += 3; \
                } \
                if (pending_sqes > 0 && ((DO_FLUSH) || !E->prefill_hmx_qfix)) { \
                    ds41_uring_submit(&E->ring_moe, 0u); \
                    pending_sqes = 0; \
                    if (E->profile_prefill) pf_io_sub += (now_us() - _tsub0) / 1000.0; \
                } \
            } while (0)

            #define DRAIN_CQES_NB() do { \
                uint64_t _ud = 0; int32_t _res = 0; \
                while (ds41_uring_peek_cqe(&E->ring_moe, &_ud, &_res)) { \
                    inflight_cqe--; \
                    int _p = (int)(_ud >> 2), _s = (int)(_ud & 3u); \
                    if (E->io_fatal_error) continue; \
                    if (ds41_verify_or_retry_cqe(E, pool_fd[_p][_s], pool_ptr[_p][_s], \
                                                 pool_len[_p][_s], pool_off[_p][_s], _res, l, cold[pool_ci[_p]].eid, _s) != 0) { \
                        int _ci = pool_ci[_p]; \
                        if (cold[_ci].promote_slot >= 0) l_slots[cold[_ci].promote_slot].exp_id = -1; \
                        continue; \
                    } \
                    pool_mask[_p] |= (1 << _s); \
                    if (pool_mask[_p] == 7) { \
                        pool_state[_p] = 2; \
                        inflight_exp--; \
                        int _ci = pool_ci[_p]; \
                        if (cold[_ci].promote_slot >= 0) { \
                            exp_slot_t *_sl = &l_slots[cold[_ci].promote_slot]; \
                            _sl->exp_id   = cold[_ci].eid; \
                            _sl->hits     = (uint32_t)cold[_ci].cnt; \
                            _sl->last_use = ++E->cache.tick; \
                        } \
                        ready_q[rq_tail & 15] = _p; \
                        rq_tail++; \
                    } \
                } \
            } while (0)

            #define POLL_A55_MACRO(BLOCK) do { \
                if (a55_busy && ((BLOCK) || __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) >= 4)) { \
                    if (BLOCK) { \
                        double _ta55w = now_us(); \
                        a55_moe_pool_wait(&E->a55_moe); \
                        pf_a55_wait += (now_us() - _ta55w) / 1000.0; \
                    } \
                    int _o0 = exp_off[a55_eid]; \
                    for (int _i = 0; _i < a55_cnt; _i++) { \
                        vec_axpy_f32(delta_m + (size_t)inv_toks[_o0 + _i] * DS41_H, \
                                     a55_d_m + (size_t)_i * DS41_H, inv_ws[_o0 + _i], DS41_H); \
                    } \
                    if (a55_pool_p >= 0) pool_state[a55_pool_p] = 0; \
                    a55_busy = 0; \
                    a55_pool_p = -1; \
                    pf_a55_exps++; \
                } \
            } while (0)

            /* Kick off first QD=6 offset-sorted cold experts BEFORE computing RAM hits! */
            SUBMIT_COLD_UPTO_QD(1);

            /* RAM hits: push heavy hits to async Hexagon v75 HMX queue, small hits to 4xA55, rest to 4xA78C! */
            double thit0 = now_us();
            for (int hi = 0; hi < n_hit; hi++) {
                DRAIN_CQES_NB();
                SUBMIT_COLD_UPTO_QD(0);
                POLL_A55_MACRO(0);
                int e = hit_eids[hi];
                int te_cnt = exp_cnt[e];
                exp_slot_t *sl = hit_slots[hi];
                if (hmx_layer_ok && macro_hmx_drv_inflight(&hmx_drv) < 3u && te_cnt >= hmx_min_te) {
                    macro_hmx_drv_push(&hmx_drv, e, -1,
                                       sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], sl->buf[2] + sl->lead[2]);
                    if (pending_sqes > 0) { ds41_uring_submit(&E->ring_moe, 0u); pending_sqes = 0; }
                } else if (E->use_a55_moe && E->a55_moe.active && !a55_busy && te_cnt <= 12 &&
                           (hi + 1 < n_hit || n_cold > 6)) {
                    a55_moe_job_t aj;
                    memset(&aj, 0, sizeof(aj));
                    aj.is_macro_exp = 1;
                    aj.qt_g = qt_g; aj.qt_u = qt_u; aj.qt_d = qt_d;
                    aj.wg = sl->buf[0] + sl->lead[0];
                    aj.wu = sl->buf[1] + sl->lead[1];
                    aj.wd = sl->buf[2] + sl->lead[2];
                    aj.m_te   = te_cnt;
                    aj.m_toks = inv_toks + exp_off[e];
                    aj.m_xq_h = xq_h_m;
                    aj.g_buf  = a55_g_m;
                    aj.u_buf  = a55_u_m;
                    aj.d_buf  = a55_d_m;
                    aj.xq_mid = a55_xqm;
                    a55_moe_pool_launch(&E->a55_moe, &aj);
                    a55_busy = 1; a55_eid = e; a55_cnt = te_cnt; a55_pool_p = -1;
                    if (pending_sqes > 0) { ds41_uring_submit(&E->ring_moe, 0u); pending_sqes = 0; }
                } else {
                    int do_fl = (pending_sqes > 0);
                    run_macro_expert_a78(E, qt_g, qt_u, qt_d,
                                         sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], sl->buf[2] + sl->lead[2],
                                         te_cnt, inv_toks + exp_off[e], inv_ws + exp_off[e],
                                         xq_h_m, delta_m, exp_g_m, exp_u_m, exp_d_m, exp_xqm, do_fl);
                    if (do_fl) pending_sqes = 0;
                }
            }
            pf_moe_hit += (now_us() - thit0) / 1000.0;

            /* Stream & compute all cold experts concurrently across async Hexagon v75 HMX + 4xA78C + 4xA55! */
            int cold_done = 0;
            while (cold_done < n_cold && !E->io_fatal_error) {
                DRAIN_CQES_NB();
                SUBMIT_COLD_UPTO_QD(0);
                POLL_A55_MACRO(0);

                if (rq_head == rq_tail) {
                    if (pending_sqes > 0) SUBMIT_COLD_UPTO_QD(1);
                    pf_rq_empty++;
                    double tw0 = now_us();
                    while (rq_head == rq_tail && !E->io_fatal_error) {
                        DRAIN_CQES_NB();
                        SUBMIT_COLD_UPTO_QD(1);
                        POLL_A55_MACRO(0);
                        if (rq_head == rq_tail && !E->io_fatal_error) ds41_uring_submit(&E->ring_moe, 1u);
                    }
                    pf_io_wait += (now_us() - tw0) / 1000.0;
                    if (E->io_fatal_error) break;
                    SUBMIT_COLD_UPTO_QD(0);
                }

                /* Priority 1: Keep async Hexagon v75 HMX queue saturated (<=3 in-flight) with heaviest T_e experts! */
                if (hmx_layer_ok) {
                    int pushed = 0;
                    while (rq_head < rq_tail && macro_hmx_drv_inflight(&hmx_drv) < 3u) {
                        int best_pos = -1, best_te = hmx_min_te - 1;
                        for (int q = rq_head; q < rq_tail; q++) {
                            int pq = ready_q[q & 15];
                            int teq = exp_cnt[cold[pool_ci[pq]].eid];
                            if (teq > best_te) { best_te = teq; best_pos = q; }
                        }
                        if (best_pos < 0) break;
                        /* V12 Sec 2 Fix: keep >=2 in-flight on HMX for heavy experts even when rq==1 (warm NVMe!),
                         * preserving double-buffered async weight copy and preventing heavy T_e dumps onto 4xA78C! */
                        uint32_t max_q1 = E->prefill_hmx_qfix ? 2u : 1u;
                        if (macro_hmx_drv_inflight(&hmx_drv) >= max_q1 && (rq_tail - rq_head) < 2) break;
                        int p = ready_q[best_pos & 15];
                        for (int q = best_pos; q > rq_head; q--) ready_q[q & 15] = ready_q[(q - 1) & 15];
                        rq_head++;
                        int e = cold[pool_ci[p]].eid;
                        int is_prom = (cold[pool_ci[p]].promote_slot >= 0);
                        pool_state[p] = is_prom ? 0 : 4; /* promoted cache slots never alias cold_pool! */
                        macro_hmx_drv_push(&hmx_drv, e, is_prom ? -1 : p,
                                           pool_ptr[p][0] + pool_lead[p][0],
                                           pool_ptr[p][1] + pool_lead[p][1],
                                           pool_ptr[p][2] + pool_lead[p][2]);
                        cold_done++;
                        pushed++;
                    }
                    if (pushed > 0) {
                        SUBMIT_COLD_UPTO_QD(rq_head == rq_tail || pending_sqes >= 9);
                        if (rq_head == rq_tail) continue;
                    }
                }

                /* Priority 2: Peel a <=12-tok ready expert to idle 4xA55 (skip on last 6 experts -> 0 tail stall!) */
                if (E->use_a55_moe && E->a55_moe.active && !a55_busy &&
                    (rq_tail - rq_head) >= 2 && (n_cold - cold_done) > 6) {
                    int p0 = ready_q[rq_head & 15];
                    int e0 = cold[pool_ci[p0]].eid;
                    if (exp_cnt[e0] <= 12) {
                        rq_head++;
                        pool_state[p0] = 3;
                        a55_moe_job_t aj;
                        memset(&aj, 0, sizeof(aj));
                        aj.is_macro_exp = 1;
                        aj.qt_g = qt_g; aj.qt_u = qt_u; aj.qt_d = qt_d;
                        aj.wg = pool_ptr[p0][0] + pool_lead[p0][0];
                        aj.wu = pool_ptr[p0][1] + pool_lead[p0][1];
                        aj.wd = pool_ptr[p0][2] + pool_lead[p0][2];
                        aj.m_te   = exp_cnt[e0];
                        aj.m_toks = inv_toks + exp_off[e0];
                        aj.m_xq_h = xq_h_m;
                        aj.g_buf  = a55_g_m;
                        aj.u_buf  = a55_u_m;
                        aj.d_buf  = a55_d_m;
                        aj.xq_mid = a55_xqm;
                        a55_moe_pool_launch(&E->a55_moe, &aj);
                        a55_busy = 1; a55_eid = e0; a55_cnt = exp_cnt[e0]; a55_pool_p = p0;
                        cold_done++;
                        SUBMIT_COLD_UPTO_QD(0);
                        continue;
                    }
                }

                /* Priority 3: 4xA78C grabs smallest-T_e ready expert (overlaps ring_moe submit behind gate!) */
                int pick_pos = rq_head;
                if (hmx_layer_ok && (rq_tail - rq_head) >= 2) {
                    int min_te = exp_cnt[cold[pool_ci[ready_q[rq_head & 15]]].eid];
                    for (int q = rq_head + 1; q < rq_tail; q++) {
                        int teq = exp_cnt[cold[pool_ci[ready_q[q & 15]]].eid];
                        if (teq < min_te) { min_te = teq; pick_pos = q; }
                    }
                }
                int p = ready_q[pick_pos & 15];
                for (int q = pick_pos; q > rq_head; q--) ready_q[q & 15] = ready_q[(q - 1) & 15];
                rq_head++;
                int e = cold[pool_ci[p]].eid;
                int do_fl = (pending_sqes > 0);
                double tc0 = now_us();
                run_macro_expert_a78(E, qt_g, qt_u, qt_d,
                                     pool_ptr[p][0] + pool_lead[p][0],
                                     pool_ptr[p][1] + pool_lead[p][1],
                                     pool_ptr[p][2] + pool_lead[p][2],
                                     exp_cnt[e], inv_toks + exp_off[e], inv_ws + exp_off[e],
                                     xq_h_m, delta_m, exp_g_m, exp_u_m, exp_d_m, exp_xqm, do_fl);
                if (do_fl) pending_sqes = 0;
                double dtc = (now_us() - tc0) / 1000.0;
                pf_moe_cold += dtc;
                if (exp_cnt[e] <= 1) { pf_a78_b1++; pf_a78_b1_ms += dtc; }
                else if (exp_cnt[e] <= 3) { pf_a78_b23++; pf_a78_b23_ms += dtc; }
                else { pf_a78_b4p++; pf_a78_b4p_ms += dtc; }
                pool_state[p] = 0;
                cold_done++;
            }
            /* Safety: on fatal I/O error, ALWAYS drain all remaining in-flight ring_moe CQEs + workers BEFORE freeing cold_pool! */
            if (E->io_fatal_error) {
                if (pending_sqes > 0) { ds41_uring_submit(&E->ring_moe, 0u); pending_sqes = 0; }
                while (inflight_cqe > 0) {
                    DRAIN_CQES_NB();
                    if (inflight_cqe > 0) ds41_uring_submit(&E->ring_moe, 1u);
                }
                if (hmx_layer_ok) macro_hmx_drv_drain(&hmx_drv);
                POLL_A55_MACRO(1);
                break;
            }

            /* Wait for async Hexagon v75 HMX driver + 4xA55 to finish, then parallel-reduce delta_npu_m! */
            if (hmx_layer_ok) {
                double tnw0 = now_us();
                macro_hmx_drv_drain(&hmx_drv);
                pf_npu_wait += (now_us() - tnw0) / 1000.0;
                if (hmx_drv.layer_exps > 0) {
                    par_add_f32_ctx_t ac = { delta_m, delta_npu_m, (size_t)M_act * DS41_H };
                    cpu_job_t ja = { CJOB_PARALLEL_FN, 0, (const void *)par_add_f32_fn, &ac, NULL, 0, 0 };
                    a78_pool_run(&E->pool, &ja);
                }
            }
            POLL_A55_MACRO(1);

            #undef RECLAIM_NPU_POOLS
            #undef SUBMIT_COLD_UPTO_QD
            #undef DRAIN_CQES_NB
            #undef POLL_A55_MACRO

            pf_l_io_wait[l]   += (pf_io_wait - l_io_w0);
            pf_l_io_sub[l]    += (pf_io_sub - l_io_s0);
            pf_l_cold_ms[l]   += (pf_moe_cold - l_cm0);
            pf_l_npu_wait[l]  += (pf_npu_wait - l_nw0);
            pf_l_a55_wait[l]  += (pf_a55_wait - l_aw0);
            pf_l_rq_empty[l]  += (pf_rq_empty - l_rq0);
            pf_l_ssd_bytes[l] += (E->cache.total_ssd_bytes - l_ssd0);

            /* 1j. mHC Post-FFN -> updates H_act in-place */
            double tm2 = now_us();
            {
                par_mhc_post_ctx_t pc = { M_act, delta_m, mhc_post_m, mhc_comb_m, H_act };
                cpu_job_t jp = { CJOB_PARALLEL_FN, 0, (const void *)par_mhc_post_fn, &pc, NULL, 0, 0 };
                a78_pool_run(&E->pool, &jp);
            }
            pf_mhc += (now_us() - tm2) / 1000.0;
        }

        /* 2. Final lm_head on the VERY LAST prompt token (exact pre_prev from L39 FFN!) */
        if (is_last_chunk && !E->io_fatal_error) {
            double th0 = now_us();
            const float *H_last = H_m + (size_t)(M - 1) * DS41_HC_DIM;
            float x_last[DS41_H];
            hc_pre_collapse(H_last, mhc_pre_a + (size_t)(M - 1) * 4u, x_last);
            rms_norm(x_last, E->W.output_norm, x_last, DS41_H, DS41_NORM_EPS);
            memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, x_last, DS41_H * sizeof(float));
            q4_npu_cmd_t cmd = {0};
            cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
            cmd.gemv.in_dim     = DS41_H;
            cmd.gemv.group_size = 64u | (48u << 8) | (E->want_full_logits ? 0x10000u : 0u);
            cmd.gemv.batch      = 1u;
            cmd.gemv.n_mats     = 3u;
            cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
            for (int c = 0; c < 3; c++) {
                cmd.gemv.mats[c] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
            }
            struct q4_dq_buffer txb = {
                (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF,
                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
            };
            q4_npu_resp_t r_lm = npu_exec_head(&E->npu, &cmd, &txb, 1, E->npu_head_spin);
            if (r_lm.status != 0) fprintf(stderr, "[ERR] npu lm_head macro status=%d\n", r_lm.status);
            const q4_top_ent_t *top = (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
            *out_next_tok = top[0].id;
            pf_head += (now_us() - th0) / 1000.0;
        }
    }

    macro_hmx_drv_destroy(&hmx_drv);

    printf("\n[PREFILL-MACRO] start=%d M_cap=%d HMX=%d | uniq_cold=%llu NPU_exp=%llu A55_exp=%llu | dense=%.1f attn=%.1f mhc=%.1f eng=%.1f rtr=%.1f shexp=%.1f hit=%.1f cold=%.1f io_wait=%.1f npu_wait=%.1f a55_wait=%.1f npu_cp=%.1f npu_hmx=%.1f head=%.1f ms\n",
           start_pos, M_cap, (E->npu.hmx_fp16 && E->use_hmx_prefill),
           (unsigned long long)pf_uniq_cold, (unsigned long long)hmx_drv.total_exps, (unsigned long long)pf_a55_exps,
           pf_dense, pf_attn, pf_mhc, pf_eng, pf_rtr, pf_shexp, pf_moe_hit, pf_moe_cold,
           pf_io_wait, pf_npu_wait, pf_a55_wait, hmx_drv.ms_copy, hmx_drv.ms_hmx, pf_head);
    if (E->profile_prefill || E->profile_prefill_layers) {
        printf("[PREFILL-DETAIL] start=%d qd=%d lrfu_mode=%d rq_empty=%llu io_sub=%.1fms | A78_cold: Te=1:%llu(%.1fms) Te=2..3:%llu(%.1fms) Te>=4:%llu(%.1fms)\n",
               start_pos, cold_qd, E->suffix_lrfu_mode, (unsigned long long)pf_rq_empty, pf_io_sub,
               (unsigned long long)pf_a78_b1, pf_a78_b1_ms,
               (unsigned long long)pf_a78_b23, pf_a78_b23_ms,
               (unsigned long long)pf_a78_b4p, pf_a78_b4p_ms);
    }
    if (E->profile_prefill_layers) {
        printf("[PREFILL-LAYERS] start=%d M=%d qd=%d:\n", start_pos, n_prompt - start_pos, cold_qd);
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            printf("  L%02d hit=%3llu cold=%3llu rq_empty=%3llu io_wait=%6.1f io_sub=%4.1f cold_ms=%6.1f npu_w=%5.1f a55_w=%4.1f ssd=%.2fMB\n",
                   l, (unsigned long long)pf_l_hit[l], (unsigned long long)pf_l_cold[l],
                   (unsigned long long)pf_l_rq_empty[l], pf_l_io_wait[l], pf_l_io_sub[l],
                   pf_l_cold_ms[l], pf_l_npu_wait[l], pf_l_a55_wait[l],
                   (double)pf_l_ssd_bytes[l] / 1e6);
        }
    }

    for (int p = 0; p < COLD_SLOTS; p++) for (int s = 0; s < 3; s++) free(cold_pool[p][s]);
    free(tok_ews); free(tok_eids); free(inv_ws); free(inv_toks);
    free(npu_d_m); free(npu_h_m); free(npu_u_m); free(npu_g_m); free(npu_x_m);
    free(a55_xqm); free(a55_d_m); free(a55_u_m); free(a55_g_m);
    free(exp_xqm); free(exp_d_m); free(exp_u_m); free(exp_g_m);
    free(eng_uniq_s); free(eng_io_s); free(eng_kv_out_s); free(eng_rows_s);
    free(idx_w_m); free(idx_q_m); free(comp_gate_m); free(comp_kv_m);
    for (int t = 0; t < 4; t++) free(kv_act_t[t]);
    free(shexp_h_s); free(shexp_gu_s); free(oa_out_s); free(oa_in_s); free(oa_buf_s); free(attn_o_s); free(q_all_s);
    free(cand_mask_m); free(topk_cnt_m); free(topk_idxs_m); free(xq_h_m);
    free(rlogits_m); free(mhc_comb_m); free(mhc_post_m); free(mhc_pre_b); free(mhc_pre_a);
    free(qr_m); free(kv_f16_m); free(kv_vec_m); free(delta_npu_m); free(delta_m); free(x_norm_m); free(H_m);
}

static void ds41_prefill_macro(ds41_engine_t *E, const int32_t *hist, int n_prompt,
                               int macro_max, int32_t *out_next_tok) {
    ds41_prefill_macro_ex(E, hist, n_prompt, 0, macro_max, out_next_tok);
}

#endif /* DS41_PREFILL_MACRO_H */
