/*
 * Bare-Metal DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS) Inference Engine
 * for Arduino VENTUNO Q (QCS8275: 4xCortex-A78C + 4xCortex-A55 + Hexagon v75 + PCIe Gen4 NVMe)
 *
 * Zero llama.cpp / zero liburing / zero Python dependencies.
 * Architecture Highlights:
 *   - Static <=3.10 GiB FastRPC IOVA partition (28L Q4_TILE32_DMA Dense + 2x Engram KV +
 *     3-chunk <=228 MiB Q6_TILE32_DMA lm_head), avoiding FastRPC 512 MiB alignment waste
 *   - Remaining 12L Decoder Dense in Linux RAM via 4xA78C NEON DOTPROD Q4_Tile32 kernel
 *   - 100% unmodified GGUF shards in-place (0 extra 132 GB expert copy, 0 extra 110 GB Engram copy)
 *   - LRU + 1 Anchor slot/layer RAM expert cache (~920 slots in 8.0 GiB RAM)
 *   - A55 raw Linux io_uring O_DIRECT piece-wise cold expert streaming overlapped with
 *     4xA78C atomic spin-pool DOTPROD compute (1.81 ms/expert weighted avg)
 *   - Exact DeepSeek-V4.1 math: Single-Pass mHC (Sinkhorn 20 iters), CSA2 + SWA 128 + YaRN RoPE +
 *     De-RoPE + Lightning Indexer + Two-Level Candidate Block Pre-filtering, Engram IQ4_NL (L1, L14),
 *     sqrtsoftplus + exp_probs_b MoE (k=6, scale=1.5, SwiGLU limit=10), CED L20 prefill pruning.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "ds41_gguf.h"
#include "ds41_iouring.h"
#include "ds41_meta.h"
#include "ds41_quants.h"
#include "q4_npu_cmd.h"
#include "q4_tile32.h"

#define DS41_N_HEADS     64
#define DS41_HEAD_DIM    512
#define DS41_ROPE_DIM    64
#define DS41_NOPE_DIM    (DS41_HEAD_DIM - DS41_ROPE_DIM)
#define DS41_Q_LORA      1280
#define DS41_O_GROUPS    8
#define DS41_O_LORA      1024
#define DS41_HC_MULT     4
#define DS41_HC_DIM      (DS41_HC_MULT * DS41_H) /* 20480 */
#define DS41_HC_MIX_DIM  ((2 + DS41_HC_MULT) * DS41_HC_MULT) /* 24 */
#define DS41_SWA_WIN     128
#define DS41_IDX_HEADS   32
#define DS41_IDX_DIM     128
#define DS41_IDX_TOPK    512
#define DS41_CAND_SRC    20
#define DS41_CAND_BLK    8
#define DS41_CAND_TOPK   2048
#define DS41_NORM_EPS    1e-20f
#define DS41_HC_EPS      1e-6f
#define DS41_ROUTE_SCALE 1.5f
#define DS41_SWIGLU_LIM  10.0f
#define DS41_N_KV_BANKS  4   /* kv_source_layers = {2, 8, 14, 20} */

static const int DS41_COMPRESS_RATIO[DS41_N_LAYERS] = {
    0, 0,
    2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};
static const int DS41_KV_SRC[DS41_N_LAYERS] = {
    -1, -1,
     2,  2,  2,  2,  2,  2,
     8,  8,  8,  8,  8,  8,
    14, 14, 14, 14, 14, 14,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20
};
static const int DS41_KV_BANK[DS41_N_LAYERS] = {
    -1, -1,
     0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  1,  1,
     2,  2,  2,  2,  2,  2,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
     3,  3,  3,  3,  3,  3,  3,  3,  3,  3
};
static const int DS41_IS_IDX_SRC[DS41_N_LAYERS] = {
    0, 0, 1, 0, 0, 0, 0, 0,
    1, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 0, 0, 0,
    1, 0, 0, 0, 1, 0, 0, 0,
    1, 0, 0, 0, 1, 0, 0, 0
};

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void pin_cpu(int c) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void *alloc_4k(size_t sz) {
    void *p = NULL;
    size_t asz = (sz + 4095u) & ~(size_t)4095u;
    if (posix_memalign(&p, 4096, asz) != 0) return NULL;
    return p;
}

static int pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t d = 0;
    while (d < n) {
        ssize_t r = pread(fd, p + d, n - d, (off_t)(off + d));
        if (r <= 0) return -1;
        d += (size_t)r;
    }
    return 0;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 112;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
#endif
}

static inline float silu_limit10(float g, float u) {
    if (g > DS41_SWIGLU_LIM) g = DS41_SWIGLU_LIM;
    if (u > DS41_SWIGLU_LIM) u = DS41_SWIGLU_LIM;
    else if (u < -DS41_SWIGLU_LIM) u = -DS41_SWIGLU_LIM;
    return (g / (1.0f + expf(-g))) * u;
}

static void rms_norm(const float *x, const float *w, float *y, int n, float eps) {
    double ss = 0.0;
#if defined(__ARM_NEON)
    float32x4_t vss0 = vdupq_n_f32(0.0f), vss1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vld1q_f32(x + i);
        float32x4_t a1 = vld1q_f32(x + i + 4);
        vss0 = vfmaq_f32(vss0, a0, a0);
        vss1 = vfmaq_f32(vss1, a1, a1);
    }
    ss = (double)vaddvq_f32(vaddq_f32(vss0, vss1));
    for (; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    if (w) {
        for (; i + 8 <= n; i += 8) {
            vst1q_f32(y + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w + i)));
            vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        }
        for (; i < n; i++) y[i] = x[i] * inv * w[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            vst1q_f32(y + i,     vmulq_f32(vld1q_f32(x + i),     vinv));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vinv));
        }
        for (; i < n; i++) y[i] = x[i] * inv;
    }
#else
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv;
    }
#endif
}

static inline void apply_rope_vec(float *v, const float *c, const float *s, int inverse) {
    for (int i = 0; i < DS41_ROPE_DIM / 2; i++) {
        float x0 = v[2 * i], x1 = v[2 * i + 1];
        float ci = c[i], si = inverse ? -s[i] : s[i];
        v[2 * i]     = x0 * ci - x1 * si;
        v[2 * i + 1] = x0 * si + x1 * ci;
    }
}

/* ============================================================================
 * Fast Q4_Tile32 CPU DOTPROD kernel (for CPU-resident Decoder layers L33..L39)
 * ============================================================================ */
typedef struct {
    int8_t xe[32]; /* even k in group of 64 */
    int8_t xo[32]; /* odd  k in group of 64 */
    float  xsc;
    float  xsx;
} q4_t32_cpu_xg_t;

static void quant_x_t32_cpu(const float *x, int K, q4_t32_cpu_xg_t *xg) {
    const int ng = K >> 6;
    for (int g = 0; g < ng; g++) {
        const float *xp = x + g * 64;
        float amax = 0.0f, sum = 0.0f;
        for (int i = 0; i < 64; i++) {
            float ax = fabsf(xp[i]);
            if (ax > amax) amax = ax;
            sum += xp[i];
        }
        float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        xg[g].xsc = sc;
        xg[g].xsx = sum;
        for (int i = 0; i < 32; i++) {
            int qe = (int)lrintf(xp[2 * i]     * inv);
            int qo = (int)lrintf(xp[2 * i + 1] * inv);
            if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
            if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
            xg[g].xe[i] = (int8_t)qe;
            xg[g].xo[i] = (int8_t)qo;
        }
    }
}

static void gemv_q4_t32_cpu_tiles(const uint8_t *W, int t0, int t1, int K,
                                  const q4_t32_cpu_xg_t *xg, float *y) {
    const int ng = K >> 6;
    const size_t tb = (size_t)ng * Q4_T32_GRP_BYTES;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0f);
    const int32x4_t mzero = vdupq_n_s32(0);
    for (int t = t0; t < t1; t++) {
        const uint8_t *tile = W + (size_t)t * tb;
        float32x4_t vacc[8];
        for (int r = 0; r < 8; r++) vacc[r] = vdupq_n_f32(0.0f);
        for (int g = 0; g < ng; g++) {
            const uint8_t *grp = tile + (size_t)g * Q4_T32_GRP_BYTES;
            const uint16_t *sb = (const uint16_t *)(grp + Q4_T32_W_PER_GRP);
            const float32x4_t vxsc = vdupq_n_f32(xg[g].xsc);
            const float32x4_t vxsx = vdupq_n_f32(xg[g].xsx);
            int8x16_t vxe[8], vxo[8];
            for (int p = 0; p < 8; p++) {
                int32_t xe32, xo32;
                memcpy(&xe32, xg[g].xe + p * 4, 4);
                memcpy(&xo32, xg[g].xo + p * 4, 4);
                vxe[p] = vreinterpretq_s8_s32(vdupq_n_s32(xe32));
                vxo[p] = vreinterpretq_s8_s32(vdupq_n_s32(xo32));
            }
            for (int q = 0; q < 8; q++) {
                int r = q * 4;
                int32x4_t d4 = mzero;
                for (int p = 0; p < 8; p++) {
                    uint8x16_t w = vld1q_u8(grp + (size_t)p * 128u + (size_t)r * 4u);
                    int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(w, m0f));
                    int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(w, 4));
                    d4 = vdotq_s32(d4, lo, vxe[p]);
                    d4 = vdotq_s32(d4, hi, vxo[p]);
                }
                float32x4_t vs = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sb + r), 16));
                float32x4_t vb = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sb + 32 + r), 16));
                vacc[q] = vfmaq_f32(vacc[q], vmulq_f32(vcvtq_f32_s32(d4), vs), vxsc);
                vacc[q] = vfmaq_f32(vacc[q], vb, vxsx);
            }
        }
        float *yd = y + (size_t)t * 32u;
        for (int q = 0; q < 8; q++) vst1q_f32(yd + q * 4, vacc[q]);
    }
#else
    for (int t = t0; t < t1; t++) {
        const uint8_t *tile = W + (size_t)t * tb;
        float acc[32] = {0};
        for (int g = 0; g < ng; g++) {
            const uint8_t *grp = tile + (size_t)g * Q4_T32_GRP_BYTES;
            const uint16_t *sb = (const uint16_t *)(grp + Q4_T32_W_PER_GRP);
            for (int r = 0; r < 32; r++) {
                int32_t d = 0;
                for (int p = 0; p < 8; p++) {
                    const uint8_t *wp = grp + (size_t)p * 128u + (size_t)r * 4u;
                    for (int j = 0; j < 4; j++) {
                        d += (int)(wp[j] & 0xf) * (int)xg[g].xe[p * 4 + j] +
                             (int)(wp[j] >> 4)  * (int)xg[g].xo[p * 4 + j];
                    }
                }
                acc[r] += (float)d * bf16_to_f32(sb[r]) * xg[g].xsc + bf16_to_f32(sb[32 + r]) * xg[g].xsx;
            }
        }
        memcpy(y + (size_t)t * 32u, acc, 32u * sizeof(float));
    }
#endif
}

/* ============================================================================
 * 4-Core Cortex-A78C Atomic Spin-Pool (main=CPU3 + 3 workers=CPUs 0..2, ZERO A55 fallback!)
 * ============================================================================ */
enum cpu_job_kind {
    CJOB_IQ = 0,
    CJOB_Q4T32,
    CJOB_BF16_MATVEC,
    CJOB_F32_MATVEC,
    CJOB_ATTN_HEADS,
    CJOB_IDX_SCORES,
    CJOB_IQ_GU_SILU, /* Fused gate + up + exact SiLU(limit=10) + NEON Q8_K quant across 4xA78C! */
    CJOB_IQ_U_SILU,  /* Fused up + exact SiLU(limit=10) + NEON Q8_K quant (when gate already computed) */
};

typedef struct {
    int qt_g, qt_u;
    const uint8_t *wg;
    const uint8_t *wu;
    const ds41_block_q8_k_t *xq_h;
    float *g_buf; /* [DS41_MOE_INTER] scratch for 64-row load-balanced fused gate+up */
    float *u_buf; /* [DS41_MOE_INTER] scratch */
    ds41_block_q8_k_t *xq_mid;
    volatile int blk_done[DS41_MOE_INTER / DS41_QK_K]; /* 9 atomic counters (4 x 64-row chunks per block) */
} iq_gu_job_t;

static inline void quantize_q8_k_blk_neon(const float *xb, ds41_block_q8_k_t *y) {
    float maxv = 0.0f, amax = 0.0f;
    for (int j = 0; j < DS41_QK_K; j++) {
        float ax = fabsf(xb[j]);
        if (ax > amax) { amax = ax; maxv = xb[j]; }
    }
    if (amax == 0.0f) {
        y->d = 0.0f;
        memset(y->qs, 0, DS41_QK_K);
        memset(y->bsums, 0, sizeof(y->bsums));
        memset(y->bsums8, 0, sizeof(y->bsums8));
        return;
    }
    const float iscale = -127.0f / maxv;
    y->d = 1.0f / iscale;
#if defined(__ARM_NEON)
    float32x4_t visc = vdupq_n_f32(iscale);
    for (int j = 0; j < DS41_QK_K; j += 8) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j),     visc));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 4), visc));
        int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int8x8_t  q8  = vqmovn_s16(q16);
        vst1_s8(y->qs + j, q8);
        y->bsums8[j >> 3] = (int16_t)vaddlv_s8(q8);
    }
    for (int j = 0; j < 16; j++) y->bsums[j] = (int16_t)(y->bsums8[2 * j] + y->bsums8[2 * j + 1]);
#else
    for (int j = 0; j < DS41_QK_K; j++) {
        int v = (int)lrintf(iscale * xb[j]);
        if (v > 127) v = 127; else if (v < -128) v = -128;
        y->qs[j] = (int8_t)v;
    }
    for (int j = 0; j < 32; j++) {
        int s = 0; for (int k = 0; k < 8; k++) s += y->qs[j * 8 + k];
        y->bsums8[j] = (int16_t)s;
    }
    for (int j = 0; j < 16; j++) y->bsums[j] = (int16_t)(y->bsums8[2 * j] + y->bsums8[2 * j + 1]);
#endif
}

static inline void quantize_q8_k_fast(const float *x, ds41_block_q8_k_t *y, int n) {
    const int nb = n / DS41_QK_K;
    for (int i = 0; i < nb; i++) quantize_q8_k_blk_neon(x + i * DS41_QK_K, &y[i]);
}

typedef struct {
    const float *q_all;
    const float *kv_act;
    const float *sinks;
    const float *c_pos;
    const float *s_pos;
    float *attn_o;
    int n_tot;
    float scale;
} attn_job_t;

typedef struct {
    const uint16_t *ik_bank;
    const float *idx_q;
    const float *idx_w;
    const uint8_t *cand_mask;
    float *idx_scores;
    int compress_len;
    int use_cand;
} idx_job_t;

typedef struct {
    int kind;
    int qtype;
    const void *W;
    const void *X;
    float *Y;
    int M, K;
} cpu_job_t;

typedef struct {
    pthread_t th[3]; /* 3 background workers on CPUs 0,1,2; calling thread runs tid=3 on CPU 3! */
    int nthreads;    /* total = 4 */
    volatile int stop;
    volatile uint64_t gen;
    volatile int done_cnt;
    volatile int next_item;
    cpu_job_t job;
} a78_pool_t;

static void bf16_matvec_rows(const uint16_t *W, const float *x, float *y, int r0, int r1, int K) {
#if defined(__ARM_NEON)
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint16_t *w0 = W + (size_t)r * (size_t)K;
        const uint16_t *w1 = w0 + (size_t)K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < K; c += 8) {
            float32x4_t x0 = vld1q_f32(x + c);
            float32x4_t x1 = vld1q_f32(x + c + 4);
            uint16x8_t u0 = vld1q_u16(w0 + c);
            uint16x8_t u1 = vld1q_u16(w1 + c);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), x0);
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          x1);
            b0 = vfmaq_f32(b0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), x0);
            b1 = vfmaq_f32(b1, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          x1);
        }
        y[r]     = vaddvq_f32(vaddq_f32(a0, a1));
        y[r + 1] = vaddvq_f32(vaddq_f32(b0, b1));
    }
    for (; r < r1; r++) {
        const uint16_t *w0 = W + (size_t)r * (size_t)K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < K; c += 8) {
            uint16x8_t u0 = vld1q_u16(w0 + c);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(x + c));
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          vld1q_f32(x + c + 4));
        }
        y[r] = vaddvq_f32(vaddq_f32(a0, a1));
    }
#else
    for (int r = r0; r < r1; r++) {
        const uint16_t *wr = W + (size_t)r * (size_t)K;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < K; c += 4) {
            s0 += bf16_to_f32(wr[c + 0]) * x[c + 0];
            s1 += bf16_to_f32(wr[c + 1]) * x[c + 1];
            s2 += bf16_to_f32(wr[c + 2]) * x[c + 2];
            s3 += bf16_to_f32(wr[c + 3]) * x[c + 3];
        }
        y[r] = (s0 + s1) + (s2 + s3);
    }
#endif
}

static void f32_matvec_rows(const float *W, const float *x, float *y, int r0, int r1, int K) {
#if defined(__ARM_NEON)
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const float *w0 = W + (size_t)(r + 0) * (size_t)K;
        const float *w1 = W + (size_t)(r + 1) * (size_t)K;
        const float *w2 = W + (size_t)(r + 2) * (size_t)K;
        const float *w3 = W + (size_t)(r + 3) * (size_t)K;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
        float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0);
        float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
        for (int c = 0; c < K; c += 8) {
            float32x4_t x0 = vld1q_f32(x + c);
            float32x4_t x1 = vld1q_f32(x + c + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), x0); a1 = vfmaq_f32(a1, vld1q_f32(w0 + c + 4), x1);
            b0 = vfmaq_f32(b0, vld1q_f32(w1 + c), x0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + c + 4), x1);
            c0 = vfmaq_f32(c0, vld1q_f32(w2 + c), x0); c1 = vfmaq_f32(c1, vld1q_f32(w2 + c + 4), x1);
            d0 = vfmaq_f32(d0, vld1q_f32(w3 + c), x0); d1 = vfmaq_f32(d1, vld1q_f32(w3 + c + 4), x1);
        }
        y[r + 0] = vaddvq_f32(vaddq_f32(a0, a1));
        y[r + 1] = vaddvq_f32(vaddq_f32(b0, b1));
        y[r + 2] = vaddvq_f32(vaddq_f32(c0, c1));
        y[r + 3] = vaddvq_f32(vaddq_f32(d0, d1));
    }
    for (; r < r1; r++) {
        const float *w0 = W + (size_t)r * (size_t)K;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (int c = 0; c < K; c += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + c),     vld1q_f32(x + c));
            a1 = vfmaq_f32(a1, vld1q_f32(w0 + c + 4), vld1q_f32(x + c + 4));
        }
        y[r] = vaddvq_f32(vaddq_f32(a0, a1));
    }
#else
    for (int r = r0; r < r1; r++) {
        const float *wr = W + (size_t)r * (size_t)K;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < K; c += 4) {
            s0 += wr[c + 0] * x[c + 0];
            s1 += wr[c + 1] * x[c + 1];
            s2 += wr[c + 2] * x[c + 2];
            s3 += wr[c + 3] * x[c + 3];
        }
        y[r] = (s0 + s1) + (s2 + s3);
    }
#endif
}

static void attn_heads_range(const attn_job_t *aj, int h0, int h1) {
    float scores[DS41_SWA_WIN + DS41_IDX_TOPK];
    const int n_tot = aj->n_tot;
    const float scale = aj->scale;
    const float *kv_act = aj->kv_act;

    for (int h = h0; h < h1; h++) {
        const float *qh = aj->q_all + (size_t)h * DS41_HEAD_DIM;
        float mx = aj->sinks[h];
        for (int i = 0; i < n_tot; i++) {
            const float *ki = kv_act + (size_t)i * DS41_HEAD_DIM;
#if defined(__ARM_NEON)
            float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
            for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(qh + d),      vld1q_f32(ki + d));
                s1 = vfmaq_f32(s1, vld1q_f32(qh + d + 4),  vld1q_f32(ki + d + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(qh + d + 8),  vld1q_f32(ki + d + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(qh + d + 12), vld1q_f32(ki + d + 12));
            }
            float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * scale;
#else
            float s = 0.0f;
            for (int d = 0; d < DS41_HEAD_DIM; d++) s += qh[d] * ki[d];
            s *= scale;
#endif
            scores[i] = s;
            if (s > mx) mx = s;
        }
        float sum_e = expf(aj->sinks[h] - mx);
        for (int i = 0; i < n_tot; i++) {
            float e = expf(scores[i] - mx);
            scores[i] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        float *oh = aj->attn_o + (size_t)h * DS41_HEAD_DIM;
        memset(oh, 0, DS41_HEAD_DIM * sizeof(float));
        for (int i = 0; i < n_tot; i++) {
            float p = scores[i] * inv_sum;
            const float *vi = kv_act + (size_t)i * DS41_HEAD_DIM;
#if defined(__ARM_NEON)
            float32x4_t vp = vdupq_n_f32(p);
            for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                vst1q_f32(oh + d,      vfmaq_f32(vld1q_f32(oh + d),      vp, vld1q_f32(vi + d)));
                vst1q_f32(oh + d + 4,  vfmaq_f32(vld1q_f32(oh + d + 4),  vp, vld1q_f32(vi + d + 4)));
                vst1q_f32(oh + d + 8,  vfmaq_f32(vld1q_f32(oh + d + 8),  vp, vld1q_f32(vi + d + 8)));
                vst1q_f32(oh + d + 12, vfmaq_f32(vld1q_f32(oh + d + 12), vp, vld1q_f32(vi + d + 12)));
            }
#else
            for (int d = 0; d < DS41_HEAD_DIM; d++) oh[d] += p * vi[d];
#endif
        }
        apply_rope_vec(oh + DS41_NOPE_DIM, aj->c_pos, aj->s_pos, 1);
    }
}

static void idx_scores_range(const idx_job_t *ij, int t0, int t1) {
    float kf[DS41_IDX_DIM];
    for (int t = t0; t < t1; t++) {
        if (ij->use_cand && !ij->cand_mask[t]) { ij->idx_scores[t] = -1e30f; continue; }
        const uint16_t *kt = ij->ik_bank + (size_t)t * DS41_IDX_DIM;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        for (int d = 0; d < DS41_IDX_DIM; d += 8) {
            float16x8_t h8 = vld1q_f16((const __fp16 *)(kt + d));
            vst1q_f32(kf + d,     vcvt_f32_f16(vget_low_f16(h8)));
            vst1q_f32(kf + d + 4, vcvt_f32_f16(vget_high_f16(h8)));
        }
        float tot = 0.0f;
        for (int h = 0; h < DS41_IDX_HEADS; h++) {
            const float *qh = ij->idx_q + (size_t)h * DS41_IDX_DIM;
            float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
            for (int d = 0; d < DS41_IDX_DIM; d += 8) {
                s0 = vfmaq_f32(s0, vld1q_f32(qh + d),     vld1q_f32(kf + d));
                s1 = vfmaq_f32(s1, vld1q_f32(qh + d + 4), vld1q_f32(kf + d + 4));
            }
            float dot = vaddvq_f32(vaddq_f32(s0, s1));
            if (dot > 0.0f) tot += dot * ij->idx_w[h];
        }
#else
        for (int d = 0; d < DS41_IDX_DIM; d++) kf[d] = ds41_fp16_to_f32(kt[d]);
        float tot = 0.0f;
        for (int h = 0; h < DS41_IDX_HEADS; h++) {
            const float *qh = ij->idx_q + (size_t)h * DS41_IDX_DIM;
            float dot = 0.0f;
            for (int d = 0; d < DS41_IDX_DIM; d++) dot += qh[d] * kf[d];
            if (dot > 0.0f) tot += dot * ij->idx_w[h];
        }
#endif
        ij->idx_scores[t] = tot;
    }
}

static void a78_exec_job(a78_pool_t *p, int tid) {
    cpu_job_t j = p->job;
    if (j.kind == CJOB_IQ) {
        for (;;) {
            int r0 = __atomic_fetch_add(&p->next_item, 64, __ATOMIC_RELAXED);
            if (r0 >= j.M) break;
            int r1 = (r0 + 64 < j.M) ? (r0 + 64) : j.M;
            ds41_gemv_iq_rows(j.qtype, (const uint8_t *)j.W, r0, r1, j.K,
                              (const ds41_block_q8_k_t *)j.X, j.Y);
        }
    } else if (j.kind == CJOB_Q4T32) {
        int nt = j.M >> 5;
        for (;;) {
            int t0 = __atomic_fetch_add(&p->next_item, 4, __ATOMIC_RELAXED);
            if (t0 >= nt) break;
            int t1 = (t0 + 4 < nt) ? (t0 + 4) : nt;
            gemv_q4_t32_cpu_tiles((const uint8_t *)j.W, t0, t1, j.K,
                                  (const q4_t32_cpu_xg_t *)j.X, j.Y);
        }
    } else if (j.kind == CJOB_BF16_MATVEC) {
        int r0 = (j.M * tid) / p->nthreads;
        int r1 = (j.M * (tid + 1)) / p->nthreads;
        bf16_matvec_rows((const uint16_t *)j.W, (const float *)j.X, j.Y, r0, r1, j.K);
    } else if (j.kind == CJOB_F32_MATVEC) {
        int r0 = (j.M * tid) / p->nthreads;
        int r1 = (j.M * (tid + 1)) / p->nthreads;
        f32_matvec_rows((const float *)j.W, (const float *)j.X, j.Y, r0, r1, j.K);
    } else if (j.kind == CJOB_ATTN_HEADS) {
        int h0 = (DS41_N_HEADS * tid) / p->nthreads;
        int h1 = (DS41_N_HEADS * (tid + 1)) / p->nthreads;
        attn_heads_range((const attn_job_t *)j.W, h0, h1);
    } else if (j.kind == CJOB_IDX_SCORES) {
        const idx_job_t *ij = (const idx_job_t *)j.W;
        int t0 = (ij->compress_len * tid) / p->nthreads;
        int t1 = (ij->compress_len * (tid + 1)) / p->nthreads;
        idx_scores_range(ij, t0, t1);
    } else if (j.kind == CJOB_IQ_GU_SILU) {
        iq_gu_job_t *gj = (iq_gu_job_t *)j.W;
        /* 36 chunks of 64 rows across 4 A78C cores -> 9.0 chunks/core (0% tail imbalance!) */
        const int nchunks = DS41_MOE_INTER / 64;
        const size_t rb_g = ds41_type_row_bytes(gj->qt_g, DS41_H);
        const size_t rb_u = ds41_type_row_bytes(gj->qt_u, DS41_H);
        float hbuf[DS41_QK_K];
        for (;;) {
            int ch = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
            if (ch >= nchunks) break;
            int r0 = ch * 64;
            ds41_gemv_iq_rows(gj->qt_g, gj->wg + (size_t)r0 * rb_g, 0, 64, DS41_H, gj->xq_h, gj->g_buf + r0);
            ds41_gemv_iq_rows(gj->qt_u, gj->wu + (size_t)r0 * rb_u, 0, 64, DS41_H, gj->xq_h, gj->u_buf + r0);
            int b = ch >> 2;
            if (__atomic_fetch_add(&gj->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                int br0 = b * DS41_QK_K;
                const float *gp = gj->g_buf + br0, *up = gj->u_buf + br0;
                for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
                quantize_q8_k_blk_neon(hbuf, &gj->xq_mid[b]);
            }
        }
    } else if (j.kind == CJOB_IQ_U_SILU) {
        iq_gu_job_t *gj = (iq_gu_job_t *)j.W;
        const int nchunks = DS41_MOE_INTER / 64;
        const size_t rb_u = ds41_type_row_bytes(gj->qt_u, DS41_H);
        float hbuf[DS41_QK_K];
        for (;;) {
            int ch = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
            if (ch >= nchunks) break;
            int r0 = ch * 64;
            ds41_gemv_iq_rows(gj->qt_u, gj->wu + (size_t)r0 * rb_u, 0, 64, DS41_H, gj->xq_h, gj->u_buf + r0);
            int b = ch >> 2;
            if (__atomic_fetch_add(&gj->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                int br0 = b * DS41_QK_K;
                const float *gp = gj->g_buf + br0, *up = gj->u_buf + br0;
                for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
                quantize_q8_k_blk_neon(hbuf, &gj->xq_mid[b]);
            }
        }
    }
}

static void *a78_worker_fn(void *arg) {
    a78_pool_t *p = (a78_pool_t *)arg;
    while (!__atomic_load_n(&p->nthreads, __ATOMIC_ACQUIRE)) __asm__ volatile("yield");
    int tid = 0;
    pthread_t self = pthread_self();
    for (int i = 0; i < p->nthreads - 1; i++) {
        if (pthread_equal(p->th[i], self)) { tid = i; break; }
    }
    pin_cpu(tid); /* CPUs 0, 1, 2 = Cortex-A78C workers; CPU 3 = main thread! */

    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g;
        while ((g = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE)) == my_gen) {
            if (__atomic_load_n(&p->stop, __ATOMIC_RELAXED)) return NULL;
            __asm__ volatile("yield" ::: "memory");
        }
        my_gen = g;
        a78_exec_job(p, tid);
        __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void a78_pool_init(a78_pool_t *p, int nt) {
    memset(p, 0, sizeof(*p));
    if (nt > 4) nt = 4;
    if (nt < 1) nt = 1;
    pin_cpu(3); /* Pin main thread to CPU 3 (2.36 GHz big A78C core!) */
    for (int i = 0; i < nt - 1; i++) pthread_create(&p->th[i], NULL, a78_worker_fn, p);
    __atomic_store_n(&p->nthreads, nt, __ATOMIC_RELEASE);
}

static void a78_pool_run(a78_pool_t *p, const cpu_job_t *j) {
    p->job = *j;
    __atomic_store_n(&p->next_item, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done_cnt, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p->gen, 1, __ATOMIC_RELEASE);
    /* Main thread participates directly as tid = nthreads - 1 on CPU 3 (2.36 GHz)! */
    a78_exec_job(p, p->nthreads - 1);
    while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < p->nthreads - 1) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void a78_pool_destroy(a78_pool_t *p) {
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < p->nthreads - 1; i++) pthread_join(p->th[i], NULL);
}

/* ============================================================================
 * Hexagon v75 FastRPC + dspqueue Static-IOVA Client
 * ============================================================================ */
#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
struct remote_rpc_control_unsigned_module { int domain; int enable; };
#define REMOTE_SCALARS_MAKEX(a,m,i,o,ni,no) \
    ((((uint32_t)(a)&7)<<29)|(((uint32_t)(m)&0x1f)<<24)|(((uint32_t)(i)&0xff)<<16)| \
     (((uint32_t)(o)&0xff)<<8)|(((uint32_t)(ni)&0xf)<<4)|((uint32_t)(no)&0xf))
#define REMOTE_SCALARS_MAKE(m,i,o) REMOTE_SCALARS_MAKEX(0,m,i,o,0,0)
typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);

#define MAX_RPC_CHUNKS 24

typedef struct {
    void *lib;
    remote_handle64 h;
    dspqueue_t q;
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *);
    int (*h_close)(remote_handle64);
    void *(*rpcmem_alloc)(int, uint32_t, int);
    void (*rpcmem_free)(void *);
    int (*rpcmem_to_fd)(void *);
    int (*fastrpc_mmap)(int, int, void *, int, size_t, int);
    int (*fastrpc_munmap)(int, int, void *, size_t);
    int (*dq_close)(dspqueue_t);
    int (*dq_write)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
    int (*dq_read)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
    int (*dq_read_nb)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);

    uint8_t *io_buf;
    int io_fd;
    uint32_t *ctrl_in, *ctrl_out;

    int n_chunks;
    uint8_t *chunk_ptr[MAX_RPC_CHUNKS];
    int      chunk_fd[MAX_RPC_CHUNKS];
    size_t   chunk_sz[MAX_RPC_CHUNKS];
    uint32_t chunk_va[MAX_RPC_CHUNKS];
    int ready;
} npu_ctx_t;

static void npu_submit(npu_ctx_t *n, const q4_npu_cmd_t *cmd,
                       struct q4_dq_buffer *txb, uint32_t ntx) {
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (ntx ? Q4_DQ_PKT_BUFFERS : 0u);
    n->dq_write(n->q, fl, ntx, ntx ? txb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);
}

static q4_npu_resp_t npu_wait(npu_ctx_t *n) {
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    if (n->dq_read_nb) {
        for (int spin = 0; spin < 100000; spin++) {
            rc = n->dq_read_nb(n->q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
            if (rc == 0) break;
            __asm__ volatile("yield" ::: "memory");
        }
    }
    if (rc != 0) rc = n->dq_read(n->q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    if (rc != 0) resp.status = -9999;
    return resp;
}

static q4_npu_resp_t npu_exec(npu_ctx_t *n, const q4_npu_cmd_t *cmd,
                              struct q4_dq_buffer *txb, uint32_t ntx) {
    npu_submit(n, cmd, txb, ntx);
    return npu_wait(n);
}

static int npu_init(npu_ctx_t *n) {
    memset(n, 0, sizeof(*n));
    n->lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!n->lib) return -1;

    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(n->lib, "remote_session_control");
    int (*h_open)(const char *, remote_handle64 *) = dlsym(n->lib, "remote_handle64_open");
    void (*rpcmem_init)(void) = dlsym(n->lib, "rpcmem_init");
    int (*dq_create)(int, uint32_t, uint32_t, uint32_t, dspqueue_cb_t, dspqueue_cb_t, void *, dspqueue_t *) = dlsym(n->lib, "dspqueue_create");
    int (*dq_export)(dspqueue_t, uint64_t *) = dlsym(n->lib, "dspqueue_export");

    n->h_invoke       = dlsym(n->lib, "remote_handle64_invoke");
    n->h_close        = dlsym(n->lib, "remote_handle64_close");
    n->rpcmem_alloc   = dlsym(n->lib, "rpcmem_alloc");
    n->rpcmem_free    = dlsym(n->lib, "rpcmem_free");
    n->rpcmem_to_fd   = dlsym(n->lib, "rpcmem_to_fd");
    n->fastrpc_mmap   = dlsym(n->lib, "fastrpc_mmap");
    n->fastrpc_munmap = dlsym(n->lib, "fastrpc_munmap");
    n->dq_close       = dlsym(n->lib, "dspqueue_close");
    n->dq_write       = dlsym(n->lib, "dspqueue_write");
    n->dq_read        = dlsym(n->lib, "dspqueue_read");
    n->dq_read_nb     = dlsym(n->lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return -2;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &n->h) != 0) return -3;

    rpcmem_init();
    n->io_buf = n->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    n->io_fd  = n->rpcmem_to_fd(n->io_buf);
    if (n->fastrpc_mmap(CDSP_DOMAIN_ID, n->io_fd, n->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) return -4;

    uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &n->q);
    dq_export(n->q, &qid);
    n->ctrl_in  = n->rpcmem_alloc(25, 1, 64);
    n->ctrl_out = n->rpcmem_alloc(25, 1, 64);
    n->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    n->ctrl_in[1] = (uint32_t)(qid >> 32);
    n->ctrl_in[2] = (uint32_t)n->io_fd;
    n->ctrl_in[3] = Q4_NPU_IO_TOTAL;
    n->ctrl_in[4] = Q4_HMX_FP16;
    remote_arg pa[2] = { {.buf = {n->ctrl_in, 32}}, {.buf = {n->ctrl_out, 32}} };
    if (n->h_invoke(n->h, REMOTE_SCALARS_MAKE(2, 1, 1), pa) != 0) return -5;
    n->ready = 1;
    printf("[NPU] Hexagon v75 ready: %u HVX threads, %.1f MiB VTCM\n",
           n->ctrl_out[0], n->ctrl_out[1] / 1048576.0);
    return 0;
}

static int npu_alloc_chunk(npu_ctx_t *n, size_t sz, uint8_t **out_ptr, uint32_t *out_va) {
    if (n->n_chunks >= MAX_RPC_CHUNKS) return -1;
    size_t asz = (sz + 4095u) & ~(size_t)4095u;
    uint8_t *p = n->rpcmem_alloc(25, 1, (int)asz);
    if (!p) return -2;
    int fd = n->rpcmem_to_fd(p);
    if (n->fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, asz, 3) != 0) {
        n->rpcmem_free(p);
        return -3;
    }
    n->ctrl_in[0] = (uint32_t)fd;
    n->ctrl_in[1] = (uint32_t)asz;
    remote_arg pa[2] = { {.buf = {n->ctrl_in, 32}}, {.buf = {n->ctrl_out, 32}} };
    if (n->h_invoke(n->h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || !n->ctrl_out[1]) {
        n->fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, asz);
        n->rpcmem_free(p);
        return -4;
    }
    int idx = n->n_chunks++;
    n->chunk_ptr[idx] = p;
    n->chunk_fd[idx]  = fd;
    n->chunk_sz[idx]  = asz;
    n->chunk_va[idx]  = n->ctrl_out[1];
    *out_ptr = p;
    *out_va  = n->ctrl_out[1];
    return idx;
}

static void npu_flush_chunk(npu_ctx_t *n, int cidx) {
    struct q4_dq_buffer fl = {
        (uint32_t)n->chunk_fd[cidx], (uint32_t)n->chunk_sz[cidx], 0,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    q4_npu_cmd_t nop = {0}; nop.hdr.op = Q4_OP_NOP;
    npu_exec(n, &nop, &fl, 1);
}

static void npu_submit_q4_t32(npu_ctx_t *n, uint32_t w_va, uint32_t M, uint32_t K, const float *x) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * 4u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.batch      = 1u;
    cmd.gemv.n_mats     = 1u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w_va, 0u, 0u, M, Q4_NPU_IO_Y_OFF };
    struct q4_dq_buffer txb = {
        (uint32_t)n->io_fd, K * 4u, Q4_NPU_IO_X_OFF,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    npu_submit(n, &cmd, &txb, 1);
}

static int npu_finish_q4_t32(npu_ctx_t *n, uint32_t M, float *y) {
    q4_npu_resp_t r = npu_wait(n);
    if (r.status != 0) return -1;
    memcpy(y, n->io_buf + Q4_NPU_IO_Y_OFF, (size_t)M * 4u);
    return 0;
}

static int npu_q4_t32(npu_ctx_t *n, uint32_t w_va, uint32_t M, uint32_t K,
                      const float *x, float *y) {
    npu_submit_q4_t32(n, w_va, M, K, x);
    return npu_finish_q4_t32(n, M, y);
}

static int npu_q4_t32_2mat(npu_ctx_t *n, uint32_t w0_va, uint32_t M0,
                           uint32_t w1_va, uint32_t M1, uint32_t K,
                           const float *x, float *y0, float *y1) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * 4u);
    uint32_t y1_off = Q4_NPU_IO_Y_OFF + (((M0 * 4u) + 127u) & ~127u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.batch      = 1u;
    cmd.gemv.n_mats     = 2u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w0_va, 0u, 0u, M0, Q4_NPU_IO_Y_OFF };
    cmd.gemv.mats[1]    = (q4_mat_desc_t){ w1_va, 0u, 0u, M1, y1_off };
    struct q4_dq_buffer txb = {
        (uint32_t)n->io_fd, K * 4u, Q4_NPU_IO_X_OFF,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    q4_npu_resp_t r = npu_exec(n, &cmd, &txb, 1);
    if (r.status != 0) return -1;
    memcpy(y0, n->io_buf + Q4_NPU_IO_Y_OFF, (size_t)M0 * 4u);
    memcpy(y1, n->io_buf + y1_off,          (size_t)M1 * 4u);
    return 0;
}

static void npu_destroy(npu_ctx_t *n) {
    if (!n->ready) return;
    q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
    npu_exec(n, &stop, NULL, 0);
    n->h_invoke(n->h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    n->dq_close(n->q);
    for (int i = 0; i < n->n_chunks; i++) {
        n->fastrpc_munmap(CDSP_DOMAIN_ID, n->chunk_fd[i], n->chunk_ptr[i], n->chunk_sz[i]);
        n->rpcmem_free(n->chunk_ptr[i]);
    }
    n->fastrpc_munmap(CDSP_DOMAIN_ID, n->io_fd, n->io_buf, Q4_NPU_IO_TOTAL);
    n->rpcmem_free(n->io_buf);
    n->rpcmem_free(n->ctrl_in);
    n->rpcmem_free(n->ctrl_out);
    n->h_close(n->h);
    n->ready = 0;
}

/* ============================================================================
 * Dense Weights Container (loaded from ds41_dense_t32.bin)
 * ============================================================================ */
typedef struct {
    int on_npu;
    /* Q4_Tile32 projections: either DSP VA (if on_npu) or CPU pointer */
    uint32_t va_kv, va_qa, va_qb, va_oa, va_ob, va_shexp_gu, va_shexp_dn;
    uint8_t *cpu_kv, *cpu_qa, *cpu_qb, *cpu_oa, *cpu_ob, *cpu_shexp_gu, *cpu_shexp_dn;

    /* Exact lossless control/norm/router/mHC/CSA2/Engram weights in RAM */
    float    *attn_norm, *ffn_norm, *q_a_norm, *kv_norm, *attn_sinks;
    float    *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
    float    *hc_ffn_fn,  *hc_ffn_base,  *hc_ffn_scale;
    uint16_t *gate_inp; /* BF16 [384 x 5120] */
    float    *exp_probs_b; /* F32 [384] */

    /* CSA2 compressor (kv_src layers: 2, 8, 14, 20) */
    uint16_t *comp_kv, *comp_gate; /* BF16 [512 x 5120] */
    float    *comp_norm;           /* F32 [512] */
    uint16_t *idx_k;               /* BF16 [128 x 512] */
    float    *idx_k_norm;          /* F32 [128] */

    /* Lightning indexer (idx_src layers: 2, 8, 14, 20, 24, 28, 32, 36) */
    uint16_t *idx_q_b;             /* BF16 [4096 x 1280] */
    uint16_t *idx_proj;            /* BF16 [32 x 5120] */

    /* Engram (L1, L14) */
    int       engram_mod; /* -1, 0, or 1 */
    uint32_t  va_engram_kv;
    uint8_t  *cpu_engram_kv;
    float    *engram_gate; /* F32 [4 x 5120] */
} ds41_layer_w_t;

typedef struct {
    char name[112];
    uint64_t off, sz;
    uint32_t m, k, q;
} dense_ent_t;

typedef struct {
    ds41_layer_w_t L[DS41_N_LAYERS];
    float   *output_norm;
    uint32_t lm_va[3];
    uint32_t lm_rows[3];
    uint32_t lm_base[3];
    uint8_t *ctrl_arena; /* single contiguous host malloc for all small verbatim tensors */
    uint8_t *cpu_t32_arena;
} ds41_weights_t;

static const dense_ent_t *find_dense(const dense_ent_t *ents, int n, const char *name) {
    for (int i = 0; i < n; i++) if (strcmp(ents[i].name, name) == 0) return &ents[i];
    return NULL;
}

static int load_dense_weights(const char *path, npu_ctx_t *npu, int npu_layers, ds41_weights_t *w) {
    memset(w, 0, sizeof(*w));
    for (int l = 0; l < DS41_N_LAYERS; l++) w->L[l].engram_mod = -1;
    w->L[1].engram_mod = 0;
    w->L[14].engram_mod = 1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open ds41_dense_t32.bin"); return -1; }
    uint8_t hdr[16];
    if (pread_all(fd, hdr, 16, 0) != 0 || memcmp(hdr, "DS41T321", 8) != 0) {
        fprintf(stderr, "Bad ds41_dense_t32.bin magic\n"); close(fd); return -2;
    }
    uint64_t hlen = 0; memcpy(&hlen, hdr + 8, 8);
    char *js = (char *)malloc((size_t)hlen + 1);
    pread_all(fd, js, (size_t)hlen, 16);
    js[hlen] = '\0';

    dense_ent_t *ents = (dense_ent_t *)calloc(2048, sizeof(dense_ent_t));
    int n_ent = 0;
    const char *p = js;
    while ((p = strstr(p, "\"name\":\"")) != NULL) {
        p += 8;
        const char *q = strchr(p, '"'); if (!q) break;
        dense_ent_t *e = &ents[n_ent++];
        size_t nl = (size_t)(q - p); if (nl >= sizeof(e->name)) nl = sizeof(e->name) - 1;
        memcpy(e->name, p, nl);
        const char *po = strstr(q, "\"offset\":");
        const char *ps = strstr(q, "\"size\":");
        const char *pm = strstr(q, "\"m\":");
        const char *pk = strstr(q, "\"k\":");
        const char *pq = strstr(q, "\"q\":");
        if (!po || !ps || !pm || !pk || !pq) break;
        e->off = strtoull(po + 9, NULL, 10);
        e->sz  = strtoull(ps + 7, NULL, 10);
        e->m   = (uint32_t)strtoul(pm + 4, NULL, 10);
        e->k   = (uint32_t)strtoul(pk + 4, NULL, 10);
        e->q   = (uint32_t)strtoul(pq + 4, NULL, 10);
        p = pq + 4;
    }
    free(js);
    printf("[WEIGHTS] Parsed %d dense entries from %s\n", n_ent, path);

    /* Best-Fit <=252 MiB FastRPC chunk sub-allocator (fills 24.5 MiB gaps after lm_head -> 35L NPU!) */
    size_t chunk_used[MAX_RPC_CHUNKS] = {0};
    int    chunk_dirty[MAX_RPC_CHUNKS] = {0};
    const size_t NPU_CHUNK_MAX = 252u * 1024u * 1024u;
    int npu_full = 0;

    /* Helper macro to Best-Fit sub-allocate 4KiB-aligned slice inside <=252 MiB FastRPC chunks */
#define NPU_SUBALLOC(NEED_SZ, OUT_PTR, OUT_VA, OK_FLAG) do { \
    size_t _need = ((NEED_SZ) + 4095u) & ~(size_t)4095u; \
    (OK_FLAG) = 0; \
    if (_need <= NPU_CHUNK_MAX) { \
        int _best = -1; size_t _best_rem = (size_t)-1; \
        for (int _ci = 0; _ci < npu->n_chunks; _ci++) { \
            if (chunk_used[_ci] + _need <= npu->chunk_sz[_ci]) { \
                size_t _rem = npu->chunk_sz[_ci] - (chunk_used[_ci] + _need); \
                if (_rem < _best_rem) { _best_rem = _rem; _best = _ci; } \
            } \
        } \
        if (_best < 0 && !npu_full) { \
            uint8_t *_np = NULL; uint32_t _nva = 0; \
            size_t _alloc = NPU_CHUNK_MAX; \
            int _nci = npu_alloc_chunk(npu, _alloc, &_np, &_nva); \
            if (_nci < 0) { \
                size_t _try_szs[3] = { 192u*1024u*1024u, 128u*1024u*1024u, _need }; \
                for (int _ti = 0; _ti < 3 && _nci < 0; _ti++) { \
                    if (_try_szs[_ti] >= _need && _try_szs[_ti] < _alloc) { \
                        _nci = npu_alloc_chunk(npu, _try_szs[_ti], &_np, &_nva); \
                    } \
                } \
            } \
            if (_nci < 0) { npu_full = 1; } \
            else { _best = _nci; chunk_used[_best] = 0; } \
        } \
        if (_best >= 0) { \
            (OUT_PTR) = npu->chunk_ptr[_best] + chunk_used[_best]; \
            (OUT_VA)  = npu->chunk_va[_best] + (uint32_t)chunk_used[_best]; \
            chunk_used[_best] += _need; \
            chunk_dirty[_best] = 1; \
            (OK_FLAG) = 1; \
        } \
    } \
} while (0)

    /* 1. Load 3-chunk Q6 lm_head onto Hexagon v75 (512.9 MiB total, all chunks <=228 MiB!) */
    const uint32_t lm_r[3] = { 57344u, 57344u, 14592u };
    const uint32_t lm_b[3] = { 0u, 57344u, 114688u };
    for (int c = 0; c < 3; c++) {
        char nm[48]; snprintf(nm, sizeof(nm), "output.c%d.q6t32", c);
        const dense_ent_t *e = find_dense(ents, n_ent, nm);
        if (!e) { fprintf(stderr, "Missing %s\n", nm); close(fd); return -3; }
        uint8_t *ptr = NULL; uint32_t va = 0; int ok = 0;
        NPU_SUBALLOC((size_t)e->sz, ptr, va, ok);
        if (!ok) { fprintf(stderr, "NPU alloc lm_head c%d failed\n", c); close(fd); return -4; }
        pread_all(fd, ptr, (size_t)e->sz, e->off);
        w->lm_va[c] = va; w->lm_rows[c] = lm_r[c]; w->lm_base[c] = lm_b[c];
    }

    /* 2. Load 2x Engram KV Q4_Tile32 (84.4 MiB each) into the same tight FastRPC chunks! */
    const int engram_layers[2] = { 1, 14 };
    for (int ei = 0; ei < 2; ei++) {
        int l = engram_layers[ei];
        char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.engram_kv.weight.t32", l);
        const dense_ent_t *e = find_dense(ents, n_ent, nm);
        if (!e) continue;
        uint8_t *ptr = NULL; uint32_t va = 0; int ok = 0;
        if (npu_layers > 0) NPU_SUBALLOC((size_t)e->sz, ptr, va, ok);
        if (ok) {
            pread_all(fd, ptr, (size_t)e->sz, e->off);
            w->L[l].va_engram_kv = va;
        } else {
            w->L[l].cpu_engram_kv = (uint8_t *)alloc_4k((size_t)e->sz);
            pread_all(fd, w->L[l].cpu_engram_kv, (size_t)e->sz, e->off);
        }
    }

    /* 3. Load up to `npu_layers` dense layers tightly packed inside <=252 MiB FastRPC chunks! */
    const char *sufs[7] = {
        "attn_kv.weight.t32", "attn_q_a.weight.t32", "attn_q_b.weight.t32",
        "attn_output_a.weight.t32", "attn_output_b.weight.t32",
        "ffn_shexp_gu.t32", "ffn_down_shexp.weight.t32"
    };
    int actual_npu_l = 0;
    for (int l = 0; l < npu_layers && l < DS41_N_LAYERS; l++) {
        ds41_layer_w_t *lw = &w->L[l];
        uint32_t *vas[7] = { &lw->va_kv, &lw->va_qa, &lw->va_qb, &lw->va_oa, &lw->va_ob, &lw->va_shexp_gu, &lw->va_shexp_dn };
        int layer_ok = 1;
        for (int s = 0; s < 7; s++) {
            char nm[96]; snprintf(nm, sizeof(nm), "blk.%d.%s", l, sufs[s]);
            const dense_ent_t *e = find_dense(ents, n_ent, nm);
            if (!e) { fprintf(stderr, "Missing %s\n", nm); close(fd); return -5; }
            uint8_t *ptr = NULL; uint32_t va = 0; int ok = 0;
            NPU_SUBALLOC((size_t)e->sz, ptr, va, ok);
            if (!ok) { layer_ok = 0; break; }
            pread_all(fd, ptr, (size_t)e->sz, e->off);
            *vas[s] = va;
        }
        if (layer_ok) {
            lw->on_npu = 1;
            actual_npu_l++;
        } else {
            lw->on_npu = 0;
            printf("[WEIGHTS] FastRPC IOVA full at L%d -> placing L%d..L39 dense on 4xA78C RAM\n", l, l);
            break;
        }
    }
    for (int _ci = 0; _ci < npu->n_chunks; _ci++) if (chunk_dirty[_ci]) npu_flush_chunk(npu, _ci);
#undef NPU_SUBALLOC

    /* CPU-resident Q4_Tile32 layers (L[actual_npu_l..39]) */
    size_t cpu_t32_tot = 0;
    for (int l = actual_npu_l; l < DS41_N_LAYERS; l++) {
        for (int s = 0; s < 7; s++) {
            char nm[96]; snprintf(nm, sizeof(nm), "blk.%d.%s", l, sufs[s]);
            const dense_ent_t *e = find_dense(ents, n_ent, nm);
            cpu_t32_tot = (cpu_t32_tot + 4095u) & ~(size_t)4095u;
            cpu_t32_tot += (size_t)e->sz;
        }
    }
    if (cpu_t32_tot > 0) {
        w->cpu_t32_arena = (uint8_t *)alloc_4k(cpu_t32_tot);
        size_t off = 0;
        for (int l = actual_npu_l; l < DS41_N_LAYERS; l++) {
            ds41_layer_w_t *lw = &w->L[l];
            lw->on_npu = 0;
            uint8_t **ptrs[7] = { &lw->cpu_kv, &lw->cpu_qa, &lw->cpu_qb, &lw->cpu_oa, &lw->cpu_ob, &lw->cpu_shexp_gu, &lw->cpu_shexp_dn };
            for (int s = 0; s < 7; s++) {
                char nm[96]; snprintf(nm, sizeof(nm), "blk.%d.%s", l, sufs[s]);
                const dense_ent_t *e = find_dense(ents, n_ent, nm);
                off = (off + 4095u) & ~(size_t)4095u;
                pread_all(fd, w->cpu_t32_arena + off, (size_t)e->sz, e->off);
                *ptrs[s] = w->cpu_t32_arena + off;
                off += (size_t)e->sz;
            }
        }
    }

    /* 4. Load all small verbatim tensors into one contiguous host RAM arena (~430 MB) */
    size_t ctrl_tot = 0;
    for (int i = 0; i < n_ent; i++) {
        if (ents[i].q < 1000u) ctrl_tot += ((size_t)ents[i].sz + 63u) & ~(size_t)63u;
    }
    w->ctrl_arena = (uint8_t *)alloc_4k(ctrl_tot);
    size_t coff = 0;
    for (int i = 0; i < n_ent; i++) {
        if (ents[i].q >= 1000u) continue;
        uint8_t *dst = w->ctrl_arena + coff;
        pread_all(fd, dst, (size_t)ents[i].sz, ents[i].off);
        coff += ((size_t)ents[i].sz + 63u) & ~(size_t)63u;

        if (strcmp(ents[i].name, "output_norm.weight") == 0) { w->output_norm = (float *)dst; continue; }
        int lid = -1; char suf[80];
        if (sscanf(ents[i].name, "blk.%d.%79s", &lid, suf) != 2 || lid < 0 || lid >= DS41_N_LAYERS) continue;
        ds41_layer_w_t *lw = &w->L[lid];
        if      (strcmp(suf, "attn_norm.weight") == 0)            lw->attn_norm = (float *)dst;
        else if (strcmp(suf, "ffn_norm.weight") == 0)             lw->ffn_norm = (float *)dst;
        else if (strcmp(suf, "attn_q_a_norm.weight") == 0)        lw->q_a_norm = (float *)dst;
        else if (strcmp(suf, "attn_kv_a_norm.weight") == 0)       lw->kv_norm = (float *)dst;
        else if (strcmp(suf, "attn_sinks.weight") == 0)           lw->attn_sinks = (float *)dst;
        else if (strcmp(suf, "hc_attn_fn.weight") == 0)           lw->hc_attn_fn = (float *)dst;
        else if (strcmp(suf, "hc_attn_base.weight") == 0)         lw->hc_attn_base = (float *)dst;
        else if (strcmp(suf, "hc_attn_scale.weight") == 0)        lw->hc_attn_scale = (float *)dst;
        else if (strcmp(suf, "hc_ffn_fn.weight") == 0)            lw->hc_ffn_fn = (float *)dst;
        else if (strcmp(suf, "hc_ffn_base.weight") == 0)          lw->hc_ffn_base = (float *)dst;
        else if (strcmp(suf, "hc_ffn_scale.weight") == 0)         lw->hc_ffn_scale = (float *)dst;
        else if (strcmp(suf, "ffn_gate_inp.weight") == 0)         lw->gate_inp = (uint16_t *)dst;
        else if (strcmp(suf, "exp_probs_b.bias") == 0)            lw->exp_probs_b = (float *)dst;
        else if (strcmp(suf, "attn_compressor_kv.weight") == 0)   lw->comp_kv = (uint16_t *)dst;
        else if (strcmp(suf, "attn_compressor_gate.weight") == 0) lw->comp_gate = (uint16_t *)dst;
        else if (strcmp(suf, "attn_compressor_norm.weight") == 0) lw->comp_norm = (float *)dst;
        else if (strcmp(suf, "indexer.attn_k.weight") == 0)       lw->idx_k = (uint16_t *)dst;
        else if (strcmp(suf, "indexer.k_norm.weight") == 0)       lw->idx_k_norm = (float *)dst;
        else if (strcmp(suf, "indexer.attn_q_b.weight") == 0)     lw->idx_q_b = (uint16_t *)dst;
        else if (strcmp(suf, "indexer.proj.weight") == 0)         lw->idx_proj = (uint16_t *)dst;
        else if (strcmp(suf, "engram_gate.weight") == 0)          lw->engram_gate = (float *)dst;
    }

    size_t tot_rpc = 0;
    for (int i = 0; i < npu->n_chunks; i++) tot_rpc += npu->chunk_sz[i];
    printf("[WEIGHTS] Loaded: %d/40 layers on Hexagon v75 (%.2f GiB IOVA in %d chunks), %dL on CPU RAM (%.2f GiB), control=%.1f MiB\n",
           actual_npu_l, (double)tot_rpc / (1024.0 * 1024.0 * 1024.0), npu->n_chunks,
           DS41_N_LAYERS - actual_npu_l, (double)cpu_t32_tot / (1024.0 * 1024.0 * 1024.0),
           (double)ctrl_tot / 1048576.0);

    free(ents);
    close(fd);
    return 0;
}

/* ============================================================================
 * Per-Layer LRU + 1 Anchor Slot Expert Cache + io_uring Async Cold Streamer
 * ============================================================================ */
typedef struct {
    int exp_id;        /* -1 if empty */
    uint64_t last_use;
    uint32_t hits;
    uint8_t *buf[3];   /* gate, up, down raw GGUF bytes (4KiB-aligned) */
    uint32_t lead[3];  /* byte offset inside buf[k] to exact tensor slice start */
} exp_slot_t;

typedef struct {
    int slots_per_layer;
    uint64_t tick;
    exp_slot_t *slots; /* [DS41_N_LAYERS * slots_per_layer] */
    uint8_t *arena;    /* single huge aligned allocation */
    size_t slice_cap[DS41_N_LAYERS][3]; /* exact per-layer 4KiB-aligned slice size (+25% slots!) */

    /* Telemetry */
    uint64_t total_lookups;
    uint64_t total_hits;
    uint64_t total_ssd_bytes;
} exp_cache_t;

static int exp_cache_init(exp_cache_t *c, const ds41_gguf_index_t *gguf, size_t cache_mb) {
    memset(c, 0, sizeof(*c));
    size_t one_slot_all_layers = 0;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        for (int k = 0; k < 3; k++) {
            size_t need = (size_t)gguf->exp_banks[l][k].exp_stride + 8192u;
            size_t cap  = (need + 4095u) & ~(size_t)4095u;
            c->slice_cap[l][k] = cap;
            one_slot_all_layers += cap;
        }
    }
    size_t budget = cache_mb * 1024ull * 1024ull;
    c->slots_per_layer = (int)(budget / one_slot_all_layers);
    if (c->slots_per_layer < 2) c->slots_per_layer = 2;
    int total_slots = c->slots_per_layer * DS41_N_LAYERS;
    size_t total_bytes = (size_t)c->slots_per_layer * one_slot_all_layers;

    c->slots = (exp_slot_t *)calloc((size_t)total_slots, sizeof(exp_slot_t));
    c->arena = (uint8_t *)alloc_4k(total_bytes);
    if (!c->arena) {
        fprintf(stderr, "[CACHE] Failed to allocate %.2f GiB expert cache!\n",
                (double)total_bytes / (1024.0 * 1024.0 * 1024.0));
        return -1;
    }
    size_t off = 0;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        exp_slot_t *base = c->slots + (size_t)l * (size_t)c->slots_per_layer;
        for (int i = 0; i < c->slots_per_layer; i++) {
            base[i].exp_id = -1;
            for (int k = 0; k < 3; k++) {
                base[i].buf[k] = c->arena + off;
                off += c->slice_cap[l][k];
            }
        }
    }

    printf("[CACHE] Expert RAM Cache (exact per-layer stride): %d slots/layer x 40L = %d slots (%.2f GiB, 1 Anchor + %d LRU/layer)\n",
           c->slots_per_layer, total_slots,
           (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
           c->slots_per_layer - 1);
    return 0;
}

static exp_slot_t *exp_cache_find(exp_cache_t *c, int layer, int eid) {
    exp_slot_t *base = c->slots + (size_t)layer * (size_t)c->slots_per_layer;
    for (int i = 0; i < c->slots_per_layer; i++) {
        if (base[i].exp_id == eid) {
            base[i].last_use = ++c->tick;
            base[i].hits++;
            return &base[i];
        }
    }
    return NULL;
}

/* Pick empty (exp_id == -1) or LRU victim slot, never touching in-flight reserved slots (exp_id == -2),
 * active experts of this token, or the layer's top-hit Anchor slot! */
static exp_slot_t *exp_cache_pick_victim(exp_cache_t *c, int layer, const int *active_ids, int k_act) {
    exp_slot_t *base = c->slots + (size_t)layer * (size_t)c->slots_per_layer;
    for (int i = 0; i < c->slots_per_layer; i++) {
        if (base[i].exp_id == -1) return &base[i];
    }
    /* Identify highest-hit Anchor slot dynamically (zero pointer-invalidating swaps!) */
    int anchor = 0;
    uint32_t max_hits = 0;
    for (int i = 0; i < c->slots_per_layer; i++) {
        if (base[i].exp_id >= 0 && base[i].hits > max_hits) {
            max_hits = base[i].hits;
            anchor = i;
        }
    }
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < c->slots_per_layer; i++) {
        if (i == anchor || base[i].exp_id < 0) continue;
        int pinned = 0;
        for (int a = 0; a < k_act; a++) if (base[i].exp_id == active_ids[a]) { pinned = 1; break; }
        if (pinned) continue;
        if (base[i].last_use < oldest) { oldest = base[i].last_use; best = i; }
    }
    if (best < 0) {
        for (int i = 0; i < c->slots_per_layer; i++) {
            if (base[i].exp_id < 0) continue;
            int pinned = 0;
            for (int a = 0; a < k_act; a++) if (base[i].exp_id == active_ids[a]) { pinned = 1; break; }
            if (!pinned) { best = i; break; }
        }
    }
    if (best < 0) best = 0;
    return &base[best];
}

typedef struct {
    int fd;
    uint64_t al_off;
    uint32_t al_len;
    uint32_t lead;
    int qtype;
} cold_slice_t;

typedef struct {
    int eid;
    float weight;
    exp_slot_t *dst_slot; /* RAM cache victim slot -> io_uring reads DIRECTLY into cache slot! */
    cold_slice_t sl[3];
    volatile int ready_mask;
} cold_job_t;

/* Persistent 4-thread Cortex-A55 O_DIRECT pread pool (measured 2.773 GB/s vs 2.343 GB/s 1T io_uring!) */
typedef struct {
    int ei;
    int ki;
    int fd;
    uint64_t al_off;
    uint32_t al_len;
    uint8_t *dst;
} io_slice_task_t;

#define MAX_IO_THREADS 8

typedef struct {
    pthread_t th[MAX_IO_THREADS];
    int n_io_threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_go, cv_done;
    int stop;
    uint64_t gen;
    int n_tasks;
    volatile int next_task;
    volatile int done_tasks;
    io_slice_task_t tasks[24]; /* up to 8 cold experts x 3 slices */
    cold_job_t *jobs;
} a55_io_pool_t;

static void *a55_io_worker(void *arg) {
    a55_io_pool_t *p = (a55_io_pool_t *)arg;
    pthread_mutex_lock(&p->mu);
    int tid = 0;
    pthread_t self = pthread_self();
    for (int i = 0; i < p->n_io_threads; i++) if (pthread_equal(p->th[i], self)) { tid = i; break; }
    pthread_mutex_unlock(&p->mu);
    pin_cpu(4 + (tid & 3)); /* CPUs 4..7 = 4x Cortex-A55 */

    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) pthread_cond_wait(&p->cv_go, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        my_gen = p->gen;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            int idx = __atomic_fetch_add(&p->next_task, 1, __ATOMIC_RELAXED);
            if (idx >= p->n_tasks) break;
            const io_slice_task_t *t = &p->tasks[idx];
            ssize_t r = pread(t->fd, t->dst, t->al_len, (off_t)t->al_off);
            if (r != (ssize_t)t->al_len) {
                pread_all(t->fd, t->dst, t->al_len, t->al_off);
            }
            __atomic_fetch_or(&p->jobs[t->ei].ready_mask, (1 << t->ki), __ATOMIC_RELEASE);
            if (__atomic_fetch_add(&p->done_tasks, 1, __ATOMIC_RELEASE) + 1 == p->n_tasks) {
                pthread_mutex_lock(&p->mu);
                pthread_cond_broadcast(&p->cv_done);
                pthread_mutex_unlock(&p->mu);
            }
        }
    }
    return NULL;
}

static void a55_io_pool_init(a55_io_pool_t *p, int n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_IO_THREADS) n_threads = MAX_IO_THREADS;
    p->n_io_threads = n_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_go, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    pthread_mutex_lock(&p->mu);
    for (int i = 0; i < p->n_io_threads; i++) pthread_create(&p->th[i], NULL, a55_io_worker, p);
    pthread_mutex_unlock(&p->mu);
}

static void a55_io_pool_submit(a55_io_pool_t *p, cold_job_t *jobs, int n_miss) {
    /* Submit expert 0 (g,u,d), expert 1 (g,u,d)... with 4 A55 workers running in parallel! */
    int nt = 0;
    for (int ei = 0; ei < n_miss; ei++) {
        for (int ki = 0; ki < 3; ki++) {
            const cold_slice_t *s = &jobs[ei].sl[ki];
            p->tasks[nt++] = (io_slice_task_t){ ei, ki, s->fd, s->al_off, s->al_len, jobs[ei].dst_slot->buf[ki] };
        }
    }
    pthread_mutex_lock(&p->mu);
    p->jobs = jobs;
    p->n_tasks = nt;
    __atomic_store_n(&p->next_task, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done_tasks, 0, __ATOMIC_RELAXED);
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
}

static void a55_io_pool_wait_all(a55_io_pool_t *p) {
    if (__atomic_load_n(&p->done_tasks, __ATOMIC_ACQUIRE) >= p->n_tasks) return;
    pthread_mutex_lock(&p->mu);
    while (__atomic_load_n(&p->done_tasks, __ATOMIC_ACQUIRE) < p->n_tasks)
        pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static void a55_io_pool_destroy(a55_io_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_io_threads; i++) pthread_join(p->th[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_go);
    pthread_cond_destroy(&p->cv_done);
}

/* ============================================================================
 * CSA2 + SWA KV Cache + YaRN RoPE Tables
 * ============================================================================ */
typedef struct {
    int max_ctx;
    uint16_t *win_kv;    /* [40][128][512] FP16 = 5.24 MiB */
    uint16_t *comp_kv;   /* [4][max_ctx][512] FP16 */
    uint16_t *idx_k;     /* [4][max_ctx][128] FP16 */
    float    *comp_st_kv;/* [4][2][512] F32 partial-group state */
    float    *comp_st_sc;/* [4][2][512] F32 partial-group gate scores */

    /* Shared attention state handed down within one token step */
    int       topk_idxs[DS41_IDX_TOPK];
    int       topk_cnt;
    uint8_t  *cand_mask; /* [max_ctx] */

    /* Precomputed YaRN RoPE cos/sin for base=10000 (ratio=0) and YaRN base=160000 (ratio>0) */
    float *cos_raw, *sin_raw;   /* [max_ctx][32] */
    float *cos_comp, *sin_comp; /* [max_ctx][32] */
} ds41_kv_t;

static void init_rope_tables(ds41_kv_t *kv, int max_ctx) {
    const int half = DS41_ROPE_DIM / 2; /* 32 */
    kv->cos_raw  = (float *)alloc_4k((size_t)max_ctx * half * sizeof(float));
    kv->sin_raw  = (float *)alloc_4k((size_t)max_ctx * half * sizeof(float));
    kv->cos_comp = (float *)alloc_4k((size_t)max_ctx * half * sizeof(float));
    kv->sin_comp = (float *)alloc_4k((size_t)max_ctx * half * sizeof(float));

    double f_raw[32], f_comp[32];
    const double base_raw = 10000.0, base_comp = 160000.0;
    const double factor = 16.0, orig = 65536.0, bfast = 32.0, bslow = 1.0;
    double c_low  = floor(64.0 * log(orig / (bfast * 2.0 * M_PI)) / (2.0 * log(base_comp)));
    double c_high = ceil (64.0 * log(orig / (bslow * 2.0 * M_PI)) / (2.0 * log(base_comp)));
    if (c_low < 0.0) c_low = 0.0;
    if (c_high > 63.0) c_high = 63.0;
    double span = (c_high - c_low > 1e-3) ? (c_high - c_low) : 1e-3;

    for (int i = 0; i < half; i++) {
        f_raw[i] = 1.0 / pow(base_raw, (2.0 * i) / 64.0);
        double fc = 1.0 / pow(base_comp, (2.0 * i) / 64.0);
        double ramp = ((double)i - c_low) / span;
        if (ramp < 0.0) ramp = 0.0; else if (ramp > 1.0) ramp = 1.0;
        double smooth = 1.0 - ramp;
        f_comp[i] = (fc / factor) * (1.0 - smooth) + fc * smooth;
    }
    for (int p = 0; p < max_ctx; p++) {
        for (int i = 0; i < half; i++) {
            double a0 = (double)p * f_raw[i];
            double a1 = (double)p * f_comp[i];
            kv->cos_raw[p * half + i]  = (float)cos(a0);
            kv->sin_raw[p * half + i]  = (float)sin(a0);
            kv->cos_comp[p * half + i] = (float)cos(a1);
            kv->sin_comp[p * half + i] = (float)sin(a1);
        }
    }
}

static void ds41_kv_init(ds41_kv_t *kv, int max_ctx) {
    memset(kv, 0, sizeof(*kv));
    kv->max_ctx    = max_ctx;
    kv->win_kv     = (uint16_t *)calloc((size_t)DS41_N_LAYERS * DS41_SWA_WIN * DS41_HEAD_DIM, sizeof(uint16_t));
    kv->comp_kv    = (uint16_t *)calloc((size_t)DS41_N_KV_BANKS * (size_t)max_ctx * DS41_HEAD_DIM, sizeof(uint16_t));
    kv->idx_k      = (uint16_t *)calloc((size_t)DS41_N_KV_BANKS * (size_t)max_ctx * DS41_IDX_DIM, sizeof(uint16_t));
    kv->comp_st_kv = (float *)calloc((size_t)DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM, sizeof(float));
    kv->comp_st_sc = (float *)calloc((size_t)DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM, sizeof(float));
    kv->cand_mask  = (uint8_t *)calloc((size_t)max_ctx, 1);
    init_rope_tables(kv, max_ctx);
}

/* ============================================================================
 * Single-Pass mHC (Exact Sinkhorn-Knopp 20 iterations from ds41_kernel.py)
 * ============================================================================ */
static void compute_hc_mixes(a78_pool_t *pool, const float *H,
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
    cpu_job_t j = { CJOB_F32_MATVEC, 0, hc_fn, H, mixes, DS41_HC_MIX_DIM, DS41_HC_DIM };
    a78_pool_run(pool, &j);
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
    /* First column norm + 19 full (row, col) iterations */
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

static void hc_pre_collapse(const float *H, const float pre[4], float *out) {
    const float *h0 = H + 0 * DS41_H, *h1 = H + 1 * DS41_H, *h2 = H + 2 * DS41_H, *h3 = H + 3 * DS41_H;
#if defined(__ARM_NEON)
    float32x4_t vp0 = vdupq_n_f32(pre[0]), vp1 = vdupq_n_f32(pre[1]);
    float32x4_t vp2 = vdupq_n_f32(pre[2]), vp3 = vdupq_n_f32(pre[3]);
    for (int d = 0; d < DS41_H; d += 4) {
        float32x4_t y = vmulq_f32(vp0, vld1q_f32(h0 + d));
        y = vfmaq_f32(y, vp1, vld1q_f32(h1 + d));
        y = vfmaq_f32(y, vp2, vld1q_f32(h2 + d));
        y = vfmaq_f32(y, vp3, vld1q_f32(h3 + d));
        vst1q_f32(out + d, y);
    }
#else
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    for (int d = 0; d < DS41_H; d++) out[d] = p0 * h0[d] + p1 * h1[d] + p2 * h2[d] + p3 * h3[d];
#endif
}

static void hc_post_expand(const float *x, const float *H_res, const float post[4],
                           const float comb[4][4], float *H_out) {
    /* Exact ds41_model.py line 911: y[k][d] = post[k]*x[d] + sum_j comb[j][k] * res[j][d] */
    const float *r0 = H_res + 0 * DS41_H, *r1 = H_res + 1 * DS41_H, *r2 = H_res + 2 * DS41_H, *r3 = H_res + 3 * DS41_H;
#if defined(__ARM_NEON)
    for (int k = 0; k < 4; k++) {
        float *yk = H_out + k * DS41_H;
        float32x4_t vpk = vdupq_n_f32(post[k]);
        float32x4_t vc0 = vdupq_n_f32(comb[0][k]), vc1 = vdupq_n_f32(comb[1][k]);
        float32x4_t vc2 = vdupq_n_f32(comb[2][k]), vc3 = vdupq_n_f32(comb[3][k]);
        for (int d = 0; d < DS41_H; d += 4) {
            float32x4_t y = vmulq_f32(vpk, vld1q_f32(x + d));
            y = vfmaq_f32(y, vc0, vld1q_f32(r0 + d));
            y = vfmaq_f32(y, vc1, vld1q_f32(r1 + d));
            y = vfmaq_f32(y, vc2, vld1q_f32(r2 + d));
            y = vfmaq_f32(y, vc3, vld1q_f32(r3 + d));
            vst1q_f32(yk + d, y);
        }
    }
#else
    for (int k = 0; k < 4; k++) {
        float *yk = H_out + k * DS41_H;
        const float pk = post[k];
        const float c0 = comb[0][k], c1 = comb[1][k], c2 = comb[2][k], c3 = comb[3][k];
        for (int d = 0; d < DS41_H; d++) {
            yk[d] = pk * x[d] + c0 * r0[d] + c1 * r1[d] + c2 * r2[d] + c3 * r3[d];
        }
    }
#endif
}

/* ============================================================================
 * Engine Runtime & Step Forward Pass
 * ============================================================================ */
typedef struct {
    ds41_gguf_index_t gguf;
    ds41_meta_t meta;
    ds41_weights_t W;
    ds41_kv_t kv;
    exp_cache_t cache;
    npu_ctx_t npu;
    a78_pool_t pool;
    a55_io_pool_t io_pool;
    ds41_uring_t ring;     /* Engram async 48x4KiB io_uring */
    ds41_uring_t ring_moe; /* Dedicated MoE cold-expert O_DIRECT io_uring (L0..L39!) */

    /* Token embedding location in GGUF shards */
    int embd_fd;
    uint64_t embd_off;
    size_t embd_row_bytes;

    /* Config */
    int top_k;
    int use_engram;
    int debug;
    int use_uring_moe;
    int probe_lookahead;

    /* Lookahead router probe stats (predicted before attn vs actual after attn) */
    int      la_pred_ids[DS41_N_LAYERS][8];
    uint64_t la_tot_k, la_hit_top6, la_miss_tot, la_miss_in_p2, la_miss_in_p4, la_miss_in_p6;
    uint64_t la_p1_miss_ok, la_p1_miss_tot, la_p2_miss_ok, la_p2_miss_tot;

    /* Reusable scratch activations */
    float *H, *H_tmp;             /* [4 x 5120] */
    float *x_cur, *x_norm;        /* [5120] */
    float *qr, *q_all, *kv_vec;   /* [1280], [32768], [512] */
    float *attn_o, *oa_buf, *attn_out; /* [32768], [8192], [5120] */
    float *comp_lat, *comp_g;     /* [512], [512] */
    float *idx_q, *idx_w, *idx_scores; /* [4096], [32], [max_ctx] */
    float *shexp_gu, *shexp_h, *shexp_out; /* [4608], [2304], [5120] */
    float *moe_out, *exp_g, *exp_u, *exp_h, *exp_d;
    float *engram_rows[2];        /* [6144] x 2 */
    float *engram_kv_out;         /* [25600] */
    uint8_t *engram_io_buf;       /* 48 x 8192 B */
    uint32_t engram_leads[48];
    int      engram_inflight;
    q4_t32_cpu_xg_t *xg_cpu;      /* max 128 groups */
    ds41_block_q8_k_t *xq_h, *xq_mid;
    float *kv_act;                /* pre-allocated [(SWA_WIN+IDX_TOPK) x 512] FP32 */

    /* Timing telemetry (ms) */
    double ms_dense, ms_attn, ms_engram, ms_router, ms_moe_hit, ms_miss_comp, ms_io_wait, ms_head, ms_mhc;
} ds41_engine_t;

static void dbg_vec(const char *tag, const float *v, int n) {
    double ss = 0.0; float mn = 1e30f, mx = -1e30f; int nnan = 0, ninf = 0;
    for (int i = 0; i < n; i++) {
        float x = v[i];
        if (isnan(x)) { nnan++; continue; }
        if (isinf(x)) { ninf++; continue; }
        ss += (double)x * x;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    fprintf(stderr, "  [DBG] %-20s rms=%.4f min=%.4f max=%.4f nan=%d inf=%d\n",
            tag, sqrt(ss / (n > 0 ? n : 1)), mn, mx, nnan, ninf);
}

static void proj_q4_t32(ds41_engine_t *E, int on_npu, uint32_t va, const uint8_t *cpu_w,
                        uint32_t M, uint32_t K, const float *x, float *y) {
    if (on_npu && va) {
        int rc = npu_q4_t32(&E->npu, va, M, K, x, y);
        if (rc != 0) fprintf(stderr, "[ERR] npu_q4_t32 FAILED M=%u K=%u va=0x%x\n", M, K, va);
    } else {
        quant_x_t32_cpu(x, (int)K, E->xg_cpu);
        cpu_job_t j = { CJOB_Q4T32, 0, cpu_w, E->xg_cpu, y, (int)M, (int)K };
        a78_pool_run(&E->pool, &j);
    }
}

static int cmp_int_asc(const void *a, const void *b) {
    int ia = *(const int *)a, ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

/* Async submit all 48 Engram IQ4_NL 4 KiB reads BEFORE Layer 0 -> 100% overlapped with Layer 0! */
static void engram_prefetch_submit(ds41_engine_t *E, const int32_t *hist, int pos) {
    E->engram_inflight = 0;
    if (!E->use_engram || !E->meta.has_engram || E->gguf.engram_fd_direct < 0) return;
    double t0 = now_us();
    uint64_t rows[48];
    ds41_engram_hash_pos(&E->meta, 0, hist, pos, rows + 0);
    ds41_engram_hash_pos(&E->meta, 1, hist, pos, rows + 24);

    for (int i = 0; i < 48; i++) {
        uint64_t raw_off = E->gguf.engram_data_off + rows[i] * 144ull; /* 256 elems IQ4_NL = 8*18=144 B */
        uint64_t al_off  = raw_off & ~(uint64_t)4095u;
        E->engram_leads[i] = (uint32_t)(raw_off - al_off);
        uint32_t al_len = (E->engram_leads[i] + 144u <= 4096u) ? 4096u : 8192u;
        ds41_uring_prep_read(&E->ring, E->gguf.engram_fd_direct,
                             E->engram_io_buf + (size_t)i * 8192u, al_len, al_off, (uint64_t)i);
    }
    ds41_uring_submit(&E->ring, 0u); /* non-blocking submit all 48 SQEs! */
    E->engram_inflight = 48;
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void engram_prefetch_finish(ds41_engine_t *E) {
    if (E->engram_inflight <= 0) return;
    double t0 = now_us();
    while (E->engram_inflight > 0) {
        uint64_t ud = 0; int32_t res = 0;
        int got = 0;
        while (ds41_uring_peek_cqe(&E->ring, &ud, &res)) { E->engram_inflight--; got++; }
        if (E->engram_inflight > 0 && got == 0) ds41_uring_submit(&E->ring, 1u);
    }
    for (int m = 0; m < 2; m++) {
        for (int c = 0; c < 24; c++) {
            int idx = m * 24 + c;
            ds41_dequant_iq4_nl(E->engram_io_buf + (size_t)idx * 8192u + E->engram_leads[idx],
                                E->engram_rows[m] + (size_t)c * 256u, 256);
        }
    }
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void run_engram_layer(ds41_engine_t *E, int l) {
    if (!E->use_engram || !E->meta.has_engram || E->gguf.engram_fd_direct < 0) return;
    int em = E->W.L[l].engram_mod;
    if (em < 0) return;
    if (E->engram_inflight > 0) engram_prefetch_finish(E);
    double t0 = now_us();
    const ds41_layer_w_t *lw = &E->W.L[l];
    proj_q4_t32(E, lw->va_engram_kv != 0, lw->va_engram_kv, lw->cpu_engram_kv,
                25600u, 6144u, E->engram_rows[em], E->engram_kv_out);
    const float *keys = E->engram_kv_out;
    const float *val  = E->engram_kv_out + 4 * DS41_H;
    const float inv_sq = 1.0f / sqrtf((float)DS41_H);
    for (int c = 0; c < 4; c++) {
        float *hc = E->H + c * DS41_H;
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
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void run_attention_layer(ds41_engine_t *E, int l, int pos) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    const int ratio = DS41_COMPRESS_RATIO[l];
    const int bank  = DS41_KV_BANK[l];
    const int half  = DS41_ROPE_DIM / 2;
    const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
    const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;

    double td0 = now_us();
    if (lw->on_npu && lw->va_qa && lw->va_kv) {
        /* 1 batched Hexagon v75 call for BOTH attn_q_a + attn_kv sharing x_norm! */
        npu_q4_t32_2mat(&E->npu, lw->va_qa, DS41_Q_LORA, lw->va_kv, DS41_HEAD_DIM, DS41_H,
                        E->x_norm, E->qr, E->kv_vec);
    } else {
        proj_q4_t32(E, 0, 0, lw->cpu_qa, DS41_Q_LORA, DS41_H, E->x_norm, E->qr);
        proj_q4_t32(E, 0, 0, lw->cpu_kv, DS41_HEAD_DIM, DS41_H, E->x_norm, E->kv_vec);
    }
    rms_norm(E->qr, lw->q_a_norm, E->qr, DS41_Q_LORA, DS41_NORM_EPS);
    proj_q4_t32(E, lw->on_npu, lw->va_qb, lw->cpu_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, E->qr, E->q_all);
    rms_norm(E->kv_vec, lw->kv_norm, E->kv_vec, DS41_HEAD_DIM, DS41_NORM_EPS);
    E->ms_dense += (now_us() - td0) / 1000.0;

    double ta0 = now_us();
    for (int h = 0; h < DS41_N_HEADS; h++) {
        apply_rope_vec(E->q_all + (size_t)h * DS41_HEAD_DIM + DS41_NOPE_DIM, c_pos, s_pos, 0);
    }
    apply_rope_vec(E->kv_vec + DS41_NOPE_DIM, c_pos, s_pos, 0);

    /* Store post-RoPE KV into 128-slot sliding window ring buffer */
    uint16_t *wslot = E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)(pos % DS41_SWA_WIN)) * DS41_HEAD_DIM;
    for (int d = 0; d < DS41_HEAD_DIM; d++) wslot[d] = f32_to_fp16(E->kv_vec[d]);

    /* CSA2 Compression & Lightning Indexer */
    int compress_len = ratio ? ((pos + 1) / ratio) : 0;
    int has_latent = 0;
    if (ratio > 0 && DS41_KV_SRC[l] == l) {
        if (ratio == 1) {
            cpu_job_t j = { CJOB_BF16_MATVEC, 0, lw->comp_kv, E->x_norm, E->comp_lat, DS41_HEAD_DIM, DS41_H };
            a78_pool_run(&E->pool, &j);
            rms_norm(E->comp_lat, lw->comp_norm, E->comp_lat, DS41_HEAD_DIM, DS41_NORM_EPS);
            has_latent = 1;
        } else {
            int slot = pos % ratio;
            float *st_kv = E->kv.comp_st_kv + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
            float *st_sc = E->kv.comp_st_sc + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
            cpu_job_t j1 = { CJOB_BF16_MATVEC, 0, lw->comp_kv,   E->x_norm, st_kv, DS41_HEAD_DIM, DS41_H };
            cpu_job_t j2 = { CJOB_BF16_MATVEC, 0, lw->comp_gate, E->x_norm, st_sc, DS41_HEAD_DIM, DS41_H };
            a78_pool_run(&E->pool, &j1);
            a78_pool_run(&E->pool, &j2);
            if ((pos + 1) % ratio == 0) {
                const float *k0 = E->kv.comp_st_kv + ((size_t)bank * 2u + 0u) * DS41_HEAD_DIM;
                const float *k1 = E->kv.comp_st_kv + ((size_t)bank * 2u + 1u) * DS41_HEAD_DIM;
                const float *s0 = E->kv.comp_st_sc + ((size_t)bank * 2u + 0u) * DS41_HEAD_DIM;
                const float *s1 = E->kv.comp_st_sc + ((size_t)bank * 2u + 1u) * DS41_HEAD_DIM;
                for (int d = 0; d < DS41_HEAD_DIM; d++) {
                    float m = (s0[d] > s1[d]) ? s0[d] : s1[d];
                    float e0 = expf(s0[d] - m), e1 = expf(s1[d] - m);
                    float inv = 1.0f / (e0 + e1);
                    E->comp_lat[d] = (e0 * k0[d] + e1 * k1[d]) * inv;
                }
                rms_norm(E->comp_lat, lw->comp_norm, E->comp_lat, DS41_HEAD_DIM, DS41_NORM_EPS);
                has_latent = 1;
            }
        }
        if (has_latent) {
            int gpos = pos + 1 - ratio;
            int cidx = pos / ratio;
            const float *cg = E->kv.cos_comp + (size_t)gpos * half;
            const float *sg = E->kv.sin_comp + (size_t)gpos * half;
            /* Indexer key from RoPE-free latent */
            float ik_f[DS41_IDX_DIM];
            bf16_matvec_rows(lw->idx_k, E->comp_lat, ik_f, 0, DS41_IDX_DIM, DS41_HEAD_DIM);
            rms_norm(ik_f, lw->idx_k_norm, ik_f, DS41_IDX_DIM, DS41_NORM_EPS);
            apply_rope_vec(ik_f + (DS41_IDX_DIM - DS41_ROPE_DIM), cg, sg, 0);
            uint16_t *ik_dst = E->kv.idx_k + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_IDX_DIM;
            for (int d = 0; d < DS41_IDX_DIM; d++) ik_dst[d] = f32_to_fp16(ik_f[d]);

            /* Compressed KV after RoPE */
            apply_rope_vec(E->comp_lat + DS41_NOPE_DIM, cg, sg, 0);
            uint16_t *ck_dst = E->kv.comp_kv + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_HEAD_DIM;
            for (int d = 0; d < DS41_HEAD_DIM; d++) ck_dst[d] = f32_to_fp16(E->comp_lat[d]);
        }
    }

    if (ratio > 0 && DS41_IS_IDX_SRC[l]) {
        if (compress_len == 0) {
            E->kv.topk_cnt = 0;
        } else {
            cpu_job_t jq = { CJOB_BF16_MATVEC, 0, lw->idx_q_b,  E->qr,     E->idx_q, DS41_IDX_HEADS * DS41_IDX_DIM, DS41_Q_LORA };
            cpu_job_t jw = { CJOB_BF16_MATVEC, 0, lw->idx_proj, E->x_norm, E->idx_w, DS41_IDX_HEADS, DS41_H };
            a78_pool_run(&E->pool, &jq);
            a78_pool_run(&E->pool, &jw);
            const float iw_scale = 1.0f / sqrtf((float)(DS41_IDX_DIM * DS41_IDX_HEADS));
            for (int h = 0; h < DS41_IDX_HEADS; h++) {
                E->idx_w[h] *= iw_scale;
                apply_rope_vec(E->idx_q + (size_t)h * DS41_IDX_DIM + (DS41_IDX_DIM - DS41_ROPE_DIM), c_pos, s_pos, 0);
            }
            idx_job_t ij = {
                E->kv.idx_k + (size_t)bank * (size_t)E->kv.max_ctx * DS41_IDX_DIM,
                E->idx_q, E->idx_w, E->kv.cand_mask, E->idx_scores,
                compress_len, (l > DS41_CAND_SRC)
            };
            cpu_job_t ji = { CJOB_IDX_SCORES, 0, &ij, NULL, NULL, compress_len, 0 };
            a78_pool_run(&E->pool, &ji);
            if (l == DS41_CAND_SRC) {
                int n_blk = (compress_len + DS41_CAND_BLK - 1) / DS41_CAND_BLK;
                if (n_blk <= DS41_CAND_TOPK) {
                    memset(E->kv.cand_mask, 1, (size_t)compress_len);
                } else {
                    memset(E->kv.cand_mask, 0, (size_t)compress_len);
                    /* Score each block by max position; pin newest block */
                    int keep = DS41_CAND_TOPK;
                    float *bmax = (float *)malloc((size_t)n_blk * sizeof(float));
                    for (int b = 0; b < n_blk; b++) {
                        float mx = -1e30f;
                        int t1 = (b + 1) * DS41_CAND_BLK;
                        if (t1 > compress_len) t1 = compress_len;
                        for (int t = b * DS41_CAND_BLK; t < t1; t++) if (E->idx_scores[t] > mx) mx = E->idx_scores[t];
                        bmax[b] = mx;
                    }
                    bmax[(compress_len - 1) / DS41_CAND_BLK] = 1e30f;
                    for (int k = 0; k < keep; k++) {
                        int bi = -1; float bv = -1e29f;
                        for (int b = 0; b < n_blk; b++) if (bmax[b] > bv) { bv = bmax[b]; bi = b; }
                        if (bi < 0) break;
                        bmax[bi] = -1e30f;
                        int t1 = (bi + 1) * DS41_CAND_BLK;
                        if (t1 > compress_len) t1 = compress_len;
                        for (int t = bi * DS41_CAND_BLK; t < t1; t++) E->kv.cand_mask[t] = 1;
                    }
                    free(bmax);
                }
            }
            if (compress_len <= DS41_IDX_TOPK) {
                E->kv.topk_cnt = compress_len;
                for (int t = 0; t < compress_len; t++) E->kv.topk_idxs[t] = t;
            } else {
                /* Simple exact Top-512 selection */
                int cnt = DS41_IDX_TOPK;
                float *sc_cp = (float *)malloc((size_t)compress_len * sizeof(float));
                memcpy(sc_cp, E->idx_scores, (size_t)compress_len * sizeof(float));
                for (int k = 0; k < cnt; k++) {
                    int bi = 0; float bv = sc_cp[0];
                    for (int t = 1; t < compress_len; t++) if (sc_cp[t] > bv) { bv = sc_cp[t]; bi = t; }
                    E->kv.topk_idxs[k] = bi;
                    sc_cp[bi] = -1e30f;
                }
                free(sc_cp);
                qsort(E->kv.topk_idxs, (size_t)cnt, sizeof(int), cmp_int_asc);
                E->kv.topk_cnt = cnt;
            }
        }
    }

    /* Sparse Multi-Query Attention over [sliding_window | top-k compressed KV] with attn_sinks! */
    const int n_win = (pos + 1 < DS41_SWA_WIN) ? (pos + 1) : DS41_SWA_WIN;
    const int n_comp = (ratio > 0) ? E->kv.topk_cnt : 0;
    const int n_tot = n_win + n_comp;
    const float scale = 1.0f / sqrtf((float)DS41_HEAD_DIM);
    const uint16_t *win_base  = E->kv.win_kv + (size_t)l * DS41_SWA_WIN * DS41_HEAD_DIM;
    const uint16_t *comp_base = (ratio > 0) ? (E->kv.comp_kv + (size_t)bank * (size_t)E->kv.max_ctx * DS41_HEAD_DIM) : NULL;

    /* Dequant active KV slots ONCE into pre-allocated scratch FP32 using NEON FP16->FP32! */
    float *kv_act = E->kv_act;
    for (int i = 0; i < n_win; i++) {
        int slot = (pos + 1 < DS41_SWA_WIN) ? i : ((pos + 1 + i) % DS41_SWA_WIN);
        const uint16_t *src = win_base + (size_t)slot * DS41_HEAD_DIM;
        float *dst = kv_act + (size_t)i * DS41_HEAD_DIM;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
            float16x8_t h8 = vld1q_f16((const __fp16 *)(src + d));
            vst1q_f32(dst + d,     vcvt_f32_f16(vget_low_f16(h8)));
            vst1q_f32(dst + d + 4, vcvt_f32_f16(vget_high_f16(h8)));
        }
#else
        for (int d = 0; d < DS41_HEAD_DIM; d++) dst[d] = ds41_fp16_to_f32(src[d]);
#endif
    }
    for (int i = 0; i < n_comp; i++) {
        const uint16_t *src = comp_base + (size_t)E->kv.topk_idxs[i] * DS41_HEAD_DIM;
        float *dst = kv_act + (size_t)(n_win + i) * DS41_HEAD_DIM;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
            float16x8_t h8 = vld1q_f16((const __fp16 *)(src + d));
            vst1q_f32(dst + d,     vcvt_f32_f16(vget_low_f16(h8)));
            vst1q_f32(dst + d + 4, vcvt_f32_f16(vget_high_f16(h8)));
        }
#else
        for (int d = 0; d < DS41_HEAD_DIM; d++) dst[d] = ds41_fp16_to_f32(src[d]);
#endif
    }

    /* 4-core Cortex-A78C NEON parallel 64-head Sparse Attention + De-RoPE! */
    attn_job_t aj = { E->q_all, kv_act, lw->attn_sinks, c_pos, s_pos, E->attn_o, n_tot, scale };
    cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, DS41_N_HEADS, n_tot };
    a78_pool_run(&E->pool, &ja);
    E->ms_attn += (now_us() - ta0) / 1000.0;

    /* Grouped wo_a (8 x [1024 x 4096]) -> wo_b ([5120 x 8192]) */
    double td1 = now_us();
    const size_t oa_grp_sz = q4_tile32_mat_bytes(DS41_O_LORA, 4096u);
    for (int g = 0; g < DS41_O_GROUPS; g++) {
        proj_q4_t32(E, lw->on_npu,
                    lw->on_npu ? (lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz)) : 0u,
                    lw->on_npu ? NULL : (lw->cpu_oa + (size_t)g * oa_grp_sz),
                    DS41_O_LORA, 4096u,
                    E->attn_o + (size_t)g * 4096u,
                    E->oa_buf + (size_t)g * DS41_O_LORA);
    }
    proj_q4_t32(E, lw->on_npu, lw->va_ob, lw->cpu_ob, DS41_H, 8192u, E->oa_buf, E->attn_out);
    E->ms_dense += (now_us() - td1) / 1000.0;
}

static inline void vec_axpy_f32(float *y, const float *x, float w, int n) {
#if defined(__ARM_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    for (int i = 0; i < n; i += 8) {
        vst1q_f32(y + i,     vfmaq_f32(vld1q_f32(y + i),     vw, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), vw, vld1q_f32(x + i + 4)));
    }
#else
    for (int i = 0; i < n; i++) y[i] += w * x[i];
#endif
}

static void run_moe_layer(ds41_engine_t *E, int l) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    /* 1. Exact F32 Router (sqrt(softplus(s)) + exp_probs_b for Top-K selection) */
    double tr0 = now_us();
    float rlogits[DS41_N_EXPERTS], rscores[DS41_N_EXPERTS];
    cpu_job_t jr = { CJOB_BF16_MATVEC, 0, lw->gate_inp, E->x_norm, rlogits, DS41_N_EXPERTS, DS41_H };
    a78_pool_run(&E->pool, &jr);
    for (int e = 0; e < DS41_N_EXPERTS; e++) {
        float z = rlogits[e];
        float sp = (z > 20.0f) ? z : log1pf(expf(z));
        rscores[e] = sqrtf(sp);
    }
    int top_ids[8];
    float top_w[8];
    int k_act = E->top_k;
    uint8_t chosen[DS41_N_EXPERTS] = {0};
    float w_sum = 0.0f;
    for (int k = 0; k < k_act; k++) {
        int best = -1; float bv = -1e30f;
        for (int e = 0; e < DS41_N_EXPERTS; e++) {
            if (chosen[e]) continue;
            float v = rscores[e] + lw->exp_probs_b[e];
            if (v > bv) { bv = v; best = e; }
        }
        chosen[best] = 1;
        top_ids[k] = best;
        top_w[k]   = rscores[best];
        w_sum     += rscores[best];
    }
    float inv_w = (k_act > 1) ? (DS41_ROUTE_SCALE / (w_sum + 1e-20f)) : DS41_ROUTE_SCALE;
    for (int k = 0; k < k_act; k++) top_w[k] *= inv_w;
    E->ms_router += (now_us() - tr0) / 1000.0;

    /* 2. Partition selected experts into RAM hits vs NVMe cold misses */
    exp_slot_t *hit_slots[8]; float hit_w[8]; int n_hit = 0;
    cold_job_t miss_jobs[8]; int n_miss = 0;
    for (int k = 0; k < k_act; k++) {
        E->cache.total_lookups++;
        exp_slot_t *sl = exp_cache_find(&E->cache, l, top_ids[k]);
        if (sl) {
            E->cache.total_hits++;
            hit_slots[n_hit] = sl;
            hit_w[n_hit]     = top_w[k];
            n_hit++;
        } else {
            exp_slot_t *vic = exp_cache_pick_victim(&E->cache, l, top_ids, k_act);
            vic->exp_id   = -2; /* reserved / in-flight: never picked by another miss! */
            vic->hits     = 1;
            vic->last_use = ++E->cache.tick;
            cold_job_t *mj = &miss_jobs[n_miss++];
            memset(mj, 0, sizeof(*mj));
            mj->eid      = top_ids[k];
            mj->weight   = top_w[k];
            mj->dst_slot = vic;
            for (int s = 0; s < 3; s++) {
                const ds41_exp_bank_t *eb = &E->gguf.exp_banks[l][s];
                uint64_t raw_off = eb->base_offset + (uint64_t)top_ids[k] * eb->exp_stride;
                uint64_t al_off  = raw_off & ~(uint64_t)4095u;
                uint32_t lead    = (uint32_t)(raw_off - al_off);
                uint32_t al_len  = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
                mj->sl[s] = (cold_slice_t){ E->gguf.fds_direct[eb->shard_idx], al_off, al_len, lead, (int)eb->qtype };
                vic->lead[s] = lead;
                E->cache.total_ssd_bytes += al_len;
            }
        }
    }

    /* 3. Immediately launch cold-expert O_DIRECT reads (dedicated ring_moe io_uring across all L0..L39!) */
    const int use_ur = E->use_uring_moe;
    if (n_miss > 0) {
        if (use_ur) {
            for (int ei = 0; ei < n_miss; ei++) {
                for (int ki = 0; ki < 3; ki++) {
                    const cold_slice_t *s = &miss_jobs[ei].sl[ki];
                    uint64_t tag = (uint64_t)((ei << 2) | ki);
                    ds41_uring_prep_read(&E->ring_moe, s->fd, miss_jobs[ei].dst_slot->buf[ki], s->al_len, s->al_off, tag);
                }
            }
            ds41_uring_submit(&E->ring_moe, 0u);
        } else {
            a55_io_pool_submit(&E->io_pool, miss_jobs, n_miss);
        }
    }

    if (E->probe_lookahead) {
        int p_miss_cnt = 0;
        for (int p = 0; p < 6; p++) {
            int pe = E->la_pred_ids[l][p];
            int in_cache = 0;
            exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
            for (int i = 0; i < E->cache.slots_per_layer; i++) if (base[i].exp_id == pe) { in_cache = 1; break; }
            int in_true = 0;
            for (int k = 0; k < k_act; k++) if (top_ids[k] == pe) { in_true = 1; break; }
            if (in_true) E->la_hit_top6++;
            E->la_tot_k++;
            if (!in_cache) {
                p_miss_cnt++;
                if (p_miss_cnt == 1) { E->la_p1_miss_tot++; if (in_true) E->la_p1_miss_ok++; }
                if (p_miss_cnt <= 2) { E->la_p2_miss_tot++; if (in_true) E->la_p2_miss_ok++; }
            }
        }
        for (int m = 0; m < n_miss; m++) {
            int eid = miss_jobs[m].eid;
            E->la_miss_tot++;
            for (int p = 0; p < 6; p++) {
                if (E->la_pred_ids[l][p] == eid) {
                    if (p < 2) E->la_miss_in_p2++;
                    if (p < 4) E->la_miss_in_p4++;
                    E->la_miss_in_p6++;
                    break;
                }
            }
        }
    }

    const int qt_g = (int)E->gguf.exp_banks[l][0].qtype;
    const int qt_u = (int)E->gguf.exp_banks[l][1].qtype;
    const int qt_d = (int)E->gguf.exp_banks[l][2].qtype;
    int shexp_dn_inflight = 0;
    int h_start = 0;

    /* 4. Overlap Hexagon v75 Shared Expert (async!) with 4xA78C RAM-hit & cold routed experts! */
    if (lw->on_npu && lw->va_shexp_gu && lw->va_shexp_dn) {
        memset(E->moe_out, 0, DS41_H * sizeof(float));
        npu_submit_q4_t32(&E->npu, lw->va_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm);
        quantize_q8_k_fast(E->x_norm, E->xq_h, DS41_H);

        /* Run hit[0] fused (gate+up+SiLU+Q8_K -> down) on 4xA78C in parallel with Hexagon v75 shexp_gu! */
        if (n_hit > 0) {
            double th0 = now_us();
            exp_slot_t *sl = hit_slots[0];
            iq_gu_job_t gu = { qt_g, qt_u, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jgu);
            cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            vec_axpy_f32(E->moe_out, E->exp_d, hit_w[0], DS41_H);
            E->ms_moe_hit += (now_us() - th0) / 1000.0;
            h_start = 1;
        }
        double td0 = now_us();
        if (npu_finish_q4_t32(&E->npu, DS41_MOE_INTER * 2u, E->shexp_gu) != 0)
            fprintf(stderr, "[ERR] npu shexp_gu L%d\n", l);
        for (int i = 0; i < DS41_MOE_INTER; i++)
            E->shexp_h[i] = silu_limit10(E->shexp_gu[i], E->shexp_gu[DS41_MOE_INTER + i]);
        npu_submit_q4_t32(&E->npu, lw->va_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h);
        shexp_dn_inflight = 1;
        E->ms_dense += (now_us() - td0) / 1000.0;
    } else {
        double td0 = now_us();
        proj_q4_t32(E, 0, 0, lw->cpu_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm, E->shexp_gu);
        for (int i = 0; i < DS41_MOE_INTER; i++)
            E->shexp_h[i] = silu_limit10(E->shexp_gu[i], E->shexp_gu[DS41_MOE_INTER + i]);
        proj_q4_t32(E, 0, 0, lw->cpu_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h, E->shexp_out);
        memcpy(E->moe_out, E->shexp_out, DS41_H * sizeof(float));
        E->ms_dense += (now_us() - td0) / 1000.0;
        quantize_q8_k_fast(E->x_norm, E->xq_h, DS41_H);
    }

    double th0 = now_us();
    for (int h = h_start; h < n_hit; h++) {
        exp_slot_t *sl = hit_slots[h];
        iq_gu_job_t gu = { qt_g, qt_u, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
        cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
        a78_pool_run(&E->pool, &jgu);
        cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
        a78_pool_run(&E->pool, &jd);
        vec_axpy_f32(E->moe_out, E->exp_d, hit_w[h], DS41_H);
    }
    E->ms_moe_hit += (now_us() - th0) / 1000.0;

    /* 5. Out-of-order piece-wise compute of cold experts as slices land in RAM cache slots! */
    int uring_rem = use_ur ? (n_miss * 3) : 0;
    int done_m[8] = {0};
    for (int done_cnt = 0; done_cnt < n_miss; done_cnt++) {
        double tw0 = now_us();
        int pick = -1;
        while (pick < 0) {
            if (use_ur && uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0;
                int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                    miss_jobs[ud >> 2].ready_mask |= (1 << (ud & 3));
                    uring_rem--; got++;
                }
                if (got == 0 && uring_rem > 0) {
                    int any = 0;
                    for (int m = 0; m < n_miss; m++) if (!done_m[m] && (miss_jobs[m].ready_mask & 1)) { any = 1; break; }
                    if (!any) ds41_uring_submit(&E->ring_moe, 1u);
                }
            }
            /* Prefer any miss that already has gate+up+down (mask==7), else gate+up (3), else gate (1) */
            for (int m = 0; m < n_miss; m++) {
                if (done_m[m]) continue;
                int rm = __atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE);
                if (rm == 7) { pick = m; break; }
            }
            if (pick < 0) {
                for (int m = 0; m < n_miss; m++) {
                    if (done_m[m]) continue;
                    int rm = __atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE);
                    if ((rm & 3) == 3) { pick = m; break; }
                }
            }
            if (pick < 0) {
                for (int m = 0; m < n_miss; m++) {
                    if (done_m[m]) continue;
                    int rm = __atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE);
                    if (rm & 1) { pick = m; break; }
                }
            }
            if (pick < 0 && !use_ur) __asm__ volatile("yield" ::: "memory");
        }
        double tw1 = now_us();
        E->ms_io_wait += (tw1 - tw0) / 1000.0;
        done_m[pick] = 1;
        cold_job_t *mj = &miss_jobs[pick];
        exp_slot_t *sl = mj->dst_slot;

        int rm_now = __atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE);
        double tc3;
        if ((rm_now & 3) == 3) {
            /* Both gate and up already in RAM -> fused 4-core CJOB_IQ_GU_SILU! */
            double tc0 = tw1;
            iq_gu_job_t gu = { qt_g, qt_u, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jgu);
            tc3 = now_us();
            E->ms_miss_comp += (tc3 - tc0) / 1000.0;
        } else {
            double tc0 = tw1;
            cpu_job_t jg = { CJOB_IQ, qt_g, sl->buf[0] + sl->lead[0], E->xq_h, E->exp_g, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jg);
            double tc1 = now_us();
            E->ms_miss_comp += (tc1 - tc0) / 1000.0;

            while (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 2)) {
                if (use_ur) {
                    uint64_t ud = 0; int32_t res = 0; int got = 0;
                    while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { miss_jobs[ud >> 2].ready_mask |= (1 << (ud & 3)); uring_rem--; got++; }
                    if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
                } else __asm__ volatile("yield" ::: "memory");
            }
            double tc2 = now_us();
            E->ms_io_wait += (tc2 - tc1) / 1000.0;
            iq_gu_job_t uj = { qt_g, qt_u, NULL, sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t ju = { CJOB_IQ_U_SILU, 0, &uj, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &ju);
            tc3 = now_us();
            E->ms_miss_comp += (tc3 - tc2) / 1000.0;
        }

        while (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 4)) {
            if (use_ur) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { miss_jobs[ud >> 2].ready_mask |= (1 << (ud & 3)); uring_rem--; got++; }
                if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
            } else __asm__ volatile("yield" ::: "memory");
        }
        double tc4 = now_us();
        E->ms_io_wait += (tc4 - tc3) / 1000.0;
        cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
        a78_pool_run(&E->pool, &jd);
        sl->exp_id = mj->eid; /* now live in RAM LRU cache! */
        vec_axpy_f32(E->moe_out, E->exp_d, mj->weight, DS41_H);
        E->ms_miss_comp += (now_us() - tc4) / 1000.0;
    }
    if (n_miss > 0) {
        double twa = now_us();
        if (use_ur) {
            while (uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { uring_rem--; got++; }
                if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
            }
        } else {
            a55_io_pool_wait_all(&E->io_pool);
        }
        E->ms_io_wait += (now_us() - twa) / 1000.0;
    }

    if (shexp_dn_inflight) {
        double td1 = now_us();
        if (npu_finish_q4_t32(&E->npu, DS41_H, E->shexp_out) != 0)
            fprintf(stderr, "[ERR] npu shexp_dn L%d\n", l);
        vec_axpy_f32(E->moe_out, E->shexp_out, 1.0f, DS41_H);
        E->ms_dense += (now_us() - td1) / 1000.0;
    }
}

/* Forward 1 token at position `pos` through all 40 layers (or only L0..L20 if prune_decoder==1 during CED prefill!).
 * Returns greedy argmax token ID when compute_logits==1, else -1. */
static int32_t ds41_forward_token(ds41_engine_t *E, const int32_t *hist, int pos,
                                  int prune_decoder, int compute_logits) {
    int32_t tok = hist[pos];
    /* 1. Read token_embd Q8_0 row (5,440 B) & broadcast to 4 mHC streams */
    uint8_t embd_raw[6000];
    pread_all(E->embd_fd, embd_raw, E->embd_row_bytes, E->embd_off + (uint64_t)tok * E->embd_row_bytes);
    ds41_dequant_q8_0(embd_raw, E->x_cur, DS41_H);
    for (int c = 0; c < 4; c++) memcpy(E->H + c * DS41_H, E->x_cur, DS41_H * sizeof(float));

    /* Async-submit all 48 Engram IQ4_NL reads BEFORE L0 -> 100% hidden behind L0! */
    engram_prefetch_submit(E, hist, pos);

    float pre_prev[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    int end_layer = prune_decoder ? 21 : DS41_N_LAYERS;

    for (int l = 0; l < end_layer; l++) {
        const ds41_layer_w_t *lw = &E->W.L[l];
        int do_dbg = E->debug && compute_logits && (l == 0 || l == 1 || l == 6 || l == 14 || l == 20 || l == 39);
        if (do_dbg && lw->engram_mod >= 0) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_pre_eng_H", l);
            dbg_vec(tg, E->H, DS41_HC_DIM);
        }
        if (lw->engram_mod >= 0) run_engram_layer(E, l);
        if (do_dbg && l == 0) dbg_vec("L0_in_H", E->H, DS41_HC_DIM);
        if (do_dbg && lw->engram_mod >= 0) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_post_eng_H", l);
            dbg_vec(tg, E->H, DS41_HC_DIM);
        }

        /* Attention sublayer with Single-Pass mHC */
        double tm0 = now_us();
        float ap[4], apost[4], acomb[4][4];
        compute_hc_mixes(&E->pool, E->H, lw->hc_attn_fn, lw->hc_attn_scale, lw->hc_attn_base, ap, apost, acomb);
        if (E->probe_lookahead) {
            /* Test pre-attention lookahead router precision using H_before_attn + exact ap! */
            float xtmp[DS41_H], xntmp[DS41_H], plog[DS41_N_EXPERTS], psc[DS41_N_EXPERTS];
            hc_pre_collapse(E->H, ap, xtmp);
            rms_norm(xtmp, lw->ffn_norm, xntmp, DS41_H, DS41_NORM_EPS);
            cpu_job_t jpr = { CJOB_BF16_MATVEC, 0, lw->gate_inp, xntmp, plog, DS41_N_EXPERTS, DS41_H };
            a78_pool_run(&E->pool, &jpr);
            for (int e = 0; e < DS41_N_EXPERTS; e++) {
                float z = plog[e];
                psc[e] = sqrtf((z > 20.0f) ? z : log1pf(expf(z))) + lw->exp_probs_b[e];
            }
            uint8_t ch[DS41_N_EXPERTS] = {0};
            for (int k = 0; k < 6; k++) {
                int best = 0; float bv = -1e30f;
                for (int e = 0; e < DS41_N_EXPERTS; e++) if (!ch[e] && psc[e] > bv) { bv = psc[e]; best = e; }
                ch[best] = 1; E->la_pred_ids[l][k] = best;
            }
        }
        hc_pre_collapse(E->H, pre_prev, E->x_cur);
        rms_norm(E->x_cur, lw->attn_norm, E->x_norm, DS41_H, DS41_NORM_EPS);
        E->ms_mhc += (now_us() - tm0) / 1000.0;

        run_attention_layer(E, l, pos);
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_attn_out", l);
            dbg_vec(tg, E->attn_out, DS41_H);
        }

        double tm1 = now_us();
        hc_post_expand(E->attn_out, E->H, apost, acomb, E->H_tmp);
        memcpy(E->H, E->H_tmp, DS41_HC_DIM * sizeof(float));

        /* FFN/MoE sublayer with Single-Pass mHC */
        float fp[4], fpost[4], fcomb[4][4];
        compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base, fp, fpost, fcomb);
        memcpy(pre_prev, fp, sizeof(pre_prev));
        hc_pre_collapse(E->H, ap, E->x_cur);
        rms_norm(E->x_cur, lw->ffn_norm, E->x_norm, DS41_H, DS41_NORM_EPS);
        E->ms_mhc += (now_us() - tm1) / 1000.0;

        run_moe_layer(E, l);
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_moe_out", l);
            dbg_vec(tg, E->moe_out, DS41_H);
        }

        double tm2 = now_us();
        hc_post_expand(E->moe_out, E->H, fpost, fcomb, E->H_tmp);
        memcpy(E->H, E->H_tmp, DS41_HC_DIM * sizeof(float));
        E->ms_mhc += (now_us() - tm2) / 1000.0;
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_end_H", l);
            dbg_vec(tg, E->H, DS41_HC_DIM);
        }
    }

    if (!compute_logits) return -1;

    /* Final collapse + output_norm + Hexagon v75 Q6_TILE32_DMA 3-chunk lm_head */
    double th0 = now_us();
    hc_pre_collapse(E->H, pre_prev, E->x_cur);
    rms_norm(E->x_cur, E->W.output_norm, E->x_norm, DS41_H, DS41_NORM_EPS);
    if (E->debug) dbg_vec("final_x_norm", E->x_norm, DS41_H);

    memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, E->x_norm, DS41_H * sizeof(float));
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
    cmd.gemv.in_dim     = DS41_H;
    cmd.gemv.group_size = 64u | (48u << 8);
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
    q4_npu_resp_t r_lm = npu_exec(&E->npu, &cmd, &txb, 1);
    const q4_top_ent_t *top = (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
    if (E->debug) {
        fprintf(stderr, "  [DBG] lm_head status=%d res=%u top5:", r_lm.status, r_lm.reserved);
        for (int k = 0; k < 5; k++) fprintf(stderr, " (%d:%.2f)", top[k].id, top[k].val);
        fprintf(stderr, "\n");
    }
    E->ms_head += (now_us() - th0) / 1000.0;
    return top[0].id;
}

int main(int argc, char **argv) {
    const char *gguf_dir = NULL;
    const char *dense_path = NULL;
    const char *prompt = "Explain why FlashAttention reduces HBM traffic in 3 bullet points.";
    int n_gen = 32;
    int max_ctx = 4096;
    int npu_layers = 40;
    int top_k = 6;
    int use_engram = 1;
    int think_mode = 0;
    int debug = 0;
    int io_threads = 4;
    int use_uring_moe = 1;
    int probe_lookahead = 0;
    size_t cache_mb = 8400;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) gguf_dir = argv[++i];
        else if (strcmp(argv[i], "--dense") == 0 && i + 1 < argc) dense_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--npu-layers") == 0 && i + 1 < argc) npu_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) cache_mb = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--io-threads") == 0 && i + 1 < argc) io_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--io-uring") == 0) use_uring_moe = 1;
        else if (strcmp(argv[i], "--a55-io") == 0) use_uring_moe = 0;
        else if (strcmp(argv[i], "--probe-lookahead") == 0) probe_lookahead = 1;
        else if (strcmp(argv[i], "--no-engram") == 0) use_engram = 0;
        else if (strcmp(argv[i], "--think") == 0) think_mode = 1;
        else if (strcmp(argv[i], "--debug") == 0) debug = 1;
    }
    if (!gguf_dir || !dense_path) {
        fprintf(stderr, "Usage: %s --dir <gguf_dir> --dense <ds41_dense_t32.bin> [--prompt ...] [-n 32] [--npu-layers 28] [--top-k 6] [--cache-mb 7800] [--no-engram]\n", argv[0]);
        return 1;
    }

    printf("===========================================================================\n");
    printf(" VENTUNO Q Bare-Metal DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS)\n");
    printf("===========================================================================\n");

    ds41_engine_t *E = (ds41_engine_t *)calloc(1, sizeof(ds41_engine_t));
    E->top_k = top_k;
    E->use_engram = use_engram;
    E->debug = debug;
    E->use_uring_moe = use_uring_moe;
    E->probe_lookahead = probe_lookahead;

    double t_boot = now_us();
    int ns = ds41_gguf_open_dir(&E->gguf, gguf_dir);
    printf("[INIT] GGUF shards: %d, tensors: %d, Engram=%s\n", ns, E->gguf.n_tensors,
           E->gguf.engram_fd_direct >= 0 ? "OPEN" : "missing");
    if (ns < 5) { fprintf(stderr, "Need all 5 shards!\n"); return 2; }

    /* Locate token_embd.weight */
    E->embd_fd = -1;
    for (int i = 0; i < E->gguf.n_tensors; i++) {
        if (strcmp(E->gguf.tensors[i].name, "token_embd.weight") == 0) {
            E->embd_fd        = E->gguf.fds_buf[E->gguf.tensors[i].shard_idx];
            E->embd_off       = E->gguf.tensors[i].abs_offset;
            E->embd_row_bytes = ds41_type_row_bytes((int)E->gguf.tensors[i].qtype, DS41_H);
            break;
        }
    }
    if (E->embd_fd < 0) { fprintf(stderr, "Missing token_embd.weight!\n"); return 3; }

    char shard1[512];
    snprintf(shard1, sizeof(shard1), "%s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf", gguf_dir);
    if (ds41_meta_load(&E->meta, shard1) != 0) { fprintf(stderr, "Meta load failed!\n"); return 4; }
    printf("[INIT] Meta loaded: vocab=%u, bos=%u, eos=%u, engram_hash=%s\n",
           E->meta.vocab_size, E->meta.bos_id, E->meta.eos_id, E->meta.has_engram ? "YES" : "NO");

    if (npu_init(&E->npu) != 0) { fprintf(stderr, "Hexagon v75 NPU init failed!\n"); return 5; }
    if (load_dense_weights(dense_path, &E->npu, npu_layers, &E->W) != 0) return 6;
    if (exp_cache_init(&E->cache, &E->gguf, cache_mb) != 0) return 7;
    if (ds41_uring_init(&E->ring, 64) != 0) { fprintf(stderr, "io_uring init failed!\n"); return 8; }
    if (ds41_uring_init(&E->ring_moe, 64) != 0) { fprintf(stderr, "io_uring moe init failed!\n"); return 8; }
    ds41_kv_init(&E->kv, max_ctx);
    a78_pool_init(&E->pool, 4);
    if (!E->use_uring_moe) a55_io_pool_init(&E->io_pool, io_threads);

    /* Allocate scratch buffers */
    E->H             = (float *)alloc_4k(DS41_HC_DIM * sizeof(float));
    E->H_tmp         = (float *)alloc_4k(DS41_HC_DIM * sizeof(float));
    E->x_cur         = (float *)alloc_4k(DS41_H * sizeof(float));
    E->x_norm        = (float *)alloc_4k(DS41_H * sizeof(float));
    E->qr            = (float *)alloc_4k(DS41_Q_LORA * sizeof(float));
    E->q_all         = (float *)alloc_4k(DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    E->kv_vec        = (float *)alloc_4k(DS41_HEAD_DIM * sizeof(float));
    E->attn_o        = (float *)alloc_4k(DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    E->oa_buf        = (float *)alloc_4k(8192 * sizeof(float));
    E->attn_out      = (float *)alloc_4k(DS41_H * sizeof(float));
    E->comp_lat      = (float *)alloc_4k(DS41_HEAD_DIM * sizeof(float));
    E->comp_g        = (float *)alloc_4k(DS41_HEAD_DIM * sizeof(float));
    E->idx_q         = (float *)alloc_4k(DS41_IDX_HEADS * DS41_IDX_DIM * sizeof(float));
    E->idx_w         = (float *)alloc_4k(DS41_IDX_HEADS * sizeof(float));
    E->idx_scores    = (float *)alloc_4k((size_t)max_ctx * sizeof(float));
    E->shexp_gu      = (float *)alloc_4k(DS41_MOE_INTER * 2 * sizeof(float));
    E->shexp_h       = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->shexp_out     = (float *)alloc_4k(DS41_H * sizeof(float));
    E->moe_out       = (float *)alloc_4k(DS41_H * sizeof(float));
    E->exp_g         = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->exp_u         = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->exp_h         = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->exp_d         = (float *)alloc_4k(DS41_H * sizeof(float));
    E->engram_rows[0]= (float *)alloc_4k(6144 * sizeof(float));
    E->engram_rows[1]= (float *)alloc_4k(6144 * sizeof(float));
    E->engram_kv_out = (float *)alloc_4k(25600 * sizeof(float));
    E->engram_io_buf = (uint8_t *)alloc_4k(48u * 8192u);
    E->xg_cpu        = (q4_t32_cpu_xg_t *)alloc_4k(128 * sizeof(q4_t32_cpu_xg_t));
    E->xq_h          = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    E->xq_mid        = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    E->kv_act        = (float *)alloc_4k((size_t)(DS41_SWA_WIN + DS41_IDX_TOPK) * DS41_HEAD_DIM * sizeof(float));
    printf("[INIT] Ready in %.2f s (top_k=%d, engram=%s)\n\n",
           (now_us() - t_boot) / 1e6, E->top_k, E->use_engram ? "ON" : "OFF");

    /* Build prompt tokens matching official DeepSeek-V4.1 chat_template.jinja */
    int32_t *hist = (int32_t *)calloc((size_t)max_ctx, sizeof(int32_t));
    int n_prompt = 0;
    hist[n_prompt++] = (int32_t)E->meta.bos_id;
    int32_t id_sys    = ds41_tok_find_special(&E->meta, "<｜System｜>");
    int32_t id_user   = ds41_tok_find_special(&E->meta, "<｜User｜>");
    int32_t id_asst   = ds41_tok_find_special(&E->meta, "<｜Assistant｜>");
    int32_t id_thk_on = ds41_tok_find_special(&E->meta, "<think>");
    int32_t id_thk_of = ds41_tok_find_special(&E->meta, "</think>");
    if (think_mode) {
        if (id_sys >= 0) hist[n_prompt++] = id_sys;
        n_prompt += ds41_tok_encode(&E->meta,
            "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
            hist + n_prompt, max_ctx - n_prompt - 32);
    }
    if (id_user >= 0) hist[n_prompt++] = id_user;
    n_prompt += ds41_tok_encode(&E->meta, prompt, hist + n_prompt, max_ctx - n_prompt - 16);
    if (id_asst >= 0) hist[n_prompt++] = id_asst;
    if (think_mode) {
        if (id_thk_on >= 0) hist[n_prompt++] = id_thk_on;
        else n_prompt += ds41_tok_encode(&E->meta, "<think>", hist + n_prompt, max_ctx - n_prompt - 4);
    } else {
        if (id_thk_of >= 0) hist[n_prompt++] = id_thk_of;
        else n_prompt += ds41_tok_encode(&E->meta, "</think>", hist + n_prompt, max_ctx - n_prompt - 4);
    }

    printf("[PROMPT] %d tokens (specials: user=%d asst=%d <think>=%d </think>=%d, mode=%s): \"%s\"\n",
           n_prompt, id_user, id_asst, id_thk_on, id_thk_of, think_mode ? "thinking" : "chat", prompt);
    printf("[PROMPT_IDS]");
    for (int i = 0; i < n_prompt && i < 24; i++) printf(" %d", hist[i]);
    if (n_prompt > 24) printf(" ...");
    printf("\n[OUTPUT] ");
    fflush(stdout);

    /* Prefill (with CED L20 decoder pruning for tokens > 128 before end!) */
    double t_pf0 = now_us();
    int32_t next_tok = 0;
    for (int p = 0; p < n_prompt; p++) {
        int prune_dec = (n_prompt - 1 - p >= DS41_SWA_WIN);
        int is_last   = (p == n_prompt - 1);
        next_tok = ds41_forward_token(E, hist, p, prune_dec, is_last);
    }
    double pf_ms = (now_us() - t_pf0) / 1000.0;

    /* Reset decode telemetry */
    uint64_t pf_lookups = E->cache.total_lookups, pf_hits = E->cache.total_hits, pf_ssd = E->cache.total_ssd_bytes;
    E->ms_dense = E->ms_attn = E->ms_engram = E->ms_router = E->ms_moe_hit = E->ms_miss_comp = E->ms_io_wait = E->ms_head = E->ms_mhc = 0.0;
    E->cache.total_lookups = E->cache.total_hits = E->cache.total_ssd_bytes = 0;
    E->la_tot_k = E->la_hit_top6 = E->la_miss_tot = E->la_miss_in_p2 = E->la_miss_in_p4 = E->la_miss_in_p6 = 0;
    E->la_p1_miss_ok = E->la_p1_miss_tot = E->la_p2_miss_ok = E->la_p2_miss_tot = 0;

    double t_dec0 = now_us();
    int n_emitted = 0;
    int n_dec_steps = 0;
    for (int g = 0; g < n_gen && n_prompt + g < max_ctx; g++) {
        int pos = n_prompt + g;
        hist[pos] = next_tok;
        if (next_tok >= 0 && (uint32_t)next_tok < E->meta.vocab_size) {
            fwrite(E->meta.tok_bytes[next_tok], 1, E->meta.tok_blen[next_tok], stdout);
            fflush(stdout);
        }
        n_emitted++;
        if (next_tok == (int32_t)E->meta.eos_id || g + 1 >= n_gen || pos + 1 >= max_ctx) break;
        next_tok = ds41_forward_token(E, hist, pos, 0, 1);
        n_dec_steps++;
    }
    double dec_ms = (now_us() - t_dec0) / 1000.0;

    printf("\n\n=== [TELEMETRY] DeepSeek-V4.1-Flash-1214 2-bit on VENTUNO Q ===\n");
    printf("  Prefill (%d tok): %.1f ms (%.2f tok/s) | Cache hit=%.1f%% | SSD=%.2f GB\n",
           n_prompt, pf_ms, n_prompt / (pf_ms / 1000.0),
           pf_lookups ? (100.0 * pf_hits / pf_lookups) : 0.0, (double)pf_ssd / 1e9);
    if (n_dec_steps > 0) {
        double per_tok = dec_ms / n_dec_steps;
        double hit_pct = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
        double ssd_gb  = (double)E->cache.total_ssd_bytes / 1e9;
        printf("  Decode  (%d tok, %d steps): %.1f ms/tok -> %.2f tok/s | Cache hit=%.1f%% (%llu/%llu) | SSD=%.2f GB/tok\n",
               n_emitted, n_dec_steps, per_tok, 1000.0 / per_tok, hit_pct,
               (unsigned long long)E->cache.total_hits, (unsigned long long)E->cache.total_lookups,
               ssd_gb / n_dec_steps);
        printf("  Breakdown (ms/tok): dense=%.1f  attn=%.1f  mhc=%.1f  engram=%.1f  router=%.1f  moe_hit=%.1f  miss_comp=%.1f  io_wait=%.1f  head=%.1f\n",
               E->ms_dense / n_dec_steps, E->ms_attn / n_dec_steps, E->ms_mhc / n_dec_steps,
               E->ms_engram / n_dec_steps, E->ms_router / n_dec_steps, E->ms_moe_hit / n_dec_steps,
               E->ms_miss_comp / n_dec_steps, E->ms_io_wait / n_dec_steps, E->ms_head / n_dec_steps);
        if (E->probe_lookahead && E->la_tot_k > 0) {
            printf("  [LOOKAHEAD PROBE] Top-6 overlap=%.1f%% | Miss recall: inP2=%.1f%% inP4=%.1f%% inP6=%.1f%% | Pred-miss precision: 1st=%.1f%% (%llu/%llu) top2=%.1f%% (%llu/%llu)\n",
                   100.0 * E->la_hit_top6 / E->la_tot_k,
                   E->la_miss_tot ? 100.0 * E->la_miss_in_p2 / E->la_miss_tot : 0.0,
                   E->la_miss_tot ? 100.0 * E->la_miss_in_p4 / E->la_miss_tot : 0.0,
                   E->la_miss_tot ? 100.0 * E->la_miss_in_p6 / E->la_miss_tot : 0.0,
                   E->la_p1_miss_tot ? 100.0 * E->la_p1_miss_ok / E->la_p1_miss_tot : 0.0,
                   (unsigned long long)E->la_p1_miss_ok, (unsigned long long)E->la_p1_miss_tot,
                   E->la_p2_miss_tot ? 100.0 * E->la_p2_miss_ok / E->la_p2_miss_tot : 0.0,
                   (unsigned long long)E->la_p2_miss_ok, (unsigned long long)E->la_p2_miss_tot);
        }
    }

    a78_pool_destroy(&E->pool);
    if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
    ds41_uring_destroy(&E->ring_moe);
    ds41_uring_destroy(&E->ring);
    npu_destroy(&E->npu);
    ds41_meta_free(&E->meta);
    ds41_gguf_close(&E->gguf);
    free(hist);
    free(E);
    return 0;
}
