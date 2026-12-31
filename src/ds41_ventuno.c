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
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "ds41_gguf.h"
#include "ds41_iouring.h"
#include "ds41_meta.h"
#include "ds41_quants.h"
#include "ds41_trace.h"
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

static inline void silu_limit10_blk_neon(const float *gp, const float *up, float *out, int n) {
#if defined(__ARM_NEON)
    const float32x4_t vlim   = vdupq_n_f32(DS41_SWIGLU_LIM);
    const float32x4_t vnlim  = vdupq_n_f32(-DS41_SWIGLU_LIM);
    const float32x4_t vinvln2= vdupq_n_f32(1.4426950408889634f);
    const float32x4_t vln2_hi= vdupq_n_f32(0.693359375f);
    const float32x4_t vln2_lo= vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t vone   = vdupq_n_f32(1.0f);
    const float32x4_t vc2    = vdupq_n_f32(0.5f);
    const float32x4_t vc3    = vdupq_n_f32(0.16666667f);
    const float32x4_t vc4    = vdupq_n_f32(0.04166667f);
    const float32x4_t vc5    = vdupq_n_f32(0.008333333f);
    const float32x4_t vemin  = vdupq_n_f32(-87.0f);
    const float32x4_t vemax  = vdupq_n_f32(88.0f);
    const int32x4_t   v127   = vdupq_n_s32(127);
    for (int i = 0; i < n; i += 4) {
        float32x4_t g = vminq_f32(vld1q_f32(gp + i), vlim);
        float32x4_t u = vmaxq_f32(vminq_f32(vld1q_f32(up + i), vlim), vnlim);
        float32x4_t x = vmaxq_f32(vminq_f32(vnegq_f32(g), vemax), vemin);
        float32x4_t nf = vrndnq_f32(vmulq_f32(x, vinvln2));
        int32x4_t   ni = vcvtq_s32_f32(nf);
        float32x4_t r  = vfmsq_f32(vfmsq_f32(x, nf, vln2_hi), nf, vln2_lo);
        float32x4_t p  = vfmaq_f32(vc4, vc5, r);
        p = vfmaq_f32(vc3, p, r);
        p = vfmaq_f32(vc2, p, r);
        p = vfmaq_f32(vone, p, r);
        p = vfmaq_f32(vone, p, r);
        float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, v127), 23));
        float32x4_t ex = vmulq_f32(p, pow2n);
        float32x4_t sg = vdivq_f32(g, vaddq_f32(vone, ex));
        vst1q_f32(out + i, vmulq_f32(sg, u));
    }
#else
    for (int i = 0; i < n; i++) out[i] = silu_limit10(gp[i], up[i]);
#endif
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
    CJOB_IQ_DOWN_AXPY, /* Static-sliced 4xA78C down GEMV fused with moe_out += w * yd (0 atomic contention!) */
    CJOB_IQ_BN,      /* Batched B=2..8 weight-reused NEON DOTPROD GEMM across 4xA78C! */
    CJOB_IQ_MACRO,   /* L2-resident 64-row tiled Macro-Batch IQ GEMM across arbitrary T_e tokens! */
    CJOB_PARALLEL_FN /* Generic 4-core parallel callback (fn in j.W, ctx in j.X) */
};

typedef void (*a78_par_fn_t)(void *ctx, int tid, int nthreads);

typedef struct {
    int qtype, B;
    const uint8_t *W;
    const ds41_block_q8_k_t *xqs[8];
    float *ys[8];
    int M, K;
} iq_bn_job_t;

typedef struct {
    int qtype, T_e;
    const uint8_t *W;
    const ds41_block_q8_k_t *const *xqs;
    float *const *ys;
    int M, K;
} iq_macro_job_t;

typedef struct {
    int qt_g, qt_u;
    int fast_mode; /* 1 = V10-B paired (gate[r], up[r]) + NEON SiLU */
    const uint8_t *wg;
    const uint8_t *wu;
    const ds41_block_q8_k_t *xq_h;
    float *g_buf; /* [DS41_MOE_INTER] scratch for 64-row load-balanced fused gate+up */
    float *u_buf; /* [DS41_MOE_INTER] scratch */
    ds41_block_q8_k_t *xq_mid;
    volatile int blk_done[DS41_MOE_INTER / DS41_QK_K]; /* 9 atomic counters (4 x 64-row chunks per block) */
} iq_gu_job_t;

typedef struct {
    int qtype;
    const uint8_t *W;
    const ds41_block_q8_k_t *xq;
    float *dst_acc;
    float scale_w;
    int M, K;
} iq_down_axpy_job_t;

static inline void quantize_q8_k_blk_neon(const float *xb, ds41_block_q8_k_t *y) {
#if defined(__ARM_NEON)
    float32x4_t vmax0 = vld1q_f32(xb + 0),  vmin0 = vmax0;
    float32x4_t vmax1 = vld1q_f32(xb + 4),  vmin1 = vmax1;
    float32x4_t vmax2 = vld1q_f32(xb + 8),  vmin2 = vmax2;
    float32x4_t vmax3 = vld1q_f32(xb + 12), vmin3 = vmax3;
    for (int j = 16; j < DS41_QK_K; j += 16) {
        float32x4_t a0 = vld1q_f32(xb + j + 0),  a1 = vld1q_f32(xb + j + 4);
        float32x4_t a2 = vld1q_f32(xb + j + 8),  a3 = vld1q_f32(xb + j + 12);
        vmax0 = vmaxq_f32(vmax0, a0); vmin0 = vminq_f32(vmin0, a0);
        vmax1 = vmaxq_f32(vmax1, a1); vmin1 = vminq_f32(vmin1, a1);
        vmax2 = vmaxq_f32(vmax2, a2); vmin2 = vminq_f32(vmin2, a2);
        vmax3 = vmaxq_f32(vmax3, a3); vmin3 = vminq_f32(vmin3, a3);
    }
    float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
    float mn = vminvq_f32(vminq_f32(vminq_f32(vmin0, vmin1), vminq_f32(vmin2, vmin3)));
    float maxv = (mx >= -mn) ? mx : mn;
    float amax = fabsf(maxv);
#else
    float maxv = 0.0f, amax = 0.0f;
    for (int j = 0; j < DS41_QK_K; j++) {
        float ax = fabsf(xb[j]);
        if (ax > amax) { amax = ax; maxv = xb[j]; }
    }
#endif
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
    float *q_all;
    const float *kv_act;
    const float *sinks;
    const float *c_pos;
    const float *s_pos;
    float *attn_o;
    int h_base;
    int n_tot;
    int apply_q_rope;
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
    volatile int idle_sleep;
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

/* 4-Token Register-Tiled NEON BF16 GEMM: loads each BF16 weight row ONCE across B<=4 tokens! */
static void bf16_gemm_rows_b4(const uint16_t *W, const float *X, float *Y,
                              int r0, int r1, int K, int B, int stride_y) {
    if (B == 1) {
        bf16_matvec_rows(W, X, Y, r0, r1, K);
        return;
    }
#if defined(__ARM_NEON)
    if (B == 4) {
        const float *x0 = X + 0 * (size_t)K, *x1 = X + 1 * (size_t)K;
        const float *x2 = X + 2 * (size_t)K, *x3 = X + 3 * (size_t)K;
        float *y0 = Y + 0 * (size_t)stride_y, *y1 = Y + 1 * (size_t)stride_y;
        float *y2 = Y + 2 * (size_t)stride_y, *y3 = Y + 3 * (size_t)stride_y;
        for (int r = r0; r < r1; r++) {
            const uint16_t *wr = W + (size_t)r * (size_t)K;
            float32x4_t a0 = vdupq_n_f32(0), b0 = vdupq_n_f32(0);
            float32x4_t a1 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
            float32x4_t a2 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
            float32x4_t a3 = vdupq_n_f32(0), b3 = vdupq_n_f32(0);
            for (int c = 0; c < K; c += 8) {
                uint16x8_t u = vld1q_u16(wr + c);
                float32x4_t wlo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16));
                float32x4_t whi = vreinterpretq_f32_u32(vshll_high_n_u16(u, 16));
                a0 = vfmaq_f32(a0, wlo, vld1q_f32(x0 + c)); b0 = vfmaq_f32(b0, whi, vld1q_f32(x0 + c + 4));
                a1 = vfmaq_f32(a1, wlo, vld1q_f32(x1 + c)); b1 = vfmaq_f32(b1, whi, vld1q_f32(x1 + c + 4));
                a2 = vfmaq_f32(a2, wlo, vld1q_f32(x2 + c)); b2 = vfmaq_f32(b2, whi, vld1q_f32(x2 + c + 4));
                a3 = vfmaq_f32(a3, wlo, vld1q_f32(x3 + c)); b3 = vfmaq_f32(b3, whi, vld1q_f32(x3 + c + 4));
            }
            y0[r] = vaddvq_f32(vaddq_f32(a0, b0));
            y1[r] = vaddvq_f32(vaddq_f32(a1, b1));
            y2[r] = vaddvq_f32(vaddq_f32(a2, b2));
            y3[r] = vaddvq_f32(vaddq_f32(a3, b3));
        }
        return;
    }
#endif
    for (int b = 0; b < B; b++) {
        bf16_matvec_rows(W, X + (size_t)b * (size_t)K, Y + (size_t)b * (size_t)stride_y, r0, r1, K);
    }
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

static void attn_mqa_block(const attn_job_t *aj, int hb, int nh) {
    /* Exact Online-Softmax MQA FlashAttention over nh in {1,2,4,8} heads sharing kv_act[0..n_tot-1]!
     * Tile T=16 keys (32 KiB) stays hot in 64 KiB L1D for BOTH QK^T and register-tiled P*V -> up to 16x less DDR BW! */
    const int n_tot = aj->n_tot;
    const float scale = aj->scale;
    const float *kv_act = aj->kv_act;
    float *qh[8], *oh[8];
    float mx[8], sum_e[8];

    for (int k = 0; k < nh; k++) {
        qh[k] = aj->q_all + (size_t)(hb + k) * DS41_HEAD_DIM;
        if (aj->apply_q_rope) apply_rope_vec(qh[k] + DS41_NOPE_DIM, aj->c_pos, aj->s_pos, 0);
        oh[k] = aj->attn_o + (size_t)(hb + k) * DS41_HEAD_DIM;
        memset(oh[k], 0, DS41_HEAD_DIM * sizeof(float));
        mx[k]    = aj->sinks[hb + k];
        sum_e[k] = 1.0f;
    }

    float sc_tile[8][16];
    for (int i0 = 0; i0 < n_tot; i0 += 16) {
        int nt = (i0 + 16 < n_tot) ? 16 : (n_tot - i0);
        /* Pass 1: QK^T for tile [i0..i0+nt) loading each ki ONCE across all nh heads */
        for (int t = 0; t < nt; t++) {
            const float *ki = kv_act + (size_t)(i0 + t) * DS41_HEAD_DIM;
            if (t + 2 < nt) __builtin_prefetch(ki + 2 * DS41_HEAD_DIM, 0, 1);
#if defined(__ARM_NEON)
            if (nh == 8) {
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);
                const float *q0 = qh[0], *q1 = qh[1], *q2 = qh[2], *q3 = qh[3];
                const float *q4 = qh[4], *q5 = qh[5], *q6 = qh[6], *q7 = qh[7];
                for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
                    float32x4_t k0 = vld1q_f32(ki + d);
                    float32x4_t k1 = vld1q_f32(ki + d + 4);
                    a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d), k0), vld1q_f32(q0 + d + 4), k1);
                    a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d), k0), vld1q_f32(q1 + d + 4), k1);
                    a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d), k0), vld1q_f32(q2 + d + 4), k1);
                    a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d), k0), vld1q_f32(q3 + d + 4), k1);
                    a4 = vfmaq_f32(vfmaq_f32(a4, vld1q_f32(q4 + d), k0), vld1q_f32(q4 + d + 4), k1);
                    a5 = vfmaq_f32(vfmaq_f32(a5, vld1q_f32(q5 + d), k0), vld1q_f32(q5 + d + 4), k1);
                    a6 = vfmaq_f32(vfmaq_f32(a6, vld1q_f32(q6 + d), k0), vld1q_f32(q6 + d + 4), k1);
                    a7 = vfmaq_f32(vfmaq_f32(a7, vld1q_f32(q7 + d), k0), vld1q_f32(q7 + d + 4), k1);
                }
                sc_tile[0][t] = vaddvq_f32(a0) * scale; sc_tile[1][t] = vaddvq_f32(a1) * scale;
                sc_tile[2][t] = vaddvq_f32(a2) * scale; sc_tile[3][t] = vaddvq_f32(a3) * scale;
                sc_tile[4][t] = vaddvq_f32(a4) * scale; sc_tile[5][t] = vaddvq_f32(a5) * scale;
                sc_tile[6][t] = vaddvq_f32(a6) * scale; sc_tile[7][t] = vaddvq_f32(a7) * scale;
            } else if (nh == 4) {
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0), b3 = vdupq_n_f32(0);
                const float *q0 = qh[0], *q1 = qh[1], *q2 = qh[2], *q3 = qh[3];
                for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
                    float32x4_t k0 = vld1q_f32(ki + d);
                    float32x4_t k1 = vld1q_f32(ki + d + 4);
                    a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), k0); b0 = vfmaq_f32(b0, vld1q_f32(q0 + d + 4), k1);
                    a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), k0); b1 = vfmaq_f32(b1, vld1q_f32(q1 + d + 4), k1);
                    a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), k0); b2 = vfmaq_f32(b2, vld1q_f32(q2 + d + 4), k1);
                    a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), k0); b3 = vfmaq_f32(b3, vld1q_f32(q3 + d + 4), k1);
                }
                sc_tile[0][t] = vaddvq_f32(vaddq_f32(a0, b0)) * scale;
                sc_tile[1][t] = vaddvq_f32(vaddq_f32(a1, b1)) * scale;
                sc_tile[2][t] = vaddvq_f32(vaddq_f32(a2, b2)) * scale;
                sc_tile[3][t] = vaddvq_f32(vaddq_f32(a3, b3)) * scale;
            } else {
                for (int k = 0; k < nh; k++) {
                    const float *qk = qh[k];
                    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
                    for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                        s0 = vfmaq_f32(s0, vld1q_f32(qk + d),      vld1q_f32(ki + d));
                        s1 = vfmaq_f32(s1, vld1q_f32(qk + d + 4),  vld1q_f32(ki + d + 4));
                        s2 = vfmaq_f32(s2, vld1q_f32(qk + d + 8),  vld1q_f32(ki + d + 8));
                        s3 = vfmaq_f32(s3, vld1q_f32(qk + d + 12), vld1q_f32(ki + d + 12));
                    }
                    sc_tile[k][t] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * scale;
                }
            }
#else
            for (int k = 0; k < nh; k++) {
                float s = 0.0f;
                for (int d = 0; d < DS41_HEAD_DIM; d++) s += qh[k][d] * ki[d];
                sc_tile[k][t] = s * scale;
            }
#endif
        }

        /* Exact Online Softmax rescale per head */
        for (int k = 0; k < nh; k++) {
            float m_new = mx[k];
            for (int t = 0; t < nt; t++) if (sc_tile[k][t] > m_new) m_new = sc_tile[k][t];
            if (m_new > mx[k]) {
                float alpha = expf(mx[k] - m_new);
                sum_e[k] *= alpha;
                if (i0 > 0) {
                    float *ok = oh[k];
#if defined(__ARM_NEON)
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                        vst1q_f32(ok + d,      vmulq_f32(vld1q_f32(ok + d),      va));
                        vst1q_f32(ok + d + 4,  vmulq_f32(vld1q_f32(ok + d + 4),  va));
                        vst1q_f32(ok + d + 8,  vmulq_f32(vld1q_f32(ok + d + 8),  va));
                        vst1q_f32(ok + d + 12, vmulq_f32(vld1q_f32(ok + d + 12), va));
                    }
#else
                    for (int d = 0; d < DS41_HEAD_DIM; d++) ok[d] *= alpha;
#endif
                }
                mx[k] = m_new;
            }
            for (int t = 0; t < nt; t++) {
                float e = expf(sc_tile[k][t] - mx[k]);
                sc_tile[k][t] = e;
                sum_e[k] += e;
            }
        }

        /* Pass 2: Register-tiled P * V (o0..o7 stay in NEON registers across all nt keys!) */
#if defined(__ARM_NEON)
        if (nh == 8) {
            float *o0 = oh[0], *o1 = oh[1], *o2 = oh[2], *o3 = oh[3];
            float *o4 = oh[4], *o5 = oh[5], *o6 = oh[6], *o7 = oh[7];
            for (int d = 0; d < DS41_HEAD_DIM; d += 4) {
                float32x4_t r0 = vld1q_f32(o0 + d), r1 = vld1q_f32(o1 + d);
                float32x4_t r2 = vld1q_f32(o2 + d), r3 = vld1q_f32(o3 + d);
                float32x4_t r4 = vld1q_f32(o4 + d), r5 = vld1q_f32(o5 + d);
                float32x4_t r6 = vld1q_f32(o6 + d), r7 = vld1q_f32(o7 + d);
                const float *vp = kv_act + (size_t)i0 * DS41_HEAD_DIM + d;
                for (int t = 0; t < nt; t++, vp += DS41_HEAD_DIM) {
                    float32x4_t v = vld1q_f32(vp);
                    r0 = vfmaq_f32(r0, vdupq_n_f32(sc_tile[0][t]), v);
                    r1 = vfmaq_f32(r1, vdupq_n_f32(sc_tile[1][t]), v);
                    r2 = vfmaq_f32(r2, vdupq_n_f32(sc_tile[2][t]), v);
                    r3 = vfmaq_f32(r3, vdupq_n_f32(sc_tile[3][t]), v);
                    r4 = vfmaq_f32(r4, vdupq_n_f32(sc_tile[4][t]), v);
                    r5 = vfmaq_f32(r5, vdupq_n_f32(sc_tile[5][t]), v);
                    r6 = vfmaq_f32(r6, vdupq_n_f32(sc_tile[6][t]), v);
                    r7 = vfmaq_f32(r7, vdupq_n_f32(sc_tile[7][t]), v);
                }
                vst1q_f32(o0 + d, r0); vst1q_f32(o1 + d, r1);
                vst1q_f32(o2 + d, r2); vst1q_f32(o3 + d, r3);
                vst1q_f32(o4 + d, r4); vst1q_f32(o5 + d, r5);
                vst1q_f32(o6 + d, r6); vst1q_f32(o7 + d, r7);
            }
        } else if (nh == 4) {
            float *o0 = oh[0], *o1 = oh[1], *o2 = oh[2], *o3 = oh[3];
            for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
                float32x4_t r0 = vld1q_f32(o0 + d), s0 = vld1q_f32(o0 + d + 4);
                float32x4_t r1 = vld1q_f32(o1 + d), s1 = vld1q_f32(o1 + d + 4);
                float32x4_t r2 = vld1q_f32(o2 + d), s2 = vld1q_f32(o2 + d + 4);
                float32x4_t r3 = vld1q_f32(o3 + d), s3 = vld1q_f32(o3 + d + 4);
                const float *vp = kv_act + (size_t)i0 * DS41_HEAD_DIM + d;
                for (int t = 0; t < nt; t++, vp += DS41_HEAD_DIM) {
                    float32x4_t v0 = vld1q_f32(vp), v1 = vld1q_f32(vp + 4);
                    float32x4_t p0 = vdupq_n_f32(sc_tile[0][t]), p1 = vdupq_n_f32(sc_tile[1][t]);
                    float32x4_t p2 = vdupq_n_f32(sc_tile[2][t]), p3 = vdupq_n_f32(sc_tile[3][t]);
                    r0 = vfmaq_f32(r0, p0, v0); s0 = vfmaq_f32(s0, p0, v1);
                    r1 = vfmaq_f32(r1, p1, v0); s1 = vfmaq_f32(s1, p1, v1);
                    r2 = vfmaq_f32(r2, p2, v0); s2 = vfmaq_f32(s2, p2, v1);
                    r3 = vfmaq_f32(r3, p3, v0); s3 = vfmaq_f32(s3, p3, v1);
                }
                vst1q_f32(o0 + d, r0); vst1q_f32(o0 + d + 4, s0);
                vst1q_f32(o1 + d, r1); vst1q_f32(o1 + d + 4, s1);
                vst1q_f32(o2 + d, r2); vst1q_f32(o2 + d + 4, s2);
                vst1q_f32(o3 + d, r3); vst1q_f32(o3 + d + 4, s3);
            }
        } else {
            for (int t = 0; t < nt; t++) {
                const float *vi = kv_act + (size_t)(i0 + t) * DS41_HEAD_DIM;
                for (int k = 0; k < nh; k++) {
                    float *ok = oh[k];
                    float32x4_t vp = vdupq_n_f32(sc_tile[k][t]);
                    for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
                        vst1q_f32(ok + d,      vfmaq_f32(vld1q_f32(ok + d),      vp, vld1q_f32(vi + d)));
                        vst1q_f32(ok + d + 4,  vfmaq_f32(vld1q_f32(ok + d + 4),  vp, vld1q_f32(vi + d + 4)));
                        vst1q_f32(ok + d + 8,  vfmaq_f32(vld1q_f32(ok + d + 8),  vp, vld1q_f32(vi + d + 8)));
                        vst1q_f32(ok + d + 12, vfmaq_f32(vld1q_f32(ok + d + 12), vp, vld1q_f32(vi + d + 12)));
                    }
                }
            }
        }
#else
        for (int t = 0; t < nt; t++) {
            const float *vi = kv_act + (size_t)(i0 + t) * DS41_HEAD_DIM;
            for (int k = 0; k < nh; k++) {
                float p = sc_tile[k][t];
                for (int d = 0; d < DS41_HEAD_DIM; d++) oh[k][d] += p * vi[d];
            }
        }
#endif
    }

    /* Final normalization + De-RoPE */
    for (int k = 0; k < nh; k++) {
        float inv = 1.0f / sum_e[k];
        float *ok = oh[k];
#if defined(__ARM_NEON)
        float32x4_t vi = vdupq_n_f32(inv);
        for (int d = 0; d < DS41_HEAD_DIM; d += 16) {
            vst1q_f32(ok + d,      vmulq_f32(vld1q_f32(ok + d),      vi));
            vst1q_f32(ok + d + 4,  vmulq_f32(vld1q_f32(ok + d + 4),  vi));
            vst1q_f32(ok + d + 8,  vmulq_f32(vld1q_f32(ok + d + 8),  vi));
            vst1q_f32(ok + d + 12, vmulq_f32(vld1q_f32(ok + d + 12), vi));
        }
#else
        for (int d = 0; d < DS41_HEAD_DIM; d++) ok[d] *= inv;
#endif
        apply_rope_vec(ok + DS41_NOPE_DIM, aj->c_pos, aj->s_pos, 1);
    }
}

static void attn_heads_range(const attn_job_t *aj, int h0, int h1) {
    int h = h0;
    for (; h + 8 <= h1; h += 8) attn_mqa_block(aj, h, 8);
    for (; h + 4 <= h1; h += 4) attn_mqa_block(aj, h, 4);
    for (; h < h1; h++) attn_mqa_block(aj, h, 1);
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
        const attn_job_t *aj = (const attn_job_t *)j.W;
        int h0 = aj->h_base + (j.M * tid) / p->nthreads;
        int h1 = aj->h_base + (j.M * (tid + 1)) / p->nthreads;
        attn_heads_range(aj, h0, h1);
    } else if (j.kind == CJOB_IDX_SCORES) {
        const idx_job_t *ij = (const idx_job_t *)j.W;
        int t0 = (ij->compress_len * tid) / p->nthreads;
        int t1 = (ij->compress_len * (tid + 1)) / p->nthreads;
        idx_scores_range(ij, t0, t1);
    } else if (j.kind == CJOB_IQ_GU_SILU) {
        iq_gu_job_t *gj = (iq_gu_job_t *)j.W;
        /* j.M / 64 chunks across 4 A78C cores (supports full 2304 rows OR partial [b0..b1)*256 rows!) */
        const int nchunks = j.M / 64;
        const size_t rb_g = ds41_type_row_bytes(gj->qt_g, DS41_H);
        const size_t rb_u = ds41_type_row_bytes(gj->qt_u, DS41_H);
        float hbuf[DS41_QK_K];
        for (;;) {
            int ch = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
            if (ch >= nchunks) break;
            int r0 = ch * 64;
            if (gj->fast_mode && gj->qt_g == gj->qt_u) {
                ds41_gemv_iq_gu_paired_rows(gj->qt_g, gj->wg, gj->wu, r0, r0 + 64, DS41_H, gj->xq_h, gj->g_buf, gj->u_buf);
            } else {
                ds41_gemv_iq_rows(gj->qt_g, gj->wg + (size_t)r0 * rb_g, 0, 64, DS41_H, gj->xq_h, gj->g_buf + r0);
                ds41_gemv_iq_rows(gj->qt_u, gj->wu + (size_t)r0 * rb_u, 0, 64, DS41_H, gj->xq_h, gj->u_buf + r0);
            }
            int b = ch >> 2;
            if (__atomic_fetch_add(&gj->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                int br0 = b * DS41_QK_K;
                const float *gp = gj->g_buf + br0, *up = gj->u_buf + br0;
                if (gj->fast_mode) silu_limit10_blk_neon(gp, up, hbuf, DS41_QK_K);
                else for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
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
                if (gj->fast_mode) silu_limit10_blk_neon(gp, up, hbuf, DS41_QK_K);
                else for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
                quantize_q8_k_blk_neon(hbuf, &gj->xq_mid[b]);
            }
        }
    } else if (j.kind == CJOB_IQ_DOWN_AXPY) {
        const iq_down_axpy_job_t *dj = (const iq_down_axpy_job_t *)j.W;
        int r0 = (dj->M * tid) / p->nthreads;
        int r1 = (dj->M * (tid + 1)) / p->nthreads;
        float tmp[64];
        const float w = dj->scale_w;
        for (int r = r0; r < r1; r += 64) {
            int n = (r + 64 <= r1) ? 64 : (r1 - r);
            ds41_gemv_iq_rows(dj->qtype, dj->W + (size_t)r * ds41_type_row_bytes(dj->qtype, dj->K), 0, n, dj->K, dj->xq, tmp);
            float *dst = dj->dst_acc + r;
#if defined(__ARM_NEON)
            float32x4_t vw = vdupq_n_f32(w);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(tmp + i), vw));
            for (; i < n; i++) dst[i] += w * tmp[i];
#else
            for (int i = 0; i < n; i++) dst[i] += w * tmp[i];
#endif
        }
    } else if (j.kind == CJOB_IQ_BN) {
        const iq_bn_job_t *bj = (const iq_bn_job_t *)j.W;
        for (;;) {
            int r0 = __atomic_fetch_add(&p->next_item, 64, __ATOMIC_RELAXED);
            if (r0 >= bj->M) break;
            int r1 = (r0 + 64 < bj->M) ? (r0 + 64) : bj->M;
            ds41_gemm_iq_rows_bN(bj->qtype, bj->W, r0, r1, bj->K, bj->B, bj->xqs, bj->ys);
        }
    } else if (j.kind == CJOB_IQ_MACRO) {
        const iq_macro_job_t *mj = (const iq_macro_job_t *)j.W;
        for (;;) {
            int r0 = __atomic_fetch_add(&p->next_item, 64, __ATOMIC_RELAXED);
            if (r0 >= mj->M) break;
            int r1 = (r0 + 64 < mj->M) ? (r0 + 64) : mj->M;
            ds41_gemm_iq_rows_macro(mj->qtype, mj->W, r0, r1, mj->K, mj->T_e, mj->xqs, mj->ys);
        }
    } else if (j.kind == CJOB_PARALLEL_FN) {
        a78_par_fn_t fn = (a78_par_fn_t)j.W;
        fn((void *)j.X, tid, p->nthreads);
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
            if (__atomic_load_n(&p->idle_sleep, __ATOMIC_RELAXED)) usleep(1000);
            else __asm__ volatile("yield" ::: "memory");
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

static void a78_pool_launch_async(a78_pool_t *p, const cpu_job_t *j) {
    p->job = *j;
    __atomic_store_n(&p->next_item, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done_cnt, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p->gen, 1, __ATOMIC_RELEASE);
}

static void a78_pool_join(a78_pool_t *p) {
    /* Main thread participates directly as tid = nthreads - 1 on CPU 3 (2.36 GHz)! */
    a78_exec_job(p, p->nthreads - 1);
    while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < p->nthreads - 1) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void a78_pool_run(a78_pool_t *p, const cpu_job_t *j) {
    a78_pool_launch_async(p, j);
    a78_pool_join(p);
}

static void a78_pool_destroy(a78_pool_t *p) {
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < p->nthreads - 1; i++) pthread_join(p->th[i], NULL);
}

/* ============================================================================
 * 4-Core Cortex-A55 Asymmetric MoE + Uncached-RPCMEM Staging Pool (CPUs 4..7)
 * Runs 1 whole RAM-hit expert asynchronously in parallel with 4xA78C + Hexagon v75,
 * and optionally performs 4-core parallel memcpy of 1 expert into uncached rpcmem!
 * ============================================================================ */
typedef struct {
    /* Mode A: Async Pre-Attention Lookahead Prefetch (runs 100% on 4xA55 during Attention -> 0 A78C cost!) */
    int is_pref;
    int pref_layer;
    int pref_want;
    int pref_top_k;
    const uint16_t *pref_gate_inp;
    const float *pref_exp_b;
    const float *pref_x;
    float *pref_logits;
    void *engine_ptr;

    /* Mode C: Async wo_a[0..3] on Hexagon v75 driven by idle CPU 4 while 4xA78C runs MQA Half 1! */
    int is_woa;
    int woa_B;
    int woa_n_grp;
    uint32_t woa_va;
    size_t woa_grp_sz;
    void *woa_npu;
    const float *woa_x;
    float *woa_y;
    float *woa_tmp_in;
    float *woa_tmp_out;

    /* Mode D: Macro-Batch multi-token expert (T_e <= 16) on 4xA55 concurrently with 4xA78C! */
    int is_macro_exp;
    int m_te;
    const int *m_toks;
    const ds41_block_q8_k_t *m_xq_h;

    /* Mode B: Stage 0 = 4-way parallel memcpy of NPU expert into uncached rpcmem */
    int has_copy;
    const uint8_t *cp_src[3];
    uint8_t *cp_dst[3];
    size_t cp_sz[3];

    /* Mode E: V13 Partial gate/up block work-stealing (blocks 0..part_cap-1 on 4xA55, A78C steals unclaimed!) */
    int is_part_gu;
    int part_cap;

    /* Mode B: Stage 1+2 = 4xA55 full expert compute (gate+up+SiLU+Q8_K -> down) */
    int has_exp;
    int qt_g, qt_u, qt_d;
    const uint8_t *wg, *wu, *wd;
    const ds41_block_q8_k_t *xq_h;
    float *g_buf, *u_buf, *d_buf;
    ds41_block_q8_k_t *xq_mid;
} a55_moe_job_t;

typedef struct {
    pthread_t th[4];
    int active;
    volatile int stop;
    volatile int idle_sleep;
    volatile uint64_t gen;
    volatile int copy_done;
    volatile int next_gu;
    volatile int blk_done[DS41_MOE_INTER / DS41_QK_K];
    volatile int part_blk_st[DS41_MOE_INTER / DS41_QK_K]; /* 0=unclaimed, 1=claimed, 2=done */
    volatile int part_blk_go[DS41_MOE_INTER / DS41_QK_K]; /* -1=wait, 0=stop, 1=run */
    volatile int phase1_done;
    volatile int next_dn;
    volatile int done_cnt;
    a55_moe_job_t job;
} a55_moe_pool_t;

static void a55_finish_lookahead_submit(void *engine_ptr, int l, int want, int top_k,
                                        const float *plog, const float *exp_b);
static void a55_run_woa_npu(void *npu_ptr, int B, uint32_t va, size_t grp_sz, int n_grp,
                            const float *x, float *y, float *tmp_in, float *tmp_out);

static void *a55_moe_worker_fn(void *arg) {
    a55_moe_pool_t *p = (a55_moe_pool_t *)arg;
    while (!__atomic_load_n(&p->active, __ATOMIC_ACQUIRE)) __asm__ volatile("yield");
    int tid = 0;
    pthread_t self = pthread_self();
    for (int i = 0; i < 4; i++) if (pthread_equal(p->th[i], self)) { tid = i; break; }
    pin_cpu(4 + tid); /* CPUs 4..7 = 4x Cortex-A55 */

    uint64_t my_gen = 0;
    float hbuf[DS41_QK_K];
    for (;;) {
        uint64_t g;
        while ((g = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE)) == my_gen) {
            if (__atomic_load_n(&p->stop, __ATOMIC_RELAXED)) return NULL;
            if (__atomic_load_n(&p->idle_sleep, __ATOMIC_RELAXED)) usleep(1000);
            else __asm__ volatile("yield" ::: "memory");
        }
        my_gen = g;
        a55_moe_job_t j = p->job;

        /* Mode A: 4xA55 Pre-Attention Lookahead Router + ring_pref io_uring_submit (0 A78C cycles!)
         *   is_pref == 1: full BF16 router on 4xA55 + submit on CPU 4
         *   is_pref == 2: router ALREADY computed on 4xA78C (0.18 ms) -> CPU 4 ONLY runs async io_uring_submit! */
        if (j.is_pref) {
            if (j.is_pref == 1) {
                int r0 = (DS41_N_EXPERTS * tid) / 4;
                int r1 = (DS41_N_EXPERTS * (tid + 1)) / 4;
                bf16_matvec_rows(j.pref_gate_inp, j.pref_x, j.pref_logits, r0, r1, DS41_H);
                __atomic_fetch_add(&p->phase1_done, 1, __ATOMIC_ACQ_REL);
                if (tid == 0) {
                    while (__atomic_load_n(&p->phase1_done, __ATOMIC_ACQUIRE) < 4) {
                        __asm__ volatile("yield" ::: "memory");
                    }
                    a55_finish_lookahead_submit(j.engine_ptr, j.pref_layer, j.pref_want, j.pref_top_k,
                                                j.pref_logits, j.pref_exp_b);
                }
            } else if (tid == 0) {
                a55_finish_lookahead_submit(j.engine_ptr, j.pref_layer, j.pref_want, j.pref_top_k,
                                            j.pref_logits, j.pref_exp_b);
            }
            __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
            continue;
        }

        /* Mode C: Drive Hexagon v75 wo_a[0..3] concurrently while 4xA78C runs MQA Half 1! */
        if (j.is_woa) {
            if (tid == 0) {
                a55_run_woa_npu(j.woa_npu, j.woa_B, j.woa_va, j.woa_grp_sz, j.woa_n_grp,
                                j.woa_x, j.woa_y, j.woa_tmp_in, j.woa_tmp_out);
            }
            __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
            continue;
        }

        /* Mode D: Full multi-token Macro-MoE expert (T_e <= 16) across 4xA55 in L2-hot 64-row strips! */
        if (j.is_macro_exp) {
            const int te = j.m_te;
            const int nblk_h = DS41_H / DS41_QK_K;
            const int nblk_m = DS41_MOE_INTER / DS41_QK_K;
            const ds41_block_q8_k_t *xqs_h[16], *xqs_m[16];
            float *ys_g[16], *ys_u[16], *ys_d[16];
            for (int i = 0; i < te; i++) {
                xqs_h[i] = j.m_xq_h + (size_t)j.m_toks[i] * (size_t)nblk_h;
                ys_g[i]  = j.g_buf + (size_t)i * DS41_MOE_INTER;
                ys_u[i]  = j.u_buf + (size_t)i * DS41_MOE_INTER;
                xqs_m[i] = j.xq_mid + (size_t)i * (size_t)nblk_m;
                ys_d[i]  = j.d_buf + (size_t)i * DS41_H;
            }
            const int nchunks = DS41_MOE_INTER / 64;
            for (;;) {
                int ch = __atomic_fetch_add(&p->next_gu, 1, __ATOMIC_RELAXED);
                if (ch >= nchunks) break;
                int r0 = ch * 64;
                ds41_gemm_iq_rows_macro(j.qt_g, j.wg, r0, r0 + 64, DS41_H, te, xqs_h, ys_g);
                ds41_gemm_iq_rows_macro(j.qt_u, j.wu, r0, r0 + 64, DS41_H, te, xqs_h, ys_u);
                int b = ch >> 2;
                if (__atomic_fetch_add(&p->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                    int br0 = b * DS41_QK_K;
                    for (int i = 0; i < te; i++) {
                        const float *gp = ys_g[i] + br0, *up = ys_u[i] + br0;
                        for (int k = 0; k < DS41_QK_K; k++) hbuf[k] = silu_limit10(gp[k], up[k]);
                        quantize_q8_k_blk_neon(hbuf, j.xq_mid + (size_t)i * (size_t)nblk_m + b);
                    }
                }
            }
            __atomic_fetch_add(&p->phase1_done, 1, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(&p->phase1_done, __ATOMIC_ACQUIRE) < 4) {
                __asm__ volatile("yield" ::: "memory");
            }
            for (;;) {
                int r0 = __atomic_fetch_add(&p->next_dn, 64, __ATOMIC_RELAXED);
                if (r0 >= DS41_H) break;
                int r1 = (r0 + 64 < DS41_H) ? (r0 + 64) : DS41_H;
                ds41_gemm_iq_rows_macro(j.qt_d, j.wd, r0, r1, DS41_MOE_INTER, te, xqs_m, ys_d);
            }
            __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
            continue;
        }

        /* Mode E: V13 Partial gate/up + SiLU + Q8_K block work-stealing (all 4 A55 cores cooperate on 1 block at a time!) */
        if (j.is_part_gu) {
            const size_t rb_g = ds41_type_row_bytes(j.qt_g, DS41_H);
            const size_t rb_u = ds41_type_row_bytes(j.qt_u, DS41_H);
            for (int b = 0; b < j.part_cap; b++) {
                if (tid == 0) {
                    int expected = 0;
                    int won = __atomic_compare_exchange_n(&p->part_blk_st[b], &expected, 1, 0,
                                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                    __atomic_store_n(&p->part_blk_go[b], won ? 1 : 0, __ATOMIC_RELEASE);
                } else {
                    while (__atomic_load_n(&p->part_blk_go[b], __ATOMIC_ACQUIRE) < 0)
                        __asm__ volatile("yield" ::: "memory");
                }
                if (__atomic_load_n(&p->part_blk_go[b], __ATOMIC_ACQUIRE) == 0) break;
                int r0 = b * DS41_QK_K + tid * 64;
                ds41_gemv_iq_rows(j.qt_g, j.wg + (size_t)r0 * rb_g, 0, 64, DS41_H, j.xq_h, j.g_buf + r0);
                ds41_gemv_iq_rows(j.qt_u, j.wu + (size_t)r0 * rb_u, 0, 64, DS41_H, j.xq_h, j.u_buf + r0);
                if (__atomic_fetch_add(&p->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                    int br0 = b * DS41_QK_K;
                    const float *gp = j.g_buf + br0, *up = j.u_buf + br0;
                    for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
                    quantize_q8_k_blk_neon(hbuf, &j.xq_mid[b]);
                    __atomic_store_n(&p->part_blk_st[b], 2, __ATOMIC_RELEASE);
                }
            }
            __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
            continue;
        }

        /* Stage 0: 4-way parallel memcpy into uncached rpcmem (draining WC buffers via DSB SY!) */
        if (j.has_copy) {
            for (int s = 0; s < 3; s++) {
                size_t tot = j.cp_sz[s];
                size_t c0 = ((tot * (size_t)tid) / 4u) & ~(size_t)63u;
                size_t c1 = (tid == 3) ? tot : (((tot * (size_t)(tid + 1)) / 4u) & ~(size_t)63u);
                if (c1 > c0) memcpy(j.cp_dst[s] + c0, j.cp_src[s] + c0, c1 - c0);
            }
            __asm__ volatile("dsb sy" ::: "memory");
            __atomic_fetch_add(&p->copy_done, 1, __ATOMIC_RELEASE);
        }

        /* Stage 1+2: Full routed expert on 4xA55 (zero barrier with A78C!) */
        if (j.has_exp) {
            const int nchunks = DS41_MOE_INTER / 64;
            const size_t rb_g = ds41_type_row_bytes(j.qt_g, DS41_H);
            const size_t rb_u = ds41_type_row_bytes(j.qt_u, DS41_H);
            for (;;) {
                int ch = __atomic_fetch_add(&p->next_gu, 1, __ATOMIC_RELAXED);
                if (ch >= nchunks) break;
                int r0 = ch * 64;
                ds41_gemv_iq_rows(j.qt_g, j.wg + (size_t)r0 * rb_g, 0, 64, DS41_H, j.xq_h, j.g_buf + r0);
                ds41_gemv_iq_rows(j.qt_u, j.wu + (size_t)r0 * rb_u, 0, 64, DS41_H, j.xq_h, j.u_buf + r0);
                int b = ch >> 2;
                if (__atomic_fetch_add(&p->blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                    int br0 = b * DS41_QK_K;
                    const float *gp = j.g_buf + br0, *up = j.u_buf + br0;
                    for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(gp[i], up[i]);
                    quantize_q8_k_blk_neon(hbuf, &j.xq_mid[b]);
                }
            }
            __atomic_fetch_add(&p->phase1_done, 1, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(&p->phase1_done, __ATOMIC_ACQUIRE) < 4) {
                __asm__ volatile("yield" ::: "memory");
            }
            for (;;) {
                int r0 = __atomic_fetch_add(&p->next_dn, 64, __ATOMIC_RELAXED);
                if (r0 >= DS41_H) break;
                int r1 = (r0 + 64 < DS41_H) ? (r0 + 64) : DS41_H;
                ds41_gemv_iq_rows(j.qt_d, j.wd, r0, r1, DS41_MOE_INTER, j.xq_mid, j.d_buf);
            }
        }
        __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void a55_moe_pool_init(a55_moe_pool_t *p) {
    memset(p, 0, sizeof(*p));
    for (int i = 0; i < 4; i++) pthread_create(&p->th[i], NULL, a55_moe_worker_fn, p);
    __atomic_store_n(&p->active, 1, __ATOMIC_RELEASE);
}

static void a55_moe_pool_launch(a55_moe_pool_t *p, const a55_moe_job_t *j) {
    p->job = *j;
    __atomic_store_n(&p->copy_done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->next_gu, 0, __ATOMIC_RELAXED);
    for (int b = 0; b < DS41_MOE_INTER / DS41_QK_K; b++) {
        __atomic_store_n(&p->blk_done[b], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&p->part_blk_st[b], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&p->part_blk_go[b], -1, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&p->phase1_done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->next_dn, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done_cnt, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p->gen, 1, __ATOMIC_RELEASE);
}

static inline int a55_moe_copy_ready(const a55_moe_pool_t *p) {
    return __atomic_load_n(&p->copy_done, __ATOMIC_ACQUIRE) >= 4;
}

static void a55_moe_pool_wait(a55_moe_pool_t *p) {
    while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < 4) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void a55_moe_pool_destroy(a55_moe_pool_t *p) {
    if (!p->active) return;
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 4; i++) pthread_join(p->th[i], NULL);
    p->active = 0;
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

#define MAX_RPC_CHUNKS 30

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

    /* Dedicated 11 MiB uncached rpcmem staging buffer for Hexagon v75 Q4_OP_DS41_IQ_GEMV! */
    uint8_t *exp_buf;
    int      exp_fd;
    size_t   exp_sz;
    uint32_t exp_va;

    int n_chunks;
    uint8_t *chunk_ptr[MAX_RPC_CHUNKS];
    int      chunk_fd[MAX_RPC_CHUNKS];
    size_t   chunk_sz[MAX_RPC_CHUNKS];
    uint32_t chunk_va[MAX_RPC_CHUNKS];
    int hmx_fp16;
    int ready;
} npu_ctx_t;

static int npu_try_wait(npu_ctx_t *n, q4_npu_resp_t *out) {
    if (!n->dq_read_nb) return 0;
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    return n->dq_read_nb(n->q, &rfl, 4, &rnb, rxb, sizeof(*out), &rml, (uint8_t *)out) == 0;
}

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

static q4_npu_resp_t npu_exec_head(npu_ctx_t *n, const q4_npu_cmd_t *cmd,
                                   struct q4_dq_buffer *txb, uint32_t ntx, int use_spin) {
    npu_submit(n, cmd, txb, ntx);
    if (!use_spin || !n->dq_read_nb) return npu_wait(n);
    /* Continuous dq_read_nb spin on CPU 3 while Hexagon runs lm_head (~10.9-11.5 ms):
     * keeps CPU3/DDR OPP awake (avoiding +0.5ms bus drop during usleep) AND eliminates 0.67ms IRQ wakeup! */
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    for (int spin = 0; spin < 4000000; spin++) {
        rc = n->dq_read_nb(n->q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
        if (rc == 0) break;
        __asm__ volatile("yield" ::: "memory");
    }
    if (rc != 0) rc = n->dq_read(n->q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    if (rc != 0) resp.status = -9999;
    return resp;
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
    n->hmx_fp16 = (n->ctrl_out[5] == Q4_HMX_FP16) ? 1 : 0;
    n->ready = 1;
    printf("[NPU] Hexagon v75 ready: %u HVX threads, %.1f MiB VTCM, HMX_FP16=%s\n",
           n->ctrl_out[0], n->ctrl_out[1] / 1048576.0, n->hmx_fp16 ? "ON" : "OFF");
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

static void npu_submit_q4_t32_b(npu_ctx_t *n, uint32_t B, uint32_t w_va, uint32_t M, uint32_t K, const float *x) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)B * (size_t)K * 4u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.batch      = B;
    cmd.gemv.n_mats     = 1u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w_va, 0u, 0u, M, Q4_NPU_IO_Y_OFF };
    struct q4_dq_buffer txb = {
        (uint32_t)n->io_fd, B * K * 4u, Q4_NPU_IO_X_OFF,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    npu_submit(n, &cmd, &txb, 1);
}

static int npu_finish_q4_t32_b(npu_ctx_t *n, uint32_t B, uint32_t M, float *y) {
    q4_npu_resp_t r = npu_wait(n);
    if (r.status != 0) return -1;
    memcpy(y, n->io_buf + Q4_NPU_IO_Y_OFF, (size_t)B * (size_t)M * 4u);
    return 0;
}

static int npu_q4_t32_b(npu_ctx_t *n, uint32_t B, uint32_t w_va, uint32_t M, uint32_t K,
                        const float *x, float *y) {
    npu_submit_q4_t32_b(n, B, w_va, M, K, x);
    return npu_finish_q4_t32_b(n, B, M, y);
}

static void a55_run_woa_npu(void *npu_ptr, int B, uint32_t va, size_t grp_sz, int n_grp,
                            const float *x, float *y, float *tmp_in, float *tmp_out) {
    npu_ctx_t *n = (npu_ctx_t *)npu_ptr;
    for (int g = 0; g < n_grp; g++) {
        uint32_t gva = va + (uint32_t)((size_t)g * grp_sz);
        if (B == 1) {
            if (npu_q4_t32_b(n, 1u, gva, DS41_O_LORA, 4096u,
                             x + (size_t)g * 4096u, y + (size_t)g * DS41_O_LORA) != 0)
                fprintf(stderr, "[ERR] a55 npu wo_a g%d\n", g);
        } else {
            for (int b = 0; b < B; b++) {
                memcpy(tmp_in + (size_t)b * 4096u,
                       x + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM + (size_t)g * 4096u,
                       4096u * sizeof(float));
            }
            if (npu_q4_t32_b(n, (uint32_t)B, gva, DS41_O_LORA, 4096u, tmp_in, tmp_out) != 0)
                fprintf(stderr, "[ERR] a55 npu wo_a_b g%d\n", g);
            for (int b = 0; b < B; b++) {
                memcpy(y + (size_t)b * 8192u + (size_t)g * DS41_O_LORA,
                       tmp_out + (size_t)b * DS41_O_LORA,
                       DS41_O_LORA * sizeof(float));
            }
        }
    }
}

static int npu_q4_t32_2mat_b(npu_ctx_t *n, uint32_t B, uint32_t w0_va, uint32_t M0,
                             uint32_t w1_va, uint32_t M1, uint32_t K,
                             const float *x, float *y0, float *y1) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)B * (size_t)K * 4u);
    uint32_t y1_off = Q4_NPU_IO_Y_OFF + (((B * M0 * 4u) + 127u) & ~127u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.batch      = B;
    cmd.gemv.n_mats     = 2u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w0_va, 0u, 0u, M0, Q4_NPU_IO_Y_OFF };
    cmd.gemv.mats[1]    = (q4_mat_desc_t){ w1_va, 0u, 0u, M1, y1_off };
    struct q4_dq_buffer txb = {
        (uint32_t)n->io_fd, B * K * 4u, Q4_NPU_IO_X_OFF,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    q4_npu_resp_t r = npu_exec(n, &cmd, &txb, 1);
    if (r.status != 0) return -1;
    memcpy(y0, n->io_buf + Q4_NPU_IO_Y_OFF, (size_t)B * (size_t)M0 * 4u);
    memcpy(y1, n->io_buf + y1_off,          (size_t)B * (size_t)M1 * 4u);
    return 0;
}

static void npu_submit_q4_t32(npu_ctx_t *n, uint32_t w_va, uint32_t M, uint32_t K, const float *x) {
    npu_submit_q4_t32_b(n, 1u, w_va, M, K, x);
}

static inline void f32_to_fp16_buf(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16((__fp16 *)(dst + i), vcombine_f16(lo, hi));
    }
#endif
    for (; i < n; i++) dst[i] = f32_to_fp16(src[i]);
}

static inline void fp16_to_f32_buf(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h8 = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h8)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h8)));
    }
#endif
    for (; i < n; i++) dst[i] = ds41_fp16_to_f32(src[i]);
}

/* Direct FP16 HMX Q4_TILE32 GEMM (1-mat, auto-chunks B<=128 within 4.5 MiB io_buf!) */
static inline int ds41_qtype_to_hmx_wbits(int qtype) {
    if (qtype == DS41_TYPE_IQ1_M)   return 1;
    if (qtype == DS41_TYPE_IQ2_XXS) return 2;
    if (qtype == DS41_TYPE_IQ2_XS)  return 3;
    return 0;
}

static void npu_hmx_iq_submit_1mat(npu_ctx_t *n, int qtype, uint32_t w_va, uint32_t M, uint32_t K,
                                   int B, const float *x, uint32_t inval_exp_off, uint32_t inval_exp_sz,
                                   uint32_t *out_yoff) {
    int wb = ds41_qtype_to_hmx_wbits(qtype);
    uint32_t x_sz  = (uint32_t)B * K * 2u;
    uint32_t y_off = (x_sz + 127u) & ~127u;
    f32_to_fp16_buf(x, (uint16_t *)(n->io_buf + 0u), (size_t)B * K);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_HMX_FP16_GEMM;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = Q4_HMX_GS_PACK(64u, (uint32_t)wb, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16);
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.n_mats     = 1u;
    cmd.gemv.x_off      = 0u;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w_va, 0u, 0u, M, y_off };
    struct q4_dq_buffer txb[2];
    txb[0] = (struct q4_dq_buffer){
        (uint32_t)n->io_fd, (x_sz + 63u) & ~63u, 0u,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    uint32_t ntx = 1u;
    if (inval_exp_sz > 0u) {
        txb[1] = (struct q4_dq_buffer){
            (uint32_t)n->exp_fd, (inval_exp_sz + 4095u) & ~4095u, inval_exp_off,
            Q4_DQ_BUF_INVAL_RECIP, {0}
        };
        ntx = 2u;
    }
    *out_yoff = y_off;
    npu_submit(n, &cmd, txb, ntx);
}

static void npu_hmx_iq_submit_2mat(npu_ctx_t *n, int qtype, uint32_t w0_va, uint32_t w1_va,
                                   uint32_t M, uint32_t K, int B, const float *x,
                                   uint32_t inval_exp_off, uint32_t inval_exp_sz,
                                   uint32_t *out_y0off, uint32_t *out_y1off) {
    int wb = ds41_qtype_to_hmx_wbits(qtype);
    uint32_t x_sz   = (uint32_t)B * K * 2u;
    uint32_t y0_off = (x_sz + 127u) & ~127u;
    uint32_t y0_sz  = (uint32_t)B * M * 2u;
    uint32_t y1_off = (y0_off + y0_sz + 127u) & ~127u;
    f32_to_fp16_buf(x, (uint16_t *)(n->io_buf + 0u), (size_t)B * K);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_HMX_FP16_GEMM;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = Q4_HMX_GS_PACK(64u, (uint32_t)wb, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16);
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.n_mats     = 2u;
    cmd.gemv.x_off      = 0u;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w0_va, 0u, 0u, M, y0_off };
    cmd.gemv.mats[1]    = (q4_mat_desc_t){ w1_va, 0u, 0u, M, y1_off };
    struct q4_dq_buffer txb[2];
    txb[0] = (struct q4_dq_buffer){
        (uint32_t)n->io_fd, (x_sz + 63u) & ~63u, 0u,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    uint32_t ntx = 1u;
    if (inval_exp_sz > 0u) {
        txb[1] = (struct q4_dq_buffer){
            (uint32_t)n->exp_fd, (inval_exp_sz + 4095u) & ~4095u, inval_exp_off,
            Q4_DQ_BUF_INVAL_RECIP, {0}
        };
        ntx = 2u;
    }
    *out_y0off = y0_off;
    *out_y1off = y1_off;
    npu_submit(n, &cmd, txb, ntx);
}

/* Direct FP16 HMX 64-Head MQA FlashAttention (T=1..16 tokens, HQ=64, HD=512, K==V, sinks+mask) */
static int npu_hmx_ds41_mqa_exec(npu_ctx_t *n, int T, int kv_len,
                                 uint32_t q_off, uint32_t sinks_off, uint32_t mask_off,
                                 uint32_t k_off, int use_mask, uint32_t flush_bytes) {
    q4_npu_cmd_t cmd = {0};
    cmd.fa.op       = Q4_OP_DS41_HMX_MQA;
    cmd.fa.batch    = (uint32_t)T;
    cmd.fa.kv_len   = (uint32_t)kv_len;
    cmd.fa.base_va  = 0u; /* all inputs/outputs reside in cached g_io_base! */
    cmd.fa.q_off    = q_off;
    cmd.fa.gate_off = sinks_off;
    cmd.fa.mask_off = mask_off;
    cmd.fa.k_off    = k_off;
    cmd.fa.o_off    = q_off; /* O_out overlays Q_f16 after VTCM Q_act init! */
    cmd.fa.flags    = use_mask ? 1u : 0u;
    struct q4_dq_buffer txb = {
        (uint32_t)n->io_fd, (flush_bytes + 63u) & ~63u, 0u,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    q4_npu_resp_t r = npu_exec(n, &cmd, &txb, 1u);
    return r.status;
}

static int npu_hmx_q4_t32_1mat(npu_ctx_t *n, uint32_t w_va, uint32_t M, uint32_t K,
                               int B, const float *x, float *y) {
    if (!n->hmx_fp16 || (K & 255u) != 0u || K < 256u || K > 8192u) return -1;
    uint32_t bpt = (K + M) * 2u;
    int max_b = (int)((Q4_NPU_IO_TOTAL - 512u) / bpt);
    if (max_b > Q4_HMX_FP16_MAX_B) max_b = Q4_HMX_FP16_MAX_B;
    if (max_b >= 32) max_b &= ~31;
    if (max_b < 1) return -2;

    for (int b0 = 0; b0 < B; b0 += max_b) {
        int cb = (b0 + max_b <= B) ? max_b : (B - b0);
        uint32_t x_sz  = (uint32_t)cb * K * 2u;
        uint32_t y_off = (x_sz + 127u) & ~127u;
        f32_to_fp16_buf(x + (size_t)b0 * K, (uint16_t *)(n->io_buf + 0u), (size_t)cb * K);
        q4_npu_cmd_t cmd = {0};
        cmd.gemv.op         = Q4_OP_HMX_FP16_GEMM;
        cmd.gemv.in_dim     = K;
        cmd.gemv.group_size = Q4_HMX_GS_PACK(64u, 4u, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16);
        cmd.gemv.batch      = (uint32_t)cb;
        cmd.gemv.n_mats     = 1u;
        cmd.gemv.x_off      = 0u;
        cmd.gemv.mats[0]    = (q4_mat_desc_t){ w_va, 0u, 0u, M, y_off };
        struct q4_dq_buffer txb = {
            (uint32_t)n->io_fd, (x_sz + 63u) & ~63u, 0u,
            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
        };
        q4_npu_resp_t r = npu_exec(n, &cmd, &txb, 1);
        if (r.status != 0) return r.status;
        fp16_to_f32_buf((const uint16_t *)(n->io_buf + y_off), y + (size_t)b0 * M, (size_t)cb * M);
    }
    return 0;
}

/* Direct FP16 HMX Q4_TILE32 GEMM (2-mat sharing X, e.g. q_a + kv in 1 HMX call!) */
static int npu_hmx_q4_t32_2mat(npu_ctx_t *n, uint32_t w0_va, uint32_t M0,
                               uint32_t w1_va, uint32_t M1, uint32_t K,
                               int B, const float *x, float *y0, float *y1) {
    if (!n->hmx_fp16 || (K & 255u) != 0u || K < 256u || K > 8192u) return -1;
    uint32_t bpt = (K + M0 + M1) * 2u;
    int max_b = (int)((Q4_NPU_IO_TOTAL - 768u) / bpt);
    if (max_b > Q4_HMX_FP16_MAX_B) max_b = Q4_HMX_FP16_MAX_B;
    if (max_b >= 32) max_b &= ~31;
    if (max_b < 1) return -2;

    for (int b0 = 0; b0 < B; b0 += max_b) {
        int cb = (b0 + max_b <= B) ? max_b : (B - b0);
        uint32_t x_sz   = (uint32_t)cb * K * 2u;
        uint32_t y0_off = (x_sz + 127u) & ~127u;
        uint32_t y0_sz  = (uint32_t)cb * M0 * 2u;
        uint32_t y1_off = (y0_off + y0_sz + 127u) & ~127u;
        f32_to_fp16_buf(x + (size_t)b0 * K, (uint16_t *)(n->io_buf + 0u), (size_t)cb * K);
        q4_npu_cmd_t cmd = {0};
        cmd.gemv.op         = Q4_OP_HMX_FP16_GEMM;
        cmd.gemv.in_dim     = K;
        cmd.gemv.group_size = Q4_HMX_GS_PACK(64u, 4u, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16);
        cmd.gemv.batch      = (uint32_t)cb;
        cmd.gemv.n_mats     = 2u;
        cmd.gemv.x_off      = 0u;
        cmd.gemv.mats[0]    = (q4_mat_desc_t){ w0_va, 0u, 0u, M0, y0_off };
        cmd.gemv.mats[1]    = (q4_mat_desc_t){ w1_va, 0u, 0u, M1, y1_off };
        struct q4_dq_buffer txb = {
            (uint32_t)n->io_fd, (x_sz + 63u) & ~63u, 0u,
            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
        };
        q4_npu_resp_t r = npu_exec(n, &cmd, &txb, 1);
        if (r.status != 0) return r.status;
        fp16_to_f32_buf((const uint16_t *)(n->io_buf + y0_off), y0 + (size_t)b0 * M0, (size_t)cb * M0);
        fp16_to_f32_buf((const uint16_t *)(n->io_buf + y1_off), y1 + (size_t)b0 * M1, (size_t)cb * M1);
    }
    return 0;
}

static int npu_finish_q4_t32(npu_ctx_t *n, uint32_t M, float *y) {
    return npu_finish_q4_t32_b(n, 1u, M, y);
}

static int npu_q4_t32(npu_ctx_t *n, uint32_t w_va, uint32_t M, uint32_t K,
                      const float *x, float *y) {
    return npu_q4_t32_b(n, 1u, w_va, M, K, x, y);
}

static int npu_q4_t32_2mat(npu_ctx_t *n, uint32_t w0_va, uint32_t M0,
                           uint32_t w1_va, uint32_t M1, uint32_t K,
                           const float *x, float *y0, float *y1) {
    return npu_q4_t32_2mat_b(n, 1u, w0_va, M0, w1_va, M1, K, x, y0, y1);
}

static int npu_alloc_exp_staging(npu_ctx_t *n, size_t sz) {
    size_t asz = (sz + 4095u) & ~(size_t)4095u;
    uint8_t *p = n->rpcmem_alloc(25, 0, (int)asz); /* flags=0 -> uncached, 0 flush needed after CPU memcpy! */
    if (!p) return -1;
    int fd = n->rpcmem_to_fd(p);
    if (n->fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, asz, 3) != 0) {
        n->rpcmem_free(p);
        return -2;
    }
    n->ctrl_in[0] = (uint32_t)fd;
    n->ctrl_in[1] = (uint32_t)asz;
    remote_arg pa[2] = { {.buf = {n->ctrl_in, 32}}, {.buf = {n->ctrl_out, 32}} };
    if (n->h_invoke(n->h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || !n->ctrl_out[1]) {
        n->fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, asz);
        n->rpcmem_free(p);
        return -3;
    }
    n->exp_buf = p;
    n->exp_fd  = fd;
    n->exp_sz  = asz;
    n->exp_va  = n->ctrl_out[1];
    printf("[NPU] Allocated %.1f MiB uncached rpcmem staging for Q4_OP_DS41_IQ_GEMV (va=0x%x)\n",
           (double)asz / 1048576.0, n->exp_va);
    return 0;
}

static void npu_submit_iq_1mat(npu_ctx_t *n, int qtype, uint32_t w_va, uint32_t M, uint32_t K,
                               uint32_t y_off, const float *x) {
    if (x) memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * 4u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_DS41_IQ_GEMV;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = (uint32_t)qtype;
    cmd.gemv.batch      = 1u;
    cmd.gemv.n_mats     = 1u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w_va, 0u, 0u, M, y_off };
    uint32_t w_off = (w_va >= n->exp_va) ? (w_va - n->exp_va) : 0u;
    uint32_t w_sz  = (uint32_t)((ds41_type_row_bytes(qtype, K) * (size_t)M + 63u) & ~(size_t)63u);
    struct q4_dq_buffer txbs[2];
    uint32_t n_tx = 0u;
    if (x) {
        txbs[n_tx++] = (struct q4_dq_buffer){
            (uint32_t)n->io_fd, K * 4u, Q4_NPU_IO_X_OFF,
            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
        };
    }
    if (n->exp_fd >= 0 && w_sz > 0u && (size_t)w_off + w_sz <= n->exp_sz) {
        txbs[n_tx++] = (struct q4_dq_buffer){
            (uint32_t)n->exp_fd, w_sz, w_off, Q4_DQ_BUF_INVAL_RECIP, {0}
        };
    }
    npu_submit(n, &cmd, n_tx ? txbs : NULL, n_tx);
}

static void npu_submit_iq_2mat(npu_ctx_t *n, int qtype, uint32_t w0_va, uint32_t w1_va,
                               uint32_t M, uint32_t K, uint32_t y0_off, uint32_t y1_off,
                               const float *x) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * 4u);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_DS41_IQ_GEMV;
    cmd.gemv.in_dim     = K;
    cmd.gemv.group_size = (uint32_t)qtype;
    cmd.gemv.batch      = 1u;
    cmd.gemv.n_mats     = 2u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ w0_va, 0u, 0u, M, y0_off };
    cmd.gemv.mats[1]    = (q4_mat_desc_t){ w1_va, 0u, 0u, M, y1_off };
    uint32_t inv_sz = (uint32_t)(((w1_va - n->exp_va) + ds41_type_row_bytes(qtype, K) * (size_t)M + 63u) & ~(size_t)63u);
    if (inv_sz > (uint32_t)n->exp_sz) inv_sz = (uint32_t)n->exp_sz;
    struct q4_dq_buffer txbs[2] = {
        { (uint32_t)n->io_fd, K * 4u, Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        { (uint32_t)n->exp_fd, inv_sz, 0u, Q4_DQ_BUF_INVAL_RECIP, {0} }
    };
    npu_submit(n, &cmd, txbs, (n->exp_fd >= 0) ? 2u : 1u);
}

static void npu_destroy(npu_ctx_t *n) {
    if (!n->ready) return;
    q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
    npu_exec(n, &stop, NULL, 0);
    n->h_invoke(n->h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    n->dq_close(n->q);
    if (n->exp_buf) {
        n->fastrpc_munmap(CDSP_DOMAIN_ID, n->exp_fd, n->exp_buf, n->exp_sz);
        n->rpcmem_free(n->exp_buf);
        n->exp_buf = NULL;
    }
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
    size_t arena_bytes;
    size_t slice_cap[DS41_N_LAYERS][3]; /* exact per-layer 4KiB-aligned slice size (+25% slots!) */

    /* V10 Causal Ghost-LRFU metadata (120 KiB total, 0 extra expert RAM!) */
    int      policy; /* 0 = Anchor+LRU (V8d baseline), 1 = Causal Ghost-LRFU */
    int      lrfu_ready;
    int32_t  lrfu_step[DS41_N_LAYERS];
    float   *lrfu_freq; /* [40 * 384] decayed access frequency */
    int32_t *lrfu_last; /* [40 * 384] last access step index */

    /* Telemetry */
    uint64_t total_lookups;
    uint64_t total_hits;
    uint64_t total_ssd_bytes;
} exp_cache_t;

static void exp_cache_lrfu_init_from_prefill(exp_cache_t *c) {
    if (!c->lrfu_freq || !c->lrfu_last) return;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        float *fr = c->lrfu_freq + (size_t)l * DS41_N_EXPERTS;
        int32_t *ls = c->lrfu_last + (size_t)l * DS41_N_EXPERTS;
        for (int e = 0; e < DS41_N_EXPERTS; e++) { fr[e] = 0.0f; ls[e] = -1000; }
        exp_slot_t *base = c->slots + (size_t)l * (size_t)c->slots_per_layer;
        uint32_t max_h = 1u;
        for (int i = 0; i < c->slots_per_layer; i++)
            if (base[i].exp_id >= 0 && base[i].hits > max_h) max_h = base[i].hits;
        const float scale = 2.0f / (float)max_h;
        for (int i = 0; i < c->slots_per_layer; i++) {
            int eid = base[i].exp_id;
            if (eid >= 0 && eid < DS41_N_EXPERTS) {
                fr[eid] = (float)base[i].hits * scale;
                ls[eid] = -1;
            }
        }
        c->lrfu_step[l] = 0;
    }
    c->lrfu_ready = 1;
}

static inline void exp_cache_lrfu_begin_layer(exp_cache_t *c, int l, const int *eids, int n_eids) {
    if (c->policy != 1 || !c->lrfu_ready) return;
    float *fr = c->lrfu_freq + (size_t)l * DS41_N_EXPERTS;
    int32_t *ls = c->lrfu_last + (size_t)l * DS41_N_EXPERTS;
    int32_t st = c->lrfu_step[l]++;
#if defined(__ARM_NEON)
    float32x4_t vd = vdupq_n_f32(0.98f);
    for (int e = 0; e < DS41_N_EXPERTS; e += 4)
        vst1q_f32(fr + e, vmulq_f32(vld1q_f32(fr + e), vd));
#else
    for (int e = 0; e < DS41_N_EXPERTS; e++) fr[e] *= 0.98f;
#endif
    for (int k = 0; k < n_eids; k++) {
        int eid = eids[k];
        if (eid >= 0 && eid < DS41_N_EXPERTS) {
            fr[eid] += 1.0f;
            ls[eid] = st;
        }
    }
}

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
    if (c->slots_per_layer < 8) c->slots_per_layer = 8; /* >= 8 slots guarantees top_k<=6 concurrent misses never alias */
    int total_slots = c->slots_per_layer * DS41_N_LAYERS;
    size_t total_bytes = (size_t)c->slots_per_layer * one_slot_all_layers;

    c->slots = (exp_slot_t *)calloc((size_t)total_slots, sizeof(exp_slot_t));
    c->arena = (uint8_t *)alloc_4k(total_bytes);
    c->arena_bytes = total_bytes;
    c->lrfu_freq = (float *)calloc((size_t)DS41_N_LAYERS * DS41_N_EXPERTS, sizeof(float));
    c->lrfu_last = (int32_t *)calloc((size_t)DS41_N_LAYERS * DS41_N_EXPERTS, sizeof(int32_t));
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

static void exp_cache_reset(exp_cache_t *c) {
    if (!c || !c->slots) return;
    int total_slots = c->slots_per_layer * DS41_N_LAYERS;
    for (int i = 0; i < total_slots; i++) {
        c->slots[i].exp_id   = -1;
        c->slots[i].hits     = 0;
        c->slots[i].last_use = 0;
        c->slots[i].lead[0]  = c->slots[i].lead[1] = c->slots[i].lead[2] = 0;
    }
    c->tick          = 0;
    c->lrfu_ready    = 0;
    c->total_lookups = 0;
    c->total_hits    = 0;
    c->total_ssd_bytes = 0;
    memset(c->lrfu_step, 0, sizeof(c->lrfu_step));
    if (c->lrfu_freq) memset(c->lrfu_freq, 0, (size_t)DS41_N_LAYERS * DS41_N_EXPERTS * sizeof(float));
    if (c->lrfu_last) memset(c->lrfu_last, 0, (size_t)DS41_N_LAYERS * DS41_N_EXPERTS * sizeof(int32_t));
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
    if (c->policy == 1 && c->lrfu_ready) {
        const float *fr = c->lrfu_freq + (size_t)layer * DS41_N_EXPERTS;
        const int32_t *ls = c->lrfu_last + (size_t)layer * DS41_N_EXPERTS;
        const int32_t cur_st = c->lrfu_step[layer] - 1;
        int best = -1;
        float best_sc = 1e30f;
        uint64_t best_lu = UINT64_MAX;
        for (int i = 0; i < c->slots_per_layer; i++) {
            int eid = base[i].exp_id;
            if (eid < 0) continue;
            int pinned = 0;
            for (int a = 0; a < k_act; a++) if (eid == active_ids[a]) { pinned = 1; break; }
            if (pinned) continue;
            int32_t age = cur_st - ls[eid] + 1;
            if (age < 1) age = 1;
            float sc = fr[eid] + 1.0f / (float)age;
            if (sc < best_sc || (sc == best_sc && base[i].last_use < best_lu)) {
                best_sc = sc;
                best_lu = base[i].last_use;
                best = i;
            }
        }
        if (best >= 0) return &base[best];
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
    if (best < 0) {
        /* Last-resort: never return an in-flight (-2) slot if any non-in-flight slot exists */
        for (int i = 0; i < c->slots_per_layer; i++) {
            if (base[i].exp_id != -2) { best = i; break; }
        }
        if (best < 0) best = 0;
    }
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
    int from_pref;        /* 0 = ring_moe; 1..2 = claimed from pre-attention lookahead pref slot (p+1) */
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

/* V14-B3: Bit-exact (0 ULP, identical FMA order) single-pass in-place hc_post_expand:
 * eliminates 4x redundant reads of H and 80 x 80 KiB H_tmp memcpy (-32 MB/tok L2/DDR traffic). */
static void hc_post_expand_inplace(const float *x, float *H, const float post[4],
                                   const float comb[4][4]) {
    float *h0 = H + 0 * DS41_H, *h1 = H + 1 * DS41_H, *h2 = H + 2 * DS41_H, *h3 = H + 3 * DS41_H;
#if defined(__ARM_NEON)
    float32x4_t vp0 = vdupq_n_f32(post[0]), vp1 = vdupq_n_f32(post[1]);
    float32x4_t vp2 = vdupq_n_f32(post[2]), vp3 = vdupq_n_f32(post[3]);
    float32x4_t c00 = vdupq_n_f32(comb[0][0]), c10 = vdupq_n_f32(comb[1][0]), c20 = vdupq_n_f32(comb[2][0]), c30 = vdupq_n_f32(comb[3][0]);
    float32x4_t c01 = vdupq_n_f32(comb[0][1]), c11 = vdupq_n_f32(comb[1][1]), c21 = vdupq_n_f32(comb[2][1]), c31 = vdupq_n_f32(comb[3][1]);
    float32x4_t c02 = vdupq_n_f32(comb[0][2]), c12 = vdupq_n_f32(comb[1][2]), c22 = vdupq_n_f32(comb[2][2]), c32 = vdupq_n_f32(comb[3][2]);
    float32x4_t c03 = vdupq_n_f32(comb[0][3]), c13 = vdupq_n_f32(comb[1][3]), c23 = vdupq_n_f32(comb[2][3]), c33 = vdupq_n_f32(comb[3][3]);
    for (int d = 0; d < DS41_H; d += 4) {
        float32x4_t vx  = vld1q_f32(x + d);
        float32x4_t vr0 = vld1q_f32(h0 + d), vr1 = vld1q_f32(h1 + d);
        float32x4_t vr2 = vld1q_f32(h2 + d), vr3 = vld1q_f32(h3 + d);
        float32x4_t y0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vp0, vx), c00, vr0), c10, vr1), c20, vr2), c30, vr3);
        float32x4_t y1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vp1, vx), c01, vr0), c11, vr1), c21, vr2), c31, vr3);
        float32x4_t y2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vp2, vx), c02, vr0), c12, vr1), c22, vr2), c32, vr3);
        float32x4_t y3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vp3, vx), c03, vr0), c13, vr1), c23, vr2), c33, vr3);
        vst1q_f32(h0 + d, y0); vst1q_f32(h1 + d, y1);
        vst1q_f32(h2 + d, y2); vst1q_f32(h3 + d, y3);
    }
#else
    for (int d = 0; d < DS41_H; d++) {
        float xv = x[d], r0 = h0[d], r1 = h1[d], r2 = h2[d], r3 = h3[d];
        h0[d] = post[0] * xv + comb[0][0] * r0 + comb[1][0] * r1 + comb[2][0] * r2 + comb[3][0] * r3;
        h1[d] = post[1] * xv + comb[0][1] * r0 + comb[1][1] * r1 + comb[2][1] * r2 + comb[3][1] * r3;
        h2[d] = post[2] * xv + comb[0][2] * r0 + comb[1][2] * r1 + comb[2][2] * r2 + comb[3][2] * r3;
        h3[d] = post[3] * xv + comb[0][3] * r0 + comb[1][3] * r1 + comb[2][3] * r2 + comb[3][3] * r3;
    }
#endif
}

typedef struct {
    int    step0, step1;
    double ms_tok, dh_ms, head_dsp_ms, moe_hit_ms, miss_comp_ms, io_wait_ms, het_wait_ms, hit_pct;
} ds41_rolling_win_t;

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
    a55_moe_pool_t a55_moe; /* 4x Cortex-A55 async MoE + rpcmem staging pool (CPUs 4..7) */
    a55_io_pool_t io_pool;
    ds41_uring_t ring;      /* Engram async 48x4KiB io_uring */
    ds41_uring_t ring_moe;  /* Dedicated MoE cold-expert O_DIRECT io_uring (L0..L39!) */
    ds41_uring_t ring_pref; /* Dedicated pre-attention lookahead prefetch io_uring */

    /* Token embedding location in GGUF shards */
    int embd_fd;
    uint64_t embd_off;
    size_t embd_row_bytes;

    /* Config */
    int top_k;
    int use_engram;
    int debug;
    int use_uring_moe;
    int use_a55_moe;
    int use_npu_moe;
    int lookahead; /* 0 = off, 1..2 = pre-attention lookahead misses prefetched during attn */
    int probe_lookahead;
    int use_hmx_prefill;
    int use_hmx_dec_mqa;

    /* V10 / V11 runtime & Fast Mode controls (all independently toggleable, default = exact V8d!) */
    int      a55_min_k;       /* default 5 (V8d); decouple A55 from NPU threshold (test 2/3/4) */
    int      a55_max_exp;     /* default 1 (V8d); 2 = async 2-expert A55 queue with A78C work-steal */
    int      fast_iq_kernel;  /* default 0 (V8d); 1 = GU paired + NEON SiLU + static down+AXPY */
    int      lookahead_gate;  /* default 0 (V8d); 1 = per-layer precision gate (<40% auto-off) */
    int      a78_lookahead;   /* default 0 (V8d A55); 1 = 4xA78C router + async A55 ring_pref submit! */
    int      pipe_hmx_mqa;    /* default 0 (V8d); 1 = pipeline fp16->f32+DeRoPE with NPU attn_o_a[0..7] */
    float    decode_dyn_k;    /* default 0.0f (off); >0 = cumulative bias-free mass threshold for k in {2,3,4,6} */
    int      in_decode_phase; /* 0 during prefill, 1 after prefill */
    int      want_full_logits;/* 1 during --eval-nll to return all 129,280 FP32 logits */
    uint32_t la_l_iss[DS41_N_LAYERS];
    uint32_t la_l_hit[DS41_N_LAYERS];
    uint64_t dyn_k_hist[DS41_N_LAYERS][4]; /* 0:k=2, 1:k=3, 2:k=4, 3:k=6 */

    /* Zero-pollution pre-attention lookahead prefetch pool (3 exact qtype buckets x 2 slots x 3 slices) */
    uint8_t *pref_pool[3][2][3];
    size_t   pref_cap[3];
    int      pref_active;
    int      pref_rem;
    int      pref_eid[2];
    int      pref_bucket[2][3];
    uint32_t pref_lead[2][3];
    uint32_t pref_al_len[2][3];
    int      pref_ready[2];
    int      pref_inflight_a55;
    float   *pref_x;
    float    pref_logits[DS41_N_EXPERTS];

    /* 4xA55 private MoE scratch buffers */
    float *a55_g, *a55_u, *a55_d;
    ds41_block_q8_k_t *a55_xq_mid;

    /* V6 telemetry counters */
    uint64_t pref_issued, pref_hits, a55_exps, npu_exps;

    /* V12 strict I/O error handling, fault injection, prefill/layer profiling, cold-pipe, determinism & Exp A/B/C */
    int      pref_fd[2][3];
    uint64_t pref_off[2][3];
    int      io_fatal_error;
    uint64_t io_retried_ok;
    int      inject_short_read;
    int      inject_short_read_perm;
    int      prefill_qd;
    int      prefill_hmx_qfix;
    int      profile_prefill;
    int      cold_pipe;
    int      deterministic_merge;
    int      profile_layers;
    int      a55_smart;
    int      dump_logits_pos;
    int      has_layer_dyn_k;
    float    layer_dyn_k[DS41_N_LAYERS]; /* >0: cum mass thresh; <0: fixed k = -(int)val; 0: use decode_top_k */
    int      dyn_k_min;                  /* 2 (V11 default) or 3 (V12 no-k2 floor) */
    int      force_layer_k_l0, force_layer_k_l1, force_layer_k_val;
    float    cold4_relax;
    uint64_t cold4_layer_mask;           /* bit l = 1 -> allow cold4_relax on layer l */
    uint64_t cold4_dropped_cold, cold4_kept_hot;
    double   ms_cold_blocked_overlap;
    uint64_t cold_blocked_events;
    double   ms_layer_io_wait[DS41_N_LAYERS];
    double   ms_layer_moe[DS41_N_LAYERS];
    double   ms_layer_a55_wait[DS41_N_LAYERS];
    uint64_t layer_misses[DS41_N_LAYERS];
    uint64_t layer_lookups[DS41_N_LAYERS];
    double   ms_a55_wait_bkt[3][5];
    uint64_t a55_cnt_bkt[3][5];
    float   *cold_g;              /* [8 * DS41_MOE_INTER] staged cold-pipe scratch */
    float   *cold_u;              /* [8 * DS41_MOE_INTER] */
    ds41_block_q8_k_t *cold_xq;   /* [8 * (DS41_MOE_INTER / DS41_QK_K)] */
    float   *det_exp_d;           /* [8 * DS41_H] fixed-order deterministic merge scratch */

    /* V9.0 / V9.2 trace, exact I/O accounting & batch verification stats */
    ds41_trace_ctx_t trace;
    int32_t  pref_req_id[2][3];
    uint64_t io_short_reads;
    uint64_t pref_issued_bytes;
    uint64_t batch_uniq_exps, batch_uniq_hits, batch_uniq_misses;
    int      diag_layer_pos;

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

    /* V7 Batched (B=1..4) scratch buffers & exact speculative KV rollback state */
    float *H_b, *H_tmp_b;               /* [4][20480] */
    float *x_cur_b, *x_norm_b;          /* [4][5120] */
    float *qr_b, *q_all_b, *kv_vec_b;   /* [4][1280], [4][32768], [4][512] */
    float *attn_o_b, *oa_buf_b, *attn_out_b; /* [4][32768], [4][8192], [4][5120] */
    float *oa_grp_in_b, *oa_grp_out_b;  /* [4][4096], [4][1024] */
    float *shexp_gu_b, *shexp_h_b, *shexp_out_b; /* [4][4608], [4][2304], [4][5120] */
    float *moe_out_b, *exp_g_b, *exp_u_b, *exp_d_b;
    float *engram_rows_b[2];            /* [4][6144] x 2 */
    float *engram_kv_out_b;             /* [4][25600] */
    uint8_t *engram_io_b;               /* 4 x 48 x 8192 B */
    uint32_t engram_leads_b[4 * 48];
    int      engram_inflight_b;
    ds41_block_q8_k_t *xq_h_b[4];
    ds41_block_q8_k_t *xq_mid_b[4];
    float *kv_act_b[4];                 /* 4 x [(SWA_WIN+IDX_TOPK) x 512] FP32 */
    uint8_t *cand_mask_b[4];            /* 4 x [max_ctx] */
    int topk_idxs_b[4][DS41_IDX_TOPK];
    int topk_cnt_b[4];
    float *spec_st_kv;                  /* [4][4][2][512] F32 exact CSA2 rollback */
    float *spec_st_sc;                  /* [4][4][2][512] F32 exact CSA2 rollback */
    uint16_t *spec_win_bak;             /* [3][40][512] FP16 exact SWA ring rollback */

    /* V13 Priority 2B + Head Spin */
    int      v14_ob_mhc;          /* V14-B1: overlap attn compute_hc_mixes with NPU attn_o_b */
    int      v14_early_io;        /* V14-B2: early NVMe submit during CPU tail-layer (L37-39) shexp_gu */
    int      v14_ffn_mhc;         /* V14-B3: defer FFN compute_hc_mixes into MoE io_wait/part_gu + inplace hc_post_expand */
    int      v14_eng_overlap;     /* V14-B4: overlap L1/L14 engram_kv NPU proj during L0/L13 MoE */
    int      v14_interleave;      /* V14-C: 0=off, 1=gate-first+monolithic part_gu on idle, 2=gate-first+1-blk steal */
    int      force_zero_hit;      /* Test/audit flag: bypass exp_cache_find to force 100% cold misses safely */
    int      engram_npu_inflight; /* 0=none, 1=L1(em0) inflight, 2=L14(em1) inflight */
    int      a55_part_gu;         /* 0=off, 2..9 = max 256-row gate/up blocks A55 may claim on last RAM hit */
    int      a55_part_gu_mode;    /* 1=full-hit only (n_miss_new==0), 2=full-hit+1-miss, 3=any */
    int      npu_head_spin;       /* 1=spin dq_read_nb on lm_head (-0.65ms FastRPC wakeup) */
    uint64_t part_gu_layers[3];   /* [0]=full-hit, [1]=1-miss, [2]=2+miss */
    uint64_t part_gu_a55_blks[3];
    uint64_t part_gu_stole_blks[3];
    double   ms_part_gu_wait[3];

    /* V14-A Startup Tier, Skel Identity & Every-32-Step Rolling Telemetry */
    uint32_t skel_build_id, skel_abi_ver;
    char     skel_path[512];
    uint64_t skel_fnv64, skel_file_bytes;
    double   startup_head_dsp_med;
    int      startup_tier_slow;
    ds41_rolling_win_t rolling_wins[64];
    int      n_rolling_wins;

    /* V14-C Fine-Grained First-Check ready_mask & Split Wait Telemetry (k x miss x qtype & layer) */
    uint64_t v14_rm_check_cnt[3][2][3][4]; /* [k:0=<=3,1=4,2=>=5][m:0=1m,1=2+m][qt:0..2][0=none,1=gate_only,2=gu,3=all] */
    double   v14_wait_first[3][2][3];
    double   v14_wait_up[3][2][3];
    double   v14_wait_down[3][2][3];
    double   v14_layer_wait_first[DS41_N_LAYERS];
    double   v14_layer_wait_up[DS41_N_LAYERS];
    double   v14_layer_wait_down[DS41_N_LAYERS];
    uint64_t v14_layer_rm_checks[DS41_N_LAYERS];
    uint64_t v14_layer_rm_gate_only[DS41_N_LAYERS];
    uint64_t layer_ssd_bytes[DS41_N_LAYERS];
    uint64_t v14_ffn_mhc_hidden_io, v14_ffn_mhc_hidden_part, v14_ffn_mhc_fallback;
    uint64_t v14_eng_overlap_hits;

    /* V14-D Suffix Macro-Prefill Profiler & 3-Way LRFU Continuity */
    int      suffix_lrfu_mode;    /* 0=keep (V13), 1=rebuild from slot hits, 2=causal token-by-token replay */
    int      profile_prefill_layers;

    /* V14-E Strict Bit-Exact Parity Digest (Sec 3) */
    int      parity_digest;
    uint64_t parity_route_hash;
    uint64_t parity_h_hash[6];    /* L0, L1, L6, L14, L20, L39 */
    uint64_t parity_logits_hash;
    int32_t  parity_last_top1;

    /* V14-F Fast Dynamic-k B=2 Ideal Verifier (Sec 4) */
    int      dyn_k_batch;
    uint64_t b2_rounds;
    uint64_t b2_total_slots, b2_union_exps, b2_overlap_exps;
    uint64_t b2_dedup_bytes_saved;
    uint64_t b2_layer_slots[DS41_N_LAYERS], b2_layer_union[DS41_N_LAYERS];
    uint64_t b2_layer_hit_both[DS41_N_LAYERS], b2_layer_hit_one[DS41_N_LAYERS];
    uint64_t b2_layer_miss_shared[DS41_N_LAYERS], b2_layer_miss_one[DS41_N_LAYERS];

    /* Timing telemetry (ms) */
    double ms_dense, ms_attn, ms_engram, ms_router, ms_io_sub, ms_q8x, ms_moe_hit, ms_miss_comp, ms_io_wait, ms_head, ms_mhc, ms_misc, ms_pref, ms_het_wait;
    double ms_a55_wait, ms_npu_wait, ms_merge, ms_dense_npu, ms_dense_cpu;
    double ms_head_dsp, ms_npu_q4_dsp;
    uint64_t npu_q4_calls;
} ds41_engine_t;

static inline uint64_t ds41_fnv1a64(const void *data, size_t n, uint64_t h) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void ds41_resolve_skel_path(ds41_engine_t *E) {
    if (!E) return;
    snprintf(E->skel_path, sizeof(E->skel_path), "unknown");
    E->skel_fnv64 = 0;
    E->skel_file_bytes = 0;
    const char *ap = getenv("ADSP_LIBRARY_PATH");
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s;/usr/lib/rfsa/adsp;/dsp/cdsp;/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp",
             (ap && ap[0]) ? ap : ".");
    char *p = buf;
    while (p && *p) {
        char *sep = p;
        while (*sep && *sep != ';' && *sep != ':') sep++;
        char saved = *sep;
        *sep = '\0';
        if (*p) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/libqwen4_skel.so", p);
            struct stat st;
            if (stat(cand, &st) == 0 && S_ISREG(st.st_mode)) {
                char rp[PATH_MAX];
                if (realpath(cand, rp)) snprintf(E->skel_path, sizeof(E->skel_path), "%.511s", rp);
                else snprintf(E->skel_path, sizeof(E->skel_path), "%.511s", cand);
                E->skel_file_bytes = (uint64_t)st.st_size;
                FILE *fp = fopen(E->skel_path, "rb");
                if (fp) {
                    uint8_t tmp[8192];
                    uint64_t h = 14695981039346656037ULL;
                    size_t nr;
                    while ((nr = fread(tmp, 1, sizeof(tmp), fp)) > 0) h = ds41_fnv1a64(tmp, nr, h);
                    fclose(fp);
                    E->skel_fnv64 = h;
                }
                return;
            }
        }
        p = saved ? (sep + 1) : NULL;
    }
}

static inline double ds41_med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

static int cmp_top_ent_desc(const void *a, const void *b) {
    const q4_top_ent_t *ea = (const q4_top_ent_t *)a;
    const q4_top_ent_t *eb = (const q4_top_ent_t *)b;
    if (ea->val > eb->val) return -1;
    if (ea->val < eb->val) return 1;
    return (ea->id < eb->id) ? -1 : ((ea->id > eb->id) ? 1 : 0);
}

/* Merge 3 per-chunk local Top-48 arrays (already carrying global vocab IDs) into exact global Top-48 */
static void ds41_merge_top48_chunks(const q4_top_ent_t chunks[3][Q4_LM_TOPK], q4_top_ent_t out[Q4_LM_TOPK]) {
    q4_top_ent_t all[3 * Q4_LM_TOPK];
    int n = 0;
    for (int c = 0; c < 3; c++) {
        for (int k = 0; k < Q4_LM_TOPK; k++) {
            if (chunks[c][k].id >= 0) all[n++] = chunks[c][k];
        }
    }
    qsort(all, (size_t)n, sizeof(q4_top_ent_t), cmp_top_ent_desc);
    for (int k = 0; k < Q4_LM_TOPK; k++) {
        if (k < n) out[k] = all[k];
        else { out[k].id = -1; out[k].val = -1e30f; }
    }
}

static void ds41_npu_diag_print(ds41_engine_t *E, const char *tag) {
    if (!E || !E->npu.ready) return;
    if (strcmp(tag, "INIT") == 0) ds41_resolve_skel_path(E);
    /* Always zero probe output buffer before RPC so old skels (pr.status != 0) never leak stale bytes! */
    memset(E->npu.io_buf + Q4_NPU_IO_Y_OFF, 0, 128u);
    q4_npu_cmd_t pcmd = {0};
    pcmd.gemv.op = Q4_OP_POWER_PROBE;
    pcmd.gemv.in_dim = 0u; /* query only */
    pcmd.gemv.x_off = Q4_NPU_IO_Y_OFF;
    q4_npu_resp_t pr = npu_exec(&E->npu, &pcmd, NULL, 0);
    long c0 = 0, c3 = 0;
    FILE *f0 = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
    if (f0) { if (fscanf(f0, "%ld", &c0) != 1) c0 = 0; fclose(f0); }
    FILE *f3 = fopen("/sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq", "r");
    if (f3) { if (fscanf(f3, "%ld", &c3) != 1) c3 = 0; fclose(f3); }
    if (pr.status != 0) {
        printf("[NPU-DIAG:%s] pr=%d (POWER_PROBE unsupported/error; probe fields omitted) | cpu0=%ld cpu3=%ld kHz | chunks=%d | skel_path=%s\n",
               tag, pr.status, c0, c3, E->npu.n_chunks, E->skel_path);
    } else {
        const uint32_t *po = (const uint32_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
        uint64_t bw_max = (uint64_t)po[4] | ((uint64_t)po[8] << 32);
        E->skel_build_id = po[6];
        E->skel_abi_ver  = po[7];
        printf("[NPU-DIAG:%s] Q6=%.1fMHz HMX=%.1fMHz dcvs=%u mips=%u bw=%.1fGB/s pr=%d | rcs=[%d,%d,%d,%d,%d,%d,%d,%d] | skel_id=0x%08x abi=0x%08x | cpu0=%ld cpu3=%ld kHz | chunks=%d\n",
               tag, po[0] / 1e6, po[1] / 1e6, po[2], po[3], bw_max / 1e9, pr.status,
               (int)po[9], (int)po[10], (int)po[11], (int)po[12], (int)po[13], (int)po[14], (int)po[15], (int)po[16],
               E->skel_build_id, E->skel_abi_ver, c0, c3, E->npu.n_chunks);
    }
    /* Probe each lm_head chunk + 3x full calls once at INIT */
    if (E->W.lm_va[0] && strcmp(tag, "INIT") == 0) {
        memset(E->npu.io_buf + Q4_NPU_IO_X_OFF, 0, DS41_H * sizeof(float));
        double h_c[3] = {0}, d_c[3] = {0};
        for (int c = 0; c < 3; c++) {
            q4_npu_cmd_t lc = {0};
            lc.gemv.op = Q4_OP_Q6_TILE32_DMA;
            lc.gemv.in_dim = DS41_H;
            lc.gemv.group_size = 64u | (48u << 8);
            lc.gemv.batch = 1u; lc.gemv.n_mats = 1u; lc.gemv.x_off = Q4_NPU_IO_X_OFF;
            lc.gemv.mats[0] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
            struct q4_dq_buffer txb = { (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            npu_exec(&E->npu, &lc, &txb, 1); /* warmup */
            double t0 = now_us();
            q4_npu_resp_t lr = npu_exec(&E->npu, &lc, &txb, 1);
            h_c[c] = (now_us() - t0) / 1000.0;
            d_c[c] = lr.dsp_us / 1000.0;
        }
        q4_npu_cmd_t fc = {0};
        fc.gemv.op = Q4_OP_Q6_TILE32_DMA; fc.gemv.in_dim = DS41_H;
        fc.gemv.group_size = 64u | (48u << 8); fc.gemv.batch = 1u; fc.gemv.n_mats = 3u; fc.gemv.x_off = Q4_NPU_IO_X_OFF;
        for (int c = 0; c < 3; c++) fc.gemv.mats[c] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
        struct q4_dq_buffer txb = { (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        double fh[3], fd[3];
        for (int r = 0; r < 3; r++) {
            double t0 = now_us();
            q4_npu_resp_t fr = npu_exec_head(&E->npu, &fc, &txb, 1, E->npu_head_spin);
            fh[r] = (now_us() - t0) / 1000.0;
            fd[r] = fr.dsp_us / 1000.0;
        }
        E->startup_head_dsp_med = ds41_med3(fd[0], fd[1], fd[2]);
        E->startup_tier_slow    = (E->startup_head_dsp_med >= 11.5) ? 1 : 0;
        printf("[NPU-DIAG:HEAD] c0=%.2f/%.2f c1=%.2f/%.2f c2=%.2f/%.2f | full1=%.2f/%.2f full2=%.2f/%.2f full3=%.2f/%.2f ms (host/dsp)\n",
               h_c[0], d_c[0], h_c[1], d_c[1], h_c[2], d_c[2], fh[0], fd[0], fh[1], fd[1], fh[2], fd[2]);
#ifndef DS41_HOST_BUILD_ID
#define DS41_HOST_BUILD_ID 0x56313400u
#endif
        printf("[NPU-DIAG:TIER] full_dsp_med=%.2fms thresh=11.50ms predicted_tier=%s | host_id=0x%08x skel_id=0x%08x skel_abi=0x%08x | skel_path=%s skel_sz=%llu skel_fnv=0x%016llx\n",
               E->startup_head_dsp_med, E->startup_tier_slow ? "SLOW" : "FAST",
               (uint32_t)DS41_HOST_BUILD_ID, E->skel_build_id, E->skel_abi_ver,
               E->skel_path, (unsigned long long)E->skel_file_bytes, (unsigned long long)E->skel_fnv64);
    }
}

/* V14 Sec 2A controlled probe: same skel, fixed input vector, compare:
 *   Mode 0: full 3-matrix lm_head + subsequent L0 dense batch
 *   Mode 1: 3x1-matrix lm_head + global Top-48 merge + subsequent L0 dense batch
 *   Mode 2: short warmup (L0 qa) + full 3-matrix lm_head + subsequent L0 dense batch
 * Prints iter 0 separately from steady-state iters 1..9 so first-call-only effects never mislead! */
static void ds41_probe_head_modes(ds41_engine_t *E) {
    if (!E || !E->npu.ready || !E->W.lm_va[0] || !E->W.L[0].on_npu) {
        fprintf(stderr, "[HEAD-PROBE] Requires NPU + lm_head + L0 on NPU\n");
        return;
    }
    const ds41_layer_w_t *lw = &E->W.L[0];
    const size_t oa_grp_sz = q4_tile32_mat_bytes(DS41_O_LORA, 4096u);
    float x_fix[DS41_H], x_qr[DS41_Q_LORA], x_oa[4096], x_ob[8192];
    for (int i = 0; i < DS41_H; i++) x_fix[i] = sinf((float)(i * 13 + 7) * 0.017f) * 0.5f;
    for (int i = 0; i < DS41_Q_LORA; i++) x_qr[i] = cosf((float)(i * 7 + 3) * 0.023f) * 0.5f;
    for (int i = 0; i < 4096; i++) x_oa[i] = sinf((float)(i * 5 + 1) * 0.013f) * 0.5f;
    for (int i = 0; i < 8192; i++) x_ob[i] = cosf((float)(i * 3 + 5) * 0.011f) * 0.5f;

    #define RUN_L0_DENSE(H_MS, D_MS) do { \
        double _dh = 0.0, _dd = 0.0; \
        struct { uint32_t va, M, K; const float *x; } _ops[12] = { \
            { lw->va_qa, DS41_Q_LORA, DS41_H, x_fix }, \
            { lw->va_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, x_qr }, \
            { lw->va_oa + (uint32_t)(0u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(1u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(2u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(3u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(4u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(5u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(6u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_oa + (uint32_t)(7u * oa_grp_sz), DS41_O_LORA, 4096u, x_oa }, \
            { lw->va_ob, DS41_H, 8192u, x_ob }, \
            { lw->va_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, x_fix } \
        }; \
        for (int _oi = 0; _oi < 12; _oi++) { \
            memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, _ops[_oi].x, (size_t)_ops[_oi].K * 4u); \
            q4_npu_cmd_t _dc = {0}; \
            _dc.gemv.op = Q4_OP_Q4_TILE32_DMA; _dc.gemv.in_dim = _ops[_oi].K; _dc.gemv.group_size = 64u; \
            _dc.gemv.batch = 1u; _dc.gemv.n_mats = 1u; _dc.gemv.x_off = Q4_NPU_IO_X_OFF; \
            _dc.gemv.mats[0] = (q4_mat_desc_t){ _ops[_oi].va, 0u, 0u, _ops[_oi].M, Q4_NPU_IO_Y_OFF }; \
            struct q4_dq_buffer _tx = { (uint32_t)E->npu.io_fd, _ops[_oi].K * 4u, Q4_NPU_IO_X_OFF, \
                                        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }; \
            double _t0 = now_us(); \
            q4_npu_resp_t _dr = npu_exec(&E->npu, &_dc, &_tx, 1); \
            _dh += (now_us() - _t0) / 1000.0; \
            _dd += _dr.dsp_us / 1000.0; \
        } \
        (H_MS) = _dh; (D_MS) = _dd; \
    } while (0)

    q4_top_ent_t ref_top48[Q4_LM_TOPK];
    memset(ref_top48, 0, sizeof(ref_top48));
    const char *mnames[3] = { "full_3mat", "split_3x1mat", "warm_3mat" };
    printf("\n=== [V14-HEAD-PROBE] skel_id=0x%08x tier=%s head_spin=%d (10 iters/mode, fixed input + L0 dense follow-up) ===\n",
           E->skel_build_id, E->startup_tier_slow ? "SLOW" : "FAST", E->npu_head_spin);

    for (int mode = 0; mode < 3; mode++) {
        double hh[10], hd[10], dh[10], dd[10];
        int top48_ok = 1;
        float max_val_diff = 0.0f;
        for (int it = 0; it < 10; it++) {
            double h_host = 0.0, h_dsp = 0.0;
            q4_top_ent_t cur_top48[Q4_LM_TOPK];
            if (mode == 2) {
                memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, x_fix, DS41_H * 4u);
                q4_npu_cmd_t wc = {0};
                wc.gemv.op = Q4_OP_Q4_TILE32_DMA; wc.gemv.in_dim = DS41_H; wc.gemv.group_size = 64u;
                wc.gemv.batch = 1u; wc.gemv.n_mats = 1u; wc.gemv.x_off = Q4_NPU_IO_X_OFF;
                wc.gemv.mats[0] = (q4_mat_desc_t){ lw->va_qa, 0u, 0u, DS41_Q_LORA, Q4_NPU_IO_Y_OFF };
                struct q4_dq_buffer wtx = { (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                double tw0 = now_us();
                q4_npu_resp_t wr = npu_exec(&E->npu, &wc, &wtx, 1);
                h_host += (now_us() - tw0) / 1000.0;
                h_dsp  += wr.dsp_us / 1000.0;
            }
            if (mode == 1) {
                q4_top_ent_t chunks[3][Q4_LM_TOPK];
                double th0 = now_us();
                memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, x_fix, DS41_H * 4u);
                for (int c = 0; c < 3; c++) {
                    q4_npu_cmd_t lc = {0};
                    lc.gemv.op = Q4_OP_Q6_TILE32_DMA; lc.gemv.in_dim = DS41_H;
                    lc.gemv.group_size = 64u | (48u << 8); lc.gemv.batch = 1u; lc.gemv.n_mats = 1u;
                    lc.gemv.x_off = Q4_NPU_IO_X_OFF;
                    lc.gemv.mats[0] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
                    struct q4_dq_buffer txb = { (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF,
                                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                    q4_npu_resp_t lr = npu_exec_head(&E->npu, &lc, (c == 0) ? &txb : NULL, (c == 0) ? 1u : 0u, E->npu_head_spin);
                    h_dsp += lr.dsp_us / 1000.0;
                    memcpy(chunks[c], E->npu.io_buf + Q4_NPU_IO_Y_OFF, sizeof(chunks[c]));
                }
                ds41_merge_top48_chunks(chunks, cur_top48);
                h_host += (now_us() - th0) / 1000.0;
            } else {
                double th0 = now_us();
                memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, x_fix, DS41_H * 4u);
                q4_npu_cmd_t fc = {0};
                fc.gemv.op = Q4_OP_Q6_TILE32_DMA; fc.gemv.in_dim = DS41_H;
                fc.gemv.group_size = 64u | (48u << 8); fc.gemv.batch = 1u; fc.gemv.n_mats = 3u;
                fc.gemv.x_off = Q4_NPU_IO_X_OFF;
                for (int c = 0; c < 3; c++)
                    fc.gemv.mats[c] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
                struct q4_dq_buffer txb = { (uint32_t)E->npu.io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                q4_npu_resp_t fr = npu_exec_head(&E->npu, &fc, &txb, 1u, E->npu_head_spin);
                h_host += (now_us() - th0) / 1000.0;
                h_dsp  += fr.dsp_us / 1000.0;
                memcpy(cur_top48, E->npu.io_buf + Q4_NPU_IO_Y_OFF, sizeof(cur_top48));
            }
            if (mode == 0 && it == 0) {
                memcpy(ref_top48, cur_top48, sizeof(ref_top48));
            } else {
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    if (cur_top48[k].id != ref_top48[k].id) top48_ok = 0;
                    float dv = fabsf(cur_top48[k].val - ref_top48[k].val);
                    if (dv > max_val_diff) max_val_diff = dv;
                }
            }
            double d_host = 0.0, d_dsp = 0.0;
            RUN_L0_DENSE(d_host, d_dsp);
            hh[it] = h_host; hd[it] = h_dsp; dh[it] = d_host; dd[it] = d_dsp;
        }
        double shh = 0, shd = 0, sdh = 0, sdd = 0;
        for (int it = 1; it < 10; it++) { shh += hh[it]; shd += hd[it]; sdh += dh[it]; sdd += dd[it]; }
        printf("  %-13s | iter0: head=%.2f/%.2f dense=%.2f/%.2f ms | ss(1..9) mean: head=%.2f/%.2f dense=%.2f/%.2f sum=%.2f ms | top48_exact=%d max_diff=%.6f\n",
               mnames[mode], hh[0], hd[0], dh[0], dd[0],
               shh / 9.0, shd / 9.0, sdh / 9.0, sdd / 9.0, (shh + sdh) / 9.0,
               top48_ok, max_val_diff);
    }
    #undef RUN_L0_DENSE
}

static inline int qtype_to_bucket(uint32_t qt) {
    if (qt == DS41_TYPE_IQ1_M)   return 0;
    if (qt == DS41_TYPE_IQ2_XXS) return 1;
    if (qt == DS41_TYPE_IQ2_XS)  return 2;
    return -1;
}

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

static int engram_prefetch_try_finish(ds41_engine_t *E) {
    if (E->engram_inflight <= 0) return 1;
    uint64_t ud = 0; int32_t res = 0;
    while (E->engram_inflight > 0 && ds41_uring_peek_cqe(&E->ring, &ud, &res)) {
        E->engram_inflight--;
    }
    if (E->engram_inflight > 0) return 0;
    double t0 = now_us();
    for (int m = 0; m < 2; m++) {
        for (int c = 0; c < 24; c++) {
            int idx = m * 24 + c;
            ds41_dequant_iq4_nl(E->engram_io_buf + (size_t)idx * 8192u + E->engram_leads[idx],
                                E->engram_rows[m] + (size_t)c * 256u, 256);
        }
    }
    E->ms_engram += (now_us() - t0) / 1000.0;
    return 1;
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
    const int overlapped = ((l == 1 && E->engram_npu_inflight == 1) || (l == 14 && E->engram_npu_inflight == 2));
    if (!overlapped && E->engram_inflight > 0) engram_prefetch_finish(E);
    double t0 = now_us();
    const ds41_layer_w_t *lw = &E->W.L[l];
    if (overlapped) {
        if (npu_finish_q4_t32(&E->npu, 25600u, E->engram_kv_out) != 0)
            fprintf(stderr, "[ERR] V14: overlapped engram_kv L%d failed\n", l);
        E->engram_npu_inflight = 0;
    } else {
        proj_q4_t32(E, lw->va_engram_kv != 0, lw->va_engram_kv, lw->cpu_engram_kv,
                    25600u, 6144u, E->engram_rows[em], E->engram_kv_out);
    }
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

static void a55_finish_lookahead_submit(void *engine_ptr, int l, int want, int top_k,
                                        const float *plog, const float *exp_b) {
    ds41_engine_t *E = (ds41_engine_t *)engine_ptr;
    float prsc[DS41_N_EXPERTS];
    for (int e = 0; e < DS41_N_EXPERTS; e++) {
        float z = plog[e];
        prsc[e] = sqrtf((z > 20.0f) ? z : log1pf(expf(z)));
    }
    if (want > 2) want = 2;
    int sel_k = (E->in_decode_phase && (E->decode_dyn_k > 0.0f || E->has_layer_dyn_k)) ? 6 : top_k;
    if (sel_k > 8) sel_k = 8;
    int pred_ids[8];
    float pred_w[8];
    uint8_t ch[DS41_N_EXPERTS] = {0};
    float w_sum = 0.0f;
    for (int k = 0; k < sel_k; k++) {
        int best = 0; float bv = -1e30f;
        for (int e = 0; e < DS41_N_EXPERTS; e++) {
            if (!ch[e]) {
                float v = prsc[e] + exp_b[e];
                if (v > bv) { bv = v; best = e; }
            }
        }
        ch[best] = 1;
        pred_ids[k] = best;
        pred_w[k]   = prsc[best];
        w_sum      += prsc[best];
    }
    int eff_k = sel_k;
    float l_thresh = E->has_layer_dyn_k ? E->layer_dyn_k[l] : E->decode_dyn_k;
    if (E->in_decode_phase && l_thresh > 0.0f) {
        const int cands[4] = { 2, 3, 4, 6 };
        float tot_pos = (w_sum > 1e-20f) ? w_sum : 1.0f;
        float cum = 0.0f;
        int ci = 0;
        for (int k = 0; k < 6; k++) {
            cum += pred_w[k];
            if (ci < 4 && (k + 1) == cands[ci]) {
                if (cum / tot_pos >= l_thresh) { eff_k = cands[ci]; break; }
                ci++;
            }
        }
    }
    int n_pref = 0;
    exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
    for (int k = 0; k < eff_k && n_pref < want; k++) {
        int best = pred_ids[k];
        int in_cache = 0;
        for (int i = 0; i < E->cache.slots_per_layer; i++) {
            if (base[i].exp_id == best) { in_cache = 1; break; }
        }
        if (in_cache) continue;
        int ok = 1;
        for (int s = 0; s < 3; s++) {
            int b = qtype_to_bucket(E->gguf.exp_banks[l][s].qtype);
            if (b < 0 || E->pref_cap[b] != E->cache.slice_cap[l][s]) { ok = 0; break; }
        }
        if (!ok) continue;

        int p = n_pref++;
        E->pref_eid[p]   = best;
        E->pref_ready[p] = 0;
        for (int s = 0; s < 3; s++) {
            const ds41_exp_bank_t *eb = &E->gguf.exp_banks[l][s];
            int b = qtype_to_bucket(eb->qtype);
            uint64_t raw_off = eb->base_offset + (uint64_t)best * eb->exp_stride;
            uint64_t al_off  = raw_off & ~(uint64_t)4095u;
            uint32_t lead    = (uint32_t)(raw_off - al_off);
            uint32_t al_len  = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
            E->pref_bucket[p][s] = b;
            E->pref_lead[p][s]   = lead;
            E->pref_al_len[p][s] = al_len;
            E->pref_fd[p][s]     = E->gguf.fds_direct[eb->shard_idx];
            E->pref_off[p][s]    = al_off;
            E->pref_issued_bytes += al_len;
            E->pref_req_id[p][s] = ds41_trace_io_submit(&E->trace, l, best, s, 1, al_len, now_us());
            uint64_t tag = (uint64_t)((p << 2) | s);
            ds41_uring_prep_read(&E->ring_pref, E->gguf.fds_direct[eb->shard_idx],
                                 E->pref_pool[b][p][s], al_len, al_off, tag);
        }
    }
    if (n_pref > 0) {
        ds41_uring_submit(&E->ring_pref, 0u);
        E->pref_active = n_pref;
        E->pref_rem    = n_pref * 3;
        E->pref_issued += (uint64_t)n_pref;
        E->la_l_iss[l] += (uint32_t)n_pref;
    }
}

static void launch_lookahead_prefetch(ds41_engine_t *E, int l, const float ap[4]) {
    E->pref_active = 0;
    E->pref_rem = 0;
    E->pref_inflight_a55 = 0;
    if (E->lookahead <= 0 || !E->use_uring_moe) return;
    if (E->lookahead_gate && E->la_l_iss[l] >= 4u &&
        (E->la_l_hit[l] * 10u) < (E->la_l_iss[l] * 4u)) return; /* <40% precision -> gate off layer l! */
    double tp0 = now_us();
    const ds41_layer_w_t *lw = &E->W.L[l];
    hc_pre_collapse(E->H, ap, E->pref_x);
    rms_norm(E->pref_x, lw->ffn_norm, E->pref_x, DS41_H, DS41_NORM_EPS);

    if (E->a78_lookahead) {
        /* V10-C: Run 0.18 ms BF16 lookahead router + direct A78C ring_pref submit overlapped behind async NPU attn_q_b! */
        cpu_job_t jr = { CJOB_BF16_MATVEC, 0, lw->gate_inp, E->pref_x, E->pref_logits, DS41_N_EXPERTS, DS41_H };
        a78_pool_run(&E->pool, &jr);
        a55_finish_lookahead_submit(E, l, E->lookahead, E->top_k, E->pref_logits, lw->exp_probs_b);
        E->ms_pref += (now_us() - tp0) / 1000.0;
        return;
    }

    /* Offload BOTH BF16 lookahead router AND ring_pref io_uring_submit 100% to idle 4xA55 during Attention! */
    a55_moe_job_t pj;
    memset(&pj, 0, sizeof(pj));
    pj.is_pref       = 1;
    pj.pref_layer    = l;
    pj.pref_want     = E->lookahead;
    pj.pref_top_k    = E->top_k;
    pj.pref_gate_inp = lw->gate_inp;
    pj.pref_exp_b    = lw->exp_probs_b;
    pj.pref_x        = E->pref_x;
    pj.pref_logits   = E->pref_logits;
    pj.engine_ptr    = E;
    a55_moe_pool_launch(&E->a55_moe, &pj);
    E->pref_inflight_a55 = 1;
    E->ms_pref += (now_us() - tp0) / 1000.0;
}

/* V14-B1: Only the previous pre vector feeds attention. The new mixes need the
 * unchanged residual H and must be ready by hc_post_expand. Charge the
 * overlapped interval once, to dense, and compare dense + mhc together. */
static void v14_project_ob(ds41_engine_t *E, const ds41_layer_w_t *lw,
                           float ap[4], float *deferred_post, float (*deferred_comb)[4]) {
    if (!deferred_post) {
        proj_q4_t32(E, 1, lw->va_ob, NULL, DS41_H, 8192u, E->oa_buf, E->attn_out);
        return;
    }
    npu_submit_q4_t32(&E->npu, lw->va_ob, DS41_H, 8192u, E->oa_buf);
    compute_hc_mixes(&E->pool, E->H, lw->hc_attn_fn, lw->hc_attn_scale,
                     lw->hc_attn_base, ap, deferred_post, deferred_comb);
    if (npu_finish_q4_t32(&E->npu, DS41_H, E->attn_out) != 0)
        fprintf(stderr, "[ERR] V14: attn_o_b failed\n");
}

static void run_attention_layer(ds41_engine_t *E, int l, int pos, float ap[4],
                                float *deferred_post, float (*deferred_comb)[4]) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    const int ratio = DS41_COMPRESS_RATIO[l];
    const int bank  = DS41_KV_BANK[l];
    const int half  = DS41_ROPE_DIM / 2;
    const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
    const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;

    double td0 = now_us();
    int qb_inflight = 0;
    if (lw->on_npu && lw->va_qa && lw->va_kv) {
        /* 1 batched Hexagon v75 call for BOTH attn_q_a + attn_kv sharing x_norm! */
        npu_q4_t32_2mat(&E->npu, lw->va_qa, DS41_Q_LORA, lw->va_kv, DS41_HEAD_DIM, DS41_H,
                        E->x_norm, E->qr, E->kv_vec);
        rms_norm(E->qr, lw->q_a_norm, E->qr, DS41_Q_LORA, DS41_NORM_EPS);
        /* Async-submit attn_q_b (23.6 MB) to Hexagon v75 -> overlapped with lookahead prefetch + kv_norm + CSA2 + Indexer! */
        npu_submit_q4_t32(&E->npu, lw->va_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, E->qr);
        qb_inflight = 1;
    } else {
        proj_q4_t32(E, 0, 0, lw->cpu_qa, DS41_Q_LORA, DS41_H, E->x_norm, E->qr);
        proj_q4_t32(E, 0, 0, lw->cpu_kv, DS41_HEAD_DIM, DS41_H, E->x_norm, E->kv_vec);
        rms_norm(E->qr, lw->q_a_norm, E->qr, DS41_Q_LORA, DS41_NORM_EPS);
        proj_q4_t32(E, 0, 0, lw->cpu_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, E->qr, E->q_all);
    }
    {
        double _d = (now_us() - td0) / 1000.0;
        E->ms_dense += _d;
        if (lw->on_npu) E->ms_dense_npu += _d; else E->ms_dense_cpu += _d;
    }

    /* Launch pre-attention lookahead prefetch while NVMe is 100% idle & Hexagon v75 computes attn_q_b! */
    if (E->lookahead > 0) launch_lookahead_prefetch(E, l, ap);

    double ta0 = now_us();
    rms_norm(E->kv_vec, lw->kv_norm, E->kv_vec, DS41_HEAD_DIM, DS41_NORM_EPS);
    apply_rope_vec(E->kv_vec + DS41_NOPE_DIM, c_pos, s_pos, 0);

    /* Store post-RoPE KV into 128-slot sliding window ring buffer */
    uint16_t *wslot = E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)(pos % DS41_SWA_WIN)) * DS41_HEAD_DIM;
    for (int d = 0; d < DS41_HEAD_DIM; d++) wslot[d] = f32_to_fp16(E->kv_vec[d]);

    /* CSA2 Compression & Lightning Indexer (all run on 4xA78C in parallel with NPU attn_q_b!) */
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
            float ik_f[DS41_IDX_DIM];
            bf16_matvec_rows(lw->idx_k, E->comp_lat, ik_f, 0, DS41_IDX_DIM, DS41_HEAD_DIM);
            rms_norm(ik_f, lw->idx_k_norm, ik_f, DS41_IDX_DIM, DS41_NORM_EPS);
            apply_rope_vec(ik_f + (DS41_IDX_DIM - DS41_ROPE_DIM), cg, sg, 0);
            uint16_t *ik_dst = E->kv.idx_k + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_IDX_DIM;
            for (int d = 0; d < DS41_IDX_DIM; d++) ik_dst[d] = f32_to_fp16(ik_f[d]);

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

    const int n_win = (pos + 1 < DS41_SWA_WIN) ? (pos + 1) : DS41_SWA_WIN;
    const int n_comp = (ratio > 0) ? E->kv.topk_cnt : 0;
    const int n_tot = n_win + n_comp;
    const float scale = 1.0f / sqrtf((float)DS41_HEAD_DIM);
    const uint16_t *win_base  = E->kv.win_kv + (size_t)l * DS41_SWA_WIN * DS41_HEAD_DIM;
    const uint16_t *comp_base = (ratio > 0) ? (E->kv.comp_kv + (size_t)bank * (size_t)E->kv.max_ctx * DS41_HEAD_DIM) : NULL;

    const int use_hmx_dec_mqa = (E->npu.hmx_fp16 && E->use_hmx_prefill && E->use_hmx_dec_mqa && n_tot >= 128 && n_tot <= 3072);
    /* Gather active KV slots ONCE (zero-dequant FP16 for HMX MQA, or FP32 for CPU MQA), overlapped with NPU q_b! */
    float *kv_act = E->kv_act;
    uint16_t *kv_act_f16 = (uint16_t *)E->kv_act;
    if (use_hmx_dec_mqa) {
        for (int i = 0; i < n_win; i++) {
            int slot = (pos + 1 < DS41_SWA_WIN) ? i : ((pos + 1 + i) % DS41_SWA_WIN);
            memcpy(kv_act_f16 + (size_t)i * DS41_HEAD_DIM,
                   win_base + (size_t)slot * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        }
        for (int i = 0; i < n_comp; i++) {
            memcpy(kv_act_f16 + (size_t)(n_win + i) * DS41_HEAD_DIM,
                   comp_base + (size_t)E->kv.topk_idxs[i] * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        }
    } else {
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
    }
    E->ms_attn += (now_us() - ta0) / 1000.0;

    if (qb_inflight) {
        double twq = now_us();
        if (npu_finish_q4_t32(&E->npu, DS41_N_HEADS * DS41_HEAD_DIM, E->q_all) != 0)
            fprintf(stderr, "[ERR] npu attn_q_b L%d\n", l);
        E->ms_dense += (now_us() - twq) / 1000.0;
    }

    const size_t oa_grp_sz = q4_tile32_mat_bytes(DS41_O_LORA, 4096u);
    if (use_hmx_dec_mqa) {
        /* V8d: Direct FP16 HMX 64-Head MQA FlashAttention for long-context B=1 Decode! */
        double tah0 = now_us();
        const uint32_t q_off     = 0u;
        const uint32_t sinks_off = 65536u;
        const uint32_t k_off     = (sinks_off + 256u + 127u) & ~127u;
        uint16_t *q_io = (uint16_t *)(E->npu.io_buf + q_off);
        for (int h = 0; h < DS41_N_HEADS; h++) {
            float *qh = E->q_all + (size_t)h * DS41_HEAD_DIM;
            apply_rope_vec(qh + DS41_NOPE_DIM, c_pos, s_pos, 0);
            uint16_t *qd = q_io + (size_t)h * DS41_HEAD_DIM;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
            float32x4_t vsc = vdupq_n_f32(scale);
            for (int d = 0; d < DS41_HEAD_DIM; d += 8) {
                float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(qh + d),     vsc));
                float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(qh + d + 4), vsc));
                vst1q_f16((__fp16 *)(qd + d), vcombine_f16(lo, hi));
            }
#else
            for (int d = 0; d < DS41_HEAD_DIM; d++) qd[d] = f32_to_fp16(qh[d] * scale);
#endif
        }
        memcpy(E->npu.io_buf + sinks_off, lw->attn_sinks, DS41_N_HEADS * sizeof(float));
        size_t kv_bytes = (size_t)n_tot * DS41_HEAD_DIM * sizeof(uint16_t);
        memcpy(E->npu.io_buf + k_off, kv_act_f16, kv_bytes);
        int mqa_rc = npu_hmx_ds41_mqa_exec(&E->npu, 1, n_tot, q_off, sinks_off, 0u, k_off,
                                           0, k_off + (uint32_t)kv_bytes);
        if (mqa_rc != 0) fprintf(stderr, "[ERR] npu HMX MQA dec L%d rc=%d\n", l, mqa_rc);
        if (E->pipe_hmx_mqa && lw->on_npu && lw->va_oa) {
            /* V10-D: Pipeline 8-head FP16->F32 + De-RoPE of group g+1 with async NPU attn_o_a[g]! */
            const uint16_t *mqa_out16 = (const uint16_t *)(E->npu.io_buf + q_off);
            /* Copy 64 KiB FP16 output to E->kv_act scratch first because npu_submit_q4_t32 writes io_buf! */
            uint16_t *o16_bak = (uint16_t *)E->kv_act;
            memcpy(o16_bak, mqa_out16, (size_t)DS41_N_HEADS * DS41_HEAD_DIM * sizeof(uint16_t));
            E->ms_attn += (now_us() - tah0) / 1000.0;

            double td1 = now_us();
            for (int g = 0; g < DS41_O_GROUPS; g++) {
                float *og = E->attn_o + (size_t)g * 4096u;
                fp16_to_f32_buf(o16_bak + (size_t)g * 4096u, og, 4096u);
                for (int h = 0; h < 8; h++)
                    apply_rope_vec(og + (size_t)h * DS41_HEAD_DIM + DS41_NOPE_DIM, c_pos, s_pos, 1);
                if (g > 0) {
                    if (npu_finish_q4_t32(&E->npu, DS41_O_LORA, E->oa_buf + (size_t)(g - 1) * DS41_O_LORA) != 0)
                        fprintf(stderr, "[ERR] npu pipe oa L%d g%d\n", l, g - 1);
                }
                npu_submit_q4_t32(&E->npu, lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz), DS41_O_LORA, 4096u, og);
            }
            if (npu_finish_q4_t32(&E->npu, DS41_O_LORA, E->oa_buf + (size_t)(DS41_O_GROUPS - 1) * DS41_O_LORA) != 0)
                fprintf(stderr, "[ERR] npu pipe oa L%d last\n", l);
            v14_project_ob(E, lw, ap, deferred_post, deferred_comb);
            E->ms_dense += (now_us() - td1) / 1000.0;
        } else {
            fp16_to_f32_buf((const uint16_t *)(E->npu.io_buf + q_off), E->attn_o, DS41_N_HEADS * DS41_HEAD_DIM);
            for (int h = 0; h < DS41_N_HEADS; h++) {
                apply_rope_vec(E->attn_o + (size_t)h * DS41_HEAD_DIM + DS41_NOPE_DIM, c_pos, s_pos, 1);
            }
            E->ms_attn += (now_us() - tah0) / 1000.0;

            double td1 = now_us();
            for (int g = 0; g < DS41_O_GROUPS; g++) {
                proj_q4_t32(E, lw->on_npu,
                            lw->on_npu ? (lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz)) : 0u,
                            lw->on_npu ? NULL : (lw->cpu_oa + (size_t)g * oa_grp_sz),
                            DS41_O_LORA, 4096u, E->attn_o + (size_t)g * 4096u, E->oa_buf + (size_t)g * DS41_O_LORA);
            }
            proj_q4_t32(E, lw->on_npu, lw->va_ob, lw->cpu_ob, DS41_H, 8192u, E->oa_buf, E->attn_out);
            E->ms_dense += (now_us() - td1) / 1000.0;
        }
    } else if (lw->on_npu && lw->va_oa) {
        attn_job_t aj = { E->q_all, kv_act, lw->attn_sinks, c_pos, s_pos, E->attn_o, 0, n_tot, 1, scale };
        if (E->a55_moe.active && !E->pref_inflight_a55) {
            cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, 32, n_tot };
            double t0 = now_us();
            a78_pool_run(&E->pool, &ja);
            E->ms_attn += (now_us() - t0) / 1000.0;

            /* Overlap ALL 4 wo_a[0..3] groups on Hexagon v75 (driven by idle CPU 4) with Half 1 (heads 32..63)! */
            double ts = now_us();
            a55_moe_job_t wj;
            memset(&wj, 0, sizeof(wj));
            wj.is_woa     = 1;
            wj.woa_B      = 1;
            wj.woa_n_grp  = 4;
            wj.woa_va     = lw->va_oa;
            wj.woa_grp_sz = oa_grp_sz;
            wj.woa_npu    = &E->npu;
            wj.woa_x      = E->attn_o;
            wj.woa_y      = E->oa_buf;
            a55_moe_pool_launch(&E->a55_moe, &wj);
            E->ms_dense += (now_us() - ts) / 1000.0;

            double ta1 = now_us();
            aj.h_base = 32;
            a78_pool_run(&E->pool, &ja);
            E->ms_attn += (now_us() - ta1) / 1000.0;

            double td1 = now_us();
            a55_moe_pool_wait(&E->a55_moe);
            for (int g = 4; g < DS41_O_GROUPS; g++) {
                proj_q4_t32(E, 1, lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz), NULL,
                            DS41_O_LORA, 4096u, E->attn_o + (size_t)g * 4096u, E->oa_buf + (size_t)g * DS41_O_LORA);
            }
            v14_project_ob(E, lw, ap, deferred_post, deferred_comb);
            E->ms_dense += (now_us() - td1) / 1000.0;
        } else {
            cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, 16, n_tot };
            double t0 = now_us();
            a78_pool_run(&E->pool, &ja);
            E->ms_attn += (now_us() - t0) / 1000.0;

            for (int blk = 0; blk < 4; blk++) {
                int g0 = blk * 2, g1 = blk * 2 + 1;
                double ts = now_us();
                proj_q4_t32(E, 1, lw->va_oa + (uint32_t)((size_t)g0 * oa_grp_sz), NULL,
                            DS41_O_LORA, 4096u, E->attn_o + (size_t)g0 * 4096u, E->oa_buf + (size_t)g0 * DS41_O_LORA);
                npu_submit_q4_t32(&E->npu, lw->va_oa + (uint32_t)((size_t)g1 * oa_grp_sz),
                                  DS41_O_LORA, 4096u, E->attn_o + (size_t)g1 * 4096u);
                E->ms_dense += (now_us() - ts) / 1000.0;
                if (blk + 1 < 4) {
                    double ta1 = now_us();
                    aj.h_base = (blk + 1) * 16;
                    a78_pool_run(&E->pool, &ja);
                    E->ms_attn += (now_us() - ta1) / 1000.0;
                }
                double tf = now_us();
                if (npu_finish_q4_t32(&E->npu, DS41_O_LORA, E->oa_buf + (size_t)g1 * DS41_O_LORA) != 0)
                    fprintf(stderr, "[ERR] npu wo_a L%d g%d\n", l, g1);
                E->ms_dense += (now_us() - tf) / 1000.0;
            }
            double td1 = now_us();
            v14_project_ob(E, lw, ap, deferred_post, deferred_comb);
            E->ms_dense += (now_us() - td1) / 1000.0;
        }
    } else {
        double ta1 = now_us();
        attn_job_t aj = { E->q_all, kv_act, lw->attn_sinks, c_pos, s_pos, E->attn_o, 0, n_tot, 1, scale };
        cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, DS41_N_HEADS, n_tot };
        a78_pool_run(&E->pool, &ja);
        E->ms_attn += (now_us() - ta1) / 1000.0;

        double td1 = now_us();
        for (int g = 0; g < DS41_O_GROUPS; g++) {
            proj_q4_t32(E, 0, 0u, lw->cpu_oa + (size_t)g * oa_grp_sz,
                        DS41_O_LORA, 4096u, E->attn_o + (size_t)g * 4096u, E->oa_buf + (size_t)g * DS41_O_LORA);
        }
        proj_q4_t32(E, 0, 0u, lw->cpu_ob, DS41_H, 8192u, E->oa_buf, E->attn_out);
        E->ms_dense += (now_us() - td1) / 1000.0;
    }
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

enum npu_moe_state {
    NPU_ST_IDLE = 0,
    NPU_ST_SHEXP_GU,
    NPU_ST_SHEXP_DN,
    NPU_ST_WAIT_COPY,
    NPU_ST_IQ_GU,
    NPU_ST_IQ_G,
    NPU_ST_IQ_U,
    NPU_ST_IQ_DN,
    NPU_ST_DONE
};

typedef struct {
    int state;
    int l;
    const ds41_layer_w_t *lw;
    int has_npu_exp;
    int qt_g, qt_u, qt_d;
    uint32_t off_g, off_u, off_d;
    float npu_w;
    float *shexp_dst; /* non-NULL in deterministic_merge mode -> copy shexp_dn here instead of moe_out */
    float *npu_dst;   /* non-NULL in deterministic_merge mode -> copy IQ_DN here instead of axpy moe_out */
} npu_moe_fsm_t;

static void npu_moe_advance(ds41_engine_t *E, npu_moe_fsm_t *f, int blocking) {
    const uint32_t y_u_off = Q4_NPU_IO_Y_OFF + 4u * DS41_MOE_INTER * 4u;
    for (;;) {
        if (f->state == NPU_ST_IDLE || f->state == NPU_ST_DONE) return;

        if (f->state == NPU_ST_SHEXP_GU) {
            q4_npu_resp_t r = {0};
            if (!blocking) { if (!npu_try_wait(&E->npu, &r)) return; }
            else r = npu_wait(&E->npu);
            if (r.status != 0) fprintf(stderr, "[ERR] npu shexp_gu L%d\n", f->l);
            const float *gu = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
            for (int i = 0; i < DS41_MOE_INTER; i++)
                E->shexp_h[i] = silu_limit10(gu[i], gu[DS41_MOE_INTER + i]);
            npu_submit_q4_t32(&E->npu, f->lw->va_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h);
            f->state = NPU_ST_SHEXP_DN;
            if (!blocking) return;
        } else if (f->state == NPU_ST_SHEXP_DN) {
            q4_npu_resp_t r = {0};
            if (!blocking) { if (!npu_try_wait(&E->npu, &r)) return; }
            else r = npu_wait(&E->npu);
            if (r.status != 0) fprintf(stderr, "[ERR] npu shexp_dn L%d\n", f->l);
            if (f->shexp_dst)
                memcpy(f->shexp_dst, (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), DS41_H * sizeof(float));
            else
                vec_axpy_f32(E->moe_out, (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), 1.0f, DS41_H);
            if (f->has_npu_exp) {
                f->state = NPU_ST_WAIT_COPY;
            } else {
                f->state = NPU_ST_DONE;
                /* V14-B4: Overlap next layer's Engram KV projection (25600x6144 Q4, ~1.8 ms) on idle Hexagon v75
                 * during L0 (for L1) and L13 (for L14) MoE! Engram KV depends only on token hashes, never on E->H. */
                if (E->v14_eng_overlap && E->in_decode_phase && E->use_engram && E->meta.has_engram &&
                    E->gguf.engram_fd_direct >= 0 && E->engram_npu_inflight == 0) {
                    if (f->l == 0 && E->W.L[1].va_engram_kv != 0 && engram_prefetch_try_finish(E)) {
                        npu_submit_q4_t32(&E->npu, E->W.L[1].va_engram_kv, 25600u, 6144u, E->engram_rows[0]);
                        E->engram_npu_inflight = 1;
                        E->v14_eng_overlap_hits++;
                    } else if (f->l == 13 && E->W.L[14].va_engram_kv != 0 && E->engram_inflight == 0) {
                        npu_submit_q4_t32(&E->npu, E->W.L[14].va_engram_kv, 25600u, 6144u, E->engram_rows[1]);
                        E->engram_npu_inflight = 2;
                        E->v14_eng_overlap_hits++;
                    }
                }
                return;
            }
        } else if (f->state == NPU_ST_WAIT_COPY) {
            if (!a55_moe_copy_ready(&E->a55_moe)) {
                if (!blocking) return;
                while (!a55_moe_copy_ready(&E->a55_moe)) __asm__ volatile("yield" ::: "memory");
            }
            if (f->qt_g == f->qt_u) {
                npu_submit_iq_2mat(&E->npu, f->qt_g, E->npu.exp_va + f->off_g, E->npu.exp_va + f->off_u,
                                   DS41_MOE_INTER, DS41_H, Q4_NPU_IO_Y_OFF, y_u_off, E->x_norm);
                f->state = NPU_ST_IQ_GU;
            } else {
                npu_submit_iq_1mat(&E->npu, f->qt_g, E->npu.exp_va + f->off_g,
                                   DS41_MOE_INTER, DS41_H, Q4_NPU_IO_Y_OFF, E->x_norm);
                f->state = NPU_ST_IQ_G;
            }
            if (!blocking) return;
        } else if (f->state == NPU_ST_IQ_G) {
            q4_npu_resp_t r = {0};
            if (!blocking) { if (!npu_try_wait(&E->npu, &r)) return; }
            else r = npu_wait(&E->npu);
            if (r.status != 0) fprintf(stderr, "[ERR] npu iq_g L%d\n", f->l);
            npu_submit_iq_1mat(&E->npu, f->qt_u, E->npu.exp_va + f->off_u,
                               DS41_MOE_INTER, DS41_H, y_u_off, NULL);
            f->state = NPU_ST_IQ_U;
            if (!blocking) return;
        } else if (f->state == NPU_ST_IQ_GU || f->state == NPU_ST_IQ_U) {
            q4_npu_resp_t r = {0};
            if (!blocking) { if (!npu_try_wait(&E->npu, &r)) return; }
            else r = npu_wait(&E->npu);
            if (r.status != 0) fprintf(stderr, "[ERR] npu iq_gu L%d\n", f->l);
            const float *yg = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
            const float *yu = (const float *)(E->npu.io_buf + y_u_off);
            float *hm = (float *)(E->npu.io_buf + Q4_NPU_IO_X_OFF);
            for (int i = 0; i < DS41_MOE_INTER; i++) hm[i] = silu_limit10(yg[i], yu[i]);
            /* x_io already holds hm -> submit down with flush of hm! */
            q4_npu_cmd_t cmd = {0};
            cmd.gemv.op         = Q4_OP_DS41_IQ_GEMV;
            cmd.gemv.in_dim     = DS41_MOE_INTER;
            cmd.gemv.group_size = (uint32_t)f->qt_d;
            cmd.gemv.batch      = 1u;
            cmd.gemv.n_mats     = 1u;
            cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0]    = (q4_mat_desc_t){ E->npu.exp_va + f->off_d, 0u, 0u, DS41_H, Q4_NPU_IO_Y_OFF };
            struct q4_dq_buffer txb = {
                (uint32_t)E->npu.io_fd, DS41_MOE_INTER * 4u, Q4_NPU_IO_X_OFF,
                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
            };
            npu_submit(&E->npu, &cmd, &txb, 1u);
            f->state = NPU_ST_IQ_DN;
            if (!blocking) return;
        } else if (f->state == NPU_ST_IQ_DN) {
            q4_npu_resp_t r = {0};
            if (!blocking) { if (!npu_try_wait(&E->npu, &r)) return; }
            else r = npu_wait(&E->npu);
            if (r.status != 0) fprintf(stderr, "[ERR] npu iq_dn L%d\n", f->l);
            if (f->npu_dst)
                memcpy(f->npu_dst, (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), DS41_H * sizeof(float));
            else
                vec_axpy_f32(E->moe_out, (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), f->npu_w, DS41_H);
            E->npu_exps++;
            f->state = NPU_ST_DONE;
            return;
        }
    }
}

/* V12 Sec 4.3: Strict CQE byte-count validation with bounded O_DIRECT pread() retry & clean abort! */
static int ds41_verify_or_retry_cqe(ds41_engine_t *E, int fd, void *buf, uint32_t expected_len,
                                    uint64_t al_off, int32_t res, int layer, int eid, int slice_idx) {
    int32_t eff_res = res;
    int injected = 0;
    if (E->inject_short_read > 0) {
        E->inject_short_read--;
        injected = 1;
        eff_res = (expected_len > 4096u) ? (int32_t)(expected_len - 4096u) : 0;
        /* Poison tail of buffer to prove retry actually restores real weights (never stale bytes!) */
        if (expected_len >= 4096u) memset((uint8_t *)buf + expected_len - 4096u, 0xA5, 4096u);
        fprintf(stderr, "[IO-FAULT] Injected short read L%d e%d s%d: res=%d (expected=%u, perm=%d)\n",
                layer, eid, slice_idx, eff_res, expected_len, E->inject_short_read_perm);
    }
    if (eff_res == (int32_t)expected_len) return 0;

    E->io_short_reads++;
    fprintf(stderr, "[IO-WARN] Short/error CQE L%d e%d s%d: got=%d expected=%u off=%llu -> retrying O_DIRECT pread\n",
            layer, eid, slice_idx, eff_res, expected_len, (unsigned long long)al_off);
    ssize_t last_n = eff_res;
    for (int attempt = 1; attempt <= 3; attempt++) {
        if (injected && E->inject_short_read_perm) {
            last_n = -EIO;
            continue;
        }
        ssize_t n = pread(fd, buf, (size_t)expected_len, (off_t)al_off);
        last_n = n;
        if (n == (ssize_t)expected_len) {
            E->io_retried_ok++;
            fprintf(stderr, "[IO-RETRY-OK] Recovered L%d e%d s%d on attempt %d (%u bytes)\n",
                    layer, eid, slice_idx, attempt, expected_len);
            return 0;
        }
    }
    E->io_fatal_error = 1;
    fprintf(stderr, "[IO-FATAL] Permanent O_DIRECT read failure L%d e%d s%d after 3 retries (last=%zd errno=%d) -> invalidating slot & aborting\n",
            layer, eid, slice_idx, last_n, errno);
    return -1;
}

static inline void poll_pref_cqes(ds41_engine_t *E, int l, cold_job_t *miss_jobs, int n_miss) {
    if (E->pref_rem <= 0) return;
    uint64_t ud = 0; int32_t res = 0;
    while (ds41_uring_peek_cqe(&E->ring_pref, &ud, &res)) {
        int p = (int)(ud >> 2), s = (int)(ud & 3);
        int b = E->pref_bucket[p][s];
        uint8_t *dst_buf = E->pref_pool[b][p][s];
        int matched_m = -1;
        for (int m = 0; m < n_miss; m++) {
            if (miss_jobs[m].from_pref == p + 1) {
                matched_m = m;
                dst_buf = miss_jobs[m].dst_slot->buf[s];
                break;
            }
        }
        int io_rc = ds41_verify_or_retry_cqe(E, E->pref_fd[p][s], dst_buf,
                                             E->pref_al_len[p][s], E->pref_off[p][s],
                                             res, l, E->pref_eid[p], s);
        ds41_trace_io_complete(&E->trace, E->pref_req_id[p][s], res, now_us());
        E->pref_rem--;
        if (io_rc == 0) {
            E->pref_ready[p] |= (1 << s);
            if (matched_m >= 0) miss_jobs[matched_m].ready_mask = E->pref_ready[p];
        } else if (matched_m >= 0) {
            miss_jobs[matched_m].dst_slot->exp_id = -1;
        }
    }
}

static inline void handle_moe_cqe(ds41_engine_t *E, int l, uint64_t ud, int32_t res,
                                  cold_job_t *miss_jobs, const int32_t miss_req_id[8][3]) {
    int ei = (int)(ud >> 2), ki = (int)(ud & 3);
    const cold_slice_t *s = &miss_jobs[ei].sl[ki];
    int io_rc = ds41_verify_or_retry_cqe(E, s->fd, miss_jobs[ei].dst_slot->buf[ki],
                                         s->al_len, s->al_off, res, l, miss_jobs[ei].eid, ki);
    ds41_trace_io_complete(&E->trace, miss_req_id[ei][ki], res, now_us());
    if (io_rc == 0) {
        miss_jobs[ei].ready_mask |= (1 << ki);
    } else {
        miss_jobs[ei].dst_slot->exp_id = -1;
    }
}

typedef struct {
    int   active;
    int   done;
    float fp[4];
    float fpost[4];
    float fcomb[4][4];
} v14_ffn_mhc_ctx_t;

/* Shared exact layer expert selection helper (used identically by B=1 run_moe_layer & B=2..4 --dyn-k-batch!) */
static void ds41_select_layer_experts(ds41_engine_t *E, int l, const float rscores[DS41_N_EXPERTS],
                                      int top_ids[8], float top_w[8], int *out_k) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    int k_act = E->top_k;
    float l_thresh = E->has_layer_dyn_k ? E->layer_dyn_k[l] : E->decode_dyn_k;
    int force_k = (E->in_decode_phase && E->force_layer_k_val > 0 &&
                   l >= E->force_layer_k_l0 && l <= E->force_layer_k_l1) ? E->force_layer_k_val : 0;
    if (force_k == 0 && E->in_decode_phase && E->has_layer_dyn_k && l_thresh < -0.5f) {
        force_k = (int)(-l_thresh + 0.5f);
        l_thresh = 0.0f;
    }
    int k_sel = (E->in_decode_phase && (l_thresh > 0.0f || force_k > 0 || (E->cold4_relax > 0.0f && k_act == 4))) ? 6 : k_act;
    uint8_t chosen[DS41_N_EXPERTS] = {0};
    float w_sum = 0.0f;
    for (int k = 0; k < k_sel; k++) {
        int best = -1; float bv = -1e30f;
        for (int e = 0; e < DS41_N_EXPERTS; e++) {
            if (chosen[e]) continue;
            float v = rscores[e] + lw->exp_probs_b[e];
            if (v > bv) { bv = v; best = e; }
        }
        if (best < 0) {
            for (int e = 0; e < DS41_N_EXPERTS; e++) if (!chosen[e]) { best = e; break; }
        }
        chosen[best] = 1;
        top_ids[k] = best;
        top_w[k]   = rscores[best];
        w_sum     += rscores[best];
    }
    if (force_k > 0) {
        k_act = force_k;
        int bi = (k_act == 2) ? 0 : (k_act == 3) ? 1 : (k_act == 4) ? 2 : 3;
        if (E->cold4_relax > 0.0f && k_act == 4 && (E->cold4_layer_mask & (1ULL << l))) {
            float tot_pos = (w_sum > 1e-20f) ? w_sum : 1.0f;
            float cum3 = (top_w[0] + top_w[1] + top_w[2]) / tot_pos;
            if (cum3 >= (0.68f - E->cold4_relax)) {
                int in_ram = 0;
                exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
                for (int i = 0; i < E->cache.slots_per_layer; i++) {
                    if (base[i].exp_id == top_ids[3]) { in_ram = 1; break; }
                }
                if (!in_ram) { k_act = 3; bi = 1; E->cold4_dropped_cold++; }
                else { E->cold4_kept_hot++; }
            }
        }
        E->dyn_k_hist[l][bi]++;
        w_sum = 0.0f;
        for (int k = 0; k < k_act; k++) w_sum += top_w[k];
    } else if (E->in_decode_phase && l_thresh > 0.0f) {
        const int cands[4] = { 2, 3, 4, 6 };
        const int k_min = (E->dyn_k_min >= 3) ? 3 : 2;
        float tot_pos = (w_sum > 1e-20f) ? w_sum : 1.0f;
        int picked_bi = 3;
        k_act = 6;
        float cum = 0.0f;
        int ci = 0;
        for (int k = 0; k < 6; k++) {
            cum += top_w[k];
            if (ci < 4 && (k + 1) == cands[ci]) {
                if (cands[ci] >= k_min && cum / tot_pos >= l_thresh) {
                    k_act = cands[ci];
                    picked_bi = ci;
                    break;
                }
                ci++;
            }
        }
        if (E->cold4_relax > 0.0f && k_act == 4 && (E->cold4_layer_mask & (1ULL << l))) {
            float cum3 = (top_w[0] + top_w[1] + top_w[2]) / tot_pos;
            if (cum3 >= l_thresh - E->cold4_relax) {
                int in_ram = 0;
                exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
                for (int i = 0; i < E->cache.slots_per_layer; i++) {
                    if (base[i].exp_id == top_ids[3]) { in_ram = 1; break; }
                }
                if (!in_ram) {
                    k_act = 3;
                    picked_bi = 1;
                    E->cold4_dropped_cold++;
                } else {
                    E->cold4_kept_hot++;
                }
            }
        }
        E->dyn_k_hist[l][picked_bi]++;
        w_sum = 0.0f;
        for (int k = 0; k < k_act; k++) w_sum += top_w[k];
    }
    float inv_w = (k_act > 1) ? (DS41_ROUTE_SCALE / (w_sum + 1e-20f)) : DS41_ROUTE_SCALE;
    for (int k = 0; k < k_act; k++) top_w[k] *= inv_w;
    *out_k = k_act;
}

static void run_moe_layer(ds41_engine_t *E, int l, v14_ffn_mhc_ctx_t *ffn_mhc) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    const double t_moe_l0 = now_us();
    const double l_io_wait_0 = E->ms_io_wait;
    const double l_a55_wait_0 = E->ms_a55_wait;

    /* 1. Exact F32 Router (zero DDR contention with NPU shexp_gu!) */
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
    ds41_select_layer_experts(E, l, rscores, top_ids, top_w, &k_act);
    E->ms_router += (now_us() - tr0) / 1000.0;
    if (E->parity_digest && E->in_decode_phase) {
        int32_t rh[10];
        rh[0] = l; rh[1] = k_act;
        for (int k = 0; k < k_act; k++) rh[2 + k] = top_ids[k];
        E->parity_route_hash = ds41_fnv1a64(rh, (size_t)(2 + k_act) * sizeof(int32_t), E->parity_route_hash);
    }

    exp_cache_lrfu_begin_layer(&E->cache, l, top_ids, k_act);

    /* 2. Ensure async 4xA55 lookahead submit finished (normally already done during Attention -> ~0.0 ms!) */
    if (E->pref_inflight_a55) {
        double tpw = now_us();
        a55_moe_pool_wait(&E->a55_moe);
        E->pref_inflight_a55 = 0;
        E->ms_pref += (now_us() - tpw) / 1000.0;
    }

    /* Partition selected experts into RAM hits, lookahead-prefetch hits, and new cold misses */
    double tio0 = now_us();
    exp_slot_t *hit_slots[8]; float hit_w[8]; int hit_rank[8]; int n_hit = 0;
    cold_job_t miss_jobs[8]; int miss_rank[8]; int n_miss = 0, n_miss_new = 0;
    int pref_claimed[2] = {0, 0};

    /* Drain any already-completed pre-attention lookahead CQEs */
    if (E->pref_rem > 0) {
        poll_pref_cqes(E, l, miss_jobs, 0);
    }

    ds41_route_rec_t *rrec = NULL;
    if (E->trace.enabled && E->trace.in_decode) {
        uint64_t ridx = E->trace.route_cnt++;
        if (ridx < E->trace.route_cap) {
            rrec = &E->trace.routes[ridx];
            memset(rrec, 0, sizeof(*rrec));
            rrec->step     = E->trace.cur_step;
            rrec->pos      = E->trace.cur_pos;
            rrec->layer    = (uint16_t)l;
            rrec->k_act    = (uint16_t)k_act;
            rrec->qtype[0] = (uint8_t)E->gguf.exp_banks[l][0].qtype;
            rrec->qtype[1] = (uint8_t)E->gguf.exp_banks[l][1].qtype;
            rrec->qtype[2] = (uint8_t)E->gguf.exp_banks[l][2].qtype;
        } else {
            E->trace.route_overflow++;
        }
    }

    if (E->force_zero_hit) {
        exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
        for (int i = 0; i < E->cache.slots_per_layer; i++) base[i].exp_id = -1;
    }
    for (int k = 0; k < k_act; k++) {
        if (rrec) {
            rrec->eids[k]    = top_ids[k];
            rrec->weights[k] = top_w[k];
            for (int s = 0; s < 3; s++) {
                const ds41_exp_bank_t *eb = &E->gguf.exp_banks[l][s];
                uint64_t raw_off = eb->base_offset + (uint64_t)top_ids[k] * eb->exp_stride;
                uint64_t al_off  = raw_off & ~(uint64_t)4095u;
                uint32_t lead    = (uint32_t)(raw_off - al_off);
                rrec->al_len[k][s] = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
            }
        }
        E->cache.total_lookups++;
        exp_slot_t *sl = exp_cache_find(&E->cache, l, top_ids[k]);
        if (sl) {
            E->cache.total_hits++;
            if (rrec) rrec->is_hit[k] = 1u;
            hit_slots[n_hit] = sl;
            hit_w[n_hit]     = top_w[k];
            hit_rank[n_hit]  = k;
            n_hit++;
        } else {
            exp_slot_t *vic = exp_cache_pick_victim(&E->cache, l, top_ids, k_act);
            vic->exp_id   = -2; /* reserved / in-flight: never picked by another miss! */
            vic->hits     = 1;
            vic->last_use = ++E->cache.tick;
            miss_rank[n_miss] = k;
            cold_job_t *mj = &miss_jobs[n_miss++];
            memset(mj, 0, sizeof(*mj));
            mj->eid      = top_ids[k];
            mj->weight   = top_w[k];
            mj->dst_slot = vic;

            /* Check if this miss was already prefetched during Attention (zero-copy pointer swap!) */
            int ph = -1;
            for (int p = 0; p < E->pref_active; p++) {
                if (!pref_claimed[p] && E->pref_eid[p] == top_ids[k]) { ph = p; break; }
            }
            if (ph >= 0) {
                pref_claimed[ph] = 1;
                mj->from_pref  = ph + 1;
                mj->ready_mask = E->pref_ready[ph];
                if (rrec) rrec->from_pref[k] = 1u;
                E->pref_hits++;
                E->la_l_hit[l]++;
                for (int s = 0; s < 3; s++) {
                    ds41_trace_io_mark_used(&E->trace, E->pref_req_id[ph][s]);
                    int b = E->pref_bucket[ph][s];
                    uint8_t *tmp = vic->buf[s];
                    vic->buf[s] = E->pref_pool[b][ph][s];
                    E->pref_pool[b][ph][s] = tmp;
                    vic->lead[s] = E->pref_lead[ph][s];
                    E->cache.total_ssd_bytes += E->pref_al_len[ph][s];
                    E->layer_ssd_bytes[l]    += E->pref_al_len[ph][s];
                }
            } else {
                n_miss_new++;
                for (int s = 0; s < 3; s++) {
                    const ds41_exp_bank_t *eb = &E->gguf.exp_banks[l][s];
                    uint64_t raw_off = eb->base_offset + (uint64_t)top_ids[k] * eb->exp_stride;
                    uint64_t al_off  = raw_off & ~(uint64_t)4095u;
                    uint32_t lead    = (uint32_t)(raw_off - al_off);
                    uint32_t al_len  = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
                    mj->sl[s] = (cold_slice_t){ E->gguf.fds_direct[eb->shard_idx], al_off, al_len, lead, (int)eb->qtype };
                    vic->lead[s] = lead;
                    E->cache.total_ssd_bytes += al_len;
                    E->layer_ssd_bytes[l]    += al_len;
                }
            }
        }
    }

    const int use_ur = E->use_uring_moe;
    /* Prepare SQEs for new unpredicted misses (submission overlapped with hit[0] on CPUs 0..2!) */
    int uring_rem = 0;
    int32_t miss_req_id[8][3];
    for (int ei = 0; ei < 8; ei++) miss_req_id[ei][0] = miss_req_id[ei][1] = miss_req_id[ei][2] = -1;
    if (n_miss_new > 0 && use_ur) {
        double tsub_tr = E->trace.enabled ? now_us() : 0.0;
        for (int ei = 0; ei < n_miss; ei++) {
            if (miss_jobs[ei].from_pref) continue;
            for (int ki = 0; ki < 3; ki++) {
                const cold_slice_t *s = &miss_jobs[ei].sl[ki];
                if (E->trace.enabled)
                    miss_req_id[ei][ki] = ds41_trace_io_submit(&E->trace, l, miss_jobs[ei].eid, ki, 0, s->al_len, tsub_tr);
                uint64_t tag = (uint64_t)((ei << 2) | ki);
                ds41_uring_prep_read(&E->ring_moe, s->fd, miss_jobs[ei].dst_slot->buf[ki], s->al_len, s->al_off, tag);
                uring_rem++;
            }
        }
    }
    E->ms_io_sub += (now_us() - tio0) / 1000.0;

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
    const size_t sz_g = ds41_type_row_bytes(qt_g, DS41_H) * DS41_MOE_INTER;
    const size_t sz_u = ds41_type_row_bytes(qt_u, DS41_H) * DS41_MOE_INTER;
    const size_t sz_d = ds41_type_row_bytes(qt_d, DS41_MOE_INTER) * DS41_H;

    double tq0 = now_us();
    quantize_q8_k_fast(E->x_norm, E->xq_h, DS41_H);
    E->ms_q8x += (now_us() - tq0) / 1000.0;

    /* 3. Assign RAM-hit experts across 3 heterogeneous engines: 4xA55 (1..2 queued), Hexagon v75, and 4xA78C! */
    exp_slot_t *a55_q[2] = { NULL, NULL };
    float a55_qw[2] = { 0.0f, 0.0f };
    int a55_qrank[2] = { -1, -1 };
    int n_a55_q = 0, a55_cur = 0;
    exp_slot_t *npu_sl = NULL;
    float npu_w = 0.0f;
    int npu_rank = -1;
    int a55_qt_bkt = qtype_to_bucket((uint32_t)qt_g);
    if (a55_qt_bkt < 0) a55_qt_bkt = 1;
    int a55_nm_bkt = (n_miss_new < 4) ? n_miss_new : 4;
    int allow_a55 = 0;
    if (E->use_a55_moe && k_act >= E->a55_min_k && n_hit >= 2) {
        if (k_act >= 5) allow_a55 = 1;
        else if (E->a55_smart == 0) allow_a55 = (n_miss_new >= 1);
        else if (E->a55_smart == 1) allow_a55 = (n_miss_new >= 2) || (n_miss_new == 1 && qt_g == DS41_TYPE_IQ1_M);
        else if (E->a55_smart == 2) allow_a55 = (n_miss_new >= 2);
        else allow_a55 = 0;
    }
    if (allow_a55) {
        int want_a55 = E->a55_max_exp;
        if (want_a55 > 2) want_a55 = 2;
        if (want_a55 > n_hit - 1) want_a55 = n_hit - 1;
        for (int a = 0; a < want_a55; a++) {
            n_hit--;
            a55_q[n_a55_q]     = hit_slots[n_hit];
            a55_qw[n_a55_q]    = hit_w[n_hit];
            a55_qrank[n_a55_q] = hit_rank[n_hit];
            n_a55_q++;
        }
    }
    if (E->use_npu_moe && E->npu.exp_va && n_hit >= 2 && k_act >= 5) {
        n_hit--;
        npu_sl   = hit_slots[n_hit];
        npu_w    = hit_w[n_hit];
        npu_rank = hit_rank[n_hit];
    }

    npu_moe_fsm_t nf;
    memset(&nf, 0, sizeof(nf));
    nf.l  = l;
    nf.lw = lw;
    nf.qt_g = qt_g; nf.qt_u = qt_u; nf.qt_d = qt_d;
    nf.off_g = 0u;
    nf.off_u = (uint32_t)((sz_g + 4095u) & ~(size_t)4095u);
    nf.off_d = (uint32_t)((nf.off_u + sz_u + 4095u) & ~(size_t)4095u);
    if (E->deterministic_merge) nf.shexp_dst = E->shexp_out;
    if (npu_sl) {
        nf.has_npu_exp = 1;
        nf.npu_w = npu_w;
        if (E->deterministic_merge) nf.npu_dst = E->det_exp_d + (size_t)npu_rank * DS41_H;
    }

    /* V13 Priority 2B: A55 Partial gate/up block work-stealing on last RAM-hit expert when full A55 is idle! */
    exp_slot_t *part_sl = NULL;
    float part_w = 0.0f;
    int part_rank = -1, part_cap = 0, part_active = 0;
    int part_bkt = (n_miss_new == 0) ? 0 : ((n_miss_new == 1) ? 1 : 2);
    if (E->use_a55_moe && E->a55_part_gu > 0 && n_a55_q == 0 && !npu_sl && n_hit >= 2) {
        int allow_part = (E->a55_part_gu_mode == 1) ? (n_miss_new == 0)
                       : (E->a55_part_gu_mode == 2) ? (n_miss_new <= 1) : 1;
        if (allow_part) {
            n_hit--;
            part_sl   = hit_slots[n_hit];
            part_w    = hit_w[n_hit];
            part_rank = hit_rank[n_hit];
            part_cap  = E->a55_part_gu;
            if (part_cap > 9) part_cap = 9;
            part_active = 1;
        }
    }

    /* Launch Engine 2 (4xA55): parallel copy of npu_sl (if any) + compute of a55_q[0] OR partial gate/up! */
    int a55_inflight = 0;
    if (part_active) {
        a55_moe_job_t aj;
        memset(&aj, 0, sizeof(aj));
        aj.is_part_gu = 1;
        aj.part_cap   = part_cap;
        aj.qt_g = qt_g; aj.qt_u = qt_u;
        aj.wg = part_sl->buf[0] + part_sl->lead[0];
        aj.wu = part_sl->buf[1] + part_sl->lead[1];
        aj.xq_h = E->xq_h;
        aj.g_buf = E->a55_g; aj.u_buf = E->a55_u;
        aj.xq_mid = E->a55_xq_mid;
        a55_moe_pool_launch(&E->a55_moe, &aj);
    } else if (n_a55_q > 0 || npu_sl) {
        a55_moe_job_t aj;
        memset(&aj, 0, sizeof(aj));
        if (npu_sl) {
            aj.has_copy  = 1;
            aj.cp_src[0] = npu_sl->buf[0] + npu_sl->lead[0];
            aj.cp_src[1] = npu_sl->buf[1] + npu_sl->lead[1];
            aj.cp_src[2] = npu_sl->buf[2] + npu_sl->lead[2];
            aj.cp_dst[0] = E->npu.exp_buf + nf.off_g;
            aj.cp_dst[1] = E->npu.exp_buf + nf.off_u;
            aj.cp_dst[2] = E->npu.exp_buf + nf.off_d;
            aj.cp_sz[0]  = sz_g;
            aj.cp_sz[1]  = sz_u;
            aj.cp_sz[2]  = sz_d;
        }
        if (n_a55_q > 0) {
            aj.has_exp = 1;
            aj.qt_g = qt_g; aj.qt_u = qt_u; aj.qt_d = qt_d;
            aj.wg = a55_q[0]->buf[0] + a55_q[0]->lead[0];
            aj.wu = a55_q[0]->buf[1] + a55_q[0]->lead[1];
            aj.wd = a55_q[0]->buf[2] + a55_q[0]->lead[2];
            aj.xq_h = E->xq_h;
            aj.g_buf = E->a55_g; aj.u_buf = E->a55_u; aj.d_buf = E->a55_d;
            aj.xq_mid = E->a55_xq_mid;
        }
        a55_moe_pool_launch(&E->a55_moe, &aj);
        a55_inflight = 1;
    }

#define POLL_A55_SINGLE() do { \
    if (a55_inflight && __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) >= 4) { \
        if (a55_cur < n_a55_q) { \
            double _tm = now_us(); \
            if (E->deterministic_merge) \
                memcpy(E->det_exp_d + (size_t)a55_qrank[a55_cur] * DS41_H, E->a55_d, DS41_H * sizeof(float)); \
            else \
                vec_axpy_f32(E->moe_out, E->a55_d, a55_qw[a55_cur], DS41_H); \
            E->ms_merge += (now_us() - _tm) / 1000.0; \
            E->a55_exps++; \
            E->a55_cnt_bkt[a55_qt_bkt][a55_nm_bkt]++; \
            a55_cur++; \
        } \
        a55_inflight = 0; \
        if (a55_cur < n_a55_q) { \
            a55_moe_job_t _aj; memset(&_aj, 0, sizeof(_aj)); \
            _aj.has_exp = 1; _aj.qt_g = qt_g; _aj.qt_u = qt_u; _aj.qt_d = qt_d; \
            _aj.wg = a55_q[a55_cur]->buf[0] + a55_q[a55_cur]->lead[0]; \
            _aj.wu = a55_q[a55_cur]->buf[1] + a55_q[a55_cur]->lead[1]; \
            _aj.wd = a55_q[a55_cur]->buf[2] + a55_q[a55_cur]->lead[2]; \
            _aj.xq_h = E->xq_h; \
            _aj.g_buf = E->a55_g; _aj.u_buf = E->a55_u; _aj.d_buf = E->a55_d; \
            _aj.xq_mid = E->a55_xq_mid; \
            a55_moe_pool_launch(&E->a55_moe, &_aj); \
            a55_inflight = 1; \
        } \
    } \
} while (0)

    int io_submitted = 0;
    /* Launch Engine 3 (Hexagon v75): async shexp_gu -> shexp_dn -> IQ_GEMV! */
    if (lw->on_npu && lw->va_shexp_gu && lw->va_shexp_dn) {
        double td0 = now_us();
        memset(E->moe_out, 0, DS41_H * sizeof(float));
        npu_submit_q4_t32(&E->npu, lw->va_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm);
        nf.state = NPU_ST_SHEXP_GU;
        double _d = (now_us() - td0) / 1000.0;
        E->ms_dense += _d; E->ms_dense_npu += _d;
    } else {
        double td0 = now_us();
        /* V14-B2: On CPU-only layers (L37-39) hide io_uring_submit (~1 ms kernel cost) on CPU 3
         * during shared GU (CPUs 0..2), so NVMe reads start ~2.1 ms earlier AND hit[0] runs on all 4 cores! */
        if (E->v14_early_io && E->in_decode_phase && !E->lookahead &&
            !lw->on_npu && use_ur && n_miss_new > 0) {
            quant_x_t32_cpu(E->x_norm, DS41_H, E->xg_cpu);
            cpu_job_t shared_gu = { CJOB_Q4T32, 0, lw->cpu_shexp_gu,
                E->xg_cpu, E->shexp_gu, DS41_MOE_INTER * 2, DS41_H };
            a78_pool_launch_async(&E->pool, &shared_gu);
            ds41_uring_submit(&E->ring_moe, 0u);
            io_submitted = 1;
            a78_pool_join(&E->pool);
        } else {
            proj_q4_t32(E, 0, 0, lw->cpu_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm, E->shexp_gu);
        }
        for (int i = 0; i < DS41_MOE_INTER; i++)
            E->shexp_h[i] = silu_limit10(E->shexp_gu[i], E->shexp_gu[DS41_MOE_INTER + i]);
        proj_q4_t32(E, 0, 0, lw->cpu_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h, E->shexp_out);
        if (!E->deterministic_merge) memcpy(E->moe_out, E->shexp_out, DS41_H * sizeof(float));
        double _d = (now_us() - td0) / 1000.0;
        E->ms_dense += _d; E->ms_dense_cpu += _d;
        if (npu_sl) nf.state = NPU_ST_WAIT_COPY;
    }

    /* 4. Engine 1 (4xA78C) RAM-hit experts, overlapping io_uring_submit on CPU 3 with hit[0] on CPUs 0..2! */
    if (n_hit > 0) {
        double th0 = now_us();
        for (int h = 0; h < n_hit; h++) {
            exp_slot_t *sl = hit_slots[h];
            iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            if (h == 0 && n_miss_new > 0 && !io_submitted) {
                a78_pool_launch_async(&E->pool, &jgu);
                if (use_ur) ds41_uring_submit(&E->ring_moe, 0u);
                else a55_io_pool_submit(&E->io_pool, miss_jobs, n_miss);
                io_submitted = 1;
                npu_moe_advance(E, &nf, 0); /* kick shexp_dn immediately at t~0.5 ms while CPUs 0..2 finish hit[0]! */
                a78_pool_join(&E->pool);
            } else {
                a78_pool_run(&E->pool, &jgu);
            }
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
            if (E->deterministic_merge) {
                cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->det_exp_d + (size_t)hit_rank[h] * DS41_H, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
            } else if (E->fast_iq_kernel) {
                iq_down_axpy_job_t dj = { qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->moe_out, hit_w[h], DS41_H, DS41_MOE_INTER };
                cpu_job_t jd = { CJOB_IQ_DOWN_AXPY, 0, &dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
            } else {
                cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
                vec_axpy_f32(E->moe_out, E->exp_d, hit_w[h], DS41_H);
            }
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
        }
        E->ms_moe_hit += (now_us() - th0) / 1000.0;
    }

#define FINISH_PART_GU() do { \
    if (part_active) { \
        double _tp0 = now_us(); \
        const size_t _rbg = ds41_type_row_bytes(qt_g, DS41_H); \
        const size_t _rbu = ds41_type_row_bytes(qt_u, DS41_H); \
        const uint8_t *_pwg = part_sl->buf[0] + part_sl->lead[0]; \
        const uint8_t *_pwu = part_sl->buf[1] + part_sl->lead[1]; \
        /* 1. Compute guaranteed blocks [part_cap..9) FIRST so A55 gets maximum overlap time! */ \
        if (part_cap < 9) { \
            int _r0 = part_cap * DS41_QK_K; \
            iq_gu_job_t _pgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu, \
                                 E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + part_cap, {0} }; \
            cpu_job_t _jpgu = { CJOB_IQ_GU_SILU, 0, &_pgu, NULL, NULL, (9 - part_cap) * DS41_QK_K, DS41_H }; \
            a78_pool_run(&E->pool, &_jpgu); \
            npu_moe_advance(E, &nf, 0); \
        } \
        /* 2. Work-steal any unclaimed blocks [0..part_cap) backwards so A78C never waits on unstarted A55 blocks! */ \
        int _steal_from = part_cap; \
        for (int _b = part_cap - 1; _b >= 0; _b--) { \
            int _exp0 = 0; \
            if (__atomic_compare_exchange_n(&E->a55_moe.part_blk_st[_b], &_exp0, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) { \
                _steal_from = _b; \
            } else { \
                break; \
            } \
        } \
        if (_steal_from < part_cap) { \
            int _r0 = _steal_from * DS41_QK_K; \
            iq_gu_job_t _sgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu, \
                                 E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + _steal_from, {0} }; \
            cpu_job_t _jsgu = { CJOB_IQ_GU_SILU, 0, &_sgu, NULL, NULL, (part_cap - _steal_from) * DS41_QK_K, DS41_H }; \
            a78_pool_run(&E->pool, &_jsgu); \
            npu_moe_advance(E, &nf, 0); \
        } \
        /* 3. If A55 is still finishing its in-progress block, fill the wait window with deferred FFN mHC! */ \
        double _ffn_in_part_ms = 0.0; \
        if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done && \
            __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) < 4) { \
            double _tf0 = now_us(); \
            compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base, \
                             ffn_mhc->fp, ffn_mhc->fpost, ffn_mhc->fcomb); \
            ffn_mhc->done = 1; \
            _ffn_in_part_ms = (now_us() - _tf0) / 1000.0; \
            E->ms_mhc += _ffn_in_part_ms; \
            E->v14_ffn_mhc_hidden_part++; \
        } \
        double _tpw0 = now_us(); \
        a55_moe_pool_wait(&E->a55_moe); \
        double _tpw1 = now_us(); \
        double _wms = (_tpw1 - _tpw0) / 1000.0; \
        E->ms_a55_wait += _wms; \
        E->ms_het_wait += _wms; \
        E->ms_part_gu_wait[part_bkt] += _wms; \
        E->part_gu_layers[part_bkt]++; \
        E->part_gu_a55_blks[part_bkt] += (uint64_t)_steal_from; \
        E->part_gu_stole_blks[part_bkt] += (uint64_t)(part_cap - _steal_from); \
        if (E->deterministic_merge) { \
            cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, \
                              E->det_exp_d + (size_t)part_rank * DS41_H, DS41_H, DS41_MOE_INTER }; \
            a78_pool_run(&E->pool, &_jd); \
        } else if (E->fast_iq_kernel) { \
            iq_down_axpy_job_t _dj = { qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->moe_out, part_w, DS41_H, DS41_MOE_INTER }; \
            cpu_job_t _jd = { CJOB_IQ_DOWN_AXPY, 0, &_dj, NULL, NULL, DS41_H, DS41_MOE_INTER }; \
            a78_pool_run(&E->pool, &_jd); \
        } else { \
            cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER }; \
            a78_pool_run(&E->pool, &_jd); \
            vec_axpy_f32(E->moe_out, E->exp_d, part_w, DS41_H); \
        } \
        npu_moe_advance(E, &nf, 0); \
        E->ms_moe_hit += ((now_us() - _tp0) / 1000.0) - _wms - _ffn_in_part_ms; \
        part_active = 0; \
    } \
} while (0)

#define RUN_DEFERRED_FFN_MHC(WHERE_TAG) do { \
    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) { \
        double _tmf0 = now_us(); \
        compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base, \
                         ffn_mhc->fp, ffn_mhc->fpost, ffn_mhc->fcomb); \
        ffn_mhc->done = 1; \
        E->ms_mhc += (now_us() - _tmf0) / 1000.0; \
        if ((WHERE_TAG) == 0) E->v14_ffn_mhc_hidden_io++; \
        else E->v14_ffn_mhc_hidden_part++; \
    } \
} while (0)

    const int v14_k_bkt = (k_act <= 3) ? 0 : ((k_act == 4) ? 1 : 2);
    const int v14_m_bkt = (n_miss <= 1) ? 0 : 1;
    const int v14_q_bkt = a55_qt_bkt; /* 0=IQ1_M, 1=IQ2_XXS, 2=IQ2_XS */
    int v14_rm_recorded = 0;
#define RECORD_FIRST_RM() do { \
    if (!v14_rm_recorded && E->in_decode_phase && n_miss > 0) { \
        int _best_cls = 0; \
        for (int _m = 0; _m < n_miss; _m++) { \
            int _rm = __atomic_load_n(&miss_jobs[_m].ready_mask, __ATOMIC_ACQUIRE); \
            int _cls = (_rm == 7) ? 3 : (((_rm & 3) == 3) ? 2 : ((_rm & 1) ? 1 : 0)); \
            if (_cls > _best_cls) _best_cls = _cls; \
        } \
        E->v14_rm_check_cnt[v14_k_bkt][v14_m_bkt][v14_q_bkt][_best_cls]++; \
        E->v14_layer_rm_checks[l]++; \
        if (_best_cls == 1) E->v14_layer_rm_gate_only[l]++; \
        v14_rm_recorded = 1; \
    } \
} while (0)

    /* Ensure cold reads are submitted before any CQE check / interleaved loop */
    if (n_miss_new > 0 && !io_submitted) {
        double ts0 = now_us();
        if (use_ur) ds41_uring_submit(&E->ring_moe, 0u);
        else a55_io_pool_submit(&E->io_pool, miss_jobs, n_miss);
        io_submitted = 1;
        E->ms_io_sub += (now_us() - ts0) / 1000.0;
    }

    const int use_v14_interleave = (E->v14_interleave > 0 && E->in_decode_phase && part_active && n_miss > 0);
    if (part_active && !use_v14_interleave) {
        int defer_part = 0;
        if (n_miss > 0) {
            /* Peek CQEs first: if a cold miss already has gate+up ready, run cold miss first so A55 finishes 100% overlap! */
            if (use_ur && uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                    handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id);
                    uring_rem--;
                }
            }
            RECORD_FIRST_RM();
            for (int m = 0; m < n_miss; m++) {
                if ((__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 3) == 3) { defer_part = 1; break; }
            }
        }
        if (!defer_part) FINISH_PART_GU();
    }
    npu_moe_advance(E, &nf, 0);

    /* 5. Out-of-order piece-wise compute of cold experts (V14 cold-hot interleave, V12 cold_pipe, or legacy) */
    if (use_v14_interleave) {
        /* V14-C: Unified Cold-Hot Interleaved Scheduler (disjoint cold_g/u/xq vs a55_g/u/xq_mid scratch).
         *   mode 1: cold gate-first; on pick<0 idle gap runs deferred FFN mHC or monolithic FINISH_PART_GU()
         *   mode 2: cold gate-first; on pick<0 idle gap steals 1 block (~95 us) at a time from part_sl tail,
         *           re-polling CQEs between every block, then runs part_sl down, before blocking on NVMe! */
        const size_t _rbg = ds41_type_row_bytes(qt_g, DS41_H);
        const size_t _rbu = ds41_type_row_bytes(qt_u, DS41_H);
        const uint8_t *_pwg = part_sl->buf[0] + part_sl->lead[0];
        const uint8_t *_pwu = part_sl->buf[1] + part_sl->lead[1];
        int part_tail = part_cap;
        int part_hi_done = (part_cap >= 9);
        int part_gu_done = 0;

        int stage[8] = {0}; /* 0=none, 1=gate_done, 2=gu_silu_done, 3=down_done */
        int completed_m = 0;

        while ((completed_m < n_miss || part_active) && !E->io_fatal_error) {
            poll_pref_cqes(E, l, miss_jobs, n_miss);
            if (use_ur && uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                    handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id);
                    uring_rem--;
                }
            }
            RECORD_FIRST_RM();
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
            if (E->io_fatal_error) break;

            int pick = -1, action = 0; /* 1=down, 2=fused_gu, 3=u_silu, 4=gate */
            if (completed_m < n_miss) {
                for (int m = 0; m < n_miss; m++) {
                    if (stage[m] == 2 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 4)) {
                        pick = m; action = 1; break;
                    }
                }
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 0 && ((__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 3) == 3)) {
                            pick = m; action = 2; break;
                        }
                    }
                }
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 1 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 2)) {
                            pick = m; action = 3; break;
                        }
                    }
                }
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 0 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 1)) {
                            pick = m; action = 4; break;
                        }
                    }
                }
            }

            if (pick >= 0) {
                double tc0 = now_us();
                cold_job_t *mj = &miss_jobs[pick];
                exp_slot_t *sl = mj->dst_slot;
                float *cg = E->cold_g + (size_t)pick * DS41_MOE_INTER;
                float *cu = E->cold_u + (size_t)pick * DS41_MOE_INTER;
                ds41_block_q8_k_t *cxq = E->cold_xq + (size_t)pick * (DS41_MOE_INTER / DS41_QK_K);
                if (action == 4) {
                    cpu_job_t jg = { CJOB_IQ, qt_g, sl->buf[0] + sl->lead[0], E->xq_h, cg, DS41_MOE_INTER, DS41_H };
                    a78_pool_run(&E->pool, &jg);
                    stage[pick] = 1;
                } else if (action == 3) {
                    iq_gu_job_t uj = { qt_g, qt_u, E->fast_iq_kernel, NULL, sl->buf[1] + sl->lead[1], E->xq_h, cg, cu, cxq, {0} };
                    cpu_job_t ju = { CJOB_IQ_U_SILU, 0, &uj, NULL, NULL, DS41_MOE_INTER, DS41_H };
                    a78_pool_run(&E->pool, &ju);
                    stage[pick] = 2;
                } else if (action == 2) {
                    iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, cg, cu, cxq, {0} };
                    cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
                    a78_pool_run(&E->pool, &jgu);
                    stage[pick] = 2;
                } else if (action == 1) {
                    if (E->deterministic_merge) {
                        cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], cxq, E->det_exp_d + (size_t)miss_rank[pick] * DS41_H, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &jd);
                    } else if (E->fast_iq_kernel) {
                        iq_down_axpy_job_t dj = { qt_d, sl->buf[2] + sl->lead[2], cxq, E->moe_out, mj->weight, DS41_H, DS41_MOE_INTER };
                        cpu_job_t jd = { CJOB_IQ_DOWN_AXPY, 0, &dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &jd);
                    } else {
                        cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], cxq, E->exp_d, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &jd);
                        vec_axpy_f32(E->moe_out, E->exp_d, mj->weight, DS41_H);
                    }
                    sl->exp_id = mj->eid;
                    stage[pick] = 3;
                    completed_m++;
                }
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                E->ms_miss_comp += (now_us() - tc0) / 1000.0;
                continue;
            }

            /* No cold slice ready right now! Fill idle gap with deferred FFN mHC first, then PartGU work! */
            if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) {
                RUN_DEFERRED_FFN_MHC(0);
                continue;
            }

            if (part_active) {
                if (E->v14_interleave == 1 || completed_m >= n_miss) {
                    /* Monolithic finish of remaining part_sl blocks + down */
                    double _tp0 = now_us();
                    if (!part_hi_done && part_cap < 9) {
                        int _r0 = part_cap * DS41_QK_K;
                        iq_gu_job_t _pgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu,
                                             E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + part_cap, {0} };
                        cpu_job_t _jpgu = { CJOB_IQ_GU_SILU, 0, &_pgu, NULL, NULL, (9 - part_cap) * DS41_QK_K, DS41_H };
                        a78_pool_run(&E->pool, &_jpgu);
                        npu_moe_advance(E, &nf, 0);
                        part_hi_done = 1;
                    }
                    if (!part_gu_done) {
                        int _steal_from = part_tail;
                        for (int _b = part_tail - 1; _b >= 0; _b--) {
                            int _exp0 = 0;
                            if (__atomic_compare_exchange_n(&E->a55_moe.part_blk_st[_b], &_exp0, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                                _steal_from = _b;
                            } else break;
                        }
                        if (_steal_from < part_tail) {
                            int _r0 = _steal_from * DS41_QK_K;
                            iq_gu_job_t _sgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu,
                                                 E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + _steal_from, {0} };
                            cpu_job_t _jsgu = { CJOB_IQ_GU_SILU, 0, &_sgu, NULL, NULL, (part_tail - _steal_from) * DS41_QK_K, DS41_H };
                            a78_pool_run(&E->pool, &_jsgu);
                            npu_moe_advance(E, &nf, 0);
                            part_tail = _steal_from;
                        }
                        part_gu_done = 1;
                    }
                    double _ffn_il_ms = 0.0;
                    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done &&
                        __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) < 4) {
                        double _tf0 = now_us();
                        compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base,
                                         ffn_mhc->fp, ffn_mhc->fpost, ffn_mhc->fcomb);
                        ffn_mhc->done = 1;
                        _ffn_il_ms = (now_us() - _tf0) / 1000.0;
                        E->ms_mhc += _ffn_il_ms;
                        E->v14_ffn_mhc_hidden_part++;
                    }
                    double _tpw0 = now_us();
                    a55_moe_pool_wait(&E->a55_moe);
                    double _wms = (now_us() - _tpw0) / 1000.0;
                    E->ms_a55_wait += _wms;
                    E->ms_het_wait += _wms;
                    E->ms_part_gu_wait[part_bkt] += _wms;
                    E->part_gu_layers[part_bkt]++;
                    E->part_gu_a55_blks[part_bkt] += (uint64_t)part_tail;
                    E->part_gu_stole_blks[part_bkt] += (uint64_t)(part_cap - part_tail);
                    if (E->deterministic_merge) {
                        cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid,
                                          E->det_exp_d + (size_t)part_rank * DS41_H, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                    } else if (E->fast_iq_kernel) {
                        iq_down_axpy_job_t _dj = { qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->moe_out, part_w, DS41_H, DS41_MOE_INTER };
                        cpu_job_t _jd = { CJOB_IQ_DOWN_AXPY, 0, &_dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                    } else {
                        cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                        vec_axpy_f32(E->moe_out, E->exp_d, part_w, DS41_H);
                    }
                    npu_moe_advance(E, &nf, 0);
                    E->ms_moe_hit += ((now_us() - _tp0) / 1000.0) - _wms - _ffn_il_ms;
                    part_active = 0;
                    continue;
                } else {
                    /* Mode 2: Incremental 1-block-at-a-time back-steal (~95 us) so CQEs are checked between every block! */
                    double _tp0 = now_us();
                    if (!part_hi_done && part_cap < 9) {
                        int _r0 = part_cap * DS41_QK_K;
                        iq_gu_job_t _pgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu,
                                             E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + part_cap, {0} };
                        cpu_job_t _jpgu = { CJOB_IQ_GU_SILU, 0, &_pgu, NULL, NULL, (9 - part_cap) * DS41_QK_K, DS41_H };
                        a78_pool_run(&E->pool, &_jpgu);
                        npu_moe_advance(E, &nf, 0);
                        part_hi_done = 1;
                        E->ms_moe_hit += (now_us() - _tp0) / 1000.0;
                        continue;
                    }
                    if (!part_gu_done) {
                        if (part_tail > 0) {
                            int _b = part_tail - 1;
                            int _exp0 = 0;
                            if (__atomic_compare_exchange_n(&E->a55_moe.part_blk_st[_b], &_exp0, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                                part_tail = _b;
                                int _r0 = _b * DS41_QK_K;
                                iq_gu_job_t _sgu = { qt_g, qt_u, E->fast_iq_kernel, _pwg + (size_t)_r0 * _rbg, _pwu + (size_t)_r0 * _rbu,
                                                     E->xq_h, E->a55_g + _r0, E->a55_u + _r0, E->a55_xq_mid + _b, {0} };
                                cpu_job_t _jsgu = { CJOB_IQ_GU_SILU, 0, &_sgu, NULL, NULL, DS41_QK_K, DS41_H };
                                a78_pool_run(&E->pool, &_jsgu);
                                npu_moe_advance(E, &nf, 0);
                                E->ms_moe_hit += (now_us() - _tp0) / 1000.0;
                                continue;
                            }
                        }
                        part_gu_done = 1;
                    }
                    /* All 9 blocks claimed/finished: join A55 in-progress block and run part_sl down! */
                    double _ffn_il_ms = 0.0;
                    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done &&
                        __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) < 4) {
                        double _tf0 = now_us();
                        compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base,
                                         ffn_mhc->fp, ffn_mhc->fpost, ffn_mhc->fcomb);
                        ffn_mhc->done = 1;
                        _ffn_il_ms = (now_us() - _tf0) / 1000.0;
                        E->ms_mhc += _ffn_il_ms;
                        E->v14_ffn_mhc_hidden_part++;
                    }
                    double _tpw0 = now_us();
                    a55_moe_pool_wait(&E->a55_moe);
                    double _wms = (now_us() - _tpw0) / 1000.0;
                    E->ms_a55_wait += _wms;
                    E->ms_het_wait += _wms;
                    E->ms_part_gu_wait[part_bkt] += _wms;
                    E->part_gu_layers[part_bkt]++;
                    E->part_gu_a55_blks[part_bkt] += (uint64_t)part_tail;
                    E->part_gu_stole_blks[part_bkt] += (uint64_t)(part_cap - part_tail);
                    if (E->deterministic_merge) {
                        cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid,
                                          E->det_exp_d + (size_t)part_rank * DS41_H, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                    } else if (E->fast_iq_kernel) {
                        iq_down_axpy_job_t _dj = { qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->moe_out, part_w, DS41_H, DS41_MOE_INTER };
                        cpu_job_t _jd = { CJOB_IQ_DOWN_AXPY, 0, &_dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                    } else {
                        cpu_job_t _jd = { CJOB_IQ, qt_d, part_sl->buf[2] + part_sl->lead[2], E->a55_xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
                        a78_pool_run(&E->pool, &_jd);
                        vec_axpy_f32(E->moe_out, E->exp_d, part_w, DS41_H);
                    }
                    npu_moe_advance(E, &nf, 0);
                    E->ms_moe_hit += ((now_us() - _tp0) / 1000.0) - _wms - _ffn_il_ms;
                    part_active = 0;
                    continue;
                }
            }

            /* Both part_active and deferred FFN mHC are done; genuinely wait for NVMe CQE! */
            if (completed_m < n_miss) {
                int wkind = 0; /* 0=first_slice, 1=up, 2=down */
                for (int m = 0; m < n_miss; m++) {
                    if (stage[m] == 2) { wkind = 2; break; }
                    if (stage[m] == 1 && wkind < 1) wkind = 1;
                }
                double tw0 = now_us();
                int need_pref = 0, need_moe = 0;
                for (int m = 0; m < n_miss; m++) {
                    if (stage[m] == 3) continue;
                    if (miss_jobs[m].from_pref) need_pref = 1;
                    else need_moe = 1;
                }
                if (need_pref && E->pref_rem > 0 && !need_moe) ds41_uring_submit(&E->ring_pref, 1u);
                else if (use_ur && need_moe && uring_rem > 0 && !need_pref) ds41_uring_submit(&E->ring_moe, 1u);
                else __asm__ volatile("yield" ::: "memory");
                double wms = (now_us() - tw0) / 1000.0;
                E->ms_io_wait += wms;
                if (wkind == 0) { E->v14_wait_first[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_first[l] += wms; }
                else if (wkind == 1) { E->v14_wait_up[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_up[l] += wms; }
                else { E->v14_wait_down[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_down[l] += wms; }
            }
        }
        /* Safety on fatal I/O error: never leave A55 workers running after abort! */
        if (E->io_fatal_error && part_active) {
            a55_moe_pool_wait(&E->a55_moe);
            part_active = 0;
        }
    } else if (E->cold_pipe && n_miss > 0) {
        int stage[8] = {0}; /* 0=none, 1=gate_done, 2=gu_silu_done, 3=down_done */
        int completed_m = 0;
        while (completed_m < n_miss && !E->io_fatal_error) {
            double tw0 = now_us();
            double mhc_sub = 0.0;
            int pick = -1, action = 0; /* 1=down, 2=fused_gu, 3=u_silu, 4=gate */
            while (pick < 0 && !E->io_fatal_error) {
                poll_pref_cqes(E, l, miss_jobs, n_miss);
                if (use_ur && uring_rem > 0) {
                    uint64_t ud = 0; int32_t res = 0;
                    while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                        handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id);
                        uring_rem--;
                    }
                }
                RECORD_FIRST_RM();
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                if (E->io_fatal_error) break;

                /* Priority 1: ready down (stage==2 && rm&4) */
                for (int m = 0; m < n_miss; m++) {
                    if (stage[m] == 2 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 4)) {
                        pick = m; action = 1; break;
                    }
                }
                /* Priority 2: ready fused gate+up (stage==0 && (rm&3)==3) */
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 0 && ((__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 3) == 3)) {
                            pick = m; action = 2; break;
                        }
                    }
                }
                /* Priority 3: ready up after gate (stage==1 && rm&2) */
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 1 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 2)) {
                            pick = m; action = 3; break;
                        }
                    }
                }
                /* Priority 4: ready gate only (stage==0 && rm&1) */
                if (pick < 0) {
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 0 && (__atomic_load_n(&miss_jobs[m].ready_mask, __ATOMIC_ACQUIRE) & 1)) {
                            pick = m; action = 4; break;
                        }
                    }
                }
                if (pick < 0) {
                    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) {
                        double _tm0 = now_us();
                        RUN_DEFERRED_FFN_MHC(0);
                        mhc_sub += (now_us() - _tm0) / 1000.0;
                        continue;
                    }
                    int need_pref = 0, need_moe = 0;
                    for (int m = 0; m < n_miss; m++) {
                        if (stage[m] == 3) continue;
                        if (miss_jobs[m].from_pref) need_pref = 1;
                        else need_moe = 1;
                    }
                    if (need_pref && E->pref_rem > 0 && !need_moe) ds41_uring_submit(&E->ring_pref, 1u);
                    else if (use_ur && need_moe && uring_rem > 0 && !need_pref) ds41_uring_submit(&E->ring_moe, 1u);
                    else __asm__ volatile("yield" ::: "memory");
                }
            }
            double tw1 = now_us();
            double wms = (tw1 - tw0) / 1000.0 - mhc_sub;
            if (wms < 0.0) wms = 0.0;
            E->ms_io_wait += wms;
            if (E->in_decode_phase && wms > 0.0) {
                int wkind = (action == 1) ? 2 : ((action == 3) ? 1 : 0);
                if (wkind == 0) { E->v14_wait_first[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_first[l] += wms; }
                else if (wkind == 1) { E->v14_wait_up[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_up[l] += wms; }
                else { E->v14_wait_down[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wms; E->v14_layer_wait_down[l] += wms; }
            }
            if (E->io_fatal_error || pick < 0) break;

            cold_job_t *mj = &miss_jobs[pick];
            exp_slot_t *sl = mj->dst_slot;
            float *cg = E->cold_g + (size_t)pick * DS41_MOE_INTER;
            float *cu = E->cold_u + (size_t)pick * DS41_MOE_INTER;
            ds41_block_q8_k_t *cxq = E->cold_xq + (size_t)pick * (DS41_MOE_INTER / DS41_QK_K);

            if (action == 4) {
                cpu_job_t jg = { CJOB_IQ, qt_g, sl->buf[0] + sl->lead[0], E->xq_h, cg, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jg);
                stage[pick] = 1;
            } else if (action == 3) {
                iq_gu_job_t uj = { qt_g, qt_u, E->fast_iq_kernel, NULL, sl->buf[1] + sl->lead[1], E->xq_h, cg, cu, cxq, {0} };
                cpu_job_t ju = { CJOB_IQ_U_SILU, 0, &uj, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &ju);
                stage[pick] = 2;
            } else if (action == 2) {
                iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, cg, cu, cxq, {0} };
                cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jgu);
                stage[pick] = 2;
            } else if (action == 1) {
                if (E->deterministic_merge) {
                    cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], cxq, E->det_exp_d + (size_t)miss_rank[pick] * DS41_H, DS41_H, DS41_MOE_INTER };
                    a78_pool_run(&E->pool, &jd);
                } else if (E->fast_iq_kernel) {
                    iq_down_axpy_job_t dj = { qt_d, sl->buf[2] + sl->lead[2], cxq, E->moe_out, mj->weight, DS41_H, DS41_MOE_INTER };
                    cpu_job_t jd = { CJOB_IQ_DOWN_AXPY, 0, &dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                    a78_pool_run(&E->pool, &jd);
                } else {
                    cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], cxq, E->exp_d, DS41_H, DS41_MOE_INTER };
                    a78_pool_run(&E->pool, &jd);
                    vec_axpy_f32(E->moe_out, E->exp_d, mj->weight, DS41_H);
                }
                sl->exp_id = mj->eid;
                stage[pick] = 3;
                completed_m++;
            }
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
            E->ms_miss_comp += (now_us() - tw1) / 1000.0;
        }
    } else {
        int done_m[8] = {0};
        for (int done_cnt = 0; done_cnt < n_miss && !E->io_fatal_error; done_cnt++) {
            double tw0 = now_us();
            double mhc_sub = 0.0;
            int pick = -1;
            while (pick < 0 && !E->io_fatal_error) {
                poll_pref_cqes(E, l, miss_jobs, n_miss);
                if (use_ur && uring_rem > 0) {
                    uint64_t ud = 0; int32_t res = 0;
                    while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                        handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id);
                        uring_rem--;
                    }
                }
                RECORD_FIRST_RM();
                npu_moe_advance(E, &nf, 0);
                if (E->io_fatal_error) break;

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
                if (pick < 0) {
                    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) {
                        double _tm0 = now_us();
                        RUN_DEFERRED_FFN_MHC(0);
                        mhc_sub += (now_us() - _tm0) / 1000.0;
                        continue;
                    }
                    int need_pref = 0, need_moe = 0;
                    for (int m = 0; m < n_miss; m++) {
                        if (done_m[m]) continue;
                        if (miss_jobs[m].from_pref) need_pref = 1;
                        else need_moe = 1;
                    }
                    if (need_pref && E->pref_rem > 0 && !need_moe) {
                        ds41_uring_submit(&E->ring_pref, 1u);
                    } else if (use_ur && need_moe && uring_rem > 0 && !need_pref) {
                        ds41_uring_submit(&E->ring_moe, 1u);
                    } else {
                        __asm__ volatile("yield" ::: "memory");
                    }
                }
            }
            double tw1 = now_us();
            double wf_ms = (tw1 - tw0) / 1000.0 - mhc_sub;
            if (wf_ms < 0.0) wf_ms = 0.0;
            E->ms_io_wait += wf_ms;
            if (E->in_decode_phase && wf_ms > 0.0) {
                E->v14_wait_first[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wf_ms;
                E->v14_layer_wait_first[l] += wf_ms;
            }
            if (E->io_fatal_error || pick < 0) break;
            done_m[pick] = 1;
            cold_job_t *mj = &miss_jobs[pick];
            exp_slot_t *sl = mj->dst_slot;

            int rm_now = __atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE);
            double tc3;
            if ((rm_now & 3) == 3) {
                double tc0 = tw1;
                iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
                cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jgu);
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                tc3 = now_us();
                E->ms_miss_comp += (tc3 - tc0) / 1000.0;
            } else {
                double tc0 = tw1;
                cpu_job_t jg = { CJOB_IQ, qt_g, sl->buf[0] + sl->lead[0], E->xq_h, E->exp_g, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jg);
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                double tc1 = now_us();
                E->ms_miss_comp += (tc1 - tc0) / 1000.0;

                int other_ready_u = 0;
                double mhc_sub_u = 0.0;
                while (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 2) && !E->io_fatal_error) {
                    if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) {
                        double _tm0 = now_us();
                        RUN_DEFERRED_FFN_MHC(0);
                        mhc_sub_u += (now_us() - _tm0) / 1000.0;
                        continue;
                    }
                    if (mj->from_pref) {
                        poll_pref_cqes(E, l, miss_jobs, n_miss);
                        if (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 2) && E->pref_rem > 0)
                            ds41_uring_submit(&E->ring_pref, 1u);
                    } else if (use_ur) {
                        uint64_t ud = 0; int32_t res = 0; int got = 0;
                        while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id); uring_rem--; got++; }
                        if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
                    } else __asm__ volatile("yield" ::: "memory");
                    if (!other_ready_u) {
                        for (int om = 0; om < n_miss; om++)
                            if (!done_m[om] && (__atomic_load_n(&miss_jobs[om].ready_mask, __ATOMIC_ACQUIRE) & 1)) { other_ready_u = 1; break; }
                    }
                    npu_moe_advance(E, &nf, 0);
                    POLL_A55_SINGLE();
                }
                double tc2 = now_us();
                double wu_ms = (tc2 - tc1) / 1000.0 - mhc_sub_u;
                if (wu_ms < 0.0) wu_ms = 0.0;
                E->ms_io_wait += wu_ms;
                if (E->in_decode_phase && wu_ms > 0.0) {
                    E->v14_wait_up[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wu_ms;
                    E->v14_layer_wait_up[l] += wu_ms;
                }
                if (other_ready_u) { E->ms_cold_blocked_overlap += wu_ms; E->cold_blocked_events++; }
                if (E->io_fatal_error) break;
                iq_gu_job_t uj = { qt_g, qt_u, E->fast_iq_kernel, NULL, sl->buf[1] + sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
                cpu_job_t ju = { CJOB_IQ_U_SILU, 0, &uj, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &ju);
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                tc3 = now_us();
                E->ms_miss_comp += (tc3 - tc2) / 1000.0;
            }

            int other_ready_d = 0;
            double mhc_sub_d = 0.0;
            while (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 4) && !E->io_fatal_error) {
                if (ffn_mhc && ffn_mhc->active && !ffn_mhc->done) {
                    double _tm0 = now_us();
                    RUN_DEFERRED_FFN_MHC(0);
                    mhc_sub_d += (now_us() - _tm0) / 1000.0;
                    continue;
                }
                if (mj->from_pref) {
                    poll_pref_cqes(E, l, miss_jobs, n_miss);
                    if (!(__atomic_load_n(&mj->ready_mask, __ATOMIC_ACQUIRE) & 4) && E->pref_rem > 0)
                        ds41_uring_submit(&E->ring_pref, 1u);
                } else if (use_ur) {
                    uint64_t ud = 0; int32_t res = 0; int got = 0;
                    while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id); uring_rem--; got++; }
                    if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
                } else __asm__ volatile("yield" ::: "memory");
                if (!other_ready_d) {
                    for (int om = 0; om < n_miss; om++)
                        if (!done_m[om] && (__atomic_load_n(&miss_jobs[om].ready_mask, __ATOMIC_ACQUIRE) & 1)) { other_ready_d = 1; break; }
                }
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
            }
            double tc4 = now_us();
            double wd_ms = (tc4 - tc3) / 1000.0 - mhc_sub_d;
            if (wd_ms < 0.0) wd_ms = 0.0;
            E->ms_io_wait += wd_ms;
            if (E->in_decode_phase && wd_ms > 0.0) {
                E->v14_wait_down[v14_k_bkt][v14_m_bkt][v14_q_bkt] += wd_ms;
                E->v14_layer_wait_down[l] += wd_ms;
            }
            if (other_ready_d) { E->ms_cold_blocked_overlap += wd_ms; E->cold_blocked_events++; }
            if (E->io_fatal_error) break;
            if (E->deterministic_merge) {
                cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->det_exp_d + (size_t)miss_rank[pick] * DS41_H, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
                sl->exp_id = mj->eid;
            } else if (E->fast_iq_kernel) {
                iq_down_axpy_job_t dj = { qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->moe_out, mj->weight, DS41_H, DS41_MOE_INTER };
                cpu_job_t jd = { CJOB_IQ_DOWN_AXPY, 0, &dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
                sl->exp_id = mj->eid;
            } else {
                cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
                sl->exp_id = mj->eid; /* now live in RAM LRU cache! */
                vec_axpy_f32(E->moe_out, E->exp_d, mj->weight, DS41_H);
            }
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
            E->ms_miss_comp += (now_us() - tc4) / 1000.0;
        }
    }

    /* If partial gate/up was deferred behind an already-ready cold miss, finish it now (or join on fatal error)! */
    if (part_active) {
        if (E->io_fatal_error) { a55_moe_pool_wait(&E->a55_moe); part_active = 0; }
        else FINISH_PART_GU();
    }
#undef RECORD_FIRST_RM
#undef RUN_DEFERRED_FFN_MHC
#undef FINISH_PART_GU

    /* 6. Join remaining async I/O, Hexagon v75 (shexp_dn + optional IQ_GEMV), and 4xA55 expert(s)! */
    if (n_miss_new > 0 || E->pref_rem > 0) {
        double twa = now_us();
        if (use_ur) {
            while (uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { handle_moe_cqe(E, l, ud, res, miss_jobs, miss_req_id); uring_rem--; got++; }
                npu_moe_advance(E, &nf, 0);
                POLL_A55_SINGLE();
                if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
            }
        } else if (n_miss_new > 0) {
            a55_io_pool_wait_all(&E->io_pool);
        }
        while (E->pref_rem > 0) {
            poll_pref_cqes(E, l, miss_jobs, n_miss);
            npu_moe_advance(E, &nf, 0);
            POLL_A55_SINGLE();
            if (E->pref_rem > 0) ds41_uring_submit(&E->ring_pref, 1u);
        }
        E->ms_io_wait += (now_us() - twa) / 1000.0;
    }
    E->pref_active = 0;

    double thw0 = now_us();
    npu_moe_advance(E, &nf, 1);
    double thw1 = now_us();
    E->ms_npu_wait += (thw1 - thw0) / 1000.0;

    /* Work-steal any unlaunched 2nd A55 expert onto idle 4xA78C immediately instead of waiting! */
    if (a55_inflight && a55_cur + 1 < n_a55_q) {
        exp_slot_t *st_sl = a55_q[n_a55_q - 1];
        float st_w = a55_qw[n_a55_q - 1];
        int st_rk = a55_qrank[n_a55_q - 1];
        n_a55_q--;
        double tst0 = now_us();
        iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, st_sl->buf[0] + st_sl->lead[0], st_sl->buf[1] + st_sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
        cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
        a78_pool_run(&E->pool, &jgu);
        if (E->deterministic_merge) {
            cpu_job_t jd = { CJOB_IQ, qt_d, st_sl->buf[2] + st_sl->lead[2], E->xq_mid, E->det_exp_d + (size_t)st_rk * DS41_H, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
        } else if (E->fast_iq_kernel) {
            iq_down_axpy_job_t dj = { qt_d, st_sl->buf[2] + st_sl->lead[2], E->xq_mid, E->moe_out, st_w, DS41_H, DS41_MOE_INTER };
            cpu_job_t jd = { CJOB_IQ_DOWN_AXPY, 0, &dj, NULL, NULL, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
        } else {
            cpu_job_t jd = { CJOB_IQ, qt_d, st_sl->buf[2] + st_sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            vec_axpy_f32(E->moe_out, E->exp_d, st_w, DS41_H);
        }
        E->ms_moe_hit += (now_us() - tst0) / 1000.0;
    }

    double ta55_0 = now_us();
    while (a55_inflight || a55_cur < n_a55_q) {
        if (a55_inflight) {
            a55_moe_pool_wait(&E->a55_moe);
            double ta55_m0 = now_us();
            double w_ms = (ta55_m0 - ta55_0) / 1000.0;
            E->ms_a55_wait += w_ms;
            if (a55_cur < n_a55_q) {
                if (E->deterministic_merge)
                    memcpy(E->det_exp_d + (size_t)a55_qrank[a55_cur] * DS41_H, E->a55_d, DS41_H * sizeof(float));
                else
                    vec_axpy_f32(E->moe_out, E->a55_d, a55_qw[a55_cur], DS41_H);
                E->a55_exps++;
                E->ms_a55_wait_bkt[a55_qt_bkt][a55_nm_bkt] += w_ms;
                E->a55_cnt_bkt[a55_qt_bkt][a55_nm_bkt]++;
                a55_cur++;
            }
            E->ms_merge += (now_us() - ta55_m0) / 1000.0;
            a55_inflight = 0;
            ta55_0 = now_us();
        }
        if (a55_cur < n_a55_q) {
            exp_slot_t *st_sl = a55_q[a55_cur];
            float st_w = a55_qw[a55_cur];
            int st_rk = a55_qrank[a55_cur++];
            iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, st_sl->buf[0] + st_sl->lead[0], st_sl->buf[1] + st_sl->lead[1], E->xq_h, E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jgu);
            if (E->deterministic_merge) {
                cpu_job_t jd = { CJOB_IQ, qt_d, st_sl->buf[2] + st_sl->lead[2], E->xq_mid, E->det_exp_d + (size_t)st_rk * DS41_H, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
            } else {
                cpu_job_t jd = { CJOB_IQ, qt_d, st_sl->buf[2] + st_sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
                a78_pool_run(&E->pool, &jd);
                vec_axpy_f32(E->moe_out, E->exp_d, st_w, DS41_H);
            }
            ta55_0 = now_us();
        }
    }
    E->ms_het_wait += (now_us() - thw0) / 1000.0;

    if (E->deterministic_merge && !E->io_fatal_error) {
        double tdm0 = now_us();
        memcpy(E->moe_out, E->shexp_out, DS41_H * sizeof(float));
        for (int k = 0; k < k_act; k++) {
            vec_axpy_f32(E->moe_out, E->det_exp_d + (size_t)k * DS41_H, top_w[k], DS41_H);
        }
        E->ms_merge += (now_us() - tdm0) / 1000.0;
    }

    E->ms_layer_moe[l]      += (now_us() - t_moe_l0) / 1000.0;
    E->ms_layer_io_wait[l]  += (E->ms_io_wait - l_io_wait_0);
    E->ms_layer_a55_wait[l] += (E->ms_a55_wait - l_a55_wait_0);
    E->layer_misses[l]      += (uint64_t)n_miss;
    E->layer_lookups[l]     += (uint64_t)k_act;
#undef POLL_A55_SINGLE
}

/* Forward 1 token at position `pos` through all 40 layers (or only L0..L20 if prune_decoder==1 during CED prefill!).
 * Returns greedy argmax token ID when compute_logits==1, else -1. */
static int32_t ds41_forward_token(ds41_engine_t *E, const int32_t *hist, int pos,
                                  int prune_decoder, int compute_logits) {
    E->trace.cur_pos = pos;
    double te0 = now_us();
    int32_t tok = hist[pos];
    /* 1. Read token_embd Q8_0 row (5,440 B) & broadcast to 4 mHC streams */
    uint8_t embd_raw[6000];
    pread_all(E->embd_fd, embd_raw, E->embd_row_bytes, E->embd_off + (uint64_t)tok * E->embd_row_bytes);
    ds41_dequant_q8_0(embd_raw, E->x_cur, DS41_H);
    for (int c = 0; c < 4; c++) memcpy(E->H + c * DS41_H, E->x_cur, DS41_H * sizeof(float));
    E->ms_misc += (now_us() - te0) / 1000.0;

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
        /* V14-B1: All NPU output branches under these conditions call v14_project_ob.
         * Both lookahead paths consume ap early and keep the original order. */
        const int defer_attn_mix = E->v14_ob_mhc && E->in_decode_phase &&
            !E->lookahead && !E->probe_lookahead && E->pipe_hmx_mqa &&
            lw->on_npu && lw->va_oa && lw->va_ob;
        if (!defer_attn_mix)
            compute_hc_mixes(&E->pool, E->H, lw->hc_attn_fn, lw->hc_attn_scale,
                             lw->hc_attn_base, ap, apost, acomb);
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

        run_attention_layer(E, l, pos, ap, defer_attn_mix ? apost : NULL,
                            defer_attn_mix ? acomb : NULL);
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_attn_out", l);
            dbg_vec(tg, E->attn_out, DS41_H);
        }

        double tm1 = now_us();
        if (E->v14_ffn_mhc) {
            hc_post_expand_inplace(E->attn_out, E->H, apost, acomb);
        } else {
            hc_post_expand(E->attn_out, E->H, apost, acomb, E->H_tmp);
            memcpy(E->H, E->H_tmp, DS41_HC_DIM * sizeof(float));
        }

        /* FFN/MoE sublayer with Single-Pass mHC (V14-B3: defer FFN compute_hc_mixes into MoE idle windows!) */
        v14_ffn_mhc_ctx_t ffn_mhc;
        ffn_mhc.active = (E->v14_ffn_mhc && E->in_decode_phase);
        ffn_mhc.done   = 0;
        if (!ffn_mhc.active) {
            compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base,
                             ffn_mhc.fp, ffn_mhc.fpost, ffn_mhc.fcomb);
            ffn_mhc.done = 1;
        }
        hc_pre_collapse(E->H, ap, E->x_cur);
        rms_norm(E->x_cur, lw->ffn_norm, E->x_norm, DS41_H, DS41_NORM_EPS);
        E->ms_mhc += (now_us() - tm1) / 1000.0;

        run_moe_layer(E, l, &ffn_mhc);
        if (E->io_fatal_error) {
            if (E->engram_npu_inflight) {
                (void)npu_wait(&E->npu);
                E->engram_npu_inflight = 0;
            }
            return -1;
        }
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_moe_out", l);
            dbg_vec(tg, E->moe_out, DS41_H);
        }

        double tm2 = now_us();
        if (!ffn_mhc.done) {
            compute_hc_mixes(&E->pool, E->H, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base,
                             ffn_mhc.fp, ffn_mhc.fpost, ffn_mhc.fcomb);
            ffn_mhc.done = 1;
            E->v14_ffn_mhc_fallback++;
        }
        memcpy(pre_prev, ffn_mhc.fp, sizeof(pre_prev));
        if (E->v14_ffn_mhc) {
            hc_post_expand_inplace(E->moe_out, E->H, ffn_mhc.fpost, ffn_mhc.fcomb);
        } else {
            hc_post_expand(E->moe_out, E->H, ffn_mhc.fpost, ffn_mhc.fcomb, E->H_tmp);
            memcpy(E->H, E->H_tmp, DS41_HC_DIM * sizeof(float));
        }
        E->ms_mhc += (now_us() - tm2) / 1000.0;
        if (E->parity_digest && E->in_decode_phase) {
            static const int ph_layers[6] = { 0, 1, 6, 14, 20, 39 };
            for (int hi = 0; hi < 6; hi++) {
                if (l == ph_layers[hi]) {
                    E->parity_h_hash[hi] = ds41_fnv1a64(E->H, DS41_HC_DIM * sizeof(float), E->parity_h_hash[hi]);
                    break;
                }
            }
        }
        if (do_dbg) {
            char tg[32]; snprintf(tg, sizeof(tg), "L%d_end_H", l);
            dbg_vec(tg, E->H, DS41_HC_DIM);
        }
        if (E->diag_layer_pos == pos) {
            double ss = 0.0;
            for (int d = 0; d < DS41_HC_DIM; d++) ss += (double)E->H[d] * (double)E->H[d];
            fprintf(stderr, "[LAYER_CHK] B=1 pos=%d L%02d rms=%.6f h0=%.6f\n",
                    pos, l, sqrt(ss / DS41_HC_DIM), E->H[0]);
        }
    }

    if (!compute_logits) return -1;

    /* Final collapse + output_norm + Hexagon v75 Q6_TILE32_DMA 3-chunk lm_head */
    double th0 = now_us();
    hc_pre_collapse(E->H, pre_prev, E->x_cur);
    rms_norm(E->x_cur, E->W.output_norm, E->x_norm, DS41_H, DS41_NORM_EPS);
    if (E->debug) dbg_vec("final_x_norm", E->x_norm, DS41_H);

    memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, E->x_norm, DS41_H * sizeof(float));
    const int need_full_l = E->want_full_logits || (E->parity_digest && E->in_decode_phase);
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
    cmd.gemv.in_dim     = DS41_H;
    cmd.gemv.group_size = 64u | (48u << 8) | (need_full_l ? 0x10000u : 0u);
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
    const q4_top_ent_t *top = (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
    if (E->parity_digest && E->in_decode_phase) {
        const float *full_l = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF + 4096u);
        E->parity_logits_hash = ds41_fnv1a64(full_l, (size_t)E->meta.vocab_size * sizeof(float), E->parity_logits_hash);
        E->parity_last_top1   = top[0].id;
    }
    if (E->debug) {
        fprintf(stderr, "  [DBG] lm_head status=%d res=%u top5:", r_lm.status, r_lm.reserved);
        for (int k = 0; k < 5; k++) fprintf(stderr, " (%d:%.2f)", top[k].id, top[k].val);
        fprintf(stderr, "\n");
    }
    if (E->dump_logits_pos == pos) {
        double ss = 0.0;
        for (int d = 0; d < DS41_H; d++) ss += (double)E->x_norm[d] * (double)E->x_norm[d];
        fprintf(stderr, "[LOGITS-DUMP] pos=%d x_norm_rms=%.6f x0=%.6f x1=%.6f | top8:",
                pos, sqrt(ss / DS41_H), E->x_norm[0], E->x_norm[1]);
        for (int k = 0; k < 8; k++) fprintf(stderr, " (%d:%.5f)", top[k].id, top[k].val);
        fprintf(stderr, " | margin01=%.5f\n", top[0].val - top[1].val);
    }
    E->ms_head += (now_us() - th0) / 1000.0;
    E->ms_head_dsp += (double)r_lm.dsp_us / 1000.0;
    return top[0].id;
}

/* ============================================================================
 * V7: Batched B=1..4 Forward Engine (Batched B=4 Prefill + 100% Lossless
 *     Prompt-Lookup / N-gram Suffix Speculative Decoding with Exact Rollback!)
 * ============================================================================ */
static void proj_q4_t32_b(ds41_engine_t *E, int B, int on_npu, uint32_t va, const uint8_t *cpu_w,
                          uint32_t M, uint32_t K, const float *x, float *y) {
    if (on_npu && va) {
        if (npu_q4_t32_b(&E->npu, (uint32_t)B, va, M, K, x, y) != 0)
            fprintf(stderr, "[ERR] npu_q4_t32_b FAILED B=%d M=%u K=%u va=0x%x\n", B, M, K, va);
    } else {
        for (int b = 0; b < B; b++) {
            quant_x_t32_cpu(x + (size_t)b * K, (int)K, E->xg_cpu);
            cpu_job_t j = { CJOB_Q4T32, 0, cpu_w, E->xg_cpu, y + (size_t)b * M, (int)M, (int)K };
            a78_pool_run(&E->pool, &j);
        }
    }
}

static void engram_prefetch_submit_batch(ds41_engine_t *E, const int32_t *hist, int start_pos, int B) {
    E->engram_inflight_b = 0;
    if (!E->use_engram || !E->meta.has_engram || E->gguf.engram_fd_direct < 0) return;
    double t0 = now_us();
    for (int b = 0; b < B; b++) {
        uint64_t rows[48];
        ds41_engram_hash_pos(&E->meta, 0, hist, start_pos + b, rows + 0);
        ds41_engram_hash_pos(&E->meta, 1, hist, start_pos + b, rows + 24);
        for (int i = 0; i < 48; i++) {
            int idx = b * 48 + i;
            uint64_t raw_off = E->gguf.engram_data_off + rows[i] * 144ull;
            uint64_t al_off  = raw_off & ~(uint64_t)4095u;
            E->engram_leads_b[idx] = (uint32_t)(raw_off - al_off);
            uint32_t al_len = (E->engram_leads_b[idx] + 144u <= 4096u) ? 4096u : 8192u;
            ds41_uring_prep_read(&E->ring, E->gguf.engram_fd_direct,
                                 E->engram_io_b + (size_t)idx * 8192u, al_len, al_off, (uint64_t)idx);
        }
    }
    ds41_uring_submit(&E->ring, 0u);
    E->engram_inflight_b = B * 48;
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void engram_prefetch_finish_batch(ds41_engine_t *E, int B) {
    if (E->engram_inflight_b <= 0) return;
    double t0 = now_us();
    while (E->engram_inflight_b > 0) {
        uint64_t ud = 0; int32_t res = 0; int got = 0;
        while (ds41_uring_peek_cqe(&E->ring, &ud, &res)) { E->engram_inflight_b--; got++; }
        if (E->engram_inflight_b > 0 && got == 0) ds41_uring_submit(&E->ring, 1u);
    }
    for (int b = 0; b < B; b++) {
        for (int m = 0; m < 2; m++) {
            for (int c = 0; c < 24; c++) {
                int idx = b * 48 + m * 24 + c;
                ds41_dequant_iq4_nl(E->engram_io_b + (size_t)idx * 8192u + E->engram_leads_b[idx],
                                    E->engram_rows_b[m] + (size_t)b * 6144u + (size_t)c * 256u, 256);
            }
        }
    }
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void run_engram_batch(ds41_engine_t *E, int l, int B) {
    if (!E->use_engram || !E->meta.has_engram || E->gguf.engram_fd_direct < 0) return;
    int em = E->W.L[l].engram_mod;
    if (em < 0) return;
    if (E->engram_inflight_b > 0) engram_prefetch_finish_batch(E, B);
    double t0 = now_us();
    const ds41_layer_w_t *lw = &E->W.L[l];
    proj_q4_t32_b(E, B, lw->va_engram_kv != 0, lw->va_engram_kv, lw->cpu_engram_kv,
                  25600u, 6144u, E->engram_rows_b[em], E->engram_kv_out_b);
    const float inv_sq = 1.0f / sqrtf((float)DS41_H);
    for (int b = 0; b < B; b++) {
        float *Hb = E->H_b + (size_t)b * DS41_HC_DIM;
        const float *keys = E->engram_kv_out_b + (size_t)b * 25600u;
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
    E->ms_engram += (now_us() - t0) / 1000.0;
}

static void run_attention_batch(ds41_engine_t *E, int l, int start_pos, int B) {
    const ds41_layer_w_t *lw = &E->W.L[l];
    const int ratio = DS41_COMPRESS_RATIO[l];
    const int bank  = DS41_KV_BANK[l];
    const int half  = DS41_ROPE_DIM / 2;

    double td0 = now_us();
    int qb_inflight = 0;
    if (lw->on_npu && lw->va_qa && lw->va_kv) {
        npu_q4_t32_2mat_b(&E->npu, (uint32_t)B, lw->va_qa, DS41_Q_LORA, lw->va_kv, DS41_HEAD_DIM,
                          DS41_H, E->x_norm_b, E->qr_b, E->kv_vec_b);
        for (int b = 0; b < B; b++)
            rms_norm(E->qr_b + (size_t)b * DS41_Q_LORA, lw->q_a_norm, E->qr_b + (size_t)b * DS41_Q_LORA, DS41_Q_LORA, DS41_NORM_EPS);
        /* Async-submit batched attn_q_b (B tokens, 1 weight pass!) overlapped with causal KV/CSA2/Indexer! */
        npu_submit_q4_t32_b(&E->npu, (uint32_t)B, lw->va_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, E->qr_b);
        qb_inflight = 1;
    } else {
        proj_q4_t32_b(E, B, 0, 0, lw->cpu_qa, DS41_Q_LORA, DS41_H, E->x_norm_b, E->qr_b);
        proj_q4_t32_b(E, B, 0, 0, lw->cpu_kv, DS41_HEAD_DIM, DS41_H, E->x_norm_b, E->kv_vec_b);
        for (int b = 0; b < B; b++)
            rms_norm(E->qr_b + (size_t)b * DS41_Q_LORA, lw->q_a_norm, E->qr_b + (size_t)b * DS41_Q_LORA, DS41_Q_LORA, DS41_NORM_EPS);
        proj_q4_t32_b(E, B, 0, 0, lw->cpu_qb, DS41_N_HEADS * DS41_HEAD_DIM, DS41_Q_LORA, E->qr_b, E->q_all_b);
    }
    E->ms_dense += (now_us() - td0) / 1000.0;

    /* Strict sequential causal update of win_kv, CSA2 compressor, Lightning Indexer, and per-token kv_act_b[b]! */
    double ta0 = now_us();
    int n_tot_b[4];
    const uint16_t *win_base  = E->kv.win_kv + (size_t)l * DS41_SWA_WIN * DS41_HEAD_DIM;
    const uint16_t *comp_base = (ratio > 0) ? (E->kv.comp_kv + (size_t)bank * (size_t)E->kv.max_ctx * DS41_HEAD_DIM) : NULL;

    for (int b = 0; b < B; b++) {
        int pos = start_pos + b;
        const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
        const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
        const float *xnb   = E->x_norm_b + (size_t)b * DS41_H;
        const float *qrb   = E->qr_b + (size_t)b * DS41_Q_LORA;
        float *kvb         = E->kv_vec_b + (size_t)b * DS41_HEAD_DIM;

        rms_norm(kvb, lw->kv_norm, kvb, DS41_HEAD_DIM, DS41_NORM_EPS);
        apply_rope_vec(kvb + DS41_NOPE_DIM, c_pos, s_pos, 0);

        uint16_t *wslot = E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)(pos % DS41_SWA_WIN)) * DS41_HEAD_DIM;
        for (int d = 0; d < DS41_HEAD_DIM; d++) wslot[d] = f32_to_fp16(kvb[d]);

        int compress_len = ratio ? ((pos + 1) / ratio) : 0;
        int has_latent = 0;
        if (ratio > 0 && DS41_KV_SRC[l] == l) {
            if (ratio == 1) {
                cpu_job_t j = { CJOB_BF16_MATVEC, 0, lw->comp_kv, xnb, E->comp_lat, DS41_HEAD_DIM, DS41_H };
                a78_pool_run(&E->pool, &j);
                rms_norm(E->comp_lat, lw->comp_norm, E->comp_lat, DS41_HEAD_DIM, DS41_NORM_EPS);
                has_latent = 1;
            } else {
                int slot = pos % ratio;
                float *st_kv = E->kv.comp_st_kv + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
                float *st_sc = E->kv.comp_st_sc + ((size_t)bank * 2u + (size_t)slot) * DS41_HEAD_DIM;
                cpu_job_t j1 = { CJOB_BF16_MATVEC, 0, lw->comp_kv,   xnb, st_kv, DS41_HEAD_DIM, DS41_H };
                cpu_job_t j2 = { CJOB_BF16_MATVEC, 0, lw->comp_gate, xnb, st_sc, DS41_HEAD_DIM, DS41_H };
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
                /* Snapshot exact CSA2 partial-group state after token b for lossless speculative rollback! */
                size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
                size_t snap_off = ((size_t)b * DS41_N_KV_BANKS + (size_t)bank) * 2u * DS41_HEAD_DIM;
                memcpy(E->spec_st_kv + snap_off, E->kv.comp_st_kv + bank_off, 2u * DS41_HEAD_DIM * sizeof(float));
                memcpy(E->spec_st_sc + snap_off, E->kv.comp_st_sc + bank_off, 2u * DS41_HEAD_DIM * sizeof(float));
            }
            if (has_latent) {
                int gpos = pos + 1 - ratio;
                int cidx = pos / ratio;
                const float *cg = E->kv.cos_comp + (size_t)gpos * half;
                const float *sg = E->kv.sin_comp + (size_t)gpos * half;
                float ik_f[DS41_IDX_DIM];
                bf16_matvec_rows(lw->idx_k, E->comp_lat, ik_f, 0, DS41_IDX_DIM, DS41_HEAD_DIM);
                rms_norm(ik_f, lw->idx_k_norm, ik_f, DS41_IDX_DIM, DS41_NORM_EPS);
                apply_rope_vec(ik_f + (DS41_IDX_DIM - DS41_ROPE_DIM), cg, sg, 0);
                uint16_t *ik_dst = E->kv.idx_k + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_IDX_DIM;
                for (int d = 0; d < DS41_IDX_DIM; d++) ik_dst[d] = f32_to_fp16(ik_f[d]);

                apply_rope_vec(E->comp_lat + DS41_NOPE_DIM, cg, sg, 0);
                uint16_t *ck_dst = E->kv.comp_kv + ((size_t)bank * (size_t)E->kv.max_ctx + (size_t)cidx) * DS41_HEAD_DIM;
                for (int d = 0; d < DS41_HEAD_DIM; d++) ck_dst[d] = f32_to_fp16(E->comp_lat[d]);
            }
        }

        if (ratio > 0 && DS41_IS_IDX_SRC[l]) {
            if (compress_len == 0) {
                E->topk_cnt_b[b] = 0;
            } else {
                cpu_job_t jq = { CJOB_BF16_MATVEC, 0, lw->idx_q_b,  qrb, E->idx_q, DS41_IDX_HEADS * DS41_IDX_DIM, DS41_Q_LORA };
                cpu_job_t jw = { CJOB_BF16_MATVEC, 0, lw->idx_proj, xnb, E->idx_w, DS41_IDX_HEADS, DS41_H };
                a78_pool_run(&E->pool, &jq);
                a78_pool_run(&E->pool, &jw);
                const float iw_scale = 1.0f / sqrtf((float)(DS41_IDX_DIM * DS41_IDX_HEADS));
                for (int h = 0; h < DS41_IDX_HEADS; h++) {
                    E->idx_w[h] *= iw_scale;
                    apply_rope_vec(E->idx_q + (size_t)h * DS41_IDX_DIM + (DS41_IDX_DIM - DS41_ROPE_DIM), c_pos, s_pos, 0);
                }
                idx_job_t ij = {
                    E->kv.idx_k + (size_t)bank * (size_t)E->kv.max_ctx * DS41_IDX_DIM,
                    E->idx_q, E->idx_w, E->cand_mask_b[b], E->idx_scores,
                    compress_len, (l > DS41_CAND_SRC)
                };
                cpu_job_t ji = { CJOB_IDX_SCORES, 0, &ij, NULL, NULL, compress_len, 0 };
                a78_pool_run(&E->pool, &ji);
                if (l == DS41_CAND_SRC) {
                    int n_blk = (compress_len + DS41_CAND_BLK - 1) / DS41_CAND_BLK;
                    if (n_blk <= DS41_CAND_TOPK) {
                        memset(E->cand_mask_b[b], 1, (size_t)compress_len);
                    } else {
                        memset(E->cand_mask_b[b], 0, (size_t)compress_len);
                        int keep = DS41_CAND_TOPK;
                        float *bmax = (float *)malloc((size_t)n_blk * sizeof(float));
                        for (int bk = 0; bk < n_blk; bk++) {
                            float mx = -1e30f;
                            int t1 = (bk + 1) * DS41_CAND_BLK;
                            if (t1 > compress_len) t1 = compress_len;
                            for (int t = bk * DS41_CAND_BLK; t < t1; t++) if (E->idx_scores[t] > mx) mx = E->idx_scores[t];
                            bmax[bk] = mx;
                        }
                        bmax[(compress_len - 1) / DS41_CAND_BLK] = 1e30f;
                        for (int k = 0; k < keep; k++) {
                            int bi = -1; float bv = -1e29f;
                            for (int bk = 0; bk < n_blk; bk++) if (bmax[bk] > bv) { bv = bmax[bk]; bi = bk; }
                            if (bi < 0) break;
                            bmax[bi] = -1e30f;
                            int t1 = (bi + 1) * DS41_CAND_BLK;
                            if (t1 > compress_len) t1 = compress_len;
                            for (int t = bi * DS41_CAND_BLK; t < t1; t++) E->cand_mask_b[b][t] = 1;
                        }
                        free(bmax);
                    }
                }
                if (compress_len <= DS41_IDX_TOPK) {
                    E->topk_cnt_b[b] = compress_len;
                    for (int t = 0; t < compress_len; t++) E->topk_idxs_b[b][t] = t;
                } else {
                    int cnt = DS41_IDX_TOPK;
                    float *sc_cp = (float *)malloc((size_t)compress_len * sizeof(float));
                    memcpy(sc_cp, E->idx_scores, (size_t)compress_len * sizeof(float));
                    for (int k = 0; k < cnt; k++) {
                        int bi = 0; float bv = sc_cp[0];
                        for (int t = 1; t < compress_len; t++) if (sc_cp[t] > bv) { bv = sc_cp[t]; bi = t; }
                        E->topk_idxs_b[b][k] = bi;
                        sc_cp[bi] = -1e30f;
                    }
                    free(sc_cp);
                    qsort(E->topk_idxs_b[b], (size_t)cnt, sizeof(int), cmp_int_asc);
                    E->topk_cnt_b[b] = cnt;
                }
            }
        }

        const int n_win = (pos + 1 < DS41_SWA_WIN) ? (pos + 1) : DS41_SWA_WIN;
        const int n_comp = (ratio > 0) ? E->topk_cnt_b[b] : 0;
        n_tot_b[b] = n_win + n_comp;
        float *kv_act = E->kv_act_b[b];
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
            const uint16_t *src = comp_base + (size_t)E->topk_idxs_b[b][i] * DS41_HEAD_DIM;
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
    }
    E->ms_attn += (now_us() - ta0) / 1000.0;

    if (qb_inflight) {
        double twq = now_us();
        if (npu_finish_q4_t32_b(&E->npu, (uint32_t)B, DS41_N_HEADS * DS41_HEAD_DIM, E->q_all_b) != 0)
            fprintf(stderr, "[ERR] npu attn_q_b_batch L%d\n", l);
        E->ms_dense += (now_us() - twq) / 1000.0;
    }

    /* V7c Batched 8-head/core MQA FlashAttention + ALL 4 batched wo_a[0..3] overlapped on Hexagon v75! */
    const float scale = 1.0f / sqrtf((float)DS41_HEAD_DIM);
    const size_t oa_grp_sz = q4_tile32_mat_bytes(DS41_O_LORA, 4096u);
    if (lw->on_npu && lw->va_oa && E->a55_moe.active) {
        double ta1 = now_us();
        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
            const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
            attn_job_t aj = {
                E->q_all_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                E->kv_act_b[b], lw->attn_sinks, c_pos, s_pos,
                E->attn_o_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                0, n_tot_b[b], 1, scale
            };
            cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, 32, n_tot_b[b] };
            a78_pool_run(&E->pool, &ja);
        }
        E->ms_attn += (now_us() - ta1) / 1000.0;

        double ts = now_us();
        a55_moe_job_t wj;
        memset(&wj, 0, sizeof(wj));
        wj.is_woa      = 1;
        wj.woa_B       = B;
        wj.woa_n_grp   = 4;
        wj.woa_va      = lw->va_oa;
        wj.woa_grp_sz  = oa_grp_sz;
        wj.woa_npu     = &E->npu;
        wj.woa_x       = E->attn_o_b;
        wj.woa_y       = E->oa_buf_b;
        wj.woa_tmp_in  = E->oa_grp_in_b;
        wj.woa_tmp_out = E->oa_grp_out_b;
        a55_moe_pool_launch(&E->a55_moe, &wj);
        E->ms_dense += (now_us() - ts) / 1000.0;

        double ta2 = now_us();
        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
            const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
            attn_job_t aj = {
                E->q_all_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                E->kv_act_b[b], lw->attn_sinks, c_pos, s_pos,
                E->attn_o_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                32, n_tot_b[b], 1, scale
            };
            cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, 32, n_tot_b[b] };
            a78_pool_run(&E->pool, &ja);
        }
        E->ms_attn += (now_us() - ta2) / 1000.0;

        double td1 = now_us();
        a55_moe_pool_wait(&E->a55_moe);
        for (int g = 4; g < DS41_O_GROUPS; g++) {
            for (int b = 0; b < B; b++) {
                memcpy(E->oa_grp_in_b + (size_t)b * 4096u,
                       E->attn_o_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM + (size_t)g * 4096u,
                       4096u * sizeof(float));
            }
            proj_q4_t32_b(E, B, 1, lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz), NULL,
                          DS41_O_LORA, 4096u, E->oa_grp_in_b, E->oa_grp_out_b);
            for (int b = 0; b < B; b++) {
                memcpy(E->oa_buf_b + (size_t)b * 8192u + (size_t)g * DS41_O_LORA,
                       E->oa_grp_out_b + (size_t)b * DS41_O_LORA,
                       DS41_O_LORA * sizeof(float));
            }
        }
        proj_q4_t32_b(E, B, 1, lw->va_ob, NULL, DS41_H, 8192u, E->oa_buf_b, E->attn_out_b);
        E->ms_dense += (now_us() - td1) / 1000.0;
    } else {
        double ta1 = now_us();
        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            const float *c_pos = (ratio ? E->kv.cos_comp : E->kv.cos_raw) + (size_t)pos * half;
            const float *s_pos = (ratio ? E->kv.sin_comp : E->kv.sin_raw) + (size_t)pos * half;
            attn_job_t aj = {
                E->q_all_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                E->kv_act_b[b], lw->attn_sinks, c_pos, s_pos,
                E->attn_o_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM,
                0, n_tot_b[b], 1, scale
            };
            cpu_job_t ja = { CJOB_ATTN_HEADS, 0, &aj, NULL, NULL, DS41_N_HEADS, n_tot_b[b] };
            a78_pool_run(&E->pool, &ja);
        }
        E->ms_attn += (now_us() - ta1) / 1000.0;

        double td1 = now_us();
        for (int g = 0; g < DS41_O_GROUPS; g++) {
            for (int b = 0; b < B; b++) {
                memcpy(E->oa_grp_in_b + (size_t)b * 4096u,
                       E->attn_o_b + (size_t)b * DS41_N_HEADS * DS41_HEAD_DIM + (size_t)g * 4096u,
                       4096u * sizeof(float));
            }
            proj_q4_t32_b(E, B, lw->on_npu,
                          lw->on_npu ? (lw->va_oa + (uint32_t)((size_t)g * oa_grp_sz)) : 0u,
                          lw->on_npu ? NULL : (lw->cpu_oa + (size_t)g * oa_grp_sz),
                          DS41_O_LORA, 4096u, E->oa_grp_in_b, E->oa_grp_out_b);
            for (int b = 0; b < B; b++) {
                memcpy(E->oa_buf_b + (size_t)b * 8192u + (size_t)g * DS41_O_LORA,
                       E->oa_grp_out_b + (size_t)b * DS41_O_LORA,
                       DS41_O_LORA * sizeof(float));
            }
        }
        proj_q4_t32_b(E, B, lw->on_npu, lw->va_ob, lw->cpu_ob, DS41_H, 8192u, E->oa_buf_b, E->attn_out_b);
        E->ms_dense += (now_us() - td1) / 1000.0;
    }
}

typedef struct {
    int eid;
    int ntok;
    int toks[4];
    int ranks[4];
    float w[4];
    exp_slot_t *slot;
    cold_slice_t sl[3];
    volatile int ready_mask;
} uniq_exp_t;

static void run_moe_batch(ds41_engine_t *E, int l, int B) {
    const ds41_layer_w_t *lw = &E->W.L[l];

    /* 1. Route all B tokens (exact per-position dynamic-k via shared ds41_select_layer_experts!) & deduplicate! */
    double tr0 = now_us();
    uniq_exp_t uexp[32];
    int n_uniq = 0;
    int all_active_ids[32];
    int b_top_ids[4][8];
    int b_k_act[4] = {0, 0, 0, 0};
    float b_top_w[4][8];

    for (int b = 0; b < B; b++) {
        float rlogits[DS41_N_EXPERTS], rscores[DS41_N_EXPERTS];
        cpu_job_t jr = { CJOB_BF16_MATVEC, 0, lw->gate_inp, E->x_norm_b + (size_t)b * DS41_H,
                         rlogits, DS41_N_EXPERTS, DS41_H };
        a78_pool_run(&E->pool, &jr);
        for (int e = 0; e < DS41_N_EXPERTS; e++) {
            float z = rlogits[e];
            rscores[e] = sqrtf((z > 20.0f) ? z : log1pf(expf(z)));
        }
        int k_act_b = E->top_k;
        ds41_select_layer_experts(E, l, rscores, b_top_ids[b], b_top_w[b], &k_act_b);
        b_k_act[b] = k_act_b;
        for (int k = 0; k < k_act_b; k++) {
            int eid = b_top_ids[b][k];
            int ui = -1;
            for (int u = 0; u < n_uniq; u++) if (uexp[u].eid == eid) { ui = u; break; }
            if (ui < 0) {
                ui = n_uniq++;
                memset(&uexp[ui], 0, sizeof(uexp[ui]));
                uexp[ui].eid = eid;
                all_active_ids[ui] = eid;
            }
            int ti = uexp[ui].ntok++;
            uexp[ui].toks[ti]  = b;
            uexp[ui].ranks[ti] = k;
            uexp[ui].w[ti]     = b_top_w[b][k];
        }
    }
    E->ms_router += (now_us() - tr0) / 1000.0;

    /* 2. Partition unique experts into RAM hits vs unique NVMe cold misses */
    double tio0 = now_us();
    int hit_idx[32], n_uhit = 0;
    int miss_idx[32], n_umiss = 0;
    if (E->dyn_k_batch && E->in_decode_phase) {
        for (int b = 0; b < B; b++) exp_cache_lrfu_begin_layer(&E->cache, l, b_top_ids[b], b_k_act[b]);
    } else {
        exp_cache_lrfu_begin_layer(&E->cache, l, all_active_ids, n_uniq);
    }
    if (E->in_decode_phase && B == 2) {
        if (l == 0) E->b2_rounds++;
        uint64_t slots_l = (uint64_t)(b_k_act[0] + b_k_act[1]);
        E->b2_total_slots    += slots_l;
        E->b2_union_exps     += (uint64_t)n_uniq;
        E->b2_overlap_exps   += (slots_l - (uint64_t)n_uniq);
        E->b2_layer_slots[l] += slots_l;
        E->b2_layer_union[l] += (uint64_t)n_uniq;
    }
    for (int u = 0; u < n_uniq; u++) {
        E->cache.total_lookups += (uint64_t)uexp[u].ntok;
        exp_slot_t *sl = exp_cache_find(&E->cache, l, uexp[u].eid);
        if (sl) {
            E->cache.total_hits += (uint64_t)uexp[u].ntok;
            uexp[u].slot = sl;
            hit_idx[n_uhit++] = u;
            if (E->in_decode_phase && B == 2) {
                if (uexp[u].ntok >= 2) E->b2_layer_hit_both[l]++;
                else E->b2_layer_hit_one[l]++;
            }
        } else {
            exp_slot_t *vic = exp_cache_pick_victim(&E->cache, l, all_active_ids, n_uniq);
            vic->exp_id   = -2;
            vic->hits     = 1;
            vic->last_use = ++E->cache.tick;
            uexp[u].slot  = vic;
            uint64_t exp_bytes = 0;
            for (int s = 0; s < 3; s++) {
                const ds41_exp_bank_t *eb = &E->gguf.exp_banks[l][s];
                uint64_t raw_off = eb->base_offset + (uint64_t)uexp[u].eid * eb->exp_stride;
                uint64_t al_off  = raw_off & ~(uint64_t)4095u;
                uint32_t lead    = (uint32_t)(raw_off - al_off);
                uint32_t al_len  = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
                uexp[u].sl[s] = (cold_slice_t){ E->gguf.fds_direct[eb->shard_idx], al_off, al_len, lead, (int)eb->qtype };
                vic->lead[s] = lead;
                E->cache.total_ssd_bytes += al_len;
                E->layer_ssd_bytes[l]    += al_len;
                exp_bytes += al_len;
            }
            if (E->in_decode_phase && B == 2) {
                if (uexp[u].ntok >= 2) {
                    E->b2_layer_miss_shared[l]++;
                    E->b2_dedup_bytes_saved += exp_bytes;
                } else {
                    E->b2_layer_miss_one[l]++;
                }
            }
            miss_idx[n_umiss++] = u;
        }
    }
    E->batch_uniq_exps   += (uint64_t)n_uniq;
    E->batch_uniq_hits   += (uint64_t)n_uhit;
    E->batch_uniq_misses += (uint64_t)n_umiss;

    int uring_rem = 0;
    if (n_umiss > 0) {
        for (int mi = 0; mi < n_umiss; mi++) {
            uniq_exp_t *ue = &uexp[miss_idx[mi]];
            for (int ki = 0; ki < 3; ki++) {
                const cold_slice_t *s = &ue->sl[ki];
                uint64_t tag = (uint64_t)((mi << 2) | ki);
                ds41_uring_prep_read(&E->ring_moe, s->fd, ue->slot->buf[ki], s->al_len, s->al_off, tag);
                uring_rem++;
            }
        }
    }
    E->ms_io_sub += (now_us() - tio0) / 1000.0;

    double tq0 = now_us();
    for (int b = 0; b < B; b++) quantize_q8_k_fast(E->x_norm_b + (size_t)b * DS41_H, E->xq_h_b[b], DS41_H);
    E->ms_q8x += (now_us() - tq0) / 1000.0;

    const int qt_g = (int)E->gguf.exp_banks[l][0].qtype;
    const int qt_u = (int)E->gguf.exp_banks[l][1].qtype;
    const int qt_d = (int)E->gguf.exp_banks[l][2].qtype;
    const size_t sz_g = ds41_type_row_bytes(qt_g, DS41_H) * DS41_MOE_INTER;
    const size_t sz_u = ds41_type_row_bytes(qt_u, DS41_H) * DS41_MOE_INTER;
    const size_t sz_d = ds41_type_row_bytes(qt_d, DS41_MOE_INTER) * DS41_H;
    const uint32_t off_g = 0u;
    const uint32_t off_u = (uint32_t)((sz_g + 4095u) & ~(size_t)4095u);
    const uint32_t off_d = (uint32_t)((off_u + sz_u + 4095u) & ~(size_t)4095u);

    /* Peel 1 highest-ntok (ntok >= 2) RAM hit for Hexagon v75 Q4_OP_DS41_IQ_GEMV (only when use_npu_moe!)
     * and up to 2 single-token (ntok == 1) RAM hits for 4xA55, always keeping >= 1 hit on 4xA78C! */
    int npu_hit_u = -1;
    if (E->use_npu_moe && E->npu.exp_va && n_uhit >= 3 && (n_uhit + n_umiss) >= 8) {
        int best_hi = -1, best_nt = 1;
        for (int h = 0; h < n_uhit; h++) {
            int nt = uexp[hit_idx[h]].ntok;
            if (nt > best_nt) { best_nt = nt; best_hi = h; }
        }
        if (best_hi >= 0) {
            npu_hit_u = hit_idx[best_hi];
            for (int h = best_hi; h + 1 < n_uhit; h++) hit_idx[h] = hit_idx[h + 1];
            n_uhit--;
        }
    }

    int a55_q[3], n_a55_q = 0, a55_cur = 0, a55_running = 0;
    if (E->use_a55_moe && n_uhit >= 2) {
        int new_n = 0;
        for (int h = 0; h < n_uhit; h++) {
            uniq_exp_t *ue = &uexp[hit_idx[h]];
            if (ue->ntok == 1 && n_a55_q < 2 && (n_uhit - 1 - n_a55_q) >= 1) {
                a55_q[n_a55_q++] = hit_idx[h];
            } else {
                hit_idx[new_n++] = hit_idx[h];
            }
        }
        n_uhit = new_n;
    }

    /* 3. Batched Hexagon v75 Shared Expert (1 weight pass for all B tokens) -> optional B=2..4 NPU IQ expert! */
    float *det_b = E->deterministic_merge ? (float *)calloc((size_t)B * 8u * DS41_H, sizeof(float)) : NULL;
    if (E->deterministic_merge && !det_b) {
        fprintf(stderr, "[ERR] OOM allocating det_b in run_moe_batch\n");
        E->io_fatal_error = 1;
        return;
    }
#define STORE_OR_AXPY_BATCH(TB, RK, SRC, W) do { \
    if (det_b) memcpy(det_b + ((size_t)(TB) * 8u + (size_t)(RK)) * DS41_H, (SRC), DS41_H * sizeof(float)); \
    else vec_axpy_f32(E->moe_out_b + (size_t)(TB) * DS41_H, (SRC), (W), DS41_H); \
} while (0)
    int npu_st = NPU_ST_IDLE; /* reuses NPU_ST_* FSM for batched shexp + optional B=2..4 IQ_GEMV! */
    if (lw->on_npu && lw->va_shexp_gu && lw->va_shexp_dn) {
        double td0 = now_us();
        memset(E->moe_out_b, 0, (size_t)B * DS41_H * sizeof(float));
        npu_submit_q4_t32_b(&E->npu, (uint32_t)B, lw->va_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm_b);
        npu_st = NPU_ST_SHEXP_GU;
        E->ms_dense += (now_us() - td0) / 1000.0;
    } else {
        double td0 = now_us();
        proj_q4_t32_b(E, B, 0, 0, lw->cpu_shexp_gu, DS41_MOE_INTER * 2u, DS41_H, E->x_norm_b, E->shexp_gu_b);
        for (int b = 0; b < B; b++) {
            const float *gu = E->shexp_gu_b + (size_t)b * (DS41_MOE_INTER * 2u);
            float *sh = E->shexp_h_b + (size_t)b * DS41_MOE_INTER;
            for (int i = 0; i < DS41_MOE_INTER; i++) sh[i] = silu_limit10(gu[i], gu[DS41_MOE_INTER + i]);
        }
        proj_q4_t32_b(E, B, 0, 0, lw->cpu_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h_b, E->shexp_out_b);
        memcpy(E->moe_out_b, E->shexp_out_b, (size_t)B * DS41_H * sizeof(float));
        E->ms_dense += (now_us() - td0) / 1000.0;
        if (npu_hit_u >= 0) npu_st = NPU_ST_WAIT_COPY;
    }

    /* Launch 4xA55 Stage 0 (parallel copy of npu_hit_u to uncached rpcmem) + Stage 1 (a55_q[0])! */
    int a55_did_copy = 0, npu_copy_finished = 0;
    if (npu_hit_u >= 0 || n_a55_q > 0) {
        a55_moe_job_t aj; memset(&aj, 0, sizeof(aj));
        if (npu_hit_u >= 0) {
            exp_slot_t *nsl = uexp[npu_hit_u].slot;
            aj.has_copy  = 1;
            aj.cp_src[0] = nsl->buf[0] + nsl->lead[0]; aj.cp_dst[0] = E->npu.exp_buf + off_g; aj.cp_sz[0] = sz_g;
            aj.cp_src[1] = nsl->buf[1] + nsl->lead[1]; aj.cp_dst[1] = E->npu.exp_buf + off_u; aj.cp_sz[1] = sz_u;
            aj.cp_src[2] = nsl->buf[2] + nsl->lead[2]; aj.cp_dst[2] = E->npu.exp_buf + off_d; aj.cp_sz[2] = sz_d;
            a55_did_copy = 1;
        }
        if (n_a55_q > 0) {
            uniq_exp_t *ae = &uexp[a55_q[0]];
            aj.has_exp = 1; aj.qt_g = qt_g; aj.qt_u = qt_u; aj.qt_d = qt_d;
            aj.wg = ae->slot->buf[0] + ae->slot->lead[0];
            aj.wu = ae->slot->buf[1] + ae->slot->lead[1];
            aj.wd = ae->slot->buf[2] + ae->slot->lead[2];
            aj.xq_h = E->xq_h_b[ae->toks[0]];
            aj.g_buf = E->a55_g; aj.u_buf = E->a55_u; aj.d_buf = E->a55_d;
            aj.xq_mid = E->a55_xq_mid;
        }
        a55_moe_pool_launch(&E->a55_moe, &aj);
        a55_running = 1;
    }

#define LAUNCH_A55_BATCH_NEXT() do { \
    if (!a55_running && a55_cur < n_a55_q) { \
        uniq_exp_t *_ae = &uexp[a55_q[a55_cur]]; \
        a55_moe_job_t _aj; memset(&_aj, 0, sizeof(_aj)); \
        _aj.has_exp = 1; _aj.qt_g = qt_g; _aj.qt_u = qt_u; _aj.qt_d = qt_d; \
        _aj.wg = _ae->slot->buf[0] + _ae->slot->lead[0]; \
        _aj.wu = _ae->slot->buf[1] + _ae->slot->lead[1]; \
        _aj.wd = _ae->slot->buf[2] + _ae->slot->lead[2]; \
        _aj.xq_h = E->xq_h_b[_ae->toks[0]]; \
        _aj.g_buf = E->a55_g; _aj.u_buf = E->a55_u; _aj.d_buf = E->a55_d; \
        _aj.xq_mid = E->a55_xq_mid; \
        a55_moe_pool_launch(&E->a55_moe, &_aj); \
        a55_running = 1; \
    } \
} while (0)

#define POLL_A55_BATCH() do { \
    if (a55_running && __atomic_load_n(&E->a55_moe.done_cnt, __ATOMIC_ACQUIRE) >= 4) { \
        if (a55_did_copy) npu_copy_finished = 1; \
        if (a55_cur < n_a55_q) { \
            uniq_exp_t *_ae = &uexp[a55_q[a55_cur]]; \
            STORE_OR_AXPY_BATCH(_ae->toks[0], _ae->ranks[0], E->a55_d, _ae->w[0]); \
            E->a55_exps++; \
            a55_cur++; \
        } \
        a55_running = 0; \
        LAUNCH_A55_BATCH_NEXT(); \
    } \
} while (0)

#define ADVANCE_NPU_BATCH(BLOCKING) do { \
    const uint32_t _yu_off = Q4_NPU_IO_Y_OFF + 4u * DS41_MOE_INTER * 4u; \
    for (;;) { \
        if (npu_st == NPU_ST_IDLE || npu_st == NPU_ST_DONE) break; \
        if (npu_st == NPU_ST_SHEXP_GU) { \
            q4_npu_resp_t _r = {0}; \
            if (!(BLOCKING)) { if (!npu_try_wait(&E->npu, &_r)) break; } else _r = npu_wait(&E->npu); \
            const float *_gu_all = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF); \
            for (int _b = 0; _b < B; _b++) { \
                const float *_gu = _gu_all + (size_t)_b * (DS41_MOE_INTER * 2u); \
                float *_sh = E->shexp_h_b + (size_t)_b * DS41_MOE_INTER; \
                for (int _i = 0; _i < DS41_MOE_INTER; _i++) _sh[_i] = silu_limit10(_gu[_i], _gu[DS41_MOE_INTER + _i]); \
            } \
            npu_submit_q4_t32_b(&E->npu, (uint32_t)B, lw->va_shexp_dn, DS41_H, DS41_MOE_INTER, E->shexp_h_b); \
            npu_st = NPU_ST_SHEXP_DN; \
            if (!(BLOCKING)) break; \
        } else if (npu_st == NPU_ST_SHEXP_DN) { \
            q4_npu_resp_t _r = {0}; \
            if (!(BLOCKING)) { if (!npu_try_wait(&E->npu, &_r)) break; } else _r = npu_wait(&E->npu); \
            const float *_so = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF); \
            if (det_b) { \
                memcpy(E->shexp_out_b, _so, (size_t)B * DS41_H * sizeof(float)); \
            } else { \
                for (int _b = 0; _b < B; _b++) \
                    vec_axpy_f32(E->moe_out_b + (size_t)_b * DS41_H, _so + (size_t)_b * DS41_H, 1.0f, DS41_H); \
            } \
            npu_st = (npu_hit_u >= 0) ? NPU_ST_WAIT_COPY : NPU_ST_DONE; \
        } else if (npu_st == NPU_ST_WAIT_COPY) { \
            if (a55_did_copy && !npu_copy_finished && !a55_moe_copy_ready(&E->a55_moe)) { \
                if (!(BLOCKING)) break; \
                while (!a55_moe_copy_ready(&E->a55_moe)) __asm__ volatile("yield" ::: "memory"); \
            } \
            npu_copy_finished = 1; \
            uniq_exp_t *_ne = &uexp[npu_hit_u]; \
            uint32_t _nb = (uint32_t)_ne->ntok; \
            float *_xio = (float *)(E->npu.io_buf + Q4_NPU_IO_X_OFF); \
            for (uint32_t _j = 0; _j < _nb; _j++) \
                memcpy(_xio + (size_t)_j * DS41_H, E->x_norm_b + (size_t)_ne->toks[_j] * DS41_H, DS41_H * sizeof(float)); \
            q4_npu_cmd_t _cmd = {0}; \
            _cmd.gemv.op = Q4_OP_DS41_IQ_GEMV; _cmd.gemv.in_dim = DS41_H; _cmd.gemv.batch = _nb; \
            _cmd.gemv.x_off = Q4_NPU_IO_X_OFF; \
            uint32_t _exp_inv = (uint32_t)((off_d + sz_d + 63u) & ~(size_t)63u); \
            if (_exp_inv > (uint32_t)E->npu.exp_sz) _exp_inv = (uint32_t)E->npu.exp_sz; \
            struct q4_dq_buffer _txbs[2] = { \
                { (uint32_t)E->npu.io_fd, _nb * DS41_H * 4u, Q4_NPU_IO_X_OFF, \
                  Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }, \
                { (uint32_t)E->npu.exp_fd, _exp_inv, 0u, Q4_DQ_BUF_INVAL_RECIP, {0} } \
            }; \
            if (qt_g == qt_u) { \
                _cmd.gemv.group_size = (uint32_t)qt_g; _cmd.gemv.n_mats = 2u; \
                _cmd.gemv.mats[0] = (q4_mat_desc_t){ E->npu.exp_va + off_g, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF }; \
                _cmd.gemv.mats[1] = (q4_mat_desc_t){ E->npu.exp_va + off_u, 0u, 0u, DS41_MOE_INTER, _yu_off }; \
                npu_submit(&E->npu, &_cmd, _txbs, (E->npu.exp_fd >= 0) ? 2u : 1u); \
                npu_st = NPU_ST_IQ_GU; \
            } else { \
                _cmd.gemv.group_size = (uint32_t)qt_g; _cmd.gemv.n_mats = 1u; \
                _cmd.gemv.mats[0] = (q4_mat_desc_t){ E->npu.exp_va + off_g, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF }; \
                npu_submit(&E->npu, &_cmd, _txbs, (E->npu.exp_fd >= 0) ? 2u : 1u); \
                npu_st = NPU_ST_IQ_G; \
            } \
            if (!(BLOCKING)) break; \
        } else if (npu_st == NPU_ST_IQ_G) { \
            q4_npu_resp_t _r = {0}; \
            if (!(BLOCKING)) { if (!npu_try_wait(&E->npu, &_r)) break; } else _r = npu_wait(&E->npu); \
            uniq_exp_t *_ne = &uexp[npu_hit_u]; \
            q4_npu_cmd_t _cmd = {0}; \
            _cmd.gemv.op = Q4_OP_DS41_IQ_GEMV; _cmd.gemv.in_dim = DS41_H; _cmd.gemv.batch = (uint32_t)_ne->ntok; \
            _cmd.gemv.group_size = (uint32_t)qt_u; _cmd.gemv.n_mats = 1u; _cmd.gemv.x_off = Q4_NPU_IO_X_OFF; \
            _cmd.gemv.mats[0] = (q4_mat_desc_t){ E->npu.exp_va + off_u, 0u, 0u, DS41_MOE_INTER, _yu_off }; \
            npu_submit(&E->npu, &_cmd, NULL, 0u); \
            npu_st = NPU_ST_IQ_U; \
            if (!(BLOCKING)) break; \
        } else if (npu_st == NPU_ST_IQ_GU || npu_st == NPU_ST_IQ_U) { \
            q4_npu_resp_t _r = {0}; \
            if (!(BLOCKING)) { if (!npu_try_wait(&E->npu, &_r)) break; } else _r = npu_wait(&E->npu); \
            uniq_exp_t *_ne = &uexp[npu_hit_u]; \
            uint32_t _nb = (uint32_t)_ne->ntok; \
            const float *_yg_all = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF); \
            const float *_yu_all = (const float *)(E->npu.io_buf + _yu_off); \
            float *_hm_all = (float *)(E->npu.io_buf + Q4_NPU_IO_X_OFF); \
            for (uint32_t _j = 0; _j < _nb; _j++) { \
                const float *_yg = _yg_all + (size_t)_j * DS41_MOE_INTER; \
                const float *_yu = _yu_all + (size_t)_j * DS41_MOE_INTER; \
                float *_hm = _hm_all + (size_t)_j * DS41_MOE_INTER; \
                for (int _i = 0; _i < DS41_MOE_INTER; _i++) _hm[_i] = silu_limit10(_yg[_i], _yu[_i]); \
            } \
            q4_npu_cmd_t _cmd = {0}; \
            _cmd.gemv.op = Q4_OP_DS41_IQ_GEMV; _cmd.gemv.in_dim = DS41_MOE_INTER; _cmd.gemv.batch = _nb; \
            _cmd.gemv.group_size = (uint32_t)qt_d; _cmd.gemv.n_mats = 1u; _cmd.gemv.x_off = Q4_NPU_IO_X_OFF; \
            _cmd.gemv.mats[0] = (q4_mat_desc_t){ E->npu.exp_va + off_d, 0u, 0u, DS41_H, Q4_NPU_IO_Y_OFF }; \
            struct q4_dq_buffer _txb = { (uint32_t)E->npu.io_fd, _nb * DS41_MOE_INTER * 4u, Q4_NPU_IO_X_OFF, \
                                         Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }; \
            npu_submit(&E->npu, &_cmd, &_txb, 1u); \
            npu_st = NPU_ST_IQ_DN; \
            if (!(BLOCKING)) break; \
        } else if (npu_st == NPU_ST_IQ_DN) { \
            q4_npu_resp_t _r = {0}; \
            if (!(BLOCKING)) { if (!npu_try_wait(&E->npu, &_r)) break; } else _r = npu_wait(&E->npu); \
            uniq_exp_t *_ne = &uexp[npu_hit_u]; \
            const float *_yd_all = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF); \
            for (int _j = 0; _j < _ne->ntok; _j++) \
                STORE_OR_AXPY_BATCH(_ne->toks[_j], _ne->ranks[_j], _yd_all + (size_t)_j * DS41_H, _ne->w[_j]); \
            E->npu_exps++; \
            npu_st = NPU_ST_DONE; \
            break; \
        } \
    } \
} while (0)

    /* 4. Compute unique RAM-hit experts on 4xA78C, overlapping io_uring_submit on CPU 3 with uhits[0]! */
    int io_submitted = 0;
    double th0 = now_us();
    for (int h = 0; h < n_uhit; h++) {
        uniq_exp_t *ue = &uexp[hit_idx[h]];
        exp_slot_t *sl = ue->slot;
        if (ue->ntok == 1) {
            int tb = ue->toks[0];
            iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1],
                               E->xq_h_b[tb], E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            if (h == 0 && n_umiss > 0 && !io_submitted) {
                a78_pool_launch_async(&E->pool, &jgu);
                ds41_uring_submit(&E->ring_moe, 0u);
                io_submitted = 1;
                ADVANCE_NPU_BATCH(0);
                a78_pool_join(&E->pool);
            } else {
                a78_pool_run(&E->pool, &jgu);
            }
            ADVANCE_NPU_BATCH(0);
            cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            STORE_OR_AXPY_BATCH(tb, ue->ranks[0], E->exp_d, ue->w[0]);
        } else {
            iq_bn_job_t bg = { qt_g, ue->ntok, sl->buf[0] + sl->lead[0], {0}, {0}, DS41_MOE_INTER, DS41_H };
            iq_bn_job_t bu = { qt_u, ue->ntok, sl->buf[1] + sl->lead[1], {0}, {0}, DS41_MOE_INTER, DS41_H };
            iq_bn_job_t bd = { qt_d, ue->ntok, sl->buf[2] + sl->lead[2], {0}, {0}, DS41_H, DS41_MOE_INTER };
            for (int j = 0; j < ue->ntok; j++) {
                bg.xqs[j] = E->xq_h_b[ue->toks[j]]; bg.ys[j] = E->exp_g_b + (size_t)j * DS41_MOE_INTER;
                bu.xqs[j] = E->xq_h_b[ue->toks[j]]; bu.ys[j] = E->exp_u_b + (size_t)j * DS41_MOE_INTER;
                bd.xqs[j] = E->xq_mid_b[j];         bd.ys[j] = E->exp_d_b + (size_t)j * DS41_H;
            }
            cpu_job_t jg = { CJOB_IQ_BN, 0, &bg, NULL, NULL, DS41_MOE_INTER, DS41_H };
            cpu_job_t ju = { CJOB_IQ_BN, 0, &bu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            if (h == 0 && n_umiss > 0 && !io_submitted) {
                a78_pool_launch_async(&E->pool, &jg);
                ds41_uring_submit(&E->ring_moe, 0u);
                io_submitted = 1;
                ADVANCE_NPU_BATCH(0);
                a78_pool_join(&E->pool);
            } else {
                a78_pool_run(&E->pool, &jg);
            }
            a78_pool_run(&E->pool, &ju);
            for (int j = 0; j < ue->ntok; j++) {
                const float *gp = bg.ys[j], *up = bu.ys[j];
                for (int i = 0; i < DS41_MOE_INTER; i++) E->exp_h[i] = silu_limit10(gp[i], up[i]);
                quantize_q8_k_fast(E->exp_h, E->xq_mid_b[j], DS41_MOE_INTER);
            }
            ADVANCE_NPU_BATCH(0);
            cpu_job_t jd = { CJOB_IQ_BN, 0, &bd, NULL, NULL, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            for (int j = 0; j < ue->ntok; j++)
                STORE_OR_AXPY_BATCH(ue->toks[j], ue->ranks[j], bd.ys[j], ue->w[j]);
        }
        ADVANCE_NPU_BATCH(0);
        POLL_A55_BATCH();
    }
    E->ms_moe_hit += (now_us() - th0) / 1000.0;
    if (n_umiss > 0 && !io_submitted) {
        double ts0 = now_us();
        ds41_uring_submit(&E->ring_moe, 0u);
        io_submitted = 1;
        E->ms_io_sub += (now_us() - ts0) / 1000.0;
    }
    ADVANCE_NPU_BATCH(0);

    /* 5. Out-of-order piece-wise compute of unique cold misses (weight-reused B=2..4 GEMM!) */
#define HANDLE_BMOE_CQE(UD, RES) do { \
    int _mi = (int)((UD) >> 2), _ki = (int)((UD) & 3); \
    uniq_exp_t *_cue = &uexp[miss_idx[_mi]]; \
    if (ds41_verify_or_retry_cqe(E, _cue->sl[_ki].fd, _cue->slot->buf[_ki], \
                                 _cue->sl[_ki].al_len, _cue->sl[_ki].al_off, \
                                 (RES), l, _cue->eid, _ki) == 0) { \
        _cue->ready_mask |= (1 << _ki); \
    } else { \
        _cue->slot->exp_id = -1; \
    } \
} while (0)
    int done_m[32] = {0};
    for (int done_cnt = 0; done_cnt < n_umiss && !E->io_fatal_error; done_cnt++) {
        double tw0 = now_us();
        int pick = -1;
        while (pick < 0 && !E->io_fatal_error) {
            if (uring_rem > 0) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) {
                    HANDLE_BMOE_CQE(ud, res);
                    uring_rem--; got++;
                }
                if (E->io_fatal_error) break;
                if (got == 0 && uring_rem > 0) {
                    int any = 0;
                    for (int m = 0; m < n_umiss; m++)
                        if (!done_m[m] && (uexp[miss_idx[m]].ready_mask & 1)) { any = 1; break; }
                    if (!any) ds41_uring_submit(&E->ring_moe, 1u);
                }
            }
            ADVANCE_NPU_BATCH(0);
            POLL_A55_BATCH();
            for (int m = 0; m < n_umiss; m++) if (!done_m[m] && uexp[miss_idx[m]].ready_mask == 7) { pick = m; break; }
            if (pick < 0) for (int m = 0; m < n_umiss; m++) if (!done_m[m] && (uexp[miss_idx[m]].ready_mask & 3) == 3) { pick = m; break; }
            if (pick < 0) for (int m = 0; m < n_umiss; m++) if (!done_m[m] && (uexp[miss_idx[m]].ready_mask & 1)) { pick = m; break; }
        }
        double tw1 = now_us();
        E->ms_io_wait += (tw1 - tw0) / 1000.0;
        if (E->io_fatal_error || pick < 0) break;
        done_m[pick] = 1;
        uniq_exp_t *ue = &uexp[miss_idx[pick]];
        exp_slot_t *sl = ue->slot;

        if (ue->ntok == 1) {
            int tb = ue->toks[0];
            double tc3;
            if ((ue->ready_mask & 3) == 3) {
                iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1],
                                   E->xq_h_b[tb], E->exp_g, E->exp_u, E->xq_mid, {0} };
                cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jgu);
                tc3 = now_us();
                E->ms_miss_comp += (tc3 - tw1) / 1000.0;
            } else {
                cpu_job_t jg = { CJOB_IQ, qt_g, sl->buf[0] + sl->lead[0], E->xq_h_b[tb], E->exp_g, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &jg);
                double tc1 = now_us(); E->ms_miss_comp += (tc1 - tw1) / 1000.0;
                while (!(ue->ready_mask & 2) && !E->io_fatal_error) {
                    uint64_t ud = 0; int32_t res = 0; int got = 0;
                    while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { HANDLE_BMOE_CQE(ud, res); uring_rem--; got++; }
                    ADVANCE_NPU_BATCH(0);
                    if (!got && uring_rem > 0 && !E->io_fatal_error) ds41_uring_submit(&E->ring_moe, 1u);
                }
                double tc2 = now_us(); E->ms_io_wait += (tc2 - tc1) / 1000.0;
                if (E->io_fatal_error) break;
                iq_gu_job_t uj = { qt_g, qt_u, E->fast_iq_kernel, NULL, sl->buf[1] + sl->lead[1], E->xq_h_b[tb], E->exp_g, E->exp_u, E->xq_mid, {0} };
                cpu_job_t ju = { CJOB_IQ_U_SILU, 0, &uj, NULL, NULL, DS41_MOE_INTER, DS41_H };
                a78_pool_run(&E->pool, &ju);
                tc3 = now_us(); E->ms_miss_comp += (tc3 - tc2) / 1000.0;
            }
            while (!(ue->ready_mask & 4) && !E->io_fatal_error) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { HANDLE_BMOE_CQE(ud, res); uring_rem--; got++; }
                ADVANCE_NPU_BATCH(0);
                if (!got && uring_rem > 0 && !E->io_fatal_error) ds41_uring_submit(&E->ring_moe, 1u);
            }
            double tc4 = now_us(); E->ms_io_wait += (tc4 - tc3) / 1000.0;
            if (E->io_fatal_error) break;
            cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            sl->exp_id = ue->eid;
            STORE_OR_AXPY_BATCH(tb, ue->ranks[0], E->exp_d, ue->w[0]);
            E->ms_miss_comp += (now_us() - tc4) / 1000.0;
        } else {
            iq_bn_job_t bg = { qt_g, ue->ntok, sl->buf[0] + sl->lead[0], {0}, {0}, DS41_MOE_INTER, DS41_H };
            iq_bn_job_t bu = { qt_u, ue->ntok, sl->buf[1] + sl->lead[1], {0}, {0}, DS41_MOE_INTER, DS41_H };
            iq_bn_job_t bd = { qt_d, ue->ntok, sl->buf[2] + sl->lead[2], {0}, {0}, DS41_H, DS41_MOE_INTER };
            for (int j = 0; j < ue->ntok; j++) {
                bg.xqs[j] = E->xq_h_b[ue->toks[j]]; bg.ys[j] = E->exp_g_b + (size_t)j * DS41_MOE_INTER;
                bu.xqs[j] = E->xq_h_b[ue->toks[j]]; bu.ys[j] = E->exp_u_b + (size_t)j * DS41_MOE_INTER;
                bd.xqs[j] = E->xq_mid_b[j];         bd.ys[j] = E->exp_d_b + (size_t)j * DS41_H;
            }
            cpu_job_t jg = { CJOB_IQ_BN, 0, &bg, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jg);
            double tc1 = now_us(); E->ms_miss_comp += (tc1 - tw1) / 1000.0;
            while (!(ue->ready_mask & 2) && !E->io_fatal_error) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { HANDLE_BMOE_CQE(ud, res); uring_rem--; got++; }
                ADVANCE_NPU_BATCH(0);
                if (!got && uring_rem > 0 && !E->io_fatal_error) ds41_uring_submit(&E->ring_moe, 1u);
            }
            double tc2 = now_us(); E->ms_io_wait += (tc2 - tc1) / 1000.0;
            if (E->io_fatal_error) break;
            cpu_job_t ju = { CJOB_IQ_BN, 0, &bu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &ju);
            for (int j = 0; j < ue->ntok; j++) {
                const float *gp = bg.ys[j], *up = bu.ys[j];
                for (int i = 0; i < DS41_MOE_INTER; i++) E->exp_h[i] = silu_limit10(gp[i], up[i]);
                quantize_q8_k_fast(E->exp_h, E->xq_mid_b[j], DS41_MOE_INTER);
            }
            double tc3 = now_us(); E->ms_miss_comp += (tc3 - tc2) / 1000.0;
            while (!(ue->ready_mask & 4) && !E->io_fatal_error) {
                uint64_t ud = 0; int32_t res = 0; int got = 0;
                while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { HANDLE_BMOE_CQE(ud, res); uring_rem--; got++; }
                ADVANCE_NPU_BATCH(0);
                if (!got && uring_rem > 0 && !E->io_fatal_error) ds41_uring_submit(&E->ring_moe, 1u);
            }
            double tc4 = now_us(); E->ms_io_wait += (tc4 - tc3) / 1000.0;
            if (E->io_fatal_error) break;
            cpu_job_t jd = { CJOB_IQ_BN, 0, &bd, NULL, NULL, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            sl->exp_id = ue->eid;
            for (int j = 0; j < ue->ntok; j++)
                STORE_OR_AXPY_BATCH(ue->toks[j], ue->ranks[j], bd.ys[j], ue->w[j]);
            E->ms_miss_comp += (now_us() - tc4) / 1000.0;
        }
        ADVANCE_NPU_BATCH(0);
        POLL_A55_BATCH();
    }

    if (uring_rem > 0) {
        double twa = now_us();
        while (uring_rem > 0) {
            uint64_t ud = 0; int32_t res = 0; int got = 0;
            while (ds41_uring_peek_cqe(&E->ring_moe, &ud, &res)) { HANDLE_BMOE_CQE(ud, res); uring_rem--; got++; }
            ADVANCE_NPU_BATCH(0);
            if (!got && uring_rem > 0) ds41_uring_submit(&E->ring_moe, 1u);
        }
        E->ms_io_wait += (now_us() - twa) / 1000.0;
    }
#undef HANDLE_BMOE_CQE

    /* Finish any remaining batched NPU work (shexp + B=2..4 IQ_GEMV) & 4xA55 experts */
    double thw = now_us();
    ADVANCE_NPU_BATCH(1);
    while (a55_running || a55_cur < n_a55_q) {
        if (a55_running) {
            a55_moe_pool_wait(&E->a55_moe);
            if (a55_cur < n_a55_q) {
                uniq_exp_t *ae = &uexp[a55_q[a55_cur]];
                STORE_OR_AXPY_BATCH(ae->toks[0], ae->ranks[0], E->a55_d, ae->w[0]);
                E->a55_exps++;
                a55_cur++;
            }
            a55_running = 0;
        }
        if (a55_cur < n_a55_q) {
            uniq_exp_t *ae = &uexp[a55_q[a55_cur++]];
            exp_slot_t *sl = ae->slot;
            int tb = ae->toks[0];
            iq_gu_job_t gu = { qt_g, qt_u, E->fast_iq_kernel, sl->buf[0] + sl->lead[0], sl->buf[1] + sl->lead[1],
                               E->xq_h_b[tb], E->exp_g, E->exp_u, E->xq_mid, {0} };
            cpu_job_t jgu = { CJOB_IQ_GU_SILU, 0, &gu, NULL, NULL, DS41_MOE_INTER, DS41_H };
            a78_pool_run(&E->pool, &jgu);
            cpu_job_t jd = { CJOB_IQ, qt_d, sl->buf[2] + sl->lead[2], E->xq_mid, E->exp_d, DS41_H, DS41_MOE_INTER };
            a78_pool_run(&E->pool, &jd);
            STORE_OR_AXPY_BATCH(tb, ae->ranks[0], E->exp_d, ae->w[0]);
        }
    }
    E->ms_het_wait += (now_us() - thw) / 1000.0;
    if (det_b) {
        if (!E->io_fatal_error) {
            double tdm0 = now_us();
            memcpy(E->moe_out_b, E->shexp_out_b, (size_t)B * DS41_H * sizeof(float));
            for (int b = 0; b < B; b++) {
                for (int k = 0; k < b_k_act[b]; k++) {
                    vec_axpy_f32(E->moe_out_b + (size_t)b * DS41_H,
                                 det_b + ((size_t)b * 8u + (size_t)k) * DS41_H,
                                 b_top_w[b][k], DS41_H);
                }
            }
            E->ms_merge += (now_us() - tdm0) / 1000.0;
        }
        free(det_b);
    }
#undef STORE_OR_AXPY_BATCH
#undef LAUNCH_A55_BATCH_NEXT
#undef POLL_A55_BATCH
#undef ADVANCE_NPU_BATCH
}

static void ds41_forward_batch(ds41_engine_t *E, const int32_t *hist, int start_pos, int B,
                               int prune_decoder, int compute_logits, int32_t *out_top1) {
    if (B == 1) {
        int32_t t = ds41_forward_token(E, hist, start_pos, prune_decoder, compute_logits);
        if (out_top1) out_top1[0] = t;
        return;
    }
    /* V12 Sec 4.3 Guard: never let run_moe_batch silently ignore dynamic-k / per-layer routing!
     * V14 Sec 4 Research Gate: --dyn-k-batch unlocks true per-position Fast dynamic-k B=2..4 verification! */
    if (!E->dyn_k_batch && E->in_decode_phase && (E->decode_dyn_k > 0.0f || E->has_layer_dyn_k || E->cold4_relax > 0.0f || E->force_layer_k_val > 0)) {
        static int warned_dyn_batch = 0;
        if (!warned_dyn_batch) {
            fprintf(stderr, "[WARN] ds41_forward_batch(B=%d) called under dynamic-k decode; falling back to exact sequential B=1 steps (pass --dyn-k-batch to enable batched dynamic-k)\n", B);
            warned_dyn_batch = 1;
        }
        for (int b = 0; b < B; b++) {
            int32_t t = ds41_forward_token(E, hist, start_pos + b, prune_decoder, compute_logits);
            if (out_top1) out_top1[b] = t;
            if (E->io_fatal_error) return;
        }
        return;
    }

    double te0 = now_us();
    uint8_t embd_raw[6000];
    for (int b = 0; b < B; b++) {
        int32_t tok = hist[start_pos + b];
        pread_all(E->embd_fd, embd_raw, E->embd_row_bytes, E->embd_off + (uint64_t)tok * E->embd_row_bytes);
        float *xc = E->x_cur_b + (size_t)b * DS41_H;
        ds41_dequant_q8_0(embd_raw, xc, DS41_H);
        float *Hb = E->H_b + (size_t)b * DS41_HC_DIM;
        for (int c = 0; c < 4; c++) memcpy(Hb + c * DS41_H, xc, DS41_H * sizeof(float));
    }
    E->ms_misc += (now_us() - te0) / 1000.0;

    engram_prefetch_submit_batch(E, hist, start_pos, B);

    float pre_prev[4][4];
    for (int b = 0; b < B; b++) { pre_prev[b][0] = 1.0f; pre_prev[b][1] = pre_prev[b][2] = pre_prev[b][3] = 0.0f; }
    int end_layer = prune_decoder ? 21 : DS41_N_LAYERS;

    for (int l = 0; l < end_layer; l++) {
        const ds41_layer_w_t *lw = &E->W.L[l];
        if (lw->engram_mod >= 0) run_engram_batch(E, l, B);

        double tm0 = now_us();
        float ap[4][4], apost[4][4], acomb[4][4][4];
        for (int b = 0; b < B; b++) {
            float *Hb = E->H_b + (size_t)b * DS41_HC_DIM;
            compute_hc_mixes(&E->pool, Hb, lw->hc_attn_fn, lw->hc_attn_scale, lw->hc_attn_base, ap[b], apost[b], acomb[b]);
            hc_pre_collapse(Hb, pre_prev[b], E->x_cur_b + (size_t)b * DS41_H);
            rms_norm(E->x_cur_b + (size_t)b * DS41_H, lw->attn_norm, E->x_norm_b + (size_t)b * DS41_H, DS41_H, DS41_NORM_EPS);
        }
        E->ms_mhc += (now_us() - tm0) / 1000.0;

        run_attention_batch(E, l, start_pos, B);

        double tm1 = now_us();
        float fp[4][4], fpost[4][4], fcomb[4][4][4];
        for (int b = 0; b < B; b++) {
            float *Hb  = E->H_b     + (size_t)b * DS41_HC_DIM;
            float *Htb = E->H_tmp_b + (size_t)b * DS41_HC_DIM;
            hc_post_expand(E->attn_out_b + (size_t)b * DS41_H, Hb, apost[b], acomb[b], Htb);
            memcpy(Hb, Htb, DS41_HC_DIM * sizeof(float));
            compute_hc_mixes(&E->pool, Hb, lw->hc_ffn_fn, lw->hc_ffn_scale, lw->hc_ffn_base, fp[b], fpost[b], fcomb[b]);
            memcpy(pre_prev[b], fp[b], sizeof(fp[b]));
            hc_pre_collapse(Hb, ap[b], E->x_cur_b + (size_t)b * DS41_H);
            rms_norm(E->x_cur_b + (size_t)b * DS41_H, lw->ffn_norm, E->x_norm_b + (size_t)b * DS41_H, DS41_H, DS41_NORM_EPS);
        }
        E->ms_mhc += (now_us() - tm1) / 1000.0;

        run_moe_batch(E, l, B);
        if (E->io_fatal_error) return;

        double tm2 = now_us();
        for (int b = 0; b < B; b++) {
            float *Hb  = E->H_b     + (size_t)b * DS41_HC_DIM;
            float *Htb = E->H_tmp_b + (size_t)b * DS41_HC_DIM;
            hc_post_expand(E->moe_out_b + (size_t)b * DS41_H, Hb, fpost[b], fcomb[b], Htb);
            memcpy(Hb, Htb, DS41_HC_DIM * sizeof(float));
            if (E->diag_layer_pos == start_pos + b) {
                double ss = 0.0;
                for (int d = 0; d < DS41_HC_DIM; d++) ss += (double)Hb[d] * (double)Hb[d];
                fprintf(stderr, "[LAYER_CHK] B=%d pos=%d L%02d rms=%.6f h0=%.6f\n",
                        B, start_pos + b, l, sqrt(ss / DS41_HC_DIM), Hb[0]);
            }
        }
        E->ms_mhc += (now_us() - tm2) / 1000.0;
    }

    if (!compute_logits) return;

    /* Batched Q6_TILE32_DMA 3-chunk lm_head: 11.5 ms TOTAL for all B=2..4 tokens (2.9 ms/tok!!)! */
    double th0 = now_us();
    for (int b = 0; b < B; b++) {
        hc_pre_collapse(E->H_b + (size_t)b * DS41_HC_DIM, pre_prev[b], E->x_cur_b + (size_t)b * DS41_H);
        rms_norm(E->x_cur_b + (size_t)b * DS41_H, E->W.output_norm, E->x_norm_b + (size_t)b * DS41_H, DS41_H, DS41_NORM_EPS);
    }
    memcpy(E->npu.io_buf + Q4_NPU_IO_X_OFF, E->x_norm_b, (size_t)B * DS41_H * sizeof(float));
    q4_npu_cmd_t cmd = {0};
    cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
    cmd.gemv.in_dim     = DS41_H;
    cmd.gemv.group_size = 64u | (48u << 8);
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.n_mats     = 3u;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    for (int c = 0; c < 3; c++) {
        cmd.gemv.mats[c] = (q4_mat_desc_t){ E->W.lm_va[c], E->W.lm_base[c], 0u, E->W.lm_rows[c], Q4_NPU_IO_Y_OFF };
    }
    struct q4_dq_buffer txb = {
        (uint32_t)E->npu.io_fd, (uint32_t)B * DS41_H * 4u, Q4_NPU_IO_X_OFF,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };
    q4_npu_resp_t r_lm = npu_exec_head(&E->npu, &cmd, &txb, 1, E->npu_head_spin);
    if (r_lm.status != 0) fprintf(stderr, "[ERR] npu lm_head_batch B=%d status=%d\n", B, r_lm.status);
    const q4_top_ent_t *top = (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
    if (out_top1) {
        for (int b = 0; b < B; b++) out_top1[b] = top[(size_t)b * Q4_LM_TOPK + 0u].id;
    }
    E->ms_head += (now_us() - th0) / 1000.0;
    E->ms_head_dsp += (double)r_lm.dsp_us / 1000.0;
}

/* Zero-RAM Prompt-Lookup / Suffix N-gram Self-Drafting (longest suffix match first, most recent first) */
static int spec_propose(const int32_t *hist, int cur_pos, int min_n, int max_draft, int32_t *draft) {
    if (max_draft <= 0 || cur_pos < min_n) return 0;
    if (max_draft > 3) max_draft = 3;
    int32_t last = hist[cur_pos];
    for (int n = 6; n >= min_n; n--) {
        if (cur_pos < n) continue;
        for (int i = cur_pos - 1; i >= n - 1; i--) {
            if (hist[i] != last) continue;
            int match = 1;
            for (int k = 1; k < n; k++) {
                if (hist[i - k] != hist[cur_pos - k]) { match = 0; break; }
            }
            if (!match) continue;
            int avail = cur_pos - i;
            if (avail <= 0) continue;
            int K = (avail < max_draft) ? avail : max_draft;
            for (int j = 0; j < K; j++) draft[j] = hist[i + 1 + j];
            return K;
        }
    }
    return 0;
}

static float parse_layer_val(const char *vs) {
    if (vs[0] == 'k' || vs[0] == 'K') return -(float)atoi(vs + 1);
    return (float)atof(vs);
}

static void parse_layer_dyn_k_spec(const char *spec, float out[DS41_N_LAYERS], int *has_out) {
    for (int l = 0; l < DS41_N_LAYERS; l++) out[l] = 0.0f;
    *has_out = 0;
    if (!spec || !spec[0]) return;
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", spec);
    /* Support either 40 comma-separated values OR key=val clauses like "default=0.68,0-4=k4,10-29=k3,38-39=k6" */
    if (strchr(buf, '=')) {
        char *savep = NULL;
        for (char *tok = strtok_r(buf, ",", &savep); tok; tok = strtok_r(NULL, ",", &savep)) {
            char *eq = strchr(tok, '=');
            if (!eq) continue;
            *eq = '\0';
            float val = parse_layer_val(eq + 1);
            if (strcmp(tok, "default") == 0 || strcmp(tok, "all") == 0) {
                for (int l = 0; l < DS41_N_LAYERS; l++) out[l] = val;
                *has_out = 1;
            } else {
                int l0 = -1, l1 = -1;
                if (sscanf(tok, "%d-%d", &l0, &l1) == 2) {
                    if (l0 < 0) l0 = 0;
                    if (l1 >= DS41_N_LAYERS) l1 = DS41_N_LAYERS - 1;
                    for (int l = l0; l <= l1; l++) out[l] = val;
                    *has_out = 1;
                } else if (sscanf(tok, "%d", &l0) == 1 && l0 >= 0 && l0 < DS41_N_LAYERS) {
                    out[l0] = val;
                    *has_out = 1;
                }
            }
        }
    } else {
        int idx = 0;
        char *savep = NULL;
        for (char *tok = strtok_r(buf, ",", &savep); tok && idx < DS41_N_LAYERS; tok = strtok_r(NULL, ",", &savep)) {
            out[idx++] = parse_layer_val(tok);
        }
        if (idx > 0) *has_out = 1;
    }
}

static uint64_t parse_layer_mask_spec(const char *spec) {
    if (!spec || !spec[0] || strcmp(spec, "all") == 0) return ~0ULL;
    uint64_t mask = 0;
    char buf[512];
    snprintf(buf, sizeof(buf), "%s", spec);
    char *savep = NULL;
    for (char *tok = strtok_r(buf, ",", &savep); tok; tok = strtok_r(NULL, ",", &savep)) {
        int l0 = -1, l1 = -1;
        if (sscanf(tok, "%d-%d", &l0, &l1) == 2) {
            if (l0 < 0) l0 = 0;
            if (l1 >= DS41_N_LAYERS) l1 = DS41_N_LAYERS - 1;
            for (int l = l0; l <= l1; l++) mask |= (1ULL << l);
        } else if (sscanf(tok, "%d", &l0) == 1 && l0 >= 0 && l0 < DS41_N_LAYERS) {
            mask |= (1ULL << l0);
        }
    }
    return mask;
}

#include "ds41_prefill_macro.h"
#include "ds41_serve.h"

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
    int use_sqpoll = 0; /* default OFF: CPU 3 io_uring_enter beats single A55 SQPOLL thread! */
    int use_a55_moe = 1;
    int use_npu_moe = 0; /* default 0 for B=1 (4xA78C+4xA55 hits 2.2+ tok/s); enable with --npu-moe */
    int lookahead = 0;   /* default 0: LA=0 beats LA=1 due to single-core io_uring_submit cost */
    int prefill_batch = 4; /* V7 batched B=4 prefill fallback when --prefill-macro 0 */
    int prefill_macro = 2048; /* V8 layer-by-layer Macro-Batch prefill (0 = V7 B=4 fallback) */
    int use_hmx_prefill = 1;  /* V8 Direct FP16 HMX Dense during Macro-Batch prefill */
    int use_hmx_dec_mqa = 1;  /* V8d Direct FP16 HMX MQA for B=1 long-context decode */
    int prefill_bench = 0;    /* >0: build synthetic N-token architecture prompt for prefill benchmarking */
    int use_spec = 0;    /* V7 100% lossless Prompt-Lookup + N-gram speculative decode */
    int spec_max = 3;    /* max draft tokens per step (B <= spec_max + 1 <= 4) */
    int spec_min_n = 3;  /* minimum n-gram match length (3-gram avoids false triggers on short prompts) */
    int probe_lookahead = 0;
    const char *trace_dir = NULL;
    const char *replay_tokens_path = NULL;
    int verify_batch = 1;
    int diag_layer_pos = -1;
    int verify_rollback_test = 0;
    int cache_policy = 0; /* 0 = alru (V8d), 1 = lrfu (V10 Causal Ghost-LRFU) */
    int a55_min_k = 5;    /* V8d default 5; V10-A decouples to 2/3/4 */
    int a55_max_exp = 1;  /* V8d default 1; V10-A tests 2-expert async queue */
    int fast_iq_kernel = 0; /* V10-B toggle */
    int lookahead_gate = 0; /* V10-C per-layer precision gate toggle */
    int a78_lookahead = 0;  /* V10-C 4xA78C lookahead + async A55 ring_pref submit */
    int pipe_hmx_mqa = 0;   /* V10-D pipelined HMX MQA FP16->F32+DeRoPE with NPU attn_o_a */
    int decode_top_k = -1;  /* V11: -1 inherits --top-k; >=2 switches after prefill */
    float decode_dyn_k = 0.0f; /* V11: >0 enables dynamic k in {2,3,4,6} after prefill */
    const char *eval_nll_path = NULL;
    const char *eval_nll_out = NULL;
    int nll_prefix_toks = 64;
    int serve_port = 0;
    const char *serve_bind = "127.0.0.1";
    const char *mode_preset = NULL;
    int serve_incr_max = 16; /* V13: Sec 4D proved suffix_macro beats incr_B4 by 1.6-2.7x from delta>=32 (keep <=16 on incr_B4) */
    int prefill_qd = 6;
    int prefill_hmx_qfix = 1; /* V12 default ON (-2.26 s warm 309t, 0 regression 2K); disable via --no-prefill-hmx-qfix */
    int profile_prefill = 0;
    int cold_pipe = 0;
    int deterministic_merge = 0;
    int profile_layers = 0;
    int a55_smart = 0;
    int a55_part_gu = 0;       /* V13 Priority 2B: 0=off, 2..9 = partial gate/up block work-stealing cap */
    int a55_part_gu_mode = 1;  /* 1=full-hit only, 2=full-hit+1-miss, 3=any */
    int npu_head_spin = 1;     /* V13: usleep(9ms)+spin dq_read_nb on lm_head (-0.65ms FastRPC wakeup) */
    int tok_legacy = 0;        /* V13: 0=exact GGUF BPE (default), 1=V12 greedy rollback */
    int verify_suffix_macro = -1; /* V13/V14: >=1 compares incr_B4 vs suffix_macro vs full_macro from split_pos */
    int suffix_order = 0;         /* V14-D: 0..5 permutation of (incr, suffix, full) */
    int suffix_verify_steps = 32; /* V14-D: continuation decode steps to verify & time */
    int suffix_lrfu_mode = 0;     /* V14-D: 0=keep, 1=rebuild, 2=causal replay */
    int profile_prefill_layers = 0;
    int probe_head_modes = 0;     /* V14-A: controlled 3-mat vs 3x1-mat vs warm-3-mat + next dense probe */
    int parity_digest = 0;        /* V14-E: raw-byte FNV-1a digest of H, full logits, routed expert IDs */
    int force_zero_hit = 0;
    int dyn_k_batch = 0;          /* V14-F: enable true per-position Fast dynamic-k inside B=2..4 batch */
    int v14_ob_mhc = -1, v14_early_io = -1, v14_ffn_mhc = -1, v14_eng_overlap = -1, v14_interleave = -1;
    int mode_v14_ob = 0, mode_v14_io = 0, mode_v14_fm = 0, mode_v14_eg = 0, mode_v14_il = 0;
    const char *prompt_file = NULL;
    char *prompt_file_buf = NULL;
    int dump_logits_pos = -1;
    const char *layer_dyn_k_spec = NULL;
    int dyn_k_min = 2;
    int force_layer_k_l0 = -1, force_layer_k_l1 = -1, force_layer_k_val = 0;
    float cold4_relax = 0.0f;
    const char *cold4_layers_spec = NULL;
    int inject_short_read = 0;
    int inject_short_read_prefill = 0;
    int inject_short_read_perm = 0;
    size_t cache_mb = 8750; /* 26 slots/layer = 1040 slots in 8.38 GiB RAM (~900 MiB headroom) */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) gguf_dir = argv[++i];
        else if (strcmp(argv[i], "--dense") == 0 && i + 1 < argc) dense_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--npu-layers") == 0 && i + 1 < argc) npu_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--decode-top-k") == 0 && i + 1 < argc) decode_top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--decode-dyn-k") == 0 && i + 1 < argc) decode_dyn_k = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cache-policy") == 0 && i + 1 < argc) {
            const char *cp = argv[++i];
            if (strcmp(cp, "lrfu") == 0) cache_policy = 1;
            else cache_policy = 0;
        }
        else if (strcmp(argv[i], "--a55-min-k") == 0 && i + 1 < argc) a55_min_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--a55-max-exp") == 0 && i + 1 < argc) a55_max_exp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fast-iq-kernel") == 0) fast_iq_kernel = 1;
        else if (strcmp(argv[i], "--no-fast-iq-kernel") == 0) fast_iq_kernel = 0;
        else if (strcmp(argv[i], "--lookahead-gate") == 0) lookahead_gate = 1;
        else if (strcmp(argv[i], "--a78-lookahead") == 0) a78_lookahead = 1;
        else if (strcmp(argv[i], "--no-a78-lookahead") == 0) a78_lookahead = 0;
        else if (strcmp(argv[i], "--pipe-hmx-mqa") == 0) pipe_hmx_mqa = 1;
        else if (strcmp(argv[i], "--no-pipe-hmx-mqa") == 0) pipe_hmx_mqa = 0;
        else if (strcmp(argv[i], "--eval-nll") == 0 && i + 1 < argc) eval_nll_path = argv[++i];
        else if (strcmp(argv[i], "--eval-nll-out") == 0 && i + 1 < argc) eval_nll_out = argv[++i];
        else if (strcmp(argv[i], "--nll-prefix-toks") == 0 && i + 1 < argc) nll_prefix_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) serve_bind = argv[++i];
        else if (strcmp(argv[i], "--serve-incr-max") == 0 && i + 1 < argc) serve_incr_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-qd") == 0 && i + 1 < argc) prefill_qd = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-hmx-qfix") == 0) prefill_hmx_qfix = 1;
        else if (strcmp(argv[i], "--no-prefill-hmx-qfix") == 0) prefill_hmx_qfix = 0;
        else if (strcmp(argv[i], "--profile-prefill") == 0) profile_prefill = 1;
        else if (strcmp(argv[i], "--profile-prefill-layers") == 0) { profile_prefill = 1; profile_prefill_layers = 1; }
        else if (strcmp(argv[i], "--suffix-lrfu-mode") == 0 && i + 1 < argc) suffix_lrfu_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--suffix-order") == 0 && i + 1 < argc) suffix_order = atoi(argv[++i]);
        else if (strcmp(argv[i], "--suffix-verify-steps") == 0 && i + 1 < argc) suffix_verify_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--probe-head-modes") == 0) probe_head_modes = 1;
        else if (strcmp(argv[i], "--parity-digest") == 0) parity_digest = 1;
        else if (strcmp(argv[i], "--force-zero-hit") == 0) force_zero_hit = 1;
        else if (strcmp(argv[i], "--dyn-k-batch") == 0) dyn_k_batch = 1;
        else if (strcmp(argv[i], "--v14-ob-mhc") == 0) v14_ob_mhc = 1;
        else if (strcmp(argv[i], "--no-v14-ob-mhc") == 0) v14_ob_mhc = 0;
        else if (strcmp(argv[i], "--v14-early-io") == 0) v14_early_io = 1;
        else if (strcmp(argv[i], "--no-v14-early-io") == 0) v14_early_io = 0;
        else if (strcmp(argv[i], "--v14-ffn-mhc") == 0) v14_ffn_mhc = 1;
        else if (strcmp(argv[i], "--no-v14-ffn-mhc") == 0) v14_ffn_mhc = 0;
        else if (strcmp(argv[i], "--v14-eng-overlap") == 0) v14_eng_overlap = 1;
        else if (strcmp(argv[i], "--no-v14-eng-overlap") == 0) v14_eng_overlap = 0;
        else if (strcmp(argv[i], "--v14-interleave") == 0 && i + 1 < argc) v14_interleave = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cold-pipe") == 0) cold_pipe = 1;
        else if (strcmp(argv[i], "--no-cold-pipe") == 0) cold_pipe = 0;
        else if (strcmp(argv[i], "--deterministic-merge") == 0) deterministic_merge = 1;
        else if (strcmp(argv[i], "--profile-layers") == 0) profile_layers = 1;
        else if (strcmp(argv[i], "--a55-smart") == 0 && i + 1 < argc) a55_smart = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dump-logits-pos") == 0 && i + 1 < argc) dump_logits_pos = atoi(argv[++i]);
        else if (strcmp(argv[i], "--layer-dyn-k") == 0 && i + 1 < argc) layer_dyn_k_spec = argv[++i];
        else if (strcmp(argv[i], "--dyn-k-min") == 0 && i + 1 < argc) dyn_k_min = atoi(argv[++i]);
        else if (strcmp(argv[i], "--force-layer-k") == 0 && i + 1 < argc) {
            const char *fs = argv[++i];
            int a = -1, b = -1, kv = 0;
            if (sscanf(fs, "%d-%d:%d", &a, &b, &kv) == 3) { force_layer_k_l0 = a; force_layer_k_l1 = b; force_layer_k_val = kv; }
            else if (sscanf(fs, "%d:%d", &a, &kv) == 2) { force_layer_k_l0 = a; force_layer_k_l1 = a; force_layer_k_val = kv; }
        }
        else if (strcmp(argv[i], "--cold4-relax") == 0 && i + 1 < argc) cold4_relax = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cold4-layers") == 0 && i + 1 < argc) cold4_layers_spec = argv[++i];
        else if (strcmp(argv[i], "--inject-short-read") == 0 && i + 1 < argc) inject_short_read = atoi(argv[++i]);
        else if (strcmp(argv[i], "--inject-short-read-prefill") == 0 && i + 1 < argc) inject_short_read_prefill = atoi(argv[++i]);
        else if (strcmp(argv[i], "--inject-short-read-perm") == 0) inject_short_read_perm = 1;
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode_preset = argv[++i];
            ds41_mode_cfg_t mc;
            if (ds41_parse_mode_preset(mode_preset, &mc) != 0) {
                fprintf(stderr, "[ERR] Unknown --mode '%s' (expected standard, fast, fast-cold4, fast-v11, fast-k4, turbo-k3, v8d-baseline)\n", mode_preset);
                return 1;
            }
            static char mode_ldk_buf[96];
            static char mode_c4l_buf[48];
            top_k        = 6;
            decode_top_k     = mc.decode_top_k;
            decode_dyn_k     = mc.decode_dyn_k;
            a55_min_k        = mc.a55_min_k;
            a55_smart        = mc.a55_smart;
            a55_part_gu      = mc.a55_part_gu;
            a55_part_gu_mode = mc.a55_part_gu_mode;
            mode_v14_ob      = mc.v14_ob_mhc;
            mode_v14_io      = mc.v14_early_io;
            mode_v14_fm      = mc.v14_ffn_mhc;
            mode_v14_eg      = mc.v14_eng_overlap;
            mode_v14_il      = mc.v14_interleave;
            dyn_k_min        = mc.dyn_k_min;
            cold4_relax  = mc.cold4_relax;
            snprintf(mode_ldk_buf, sizeof(mode_ldk_buf), "%s", mc.layer_dyn_k);
            snprintf(mode_c4l_buf, sizeof(mode_c4l_buf), "%s", mc.cold4_layers);
            layer_dyn_k_spec  = mode_ldk_buf[0] ? mode_ldk_buf : NULL;
            cold4_layers_spec = mode_c4l_buf[0] ? mode_c4l_buf : NULL;
            cache_policy = mc.cache_policy;
            pipe_hmx_mqa = mc.pipe_hmx_mqa;
            lookahead    = mc.lookahead;
        }
        else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) cache_mb = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--io-threads") == 0 && i + 1 < argc) io_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--io-uring") == 0) use_uring_moe = 1;
        else if (strcmp(argv[i], "--a55-io") == 0) use_uring_moe = 0;
        else if (strcmp(argv[i], "--sqpoll") == 0) use_sqpoll = 1;
        else if (strcmp(argv[i], "--no-sqpoll") == 0) use_sqpoll = 0;
        else if (strcmp(argv[i], "--a55-moe") == 0) use_a55_moe = 1;
        else if (strcmp(argv[i], "--no-a55-moe") == 0) use_a55_moe = 0;
        else if (strcmp(argv[i], "--a55-part-gu") == 0 && i + 1 < argc) a55_part_gu = atoi(argv[++i]);
        else if (strcmp(argv[i], "--a55-part-gu-mode") == 0 && i + 1 < argc) a55_part_gu_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--npu-head-spin") == 0) npu_head_spin = 1;
        else if (strcmp(argv[i], "--no-npu-head-spin") == 0) npu_head_spin = 0;
        else if (strcmp(argv[i], "--tok-legacy") == 0) tok_legacy = 1;
        else if (strcmp(argv[i], "--verify-suffix-macro") == 0 && i + 1 < argc) verify_suffix_macro = atoi(argv[++i]);
        else if (strcmp(argv[i], "--npu-moe") == 0) use_npu_moe = 1;
        else if (strcmp(argv[i], "--no-npu-moe") == 0) use_npu_moe = 0;
        else if (strcmp(argv[i], "--lookahead") == 0 && i + 1 < argc) lookahead = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-batch") == 0 && i + 1 < argc) prefill_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-macro") == 0 && i + 1 < argc) prefill_macro = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hmx-prefill") == 0) use_hmx_prefill = 1;
        else if (strcmp(argv[i], "--no-hmx-prefill") == 0) use_hmx_prefill = 0;
        else if (strcmp(argv[i], "--hmx-dec-mqa") == 0) use_hmx_dec_mqa = 1;
        else if (strcmp(argv[i], "--no-hmx-dec-mqa") == 0) use_hmx_dec_mqa = 0;
        else if (strcmp(argv[i], "--prefill-bench") == 0 && i + 1 < argc) prefill_bench = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spec") == 0) use_spec = 1;
        else if (strcmp(argv[i], "--no-spec") == 0) use_spec = 0;
        else if (strcmp(argv[i], "--spec-max") == 0 && i + 1 < argc) spec_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spec-min-n") == 0 && i + 1 < argc) spec_min_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--probe-lookahead") == 0) probe_lookahead = 1;
        else if (strcmp(argv[i], "--trace-dir") == 0 && i + 1 < argc) trace_dir = argv[++i];
        else if (strcmp(argv[i], "--replay-tokens") == 0 && i + 1 < argc) replay_tokens_path = argv[++i];
        else if (strcmp(argv[i], "--verify-batch") == 0 && i + 1 < argc) verify_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--diag-layer-pos") == 0 && i + 1 < argc) diag_layer_pos = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify-rollback-test") == 0) verify_rollback_test = 1;
        else if (strcmp(argv[i], "--no-engram") == 0) use_engram = 0;
        else if (strcmp(argv[i], "--think") == 0) think_mode = 1;
        else if (strcmp(argv[i], "--debug") == 0) debug = 1;
    }
    if (prefill_batch < 1) prefill_batch = 1;
    if (prefill_batch > 4) prefill_batch = 4;
    if (verify_batch < 1) verify_batch = 1;
    if (verify_batch > 4) verify_batch = 4;
    if (prefill_bench > 0 && prefill_bench + n_gen + 64 > max_ctx) max_ctx = prefill_bench + n_gen + 64;
    if (spec_max < 1) spec_max = 1;
    if (spec_max > 3) spec_max = 3;
    if (decode_top_k == 1) {
        fprintf(stderr, "[ERR] --decode-top-k 1 is disabled until prefill/decode k=1 normalization is unified (use 2..6).\n");
        return 1;
    }
    if (decode_top_k > 6) decode_top_k = 6;
    if (a55_min_k < 1) a55_min_k = 1;
    if (a55_max_exp < 1) a55_max_exp = 1;
    if (a55_max_exp > 2) a55_max_exp = 2;
    if (!gguf_dir || !dense_path) {
        fprintf(stderr, "Usage: %s --dir <gguf_dir> --dense <ds41_dense_t32.bin> [--prompt ...] [-n 32] [--npu-layers 28] [--top-k 6] [--cache-mb 7800] [--no-engram]\n", argv[0]);
        return 1;
    }

    ds41_replay_tokens_t rtoks;
    memset(&rtoks, 0, sizeof(rtoks));
    if (replay_tokens_path) {
        if (ds41_load_replay_tokens(replay_tokens_path, &rtoks) != 0) return 1;
        if ((int)(rtoks.meta.n_prompt + rtoks.meta.n_emitted + 16u) > max_ctx)
            max_ctx = (int)(rtoks.meta.n_prompt + rtoks.meta.n_emitted + 16u);
    }

    printf("===========================================================================\n");
    printf(" VENTUNO Q Bare-Metal DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS)\n");
    printf("===========================================================================\n");

    if (prompt_file) {
        FILE *pfp = fopen(prompt_file, "rb");
        if (!pfp) { fprintf(stderr, "[ERR] Cannot open --prompt-file '%s'\n", prompt_file); return 1; }
        fseek(pfp, 0, SEEK_END);
        long psz = ftell(pfp);
        fseek(pfp, 0, SEEK_SET);
        if (psz < 0) psz = 0;
        prompt_file_buf = (char *)malloc((size_t)psz + 1u);
        size_t nr = fread(prompt_file_buf, 1, (size_t)psz, pfp);
        prompt_file_buf[nr] = '\0';
        fclose(pfp);
        prompt = prompt_file_buf;
    }

    ds41_engine_t *E = (ds41_engine_t *)calloc(1, sizeof(ds41_engine_t));
    E->top_k = top_k;
    E->use_engram = use_engram;
    E->debug = debug;
    E->use_uring_moe = use_uring_moe;
    E->use_a55_moe = use_a55_moe;
    E->use_npu_moe = use_npu_moe;
    E->lookahead = lookahead;
    E->probe_lookahead = probe_lookahead;
    E->use_hmx_prefill = use_hmx_prefill;
    E->use_hmx_dec_mqa = use_hmx_dec_mqa;
    E->diag_layer_pos  = diag_layer_pos;
    E->a55_min_k       = a55_min_k;
    E->a55_max_exp     = a55_max_exp;
    E->fast_iq_kernel  = fast_iq_kernel;
    E->lookahead_gate  = lookahead_gate;
    E->a78_lookahead   = a78_lookahead;
    E->pipe_hmx_mqa    = pipe_hmx_mqa;
    E->decode_dyn_k    = decode_dyn_k;
    E->prefill_qd      = prefill_qd;
    E->prefill_hmx_qfix = prefill_hmx_qfix;
    E->profile_prefill = profile_prefill;
    E->profile_prefill_layers = profile_prefill_layers;
    E->cold_pipe       = cold_pipe;
    E->deterministic_merge = deterministic_merge;
    E->profile_layers  = profile_layers;
    E->a55_smart       = a55_smart;
    E->a55_part_gu     = a55_part_gu;
    E->a55_part_gu_mode = a55_part_gu_mode;
    E->npu_head_spin   = npu_head_spin;
    E->dump_logits_pos = dump_logits_pos;
    E->parity_digest   = parity_digest;
    E->force_zero_hit  = force_zero_hit;
    E->dyn_k_batch     = dyn_k_batch;
    {
        const char *ob_env  = getenv("DS41_V14_OB_MHC");
        const char *io_env  = getenv("DS41_V14_EARLY_IO");
        const char *fm_env  = getenv("DS41_V14_FFN_MHC");
        const char *eg_env  = getenv("DS41_V14_ENG_OVERLAP");
        const char *il_env  = getenv("DS41_V14_INTERLEAVE");
        const char *slm_env = getenv("DS41_SUFFIX_LRFU_MODE");
        E->v14_ob_mhc      = (v14_ob_mhc >= 0) ? v14_ob_mhc : (ob_env ? !strcmp(ob_env, "1") : mode_v14_ob);
        E->v14_early_io    = (v14_early_io >= 0) ? v14_early_io : (io_env ? !strcmp(io_env, "1") : mode_v14_io);
        E->v14_ffn_mhc     = (v14_ffn_mhc >= 0) ? v14_ffn_mhc : (fm_env ? !strcmp(fm_env, "1") : mode_v14_fm);
        E->v14_eng_overlap = (v14_eng_overlap >= 0) ? v14_eng_overlap : (eg_env ? !strcmp(eg_env, "1") : mode_v14_eg);
        E->v14_interleave  = (v14_interleave >= 0) ? v14_interleave : (il_env ? atoi(il_env) : mode_v14_il);
        if (E->v14_interleave < 0 || E->v14_interleave > 2) E->v14_interleave = 0;
        E->suffix_lrfu_mode = (suffix_lrfu_mode != 0) ? suffix_lrfu_mode : (slm_env ? atoi(slm_env) : 0);
        if (E->suffix_lrfu_mode < 0 || E->suffix_lrfu_mode > 2) E->suffix_lrfu_mode = 0;
        fprintf(stderr, "[V14] ob_mhc=%d early_io=%d ffn_mhc=%d eng_overlap=%d interleave=%d suffix_lrfu=%d dyn_k_batch=%d parity_digest=%d\n",
                E->v14_ob_mhc, E->v14_early_io, E->v14_ffn_mhc, E->v14_eng_overlap,
                E->v14_interleave, E->suffix_lrfu_mode, E->dyn_k_batch, E->parity_digest);
    }
    E->force_layer_k_l0 = force_layer_k_l0;
    E->force_layer_k_l1 = force_layer_k_l1;
    E->force_layer_k_val = force_layer_k_val;
    E->dyn_k_min       = dyn_k_min;
    E->cold4_relax     = cold4_relax;
    E->cold4_layer_mask = parse_layer_mask_spec(cold4_layers_spec);
    E->inject_short_read_perm = inject_short_read_perm;
    if (layer_dyn_k_spec) parse_layer_dyn_k_spec(layer_dyn_k_spec, E->layer_dyn_k, &E->has_layer_dyn_k);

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
    E->meta.use_legacy_greedy = tok_legacy;
    printf("[INIT] Meta loaded: vocab=%u, merges=%u, tok=%s, bos=%u, eos=%u, engram_hash=%s\n",
           E->meta.vocab_size, E->meta.n_merges, E->meta.use_legacy_greedy ? "legacy_greedy" : "gguf_bpe",
           E->meta.bos_id, E->meta.eos_id, E->meta.has_engram ? "YES" : "NO");

    if (npu_init(&E->npu) != 0) { fprintf(stderr, "Hexagon v75 NPU init failed!\n"); return 5; }
    if (E->use_npu_moe || prefill_batch > 1 || use_spec) {
        if (npu_alloc_exp_staging(&E->npu, 20u * 1024u * 1024u) != 0) {
            if (npu_alloc_exp_staging(&E->npu, 11u * 1024u * 1024u) != 0) {
                fprintf(stderr, "[WARN] Uncached NPU staging alloc failed; disabling NPU MoE\n");
                E->use_npu_moe = 0;
            }
        }
    }
    if (load_dense_weights(dense_path, &E->npu, npu_layers, &E->W) != 0) return 6;
    ds41_npu_diag_print(E, "INIT");
    if (probe_head_modes) {
        ds41_probe_head_modes(E);
        npu_destroy(&E->npu);
        ds41_meta_free(&E->meta);
        ds41_gguf_close(&E->gguf);
        free(prompt_file_buf);
        free(E);
        return 0;
    }
    if (exp_cache_init(&E->cache, &E->gguf, cache_mb) != 0) return 7;
    E->cache.policy = cache_policy;
    if (ds41_uring_init_ex(&E->ring, 256, use_sqpoll, 5) != 0) { fprintf(stderr, "io_uring init failed!\n"); return 8; }
    if (ds41_uring_init_ex(&E->ring_moe, 128, use_sqpoll, 4) != 0) { fprintf(stderr, "io_uring moe init failed!\n"); return 8; }
    if (ds41_uring_init_ex(&E->ring_pref, 32, 0, -1) != 0) { fprintf(stderr, "io_uring pref init failed!\n"); return 8; }
    printf("[INIT] io_uring: engram_sqpoll=%d moe_sqpoll=%d | a55_moe=%d npu_moe=%d lookahead=%d prefill_B=%d spec=%d(max=%d,n>=%d)\n",
           E->ring.sqpoll, E->ring_moe.sqpoll, E->use_a55_moe, E->use_npu_moe, E->lookahead,
           prefill_batch, use_spec, spec_max, spec_min_n);
    ds41_kv_init(&E->kv, max_ctx);
    a78_pool_init(&E->pool, 4);
    /* Parallel pre-fault of 8.38 GiB expert RAM cache arena at [INIT] (eliminates 5.5s first-prompt page-fault tax!) */
    {
        par_prefault_ctx_t pfc = { E->cache.arena, E->cache.arena_bytes };
        cpu_job_t jpf = { CJOB_PARALLEL_FN, 0, (const void *)par_prefault_fn, &pfc, NULL, 0, 0 };
        a78_pool_run(&E->pool, &jpf);
    }
    if (E->use_a55_moe || E->use_npu_moe || E->lookahead > 0 || E->npu.exp_va) a55_moe_pool_init(&E->a55_moe);
    if (!E->use_uring_moe) a55_io_pool_init(&E->io_pool, io_threads);

    /* Allocate exact-size zero-pollution lookahead prefetch buffers (3 qtype buckets x 2 slots x 3 slices) */
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        for (int s = 0; s < 3; s++) {
            int b = qtype_to_bucket(E->gguf.exp_banks[l][s].qtype);
            if (b >= 0 && E->pref_cap[b] == 0) E->pref_cap[b] = E->cache.slice_cap[l][s];
        }
    }
    if (E->lookahead > 0) {
        for (int b = 0; b < 3; b++) {
            if (E->pref_cap[b] == 0) continue;
            for (int p = 0; p < 2; p++)
                for (int s = 0; s < 3; s++)
                    E->pref_pool[b][p][s] = (uint8_t *)alloc_4k(E->pref_cap[b]);
        }
    }
    E->pref_x     = (float *)alloc_4k(DS41_H * sizeof(float));
    E->a55_g      = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->a55_u      = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    E->a55_d      = (float *)alloc_4k(DS41_H * sizeof(float));
    E->a55_xq_mid = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    E->cold_g     = (float *)alloc_4k(8u * DS41_MOE_INTER * sizeof(float));
    E->cold_u     = (float *)alloc_4k(8u * DS41_MOE_INTER * sizeof(float));
    E->cold_xq    = (ds41_block_q8_k_t *)alloc_4k(8u * (DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    E->det_exp_d  = (float *)alloc_4k(8u * DS41_H * sizeof(float));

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

    /* V7 Batched B=1..4 scratch & exact speculative KV rollback buffers (~13 MiB total) */
    E->H_b             = (float *)alloc_4k(4u * DS41_HC_DIM * sizeof(float));
    E->H_tmp_b         = (float *)alloc_4k(4u * DS41_HC_DIM * sizeof(float));
    E->x_cur_b         = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->x_norm_b        = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->qr_b            = (float *)alloc_4k(4u * DS41_Q_LORA * sizeof(float));
    E->q_all_b         = (float *)alloc_4k(4u * DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    E->kv_vec_b        = (float *)alloc_4k(4u * DS41_HEAD_DIM * sizeof(float));
    E->attn_o_b        = (float *)alloc_4k(4u * DS41_N_HEADS * DS41_HEAD_DIM * sizeof(float));
    E->oa_buf_b        = (float *)alloc_4k(4u * 8192u * sizeof(float));
    E->attn_out_b      = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->oa_grp_in_b     = (float *)alloc_4k(4u * 4096u * sizeof(float));
    E->oa_grp_out_b    = (float *)alloc_4k(4u * DS41_O_LORA * sizeof(float));
    E->shexp_gu_b      = (float *)alloc_4k(4u * DS41_MOE_INTER * 2u * sizeof(float));
    E->shexp_h_b       = (float *)alloc_4k(4u * DS41_MOE_INTER * sizeof(float));
    E->shexp_out_b     = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->moe_out_b       = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->exp_g_b         = (float *)alloc_4k(4u * DS41_MOE_INTER * sizeof(float));
    E->exp_u_b         = (float *)alloc_4k(4u * DS41_MOE_INTER * sizeof(float));
    E->exp_d_b         = (float *)alloc_4k(4u * DS41_H * sizeof(float));
    E->engram_rows_b[0]= (float *)alloc_4k(4u * 6144u * sizeof(float));
    E->engram_rows_b[1]= (float *)alloc_4k(4u * 6144u * sizeof(float));
    E->engram_kv_out_b = (float *)alloc_4k(4u * 25600u * sizeof(float));
    E->engram_io_b     = (uint8_t *)alloc_4k(4u * 48u * 8192u);
    for (int b = 0; b < 4; b++) {
        E->xq_h_b[b]      = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
        E->xq_mid_b[b]    = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
        E->kv_act_b[b]    = (float *)alloc_4k((size_t)(DS41_SWA_WIN + DS41_IDX_TOPK) * DS41_HEAD_DIM * sizeof(float));
        E->cand_mask_b[b] = (uint8_t *)calloc((size_t)max_ctx, 1);
    }
    E->spec_st_kv   = (float *)calloc(4u * DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM, sizeof(float));
    E->spec_st_sc   = (float *)calloc(4u * DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM, sizeof(float));
    E->spec_win_bak = (uint16_t *)calloc(3u * DS41_N_LAYERS * DS41_HEAD_DIM, sizeof(uint16_t));
    if (trace_dir) ds41_trace_init(&E->trace, trace_dir, n_gen + 64, E->cache.slots_per_layer);
    printf("[INIT] Ready in %.2f s (top_k=%d, dec_k=%d, dyn_k=%.2f, cache=%s, a55_min_k=%d, a55_max=%d, fast_iq=%d, la_gate=%d, engram=%s, hmx_dec_mqa=%d)\n\n",
           (now_us() - t_boot) / 1e6, E->top_k, (decode_top_k > 0 ? decode_top_k : E->top_k),
           E->decode_dyn_k, E->cache.policy == 1 ? "lrfu" : "alru",
           E->a55_min_k, E->a55_max_exp, E->fast_iq_kernel, E->lookahead_gate,
           E->use_engram ? "ON" : "OFF", E->use_hmx_dec_mqa);

    /* Embedded HTTP/1.1 + OpenAI-Compatible SSE Server & Web Chat UI (--serve <port>) */
    if (serve_port > 0) {
        ds41_mode_cfg_t init_mode;
        memset(&init_mode, 0, sizeof(init_mode));
        init_mode.decode_top_k = (decode_top_k > 0) ? decode_top_k : E->top_k;
        init_mode.decode_dyn_k = E->decode_dyn_k;
        init_mode.a55_min_k    = E->a55_min_k;
        init_mode.a55_smart    = E->a55_smart;
        init_mode.dyn_k_min    = E->dyn_k_min;
        init_mode.cold4_relax  = E->cold4_relax;
        if (layer_dyn_k_spec && layer_dyn_k_spec[0])
            snprintf(init_mode.layer_dyn_k, sizeof(init_mode.layer_dyn_k), "%s", layer_dyn_k_spec);
        if (cold4_layers_spec && cold4_layers_spec[0])
            snprintf(init_mode.cold4_layers, sizeof(init_mode.cold4_layers), "%s", cold4_layers_spec);
        init_mode.cache_policy = E->cache.policy;
        init_mode.pipe_hmx_mqa = E->pipe_hmx_mqa;
        init_mode.lookahead    = E->lookahead;
        if (mode_preset && mode_preset[0]) {
            ds41_mode_cfg_t tmp_mc;
            if (ds41_parse_mode_preset(mode_preset, &tmp_mc) == 0)
                snprintf(init_mode.name, sizeof(init_mode.name), "%s", tmp_mc.name);
            else
                snprintf(init_mode.name, sizeof(init_mode.name), "%s", mode_preset);
        } else if (init_mode.cold4_relax > 0.0f) {
            snprintf(init_mode.name, sizeof(init_mode.name), "fast-cold4");
        } else if (init_mode.layer_dyn_k[0]) {
            snprintf(init_mode.name, sizeof(init_mode.name), "fast");
        } else if (init_mode.decode_dyn_k > 0.65f && init_mode.decode_dyn_k < 0.75f) {
            snprintf(init_mode.name, sizeof(init_mode.name), "fast-v11");
        } else if (init_mode.decode_top_k == 6 && init_mode.decode_dyn_k == 0.0f &&
                   init_mode.cache_policy == 1 && init_mode.pipe_hmx_mqa == 1) {
            snprintf(init_mode.name, sizeof(init_mode.name), "standard");
        } else if (init_mode.decode_top_k == 4 && init_mode.decode_dyn_k == 0.0f) {
            snprintf(init_mode.name, sizeof(init_mode.name), "fast-k4");
        } else if (init_mode.decode_top_k == 3 && init_mode.decode_dyn_k == 0.0f) {
            snprintf(init_mode.name, sizeof(init_mode.name), "turbo-k3");
        } else {
            snprintf(init_mode.name, sizeof(init_mode.name), "custom");
        }
        int srv_rc = ds41_run_http_server(E, serve_port, serve_bind, max_ctx, prefill_macro, prefill_batch, serve_incr_max, &init_mode);
        a78_pool_destroy(&E->pool);
        a55_moe_pool_destroy(&E->a55_moe);
        if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
        ds41_uring_destroy(&E->ring_pref);
        ds41_uring_destroy(&E->ring_moe);
        ds41_uring_destroy(&E->ring);
        npu_destroy(&E->npu);
        ds41_meta_free(&E->meta);
        ds41_gguf_close(&E->gguf);
        free(E);
        return srv_rc;
    }

    /* Optional V11/V12 Held-Out Full-Vocab (129,280-way) Exact NLL Evaluation Path
     * V12 Sec 4.1 fix: Prefill returns full 129,280 logits for pos=pref_n-1 (predicting all_toks[pref_n]),
     * so decode loop begins strictly at pos=pref_n with ZERO re-run / ZERO KV double-write! */
    if (eval_nll_path) {
        FILE *nf = fopen(eval_nll_path, "rb");
        if (!nf) { fprintf(stderr, "[EVAL-NLL] Cannot open %s\n", eval_nll_path); return 1; }
        fseek(nf, 0, SEEK_END);
        long fsz = ftell(nf);
        fseek(nf, 0, SEEK_SET);
        char *txt = (char *)calloc((size_t)fsz + 1u, 1);
        if (fsz > 0 && fread(txt, 1, (size_t)fsz, nf) != (size_t)fsz) { fclose(nf); free(txt); return 1; }
        fclose(nf);
        int32_t *all_toks = (int32_t *)calloc((size_t)max_ctx, sizeof(int32_t));
        int n_all = 0;
        all_toks[n_all++] = (int32_t)E->meta.bos_id;
        n_all += ds41_tok_encode(&E->meta, txt, all_toks + n_all, max_ctx - n_all - 4);
        free(txt);
        int pref_n = nll_prefix_toks;
        if (pref_n < 8) pref_n = 8;
        if (pref_n >= n_all - 1) pref_n = n_all / 2;
        int eval_n = n_all - pref_n;
        if (n_gen > 0 && eval_n > n_gen) eval_n = n_gen;
        printf("[EVAL-NLL] file=%s total_toks=%d prefix=%d eval_toks=%d (1 prefill + %d decode | k=%d->%d dyn=%.2f layer_dyn=%d cold4=%.3f a55_min_k=%d)\n",
               eval_nll_path, n_all, pref_n, eval_n, eval_n > 0 ? eval_n - 1 : 0, E->top_k,
               (decode_top_k > 0 ? decode_top_k : E->top_k), E->decode_dyn_k,
               E->has_layer_dyn_k, E->cold4_relax, E->a55_min_k);

        FILE *csv_f = NULL;
        if (eval_nll_out && eval_nll_out[0]) {
            csv_f = fopen(eval_nll_out, "w");
            if (csv_f) fprintf(csv_f, "pos,target,pred,top1_ok,nll,phase\n");
        }

        E->want_full_logits = 1;
        int32_t pf_pred = 0;
        ds41_prefill_macro(E, all_toks, pref_n, prefill_macro > 0 ? prefill_macro : 2048, &pf_pred);
        if (E->io_fatal_error) {
            fprintf(stderr, "[EVAL-NLL] Aborted due to fatal I/O error during prefill\n");
            if (csv_f) fclose(csv_f);
            free(all_toks);
            return 2;
        }
        /* Score i=0 directly from prefill full logits (pos=pref_n-1 predicting all_toks[pref_n])! */
        double sum_nll_all = 0.0, sum_nll_dec = 0.0;
        int top1_all = 0, top1_dec = 0, n_dec_eval = 0;
        if (eval_n > 0) {
            const float *logits = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF + 4096u);
            uint32_t V = E->meta.vocab_size;
            int32_t target = all_toks[pref_n];
            float mx = -1e30f;
            for (uint32_t v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
            double se = 0.0;
            for (uint32_t v = 0; v < V; v++) se += exp((double)(logits[v] - mx));
            double nll = ((double)mx + log(se)) - (double)logits[target];
            int ok = (pf_pred == target) ? 1 : 0;
            sum_nll_all += nll;
            top1_all += ok;
            if (csv_f) fprintf(csv_f, "%d,%d,%d,%d,%.8f,prefill\n", pref_n - 1, target, pf_pred, ok, nll);
        }

        if (E->cache.policy == 1) exp_cache_lrfu_init_from_prefill(&E->cache);
        E->in_decode_phase = 1;
        if (decode_top_k > 0) E->top_k = decode_top_k;
        E->cache.total_lookups = E->cache.total_hits = E->cache.total_ssd_bytes = 0;
        memset(E->dyn_k_hist, 0, sizeof(E->dyn_k_hist));
        E->cold4_dropped_cold = E->cold4_kept_hot = 0;

        double tn0 = now_us();
        for (int i = 1; i < eval_n; i++) {
            int pos = pref_n - 1 + i; /* starts strictly at pref_n! */
            int32_t target = all_toks[pos + 1];
            int32_t pred = ds41_forward_token(E, all_toks, pos, 0, 1);
            if (E->io_fatal_error) break;
            const float *logits = (const float *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF + 4096u);
            uint32_t V = E->meta.vocab_size;
            float mx = -1e30f;
            for (uint32_t v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
            double se = 0.0;
            for (uint32_t v = 0; v < V; v++) se += exp((double)(logits[v] - mx));
            double nll = ((double)mx + log(se)) - (double)logits[target];
            int ok = (pred == target) ? 1 : 0;
            sum_nll_all += nll;
            sum_nll_dec += nll;
            top1_all += ok;
            top1_dec += ok;
            n_dec_eval++;
            if (csv_f) fprintf(csv_f, "%d,%d,%d,%d,%.8f,decode\n", pos, target, pred, ok, nll);
        }
        double eval_ms = (now_us() - tn0) / 1000.0;
        if (csv_f) fclose(csv_f);
        double mean_all = sum_nll_all / (double)((n_dec_eval + 1) > 0 ? (n_dec_eval + 1) : 1);
        double mean_dec = sum_nll_dec / (double)(n_dec_eval > 0 ? n_dec_eval : 1);
        printf("[EVAL-NLL-RESULT] eval_toks=%d (dec=%d) | mean_nll=%.6f (dec_nll=%.6f) | ppl=%.4f (dec_ppl=%.4f) | top1=%.2f%% (%d/%d) | %.1f ms/tok (%.2f tok/s) | SSD=%.2f GB/tok\n",
               n_dec_eval + 1, n_dec_eval, mean_all, mean_dec, exp(mean_all), exp(mean_dec),
               100.0 * top1_all / ((n_dec_eval + 1) > 0 ? (n_dec_eval + 1) : 1), top1_all, n_dec_eval + 1,
               n_dec_eval ? (eval_ms / n_dec_eval) : 0.0, n_dec_eval ? (1000.0 * n_dec_eval / eval_ms) : 0.0,
               n_dec_eval ? ((double)E->cache.total_ssd_bytes / 1e9 / n_dec_eval) : 0.0);
        if (E->decode_dyn_k > 0.0f || E->has_layer_dyn_k || E->force_layer_k_val > 0) {
            uint64_t dk[4] = {0, 0, 0, 0};
            for (int l = 0; l < DS41_N_LAYERS; l++) for (int j = 0; j < 4; j++) dk[j] += E->dyn_k_hist[l][j];
            uint64_t dtot = dk[0] + dk[1] + dk[2] + dk[3];
            double avg_k = dtot ? (2.0 * dk[0] + 3.0 * dk[1] + 4.0 * dk[2] + 6.0 * dk[3]) / (double)dtot : 0.0;
            printf("[DYN-K] thresh=%.2f layer_dyn=%d avg_k=%.3f | k2=%.1f%% k3=%.1f%% k4=%.1f%% k6=%.1f%% | cold4_drop=%llu kept_hot=%llu\n",
                   E->decode_dyn_k, E->has_layer_dyn_k, avg_k,
                   dtot ? 100.0 * dk[0] / dtot : 0.0, dtot ? 100.0 * dk[1] / dtot : 0.0,
                   dtot ? 100.0 * dk[2] / dtot : 0.0, dtot ? 100.0 * dk[3] / dtot : 0.0,
                   (unsigned long long)E->cold4_dropped_cold, (unsigned long long)E->cold4_kept_hot);
            printf("[DYN-K-LAYERS]");
            for (int l = 0; l < DS41_N_LAYERS; l++) {
                uint64_t lt = E->dyn_k_hist[l][0] + E->dyn_k_hist[l][1] + E->dyn_k_hist[l][2] + E->dyn_k_hist[l][3];
                double lk = lt ? (2.0 * E->dyn_k_hist[l][0] + 3.0 * E->dyn_k_hist[l][1] + 4.0 * E->dyn_k_hist[l][2] + 6.0 * E->dyn_k_hist[l][3]) / (double)lt : 0.0;
                printf(" L%d=%.2f", l, lk);
            }
            printf("\n");
        }
        int eval_rc = E->io_fatal_error ? 2 : 0;
        free(all_toks);
        a78_pool_destroy(&E->pool); a55_moe_pool_destroy(&E->a55_moe);
        if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
        ds41_uring_destroy(&E->ring_pref); ds41_uring_destroy(&E->ring_moe); ds41_uring_destroy(&E->ring);
        npu_destroy(&E->npu); ds41_meta_free(&E->meta); ds41_gguf_close(&E->gguf); free(E);
        return eval_rc;
    }

    /* Build prompt tokens matching official DeepSeek-V4.1 chat_template.jinja (or exact replay prompt_ids) */
    int32_t *hist = (int32_t *)calloc((size_t)max_ctx, sizeof(int32_t));
    int n_prompt = 0;
    int32_t id_sys    = ds41_tok_find_special(&E->meta, "<｜System｜>");
    int32_t id_user   = ds41_tok_find_special(&E->meta, "<｜User｜>");
    int32_t id_asst   = ds41_tok_find_special(&E->meta, "<｜Assistant｜>");
    int32_t id_thk_on = ds41_tok_find_special(&E->meta, "<think>");
    int32_t id_thk_of = ds41_tok_find_special(&E->meta, "</think>");
    if (replay_tokens_path) {
        n_prompt = (int)rtoks.meta.n_prompt;
        memcpy(hist, rtoks.prompt_ids, (size_t)n_prompt * sizeof(int32_t));
        prompt = replay_tokens_path;
    } else {
        hist[n_prompt++] = (int32_t)E->meta.bos_id;
        if (think_mode) {
            if (id_sys >= 0) hist[n_prompt++] = id_sys;
            n_prompt += ds41_tok_encode(&E->meta,
                "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                hist + n_prompt, max_ctx - n_prompt - 32);
        }
        if (id_user >= 0) hist[n_prompt++] = id_user;
        if (prefill_bench > 0) {
            const char *filler = "DeepSeek-V4.1-Flash-1214 uses 40 sparse MoE layers with hidden dimension 5120, 4-stream Single-Pass mHC, CSA2 compressed sparse attention with 64 heads of dimension 512, 384 routed experts with Top-6 routing, and 110.6 GB Engram tables on Arduino VENTUNO Q with Hexagon v75 HMX and PCIe Gen4 NVMe SSD.\n";
            int32_t ftoks[256];
            int nf = ds41_tok_encode(&E->meta, filler, ftoks, 256);
            int32_t qtoks[64];
            int nq = ds41_tok_encode(&E->meta, "\nBased on the specification above, summarize the hardware and model architecture in one clear sentence.", qtoks, 64);
            int target_body = prefill_bench - n_prompt - 2 - nq;
            if (target_body < 0) target_body = 0;
            while (target_body >= nf && nf > 0) {
                memcpy(hist + n_prompt, ftoks, (size_t)nf * sizeof(int32_t));
                n_prompt += nf;
                target_body -= nf;
            }
            if (target_body > 0 && nf > 0) {
                memcpy(hist + n_prompt, ftoks, (size_t)target_body * sizeof(int32_t));
                n_prompt += target_body;
            }
            memcpy(hist + n_prompt, qtoks, (size_t)nq * sizeof(int32_t));
            n_prompt += nq;
            prompt = "<synthetic prefill-bench>";
        } else {
            n_prompt += ds41_tok_encode(&E->meta, prompt, hist + n_prompt, max_ctx - n_prompt - 16);
        }
        if (id_asst >= 0) hist[n_prompt++] = id_asst;
        if (think_mode) {
            if (id_thk_on >= 0) hist[n_prompt++] = id_thk_on;
            else n_prompt += ds41_tok_encode(&E->meta, "<think>", hist + n_prompt, max_ctx - n_prompt - 4);
        } else {
            if (id_thk_of >= 0) hist[n_prompt++] = id_thk_of;
            else n_prompt += ds41_tok_encode(&E->meta, "</think>", hist + n_prompt, max_ctx - n_prompt - 4);
        }
    }

    printf("[PROMPT] %d tokens (specials: user=%d asst=%d <think>=%d </think>=%d, mode=%s): \"%s\"\n",
           n_prompt, id_user, id_asst, id_thk_on, id_thk_of, think_mode ? "thinking" : "chat", prompt);
    printf("[PROMPT_IDS]");
    for (int i = 0; i < n_prompt && i < 24; i++) printf(" %d", hist[i]);
    if (n_prompt > 24) printf(" ...");
    printf("\n[OUTPUT] ");
    fflush(stdout);

    /* V14 Sec 2D: Clean Full-State Suffix Macro-Prefill Parity, Alternating Order & 3-Way LRFU Verifier */
    if (verify_suffix_macro > 0 && verify_suffix_macro < n_prompt) {
        int split = verify_suffix_macro;
        int delta = n_prompt - split;
        int vsteps = (suffix_verify_steps > 0) ? suffix_verify_steps : 32;
        if (n_prompt + vsteps + 4 > max_ctx) vsteps = max_ctx - n_prompt - 4;
        if (vsteps < 1) vsteps = 1;
        static const int orders[6][3] = {
            {0, 1, 2}, {1, 0, 2}, {2, 1, 0},
            {0, 2, 1}, {1, 2, 0}, {2, 0, 1}
        };
        const char *pnames[3] = { "incr", "suffix", "full" };
        int ord_id = ((suffix_order % 6) + 6) % 6;
        printf("\n=== [V14-SUFFIX-MACRO] prefix=%d delta=%d total=%d order=%d(%s,%s,%s) vsteps=%d lrfu_mode=%d qd=%d ===\n",
               split, delta, n_prompt, ord_id,
               pnames[orders[ord_id][0]], pnames[orders[ord_id][1]], pnames[orders[ord_id][2]],
               vsteps, E->suffix_lrfu_mode, E->prefill_qd);

        double ms_path[3] = {0, 0, 0};
        double dec_ms32[3] = {0, 0, 0}, dec_ms64[3] = {0, 0, 0}, dec_ms_all[3] = {0, 0, 0};
        double dec_hit32[3] = {0, 0, 0}, dec_hit64[3] = {0, 0, 0}, dec_hit_all[3] = {0, 0, 0};
        double dec_ssd32[3] = {0, 0, 0}, dec_ssd64[3] = {0, 0, 0}, dec_ssd_all[3] = {0, 0, 0};
        int32_t next_path[3] = {-1, -1, -1};
        q4_top_ent_t top_path[3][Q4_LM_TOPK];
        memset(top_path, 0, sizeof(top_path));
        int32_t *dec_toks[3];
        for (int pi = 0; pi < 3; pi++) dec_toks[pi] = (int32_t *)calloc((size_t)vsteps, sizeof(int32_t));
        int saved_dec_top_k = (decode_top_k > 0) ? decode_top_k : E->top_k;

        for (int step_oi = 0; step_oi < 3; step_oi++) {
            int pkind = orders[ord_id][step_oi]; /* 0=incr, 1=suffix, 2=full */
            /* Rebuild IDENTICAL clean KV + expert cache + LRFU state before EVERY path! */
            E->in_decode_phase = 0;
            E->top_k = 6;
            E->want_full_logits = 0;
            ds41_kv_reset(&E->kv);
            exp_cache_reset(&E->cache);
            if (pkind == 0 || pkind == 1) {
                int32_t dummy_tok = 0;
                ds41_prefill_macro_ex(E, hist, split, 0, prefill_macro > 0 ? prefill_macro : 2048, &dummy_tok);
                if (E->cache.policy == 1) exp_cache_lrfu_init_from_prefill(&E->cache);
            }

            double tp0 = now_us();
            if (pkind == 0) {
                int32_t tok_i = 0;
                for (int p = split; p < n_prompt; ) {
                    int B = n_prompt - p; if (B > prefill_batch) B = prefill_batch;
                    int is_last = (p + B == n_prompt);
                    int32_t top1_b[4] = {0};
                    ds41_forward_batch(E, hist, p, B, 0, is_last, top1_b);
                    if (is_last) tok_i = top1_b[B - 1];
                    p += B;
                }
                ms_path[0] = (now_us() - tp0) / 1000.0;
                next_path[0] = tok_i;
                int last_b = ((n_prompt - split) % prefill_batch); if (last_b == 0) last_b = prefill_batch;
                memcpy(top_path[0], (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF) + (size_t)(last_b - 1) * Q4_LM_TOPK, sizeof(top_path[0]));
            } else if (pkind == 1) {
                int32_t tok_s = 0;
                ds41_prefill_macro_ex(E, hist, n_prompt, split, prefill_macro > 0 ? prefill_macro : 2048, &tok_s);
                ms_path[1] = (now_us() - tp0) / 1000.0;
                next_path[1] = tok_s;
                memcpy(top_path[1], (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), sizeof(top_path[1]));
                if (E->cache.policy == 1 && E->suffix_lrfu_mode == 1) {
                    exp_cache_lrfu_init_from_prefill(&E->cache);
                }
            } else {
                int32_t tok_f = 0;
                ds41_prefill_macro_ex(E, hist, n_prompt, 0, prefill_macro > 0 ? prefill_macro : 2048, &tok_f);
                ms_path[2] = (now_us() - tp0) / 1000.0;
                next_path[2] = tok_f;
                memcpy(top_path[2], (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF), sizeof(top_path[2]));
                if (E->cache.policy == 1) exp_cache_lrfu_init_from_prefill(&E->cache);
            }

            /* Continuation decode verification & LRFU benchmark for incr and suffix (and full) */
            E->in_decode_phase = 1;
            E->top_k = saved_dec_top_k;
            E->cache.total_lookups = E->cache.total_hits = E->cache.total_ssd_bytes = 0;
            int32_t cur_t = next_path[pkind];
            double td0 = now_us();
            for (int s = 0; s < vsteps; s++) {
                hist[n_prompt + s] = cur_t;
                cur_t = ds41_forward_token(E, hist, n_prompt + s, 0, 1);
                dec_toks[pkind][s] = cur_t;
                if (s + 1 == 32) {
                    dec_ms32[pkind]  = (now_us() - td0) / 1000.0;
                    dec_hit32[pkind] = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
                    dec_ssd32[pkind] = (double)E->cache.total_ssd_bytes / 1e9;
                } else if (s + 1 == 64) {
                    dec_ms64[pkind]  = (now_us() - td0) / 1000.0;
                    dec_hit64[pkind] = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
                    dec_ssd64[pkind] = (double)E->cache.total_ssd_bytes / 1e9;
                }
            }
            dec_ms_all[pkind]  = (now_us() - td0) / 1000.0;
            dec_hit_all[pkind] = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
            dec_ssd_all[pkind] = (double)E->cache.total_ssd_bytes / 1e9;
        }

        /* Token-ID-aligned Top-8 comparison (incr vs suffix) instead of rank-only comparison! */
        float max_id_diff = 0.0f;
        int missing_top8 = 0;
        for (int k = 0; k < 8; k++) {
            int32_t tid = top_path[0][k].id;
            int found = 0;
            for (int j = 0; j < Q4_LM_TOPK; j++) {
                if (top_path[1][j].id == tid) {
                    float d = fabsf(top_path[0][k].val - top_path[1][j].val);
                    if (d > max_id_diff) max_id_diff = d;
                    found = 1;
                    break;
                }
            }
            if (!found) missing_top8++;
        }
        int dec_matches = 0, first_diff = -1;
        for (int s = 0; s < vsteps; s++) {
            if (dec_toks[0][s] == dec_toks[1][s]) dec_matches++;
            else if (first_diff < 0) first_diff = s;
        }
        printf("[SUFFIX-MACRO-RES] prefix=%d delta=%d order=%d | incr_B%d=%.1fms suffix_macro=%.1fms full_macro=%.1fms | speedup_vs_incr=%.2fx vs_full=%.2fx\n",
               split, delta, ord_id, prefill_batch, ms_path[0], ms_path[1], ms_path[2],
               ms_path[1] > 0 ? ms_path[0] / ms_path[1] : 0.0, ms_path[1] > 0 ? ms_path[2] / ms_path[1] : 0.0);
        printf("[SUFFIX-MACRO-PARITY] next_tok: incr=%d(%.3f) suf=%d(%.3f) full=%d | top1_match=%d dec1_match=%d dec_match=%d/%d(first_diff=%d) id_aligned_top8_diff=%.4f missing_top8=%d\n",
               next_path[0], top_path[0][0].val, next_path[1], top_path[1][0].val, next_path[2],
               (next_path[0] == next_path[1]), (dec_toks[0][0] == dec_toks[1][0]),
               dec_matches, vsteps, first_diff, max_id_diff, missing_top8);
        for (int pi = 0; pi < 3; pi++) {
            printf("[SUFFIX-CONT:%s] slm=%d steps=%d | all(hit=%.1f%% ssd=%.3fGB dec=%.1fms pf+dec=%.1fms)",
                   pnames[pi], E->suffix_lrfu_mode, vsteps, dec_hit_all[pi], dec_ssd_all[pi], dec_ms_all[pi], ms_path[pi] + dec_ms_all[pi]);
            if (vsteps >= 32) printf(" | s32(hit=%.1f%% ssd=%.3fGB dec=%.1fms)", dec_hit32[pi], dec_ssd32[pi], dec_ms32[pi]);
            if (vsteps >= 64) printf(" | s64(hit=%.1f%% ssd=%.3fGB dec=%.1fms)", dec_hit64[pi], dec_ssd64[pi], dec_ms64[pi]);
            printf("\n");
        }
        for (int pi = 0; pi < 3; pi++) free(dec_toks[pi]);
        a78_pool_destroy(&E->pool); a55_moe_pool_destroy(&E->a55_moe);
        if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
        ds41_uring_destroy(&E->ring_pref); ds41_uring_destroy(&E->ring_moe); ds41_uring_destroy(&E->ring);
        npu_destroy(&E->npu); ds41_meta_free(&E->meta); ds41_gguf_close(&E->gguf); free(prompt_file_buf); free(hist); free(E);
        return 0;
    }

    /* V8 Layer-by-Layer Macro-Batch Prefill (with CED L20 + Direct FP16 HMX + Sorted O_DIRECT Macro-MoE!) */
    E->inject_short_read = inject_short_read_prefill;
    double t_pf0 = now_us();
    int32_t next_tok = 0;
    if (prefill_macro > 0 && n_prompt >= 8) {
        ds41_prefill_macro(E, hist, n_prompt, prefill_macro, &next_tok);
    } else {
        int ced_end = n_prompt - DS41_SWA_WIN;
        if (ced_end < 0) ced_end = 0;
        for (int p = 0; p < n_prompt; ) {
            int prune_dec = (p < ced_end);
            int seg_end   = prune_dec ? ced_end : n_prompt;
            int B = seg_end - p;
            if (B > prefill_batch) B = prefill_batch;
            int is_last = (p + B == n_prompt);
            int32_t top1_b[4] = {0, 0, 0, 0};
            ds41_forward_batch(E, hist, p, B, prune_dec, is_last, top1_b);
            if (E->io_fatal_error) break;
            if (is_last) next_tok = top1_b[B - 1];
            p += B;
        }
    }
    double pf_ms = (now_us() - t_pf0) / 1000.0;
    if (E->io_fatal_error) {
        fprintf(stderr, "\n[ABORT] Fatal I/O error during prefill (short_reads=%llu retried_ok=%llu); exiting cleanly.\n",
                (unsigned long long)E->io_short_reads, (unsigned long long)E->io_retried_ok);
        a78_pool_destroy(&E->pool); a55_moe_pool_destroy(&E->a55_moe);
        if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
        ds41_uring_destroy(&E->ring_pref); ds41_uring_destroy(&E->ring_moe); ds41_uring_destroy(&E->ring);
        npu_destroy(&E->npu); ds41_meta_free(&E->meta); ds41_gguf_close(&E->gguf); free(hist); free(E);
        return 2;
    }

    /* Snapshot exact post-prefill cache state BEFORE decode begins (V9.0 cache_start.bin) */
    if (E->trace.enabled) {
        ds41_cache_meta_t *cm = &E->trace.cache_meta;
        cm->global_tick     = E->cache.tick;
        cm->arena_bytes     = E->cache.arena_bytes;
        cm->slots_per_layer = (uint32_t)E->cache.slots_per_layer;
        cm->n_layers        = DS41_N_LAYERS;
        uint64_t sidx = 0;
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            for (int s = 0; s < 3; s++) {
                cm->slice_cap[l][s]  = E->cache.slice_cap[l][s];
                cm->exp_stride[l][s] = E->gguf.exp_banks[l][s].exp_stride;
                cm->exp_qtype[l][s]  = E->gguf.exp_banks[l][s].qtype;
            }
            exp_slot_t *base = E->cache.slots + (size_t)l * (size_t)E->cache.slots_per_layer;
            for (int i = 0; i < E->cache.slots_per_layer; i++) {
                ds41_cache_slot_rec_t *sr = &E->trace.cache_slots[sidx++];
                sr->layer    = (uint16_t)l;
                sr->slot     = (uint16_t)i;
                sr->exp_id   = base[i].exp_id;
                sr->hits     = base[i].hits;
                sr->lead[0]  = base[i].lead[0];
                sr->lead[1]  = base[i].lead[1];
                sr->lead[2]  = base[i].lead[2];
                sr->last_use = base[i].last_use;
            }
        }
        E->trace.cache_slot_cnt = sidx;
    }

    /* Reset decode telemetry & transition strictly from prefill -> decode phase! */
    if (E->cache.policy == 1) exp_cache_lrfu_init_from_prefill(&E->cache);
    E->in_decode_phase = 1;
    if (decode_top_k > 0) E->top_k = decode_top_k;
    uint64_t pf_lookups = E->cache.total_lookups, pf_hits = E->cache.total_hits, pf_ssd = E->cache.total_ssd_bytes;
    E->ms_dense = E->ms_attn = E->ms_engram = E->ms_router = E->ms_io_sub = E->ms_q8x = E->ms_moe_hit = E->ms_miss_comp = E->ms_io_wait = E->ms_head = E->ms_mhc = E->ms_misc = E->ms_pref = E->ms_het_wait = 0.0;
    E->ms_a55_wait = E->ms_npu_wait = E->ms_merge = E->ms_dense_npu = E->ms_dense_cpu = 0.0;
    E->ms_head_dsp = E->ms_npu_q4_dsp = 0.0; E->npu_q4_calls = 0;
    memset(E->part_gu_layers, 0, sizeof(E->part_gu_layers));
    memset(E->part_gu_a55_blks, 0, sizeof(E->part_gu_a55_blks));
    memset(E->part_gu_stole_blks, 0, sizeof(E->part_gu_stole_blks));
    memset(E->ms_part_gu_wait, 0, sizeof(E->ms_part_gu_wait));
    memset(E->la_l_iss, 0, sizeof(E->la_l_iss));
    memset(E->la_l_hit, 0, sizeof(E->la_l_hit));
    memset(E->dyn_k_hist, 0, sizeof(E->dyn_k_hist));
    E->pref_issued = E->pref_hits = E->a55_exps = E->npu_exps = 0;
    E->io_short_reads = 0;
    E->io_retried_ok = 0;
    E->inject_short_read = inject_short_read;
    E->cold4_dropped_cold = E->cold4_kept_hot = 0;
    E->ms_cold_blocked_overlap = 0.0;
    E->cold_blocked_events = 0;
    memset(E->ms_layer_io_wait, 0, sizeof(E->ms_layer_io_wait));
    memset(E->ms_layer_moe, 0, sizeof(E->ms_layer_moe));
    memset(E->ms_layer_a55_wait, 0, sizeof(E->ms_layer_a55_wait));
    memset(E->layer_misses, 0, sizeof(E->layer_misses));
    memset(E->layer_lookups, 0, sizeof(E->layer_lookups));
    memset(E->ms_a55_wait_bkt, 0, sizeof(E->ms_a55_wait_bkt));
    memset(E->a55_cnt_bkt, 0, sizeof(E->a55_cnt_bkt));
    memset(E->v14_rm_check_cnt, 0, sizeof(E->v14_rm_check_cnt));
    memset(E->v14_wait_first, 0, sizeof(E->v14_wait_first));
    memset(E->v14_wait_up, 0, sizeof(E->v14_wait_up));
    memset(E->v14_wait_down, 0, sizeof(E->v14_wait_down));
    memset(E->v14_layer_wait_first, 0, sizeof(E->v14_layer_wait_first));
    memset(E->v14_layer_wait_up, 0, sizeof(E->v14_layer_wait_up));
    memset(E->v14_layer_wait_down, 0, sizeof(E->v14_layer_wait_down));
    memset(E->v14_layer_rm_checks, 0, sizeof(E->v14_layer_rm_checks));
    memset(E->v14_layer_rm_gate_only, 0, sizeof(E->v14_layer_rm_gate_only));
    memset(E->layer_ssd_bytes, 0, sizeof(E->layer_ssd_bytes));
    E->v14_ffn_mhc_hidden_io = E->v14_ffn_mhc_hidden_part = E->v14_ffn_mhc_fallback = 0;
    E->v14_eng_overlap_hits = 0;
    E->engram_npu_inflight = 0;
    E->n_rolling_wins = 0;
    E->parity_route_hash  = 14695981039346656037ULL;
    E->parity_logits_hash = 14695981039346656037ULL;
    for (int hi = 0; hi < 6; hi++) E->parity_h_hash[hi] = 14695981039346656037ULL;
    E->parity_last_top1 = -1;
    E->b2_rounds = E->b2_total_slots = E->b2_union_exps = E->b2_overlap_exps = E->b2_dedup_bytes_saved = 0;
    memset(E->b2_layer_slots, 0, sizeof(E->b2_layer_slots));
    memset(E->b2_layer_union, 0, sizeof(E->b2_layer_union));
    memset(E->b2_layer_hit_both, 0, sizeof(E->b2_layer_hit_both));
    memset(E->b2_layer_hit_one, 0, sizeof(E->b2_layer_hit_one));
    memset(E->b2_layer_miss_shared, 0, sizeof(E->b2_layer_miss_shared));
    memset(E->b2_layer_miss_one, 0, sizeof(E->b2_layer_miss_one));
    E->pref_issued_bytes = 0;
    E->batch_uniq_exps = E->batch_uniq_hits = E->batch_uniq_misses = 0;
    E->cache.total_lookups = E->cache.total_hits = E->cache.total_ssd_bytes = 0;
    E->la_tot_k = E->la_hit_top6 = E->la_miss_tot = E->la_miss_in_p2 = E->la_miss_in_p4 = E->la_miss_in_p6 = 0;
    E->la_p1_miss_ok = E->la_p1_miss_tot = E->la_p2_miss_ok = E->la_p2_miss_tot = 0;

    /* Optional V9.2 Rollback Edge-Case Self-Test (SWA wrap, CSA2 boundary, first/last draft reject) */
    if (verify_rollback_test) {
        printf("\n[ROLLBACK-TEST] Running deterministic SWA+CSA2 speculative rollback verification at pos=%d...\n", n_prompt);
        int p_base = n_prompt;
        hist[p_base] = next_tok;
        /* Snapshot exact KV & CSA2 before test */
        size_t win_sz  = (size_t)DS41_N_LAYERS * DS41_SWA_WIN * DS41_HEAD_DIM * sizeof(uint16_t);
        size_t st_sz   = (size_t)DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM * sizeof(float);
        uint16_t *win_ref = (uint16_t *)malloc(win_sz);
        float *st_kv_ref  = (float *)malloc(st_sz);
        float *st_sc_ref  = (float *)malloc(st_sz);
        memcpy(win_ref, E->kv.win_kv, win_sz);
        memcpy(st_kv_ref, E->kv.comp_st_kv, st_sz);
        memcpy(st_sc_ref, E->kv.comp_st_sc, st_sz);

        /* 1. Ground-truth 4-step pure B=1 trajectory (disabling HMX dec MQA so both B=1 & B>1 use identical FP32 MQA) */
        int saved_hmx_dec = E->use_hmx_dec_mqa;
        E->use_hmx_dec_mqa = 0;
        int32_t gt[4];
        for (int s = 0; s < 4; s++) {
            gt[s] = ds41_forward_token(E, hist, p_base + s, 0, 1);
            hist[p_base + s + 1] = gt[s];
        }
        /* Restore KV & CSA2 to p_base */
        memcpy(E->kv.win_kv, win_ref, win_sz);
        memcpy(E->kv.comp_st_kv, st_kv_ref, st_sz);
        memcpy(E->kv.comp_st_sc, st_sc_ref, st_sz);

        /* 2. Test Case A: First draft rejected (n_acc = 0) with K=3 -> rollback -> verify next 3 B=1 tokens match gt[1..3]! */
        int32_t fake_a[3] = { (gt[0] + 17) % (int32_t)E->meta.vocab_size, 42, 43 };
        for (int j = 0; j < 3; j++) {
            int slot = (p_base + 1 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM,
                       E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
            hist[p_base + 1 + j] = fake_a[j];
        }
        int32_t out_a[4] = {0};
        ds41_forward_batch(E, hist, p_base, 4, 0, 1, out_a);
        int n_acc_a = 0;
        while (n_acc_a < 3 && out_a[n_acc_a] == fake_a[n_acc_a]) n_acc_a++;
        for (int j = n_acc_a; j < 3; j++) {
            int slot = (p_base + 1 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM,
                       E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        }
        for (int bank = 0; bank < 3; bank++) {
            size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
            size_t snap_off = ((size_t)n_acc_a * DS41_N_KV_BANKS + (size_t)bank) * 2u * DS41_HEAD_DIM;
            memcpy(E->kv.comp_st_kv + bank_off, E->spec_st_kv + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
            memcpy(E->kv.comp_st_sc + bank_off, E->spec_st_sc + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
        }
        hist[p_base + 1] = out_a[0];
        int32_t rec_a1 = ds41_forward_token(E, hist, p_base + 1, 0, 1);
        hist[p_base + 2] = rec_a1;
        int32_t rec_a2 = ds41_forward_token(E, hist, p_base + 2, 0, 1);
        int ok_a = (n_acc_a == 0 && out_a[0] == gt[0] && rec_a1 == gt[1] && rec_a2 == gt[2]);

        /* 3. Test Case B: Last draft rejected (n_acc = 2 of K=3) -> rollback slot 3 -> verify next B=1 token matches gt[3]! */
        memcpy(E->kv.win_kv, win_ref, win_sz);
        memcpy(E->kv.comp_st_kv, st_kv_ref, st_sz);
        memcpy(E->kv.comp_st_sc, st_sc_ref, st_sz);
        int32_t fake_b[3] = { gt[0], gt[1], (gt[2] + 19) % (int32_t)E->meta.vocab_size };
        for (int j = 0; j < 3; j++) {
            int slot = (p_base + 1 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM,
                       E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
            hist[p_base + 1 + j] = fake_b[j];
        }
        int32_t out_b[4] = {0};
        ds41_forward_batch(E, hist, p_base, 4, 0, 1, out_b);
        int n_acc_b = 0;
        while (n_acc_b < 3 && out_b[n_acc_b] == fake_b[n_acc_b]) n_acc_b++;
        for (int j = n_acc_b; j < 3; j++) {
            int slot = (p_base + 1 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM,
                       E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        }
        for (int bank = 0; bank < 3; bank++) {
            size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
            size_t snap_off = ((size_t)n_acc_b * DS41_N_KV_BANKS + (size_t)bank) * 2u * DS41_HEAD_DIM;
            memcpy(E->kv.comp_st_kv + bank_off, E->spec_st_kv + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
            memcpy(E->kv.comp_st_sc + bank_off, E->spec_st_sc + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
        }
        hist[p_base + 3] = out_b[2];
        int32_t rec_b3 = ds41_forward_token(E, hist, p_base + 3, 0, 1);
        int ok_b = (n_acc_b == 2 && out_b[2] == gt[2] && rec_b3 == gt[3]);

        /* 4. Test Case C: Opposite CSA2 parity (p_base + 1) first-draft rejection + rollback -> verify gt[2..3]! */
        memcpy(E->kv.win_kv, win_ref, win_sz);
        memcpy(E->kv.comp_st_kv, st_kv_ref, st_sz);
        memcpy(E->kv.comp_st_sc, st_sc_ref, st_sz);
        hist[p_base] = next_tok;
        int32_t c_step0 = ds41_forward_token(E, hist, p_base, 0, 1);
        hist[p_base + 1] = c_step0;
        int32_t fake_c[2] = { (gt[1] + 23) % (int32_t)E->meta.vocab_size, 55 };
        for (int j = 0; j < 2; j++) {
            int slot = (p_base + 2 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM,
                       E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
            hist[p_base + 2 + j] = fake_c[j];
        }
        int32_t out_c[4] = {0};
        ds41_forward_batch(E, hist, p_base + 1, 3, 0, 1, out_c);
        int n_acc_c = 0;
        while (n_acc_c < 2 && out_c[n_acc_c] == fake_c[n_acc_c]) n_acc_c++;
        for (int j = n_acc_c; j < 2; j++) {
            int slot = (p_base + 2 + j) % DS41_SWA_WIN;
            for (int l = 0; l < DS41_N_LAYERS; l++)
                memcpy(E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM,
                       E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        }
        for (int bank = 0; bank < 3; bank++) {
            size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
            size_t snap_off = ((size_t)n_acc_c * DS41_N_KV_BANKS + (size_t)bank) * 2u * DS41_HEAD_DIM;
            memcpy(E->kv.comp_st_kv + bank_off, E->spec_st_kv + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
            memcpy(E->kv.comp_st_sc + bank_off, E->spec_st_sc + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
        }
        hist[p_base + 2] = out_c[0];
        int32_t rec_c2 = ds41_forward_token(E, hist, p_base + 2, 0, 1);
        hist[p_base + 3] = rec_c2;
        int32_t rec_c3 = ds41_forward_token(E, hist, p_base + 3, 0, 1);
        int ok_c = (c_step0 == gt[0] && n_acc_c == 0 && out_c[0] == gt[1] && rec_c2 == gt[2] && rec_c3 == gt[3]);

        /* 5. Test Case D (V14 Sec 4): B=2 (K=1) accept & reject under current mode (incl. --dyn-k-batch)! */
        memcpy(E->kv.win_kv, win_ref, win_sz);
        memcpy(E->kv.comp_st_kv, st_kv_ref, st_sz);
        memcpy(E->kv.comp_st_sc, st_sc_ref, st_sz);
        hist[p_base] = next_tok;
        hist[p_base + 1] = gt[0]; /* exact draft -> should accept! */
        int32_t out_d_acc[4] = {0};
        ds41_forward_batch(E, hist, p_base, 2, 0, 1, out_d_acc);
        int ok_d_acc = (out_d_acc[0] == gt[0] && out_d_acc[1] == gt[1]);

        memcpy(E->kv.win_kv, win_ref, win_sz);
        memcpy(E->kv.comp_st_kv, st_kv_ref, st_sz);
        memcpy(E->kv.comp_st_sc, st_sc_ref, st_sz);
        int slot_d = (p_base + 1) % DS41_SWA_WIN;
        for (int l = 0; l < DS41_N_LAYERS; l++)
            memcpy(E->spec_win_bak + (size_t)l * DS41_HEAD_DIM,
                   E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot_d) * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        hist[p_base] = next_tok;
        hist[p_base + 1] = (gt[0] + 31) % (int32_t)E->meta.vocab_size; /* wrong draft -> reject & rollback! */
        int32_t out_d_rej[4] = {0};
        ds41_forward_batch(E, hist, p_base, 2, 0, 1, out_d_rej);
        for (int l = 0; l < DS41_N_LAYERS; l++)
            memcpy(E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot_d) * DS41_HEAD_DIM,
                   E->spec_win_bak + (size_t)l * DS41_HEAD_DIM, DS41_HEAD_DIM * sizeof(uint16_t));
        for (int bank = 0; bank < 3; bank++) {
            size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
            size_t snap_off = (size_t)bank * 2u * DS41_HEAD_DIM;
            memcpy(E->kv.comp_st_kv + bank_off, E->spec_st_kv + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
            memcpy(E->kv.comp_st_sc + bank_off, E->spec_st_sc + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
        }
        hist[p_base + 1] = out_d_rej[0];
        int32_t rec_d1 = ds41_forward_token(E, hist, p_base + 1, 0, 1);
        int ok_d = ok_d_acc && (out_d_rej[0] == gt[0] && rec_d1 == gt[1]);

        printf("[ROLLBACK-TEST] pos=%d(parity=%d)+%d dyn_k_batch=%d | gt=[%d,%d,%d,%d] | CaseA(first_rej,n_acc=%d)=%s [%d,%d,%d] | CaseB(last_rej,n_acc=%d)=%s [%d,%d] | CaseC(opp_parity_rej,n_acc=%d)=%s [%d,%d,%d,%d] | CaseD(B2_acc=%d_rej=%d)=%s [%d,%d|%d,%d]\n",
               p_base, p_base & 1, p_base + 1, E->dyn_k_batch, gt[0], gt[1], gt[2], gt[3],
               n_acc_a, ok_a ? "PASS" : "FAIL", out_a[0], rec_a1, rec_a2,
               n_acc_b, ok_b ? "PASS" : "FAIL", out_b[2], rec_b3,
               n_acc_c, ok_c ? "PASS" : "FAIL", c_step0, out_c[0], rec_c2, rec_c3,
               ok_d_acc, (out_d_rej[0] == gt[0] && rec_d1 == gt[1]), ok_d ? "PASS" : "FAIL",
               out_d_acc[0], out_d_acc[1], out_d_rej[0], rec_d1);
        E->use_hmx_dec_mqa = saved_hmx_dec;
        free(win_ref); free(st_kv_ref); free(st_sc_ref);
        ds41_trace_free(&E->trace);
        a78_pool_destroy(&E->pool);
        a55_moe_pool_destroy(&E->a55_moe);
        if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
        ds41_uring_destroy(&E->ring_pref);
        ds41_uring_destroy(&E->ring_moe);
        ds41_uring_destroy(&E->ring);
        npu_destroy(&E->npu);
        ds41_meta_free(&E->meta);
        ds41_gguf_close(&E->gguf);
        free(prompt_file_buf);
        free(hist);
        free(E);
        return (ok_a && ok_b && ok_c && ok_d) ? 0 : 1;
    }

    int32_t first_tok_saved = next_tok;
    uint32_t hit_eos = 0;
    double *tok_lat_ms = (double *)calloc((size_t)(max_ctx + 16), sizeof(double));
    int n_tok_lat = 0;

    double t_dec0 = now_us();
    /* V14-A Rolling 32-step snapshot anchors (buffered so [OUTPUT] stays 100% clean!) */
    double rw_t0 = t_dec0, rw_dh0 = 0.0, rw_hdsp0 = 0.0, rw_mh0 = 0.0, rw_mc0 = 0.0, rw_io0 = 0.0, rw_hw0 = 0.0;
    uint64_t rw_hits0 = 0, rw_look0 = 0;
    int rw_step0 = 0;
    if (E->trace.enabled) {
        E->trace.t_dec0    = t_dec0;
        E->trace.in_decode = 1;
        E->trace.out_ids[E->trace.out_cnt++] = next_tok;
    }
    int n_emitted = 0;
    int n_dec_steps = 0;
    int n_spec_batches = 0, n_spec_drafted = 0, n_spec_accepted = 0;
    int replay_matches = 0, replay_mismatches = 0, replay_first_diff_pos = -1;
    int32_t replay_first_exp = -1, replay_first_got = -1;
    int cur_pos = n_prompt;

    if (replay_tokens_path) {
        /* V9.2 Oracle Batch Verifier Replay (fixed known output sequence, B=1..4) */
        int n_ref_emitted = (int)rtoks.meta.n_emitted;
        int n_ref_dec = (n_ref_emitted > 1) ? (n_ref_emitted - 1) : 0;
        int first_tok_match = (next_tok == rtoks.output_ids[0]);
        if (!first_tok_match) {
            replay_first_diff_pos = n_prompt;
            replay_first_exp = rtoks.output_ids[0];
            replay_first_got = next_tok;
        }
        hist[n_prompt] = rtoks.output_ids[0];
        n_emitted = 1;

        int dec_done = 0;
        while (dec_done < n_ref_dec && cur_pos < max_ctx) {
            int rem = n_ref_dec - dec_done;
            int B = (verify_batch < rem) ? verify_batch : rem;
            if (cur_pos + B >= max_ctx) B = max_ctx - 1 - cur_pos;
            if (B <= 0) break;
            for (int j = 0; j < B; j++) hist[cur_pos + j] = rtoks.output_ids[dec_done + j];
            double ts0 = now_us();
            E->trace.cur_step = (uint32_t)n_dec_steps;
            int32_t out_top1[4] = {0, 0, 0, 0};
            if (verify_batch == 1 || B == 1) {
                out_top1[0] = ds41_forward_token(E, hist, cur_pos, 0, 1);
            } else {
                ds41_forward_batch(E, hist, cur_pos, B, 0, 1, out_top1);
            }
            double step_us = now_us() - ts0;
            for (int j = 0; j < B; j++) {
                int32_t expected = rtoks.output_ids[dec_done + j + 1];
                if (out_top1[j] == expected) {
                    replay_matches++;
                } else {
                    replay_mismatches++;
                    if (replay_first_diff_pos < 0) {
                        replay_first_diff_pos = cur_pos + j + 1;
                        replay_first_exp = expected;
                        replay_first_got = out_top1[j];
                    }
                }
                if (n_tok_lat < max_ctx) tok_lat_ms[n_tok_lat++] = (step_us / 1000.0) / (double)B;
            }
            if (E->trace.enabled && E->trace.step_cnt < E->trace.step_cap) {
                ds41_step_rec_t *sr = &E->trace.steps[E->trace.step_cnt++];
                sr->step        = (uint32_t)n_dec_steps;
                sr->pos         = cur_pos;
                sr->batch_size  = (uint32_t)B;
                sr->n_committed = (uint32_t)B;
                sr->step_us     = step_us;
                for (int j = 0; j < B; j++) sr->out_toks[j] = out_top1[j];
            }
            dec_done  += B;
            cur_pos   += B;
            n_emitted += B;
            n_dec_steps++;
        }
        printf("[REPLAY-VERIFY] B=%d ref_toks=%d first_tok=%s | step_matches=%d/%d mismatches=%d",
               verify_batch, n_ref_emitted, first_tok_match ? "EXACT" : "DIFF",
               replay_matches, dec_done, replay_mismatches);
        if (replay_first_diff_pos >= 0) {
            printf(" | first_diff_pos=%d(exp=%d,got=%d)", replay_first_diff_pos, replay_first_exp, replay_first_got);
        }
        printf("\n");
    } else while (n_emitted < n_gen && cur_pos < max_ctx) {
        hist[cur_pos] = next_tok;
        if (next_tok >= 0 && (uint32_t)next_tok < E->meta.vocab_size) {
            fwrite(E->meta.tok_bytes[next_tok], 1, E->meta.tok_blen[next_tok], stdout);
            fflush(stdout);
        }
        n_emitted++;
        if (next_tok == (int32_t)E->meta.eos_id) { hit_eos = 1; break; }
        if (n_emitted >= n_gen || cur_pos + 1 >= max_ctx) break;

        int K = 0;
        int32_t draft[4];
        if (use_spec) {
            int rem_gen = n_gen - n_emitted;
            int rem_ctx = max_ctx - 1 - cur_pos;
            int cap_k = spec_max;
            if (cap_k > rem_gen - 1) cap_k = rem_gen - 1;
            if (cap_k > rem_ctx - 1) cap_k = rem_ctx - 1;
            if (cap_k >= 1) K = spec_propose(hist, cur_pos, spec_min_n, cap_k, draft);
        }

        double ts0 = now_us();
        E->trace.cur_step = (uint32_t)n_dec_steps;
        if (K <= 0) {
            int step_pos = cur_pos;
            next_tok = ds41_forward_token(E, hist, cur_pos, 0, 1);
            if (E->io_fatal_error) break;
            double step_us = now_us() - ts0;
            if (n_tok_lat < max_ctx) tok_lat_ms[n_tok_lat++] = step_us / 1000.0;
            if (E->trace.enabled) {
                if (E->trace.step_cnt < E->trace.step_cap) {
                    ds41_step_rec_t *sr = &E->trace.steps[E->trace.step_cnt++];
                    sr->step = (uint32_t)n_dec_steps; sr->pos = step_pos;
                    sr->batch_size = 1u; sr->n_committed = 1u; sr->step_us = step_us;
                    sr->out_toks[0] = next_tok;
                } else E->trace.step_overflow++;
                if (E->trace.out_cnt < E->trace.out_cap) E->trace.out_ids[E->trace.out_cnt++] = next_tok;
            }
            cur_pos += 1;
            n_dec_steps++;
            if ((n_dec_steps - rw_step0) >= 32 && E->n_rolling_wins < 64) {
                double now_t = now_us();
                int dn = n_dec_steps - rw_step0;
                uint64_t dlk = E->cache.total_lookups - rw_look0;
                uint64_t dht = E->cache.total_hits - rw_hits0;
                double cur_dh = E->ms_dense + E->ms_head;
                ds41_rolling_win_t *rw = &E->rolling_wins[E->n_rolling_wins++];
                rw->step0        = rw_step0;
                rw->step1        = n_dec_steps;
                rw->ms_tok       = ((now_t - rw_t0) / 1000.0) / dn;
                rw->dh_ms        = (cur_dh - rw_dh0) / dn;
                rw->head_dsp_ms  = (E->ms_head_dsp - rw_hdsp0) / dn;
                rw->moe_hit_ms   = (E->ms_moe_hit - rw_mh0) / dn;
                rw->miss_comp_ms = (E->ms_miss_comp - rw_mc0) / dn;
                rw->io_wait_ms   = (E->ms_io_wait - rw_io0) / dn;
                rw->het_wait_ms  = (E->ms_het_wait - rw_hw0) / dn;
                rw->hit_pct      = dlk ? (100.0 * (double)dht / (double)dlk) : 0.0;
                rw_t0 = now_t; rw_dh0 = cur_dh; rw_hdsp0 = E->ms_head_dsp;
                rw_mh0 = E->ms_moe_hit; rw_mc0 = E->ms_miss_comp; rw_io0 = E->ms_io_wait; rw_hw0 = E->ms_het_wait;
                rw_hits0 = E->cache.total_hits; rw_look0 = E->cache.total_lookups; rw_step0 = n_dec_steps;
            }
        } else {
            int step_pos = cur_pos;
            /* Exact SWA ring-buffer backup for slots cur_pos+1 .. cur_pos+K */
            for (int j = 0; j < K; j++) {
                int slot = (cur_pos + 1 + j) % DS41_SWA_WIN;
                for (int l = 0; l < DS41_N_LAYERS; l++) {
                    memcpy(E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM,
                           E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM,
                           DS41_HEAD_DIM * sizeof(uint16_t));
                }
                hist[cur_pos + 1 + j] = draft[j];
            }
            int32_t out_top1[4] = {0, 0, 0, 0};
            ds41_forward_batch(E, hist, cur_pos, K + 1, 0, 1, out_top1);
            int n_acc = 0;
            while (n_acc < K && out_top1[n_acc] == draft[n_acc]) n_acc++;

            /* 100% Bit-Exact SWA + CSA2 rollback for rejected draft positions n_acc .. K-1 */
            if (n_acc < K) {
                for (int j = n_acc; j < K; j++) {
                    int slot = (cur_pos + 1 + j) % DS41_SWA_WIN;
                    for (int l = 0; l < DS41_N_LAYERS; l++) {
                        memcpy(E->kv.win_kv + ((size_t)l * DS41_SWA_WIN + (size_t)slot) * DS41_HEAD_DIM,
                               E->spec_win_bak + ((size_t)j * DS41_N_LAYERS + (size_t)l) * DS41_HEAD_DIM,
                               DS41_HEAD_DIM * sizeof(uint16_t));
                    }
                }
                for (int bank = 0; bank < 3; bank++) { /* ratio==2 banks: L2, L8, L14 */
                    size_t bank_off = (size_t)bank * 2u * DS41_HEAD_DIM;
                    size_t snap_off = ((size_t)n_acc * DS41_N_KV_BANKS + (size_t)bank) * 2u * DS41_HEAD_DIM;
                    memcpy(E->kv.comp_st_kv + bank_off, E->spec_st_kv + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
                    memcpy(E->kv.comp_st_sc + bank_off, E->spec_st_sc + snap_off, 2u * DS41_HEAD_DIM * sizeof(float));
                }
            }
            double step_us = now_us() - ts0;
            for (int j = 0; j < n_acc + 1 && n_tok_lat < max_ctx; j++)
                tok_lat_ms[n_tok_lat++] = (step_us / 1000.0) / (double)(n_acc + 1);
            if (E->trace.enabled && E->trace.step_cnt < E->trace.step_cap) {
                ds41_step_rec_t *sr = &E->trace.steps[E->trace.step_cnt++];
                sr->step = (uint32_t)n_dec_steps; sr->pos = step_pos;
                sr->batch_size = (uint32_t)(K + 1); sr->n_committed = (uint32_t)(n_acc + 1);
                sr->step_us = step_us;
                for (int j = 0; j <= n_acc && j < 4; j++) sr->out_toks[j] = out_top1[j];
            }

            n_spec_batches++;
            n_spec_drafted  += K;
            n_spec_accepted += n_acc;
            n_dec_steps++;

            int hit_stop = 0;
            for (int j = 0; j < n_acc; j++) {
                int32_t dt = draft[j];
                if (dt >= 0 && (uint32_t)dt < E->meta.vocab_size) {
                    fwrite(E->meta.tok_bytes[dt], 1, E->meta.tok_blen[dt], stdout);
                    fflush(stdout);
                }
                if (E->trace.enabled && E->trace.out_cnt < E->trace.out_cap) E->trace.out_ids[E->trace.out_cnt++] = dt;
                n_emitted++;
                if (dt == (int32_t)E->meta.eos_id) { hit_eos = 1; hit_stop = 1; break; }
                if (n_emitted >= n_gen) { hit_stop = 1; break; }
            }
            if (hit_stop) break;
            next_tok = out_top1[n_acc];
            if (E->trace.enabled && E->trace.out_cnt < E->trace.out_cap) E->trace.out_ids[E->trace.out_cnt++] = next_tok;
            cur_pos += n_acc + 1;
        }
    }
    double dec_ms = (now_us() - t_dec0) / 1000.0;
    E->trace.in_decode = 0;
    int n_dec_toks = (n_emitted > 1) ? (n_emitted - 1) : 0;

    double p50_ms = 0.0, p95_ms = 0.0;
    if (n_tok_lat > 0) {
        qsort(tok_lat_ms, (size_t)n_tok_lat, sizeof(double), cmp_double_asc);
        p50_ms = tok_lat_ms[n_tok_lat / 2];
        int i95 = (int)(0.95 * (n_tok_lat - 1));
        p95_ms = tok_lat_ms[i95];
    }

    printf("\n\n=== [TELEMETRY] DeepSeek-V4.1-Flash-1214 2-bit on VENTUNO Q ===\n");
    printf("  Prefill (%d tok, B=%d): %.1f ms (%.2f tok/s) | Cache hit=%.1f%% | SSD=%.2f GB\n",
           n_prompt, prefill_batch, pf_ms, n_prompt / (pf_ms / 1000.0),
           pf_lookups ? (100.0 * pf_hits / pf_lookups) : 0.0, (double)pf_ssd / 1e9);
    if (n_dec_toks > 0) {
        double per_tok = dec_ms / n_dec_toks;
        double hit_pct = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
        double ssd_gb  = (double)E->cache.total_ssd_bytes / 1e9;
        printf("  Decode  (%d tok, %d steps): %.1f ms/tok -> %.2f tok/s | Cache hit=%.1f%% (%llu/%llu) | SSD=%.2f GB/tok\n",
               n_emitted, n_dec_steps, per_tok, 1000.0 / per_tok, hit_pct,
               (unsigned long long)E->cache.total_hits, (unsigned long long)E->cache.total_lookups,
               ssd_gb / n_dec_toks);
        printf("  Breakdown (ms/tok): dense=%.1f  attn=%.1f  pref=%.1f  mhc=%.1f  engram=%.1f  router=%.1f  io_sub=%.1f  q8x=%.1f  moe_hit=%.1f  miss_comp=%.1f  io_wait=%.1f  het_wait=%.1f  head=%.1f  misc=%.1f\n",
               E->ms_dense / n_dec_toks, E->ms_attn / n_dec_toks, E->ms_pref / n_dec_toks,
               E->ms_mhc / n_dec_toks, E->ms_engram / n_dec_toks, E->ms_router / n_dec_toks,
               E->ms_io_sub / n_dec_toks, E->ms_q8x / n_dec_toks, E->ms_moe_hit / n_dec_toks,
               E->ms_miss_comp / n_dec_toks, E->ms_io_wait / n_dec_toks, E->ms_het_wait / n_dec_toks,
               E->ms_head / n_dec_toks, E->ms_misc / n_dec_toks);
        printf("  Het/Pref stats: lookahead=%llu/%llu (%.1f%% prec) | A55_exp=%.1f/tok | NPU_exp=%.1f/tok | a55_wait=%.1f npu_wait=%.1f merge=%.1f | dense_npu=%.1f dense_cpu=%.1f | head_dsp=%.2f\n",
               (unsigned long long)E->pref_hits, (unsigned long long)E->pref_issued,
               E->pref_issued ? (100.0 * E->pref_hits / E->pref_issued) : 0.0,
               (double)E->a55_exps / n_dec_toks, (double)E->npu_exps / n_dec_toks,
               E->ms_a55_wait / n_dec_toks, E->ms_npu_wait / n_dec_toks, E->ms_merge / n_dec_toks,
               E->ms_dense_npu / n_dec_toks, E->ms_dense_cpu / n_dec_toks,
               E->ms_head_dsp / n_dec_toks);
        if (E->a55_part_gu > 0) {
            printf("  A55-PartGU (cap=%d/9 mode=%d): full_hit(L=%.1f/t a55=%.1f/t stole=%.1f/t w=%.2fms) 1_miss(L=%.1f/t a55=%.1f/t stole=%.1f/t w=%.2fms) 2p_miss(L=%.1f/t a55=%.1f/t stole=%.1f/t w=%.2fms)\n",
                   E->a55_part_gu, E->a55_part_gu_mode,
                   (double)E->part_gu_layers[0] / n_dec_toks, (double)E->part_gu_a55_blks[0] / n_dec_toks, (double)E->part_gu_stole_blks[0] / n_dec_toks, E->ms_part_gu_wait[0] / n_dec_toks,
                   (double)E->part_gu_layers[1] / n_dec_toks, (double)E->part_gu_a55_blks[1] / n_dec_toks, (double)E->part_gu_stole_blks[1] / n_dec_toks, E->ms_part_gu_wait[1] / n_dec_toks,
                   (double)E->part_gu_layers[2] / n_dec_toks, (double)E->part_gu_a55_blks[2] / n_dec_toks, (double)E->part_gu_stole_blks[2] / n_dec_toks, E->ms_part_gu_wait[2] / n_dec_toks);
        }
        ds41_npu_diag_print(E, "POST");
        if (E->decode_dyn_k > 0.0f || E->has_layer_dyn_k || E->force_layer_k_val > 0) {
            uint64_t dk[4] = {0, 0, 0, 0};
            for (int l = 0; l < DS41_N_LAYERS; l++) for (int j = 0; j < 4; j++) dk[j] += E->dyn_k_hist[l][j];
            uint64_t dtot = dk[0] + dk[1] + dk[2] + dk[3];
            double avg_k = dtot ? (2.0 * dk[0] + 3.0 * dk[1] + 4.0 * dk[2] + 6.0 * dk[3]) / (double)dtot : 0.0;
            printf("  DynK stats: thresh=%.2f layer_dyn=%d avg_k=%.3f | k2=%.1f%% k3=%.1f%% k4=%.1f%% k6=%.1f%% | cold4_drop=%llu kept_hot=%llu\n",
                   E->decode_dyn_k, E->has_layer_dyn_k, avg_k,
                   dtot ? 100.0 * dk[0] / dtot : 0.0, dtot ? 100.0 * dk[1] / dtot : 0.0,
                   dtot ? 100.0 * dk[2] / dtot : 0.0, dtot ? 100.0 * dk[3] / dtot : 0.0,
                   (unsigned long long)E->cold4_dropped_cold, (unsigned long long)E->cold4_kept_hot);
            printf("  DynK layers:");
            for (int l = 0; l < DS41_N_LAYERS; l++) {
                uint64_t lt = E->dyn_k_hist[l][0] + E->dyn_k_hist[l][1] + E->dyn_k_hist[l][2] + E->dyn_k_hist[l][3];
                double lk = lt ? (2.0 * E->dyn_k_hist[l][0] + 3.0 * E->dyn_k_hist[l][1] + 4.0 * E->dyn_k_hist[l][2] + 6.0 * E->dyn_k_hist[l][3]) / (double)lt : 0.0;
                printf(" L%d=%.2f", l, lk);
            }
            printf("\n");
        }
        printf("  Extra stats: PeakRSS=%.1f MiB | P50=%.1f P95=%.1f ms/tok | ssd_bytes=%llu | pref_iss_bytes=%llu | short_reads=%llu retried_ok=%llu io_fatal=%d\n",
               ds41_peak_rss_mb(), p50_ms, p95_ms,
               (unsigned long long)E->cache.total_ssd_bytes,
               (unsigned long long)E->pref_issued_bytes,
               (unsigned long long)E->io_short_reads,
               (unsigned long long)E->io_retried_ok,
               E->io_fatal_error);
        printf("  ColdPipe/V12: cold_pipe=%d det_merge=%d a55_smart=%d | blocked_overlap=%.2f ms/tok (events=%llu)\n",
               E->cold_pipe, E->deterministic_merge, E->a55_smart,
               E->ms_cold_blocked_overlap / n_dec_toks, (unsigned long long)E->cold_blocked_events);
        printf("  [V14-STATS] ob_mhc=%d early_io=%d ffn_mhc=%d(io=%llu,part=%llu,fb=%llu) eng_ov=%d(hits=%llu) interleave=%d | startup_tier=%s(%.2fms) obs_tier=%s(dh=%.1f)\n",
               E->v14_ob_mhc, E->v14_early_io, E->v14_ffn_mhc,
               (unsigned long long)E->v14_ffn_mhc_hidden_io, (unsigned long long)E->v14_ffn_mhc_hidden_part,
               (unsigned long long)E->v14_ffn_mhc_fallback,
               E->v14_eng_overlap, (unsigned long long)E->v14_eng_overlap_hits, E->v14_interleave,
               E->startup_tier_slow ? "SLOW" : "FAST", E->startup_head_dsp_med,
               ((E->ms_dense + E->ms_head) / n_dec_toks >= 84.0) ? "SLOW" : "FAST",
               (E->ms_dense + E->ms_head) / n_dec_toks);
        if (E->n_rolling_wins > 0) {
            for (int ri = 0; ri < E->n_rolling_wins; ri++) {
                const ds41_rolling_win_t *rw = &E->rolling_wins[ri];
                printf("  [ROLLING-32] steps=%d..%d ms=%.1f dh=%.1f head_dsp=%.2f moe_hit=%.1f miss_cp=%.1f io_w=%.1f het_w=%.1f hit=%.1f%% tier=%s\n",
                       rw->step0, rw->step1, rw->ms_tok, rw->dh_ms, rw->head_dsp_ms,
                       rw->moe_hit_ms, rw->miss_comp_ms, rw->io_wait_ms, rw->het_wait_ms,
                       rw->hit_pct, (rw->dh_ms >= 84.0) ? "SLOW" : "FAST");
            }
        }
        /* V14-C Split wait & first-check ready_mask summary */
        {
            uint64_t rm_tot[4] = {0, 0, 0, 0};
            double wf_tot = 0.0, wu_tot = 0.0, wd_tot = 0.0;
            for (int kb = 0; kb < 3; kb++) for (int mb = 0; mb < 2; mb++) for (int qb = 0; qb < 3; qb++) {
                for (int c = 0; c < 4; c++) rm_tot[c] += E->v14_rm_check_cnt[kb][mb][qb][c];
                wf_tot += E->v14_wait_first[kb][mb][qb];
                wu_tot += E->v14_wait_up[kb][mb][qb];
                wd_tot += E->v14_wait_down[kb][mb][qb];
            }
            uint64_t rsum = rm_tot[0] + rm_tot[1] + rm_tot[2] + rm_tot[3];
            if (rsum > 0) {
                printf("  [V14-RM-WAIT] checks=%llu | rm0=%.1f%% rm1_gate_only=%.1f%% rm3_gu=%.1f%% rm7_all=%.1f%% | wait_first=%.2f wait_up=%.2f wait_down=%.2f ms/tok\n",
                       (unsigned long long)rsum,
                       100.0 * rm_tot[0] / rsum, 100.0 * rm_tot[1] / rsum,
                       100.0 * rm_tot[2] / rsum, 100.0 * rm_tot[3] / rsum,
                       wf_tot / n_dec_toks, wu_tot / n_dec_toks, wd_tot / n_dec_toks);
                if (E->profile_layers) {
                    const char *knames[3] = {"k<=3", "k=4", "k>=5"};
                    const char *mnames[2] = {"1miss", "2+miss"};
                    const char *qnames[3] = {"IQ1_M", "IQ2_XXS", "IQ2_XS"};
                    printf("  [V14-RM-BUCKETS] (k x miss x qtype: checks, gate_only%%, wait_first/up/down ms/tok):\n");
                    for (int kb = 0; kb < 3; kb++) for (int mb = 0; mb < 2; mb++) for (int qb = 0; qb < 3; qb++) {
                        uint64_t c0 = E->v14_rm_check_cnt[kb][mb][qb][0], c1 = E->v14_rm_check_cnt[kb][mb][qb][1];
                        uint64_t c2 = E->v14_rm_check_cnt[kb][mb][qb][2], c3 = E->v14_rm_check_cnt[kb][mb][qb][3];
                        uint64_t cs = c0 + c1 + c2 + c3;
                        if (!cs) continue;
                        printf("    %-4s %-6s %-7s: n=%4llu rm0=%4.1f%% rm1=%4.1f%% rm3=%4.1f%% rm7=%4.1f%% | wf=%5.2f wu=%5.2f wd=%5.2f ms/t\n",
                               knames[kb], mnames[mb], qnames[qb], (unsigned long long)cs,
                               100.0 * c0 / cs, 100.0 * c1 / cs, 100.0 * c2 / cs, 100.0 * c3 / cs,
                               E->v14_wait_first[kb][mb][qb] / n_dec_toks,
                               E->v14_wait_up[kb][mb][qb] / n_dec_toks,
                               E->v14_wait_down[kb][mb][qb] / n_dec_toks);
                    }
                }
            }
        }
        if (E->parity_digest) {
            printf("  [PARITY-DIGEST] steps=%d last_top1=%d | route_fnv=0x%016llx | logits_fnv=0x%016llx | ssd_bytes=%llu | H_fnv(L0,L1,L6,L14,L20,L39)=0x%016llx,0x%016llx,0x%016llx,0x%016llx,0x%016llx,0x%016llx\n",
                   n_dec_toks, E->parity_last_top1,
                   (unsigned long long)E->parity_route_hash,
                   (unsigned long long)E->parity_logits_hash,
                   (unsigned long long)E->cache.total_ssd_bytes,
                   (unsigned long long)E->parity_h_hash[0], (unsigned long long)E->parity_h_hash[1],
                   (unsigned long long)E->parity_h_hash[2], (unsigned long long)E->parity_h_hash[3],
                   (unsigned long long)E->parity_h_hash[4], (unsigned long long)E->parity_h_hash[5]);
        }
        if (E->profile_layers) {
            printf("  [LAYER-PROFILE] (per-tok means over %d decode toks):\n", n_dec_toks);
            for (int l = 0; l < DS41_N_LAYERS; l++) {
                double lk = (double)E->layer_lookups[l] / n_dec_toks;
                double lm = (double)E->layer_misses[l] / n_dec_toks;
                double hp = E->layer_lookups[l] ? 100.0 * (1.0 - (double)E->layer_misses[l] / E->layer_lookups[l]) : 0.0;
                double rm1p = E->v14_layer_rm_checks[l] ? (100.0 * E->v14_layer_rm_gate_only[l] / E->v14_layer_rm_checks[l]) : 0.0;
                printf("    L%02d q=%2d/%2d/%2d | k=%.2f miss=%.2f hit=%5.1f%% | io_wait=%5.2f(f=%.2f,u=%.2f,d=%.2f) a55_wait=%4.2f moe=%5.2f ms | rm1=%4.1f%% ssd=%.2fMB/t\n",
                       l, E->gguf.exp_banks[l][0].qtype, E->gguf.exp_banks[l][1].qtype, E->gguf.exp_banks[l][2].qtype,
                       lk, lm, hp,
                       E->ms_layer_io_wait[l] / n_dec_toks,
                       E->v14_layer_wait_first[l] / n_dec_toks,
                       E->v14_layer_wait_up[l] / n_dec_toks,
                       E->v14_layer_wait_down[l] / n_dec_toks,
                       E->ms_layer_a55_wait[l] / n_dec_toks,
                       E->ms_layer_moe[l] / n_dec_toks,
                       rm1p, (double)E->layer_ssd_bytes[l] / 1e6 / n_dec_toks);
            }
            const char *qbn[3] = { "IQ1_M", "IQ2_XXS", "IQ2_XS" };
            printf("  [A55-BUCKETS] wait_ms/tok (dispatches) by qtype x n_miss_new(0..4+):\n");
            for (int qb = 0; qb < 3; qb++) {
                printf("    %-7s:", qbn[qb]);
                for (int nb = 0; nb < 5; nb++) {
                    printf(" m%d=%.2f(%llu)", nb, E->ms_a55_wait_bkt[qb][nb] / n_dec_toks,
                           (unsigned long long)E->a55_cnt_bkt[qb][nb]);
                }
                printf("\n");
            }
        }
        if (E->b2_rounds > 0) {
            double ms_round = dec_ms / (double)E->b2_rounds;
            double slots_r  = (double)E->b2_total_slots / (double)E->b2_rounds;
            double union_r  = (double)E->b2_union_exps / (double)E->b2_rounds;
            double ovlp_r   = (double)E->b2_overlap_exps / (double)E->b2_rounds;
            double saved_mb = (double)E->b2_dedup_bytes_saved / 1e6 / (double)E->b2_rounds;
            double ssd_r    = (double)E->cache.total_ssd_bytes / 1e9 / (double)E->b2_rounds;
            printf("  [B2-IDEAL-VERIFIER] rounds=%llu | ms/round=%.2f (eff=%.2f tok/s @ p=1.0) | slots=%.1f/r union=%.1f/r overlap=%.1f/r (%.1f%% dedup) | ssd=%.3fGB/r saved=%.1fMB/r | gate_p1_400ms=%s gate_p08_340ms=%s\n",
                   (unsigned long long)E->b2_rounds, ms_round, 2000.0 / ms_round,
                   slots_r, union_r, ovlp_r, slots_r > 0 ? 100.0 * ovlp_r / slots_r : 0.0,
                   ssd_r, saved_mb,
                   (ms_round <= 400.0) ? "PASS" : "FAIL",
                   (ms_round <= 340.0) ? "PASS" : "FAIL");
            if (E->profile_layers) {
                printf("  [B2-LAYER-EVENTS] (per-round means over %llu B=2 rounds):\n", (unsigned long long)E->b2_rounds);
                for (int l = 0; l < DS41_N_LAYERS; l++) {
                    double dr = (double)E->b2_rounds;
                    printf("    L%02d slots=%.2f union=%.2f | hit_both=%.2f hit_one=%.2f miss_shared=%.2f miss_one=%.2f\n",
                           l, E->b2_layer_slots[l] / dr, E->b2_layer_union[l] / dr,
                           E->b2_layer_hit_both[l] / dr, E->b2_layer_hit_one[l] / dr,
                           E->b2_layer_miss_shared[l] / dr, E->b2_layer_miss_one[l] / dr);
                }
            }
        }
        if (E->batch_uniq_exps > 0) {
            printf("  BatchMoE stats: uniq=%.2f/tok (hit=%.2f miss=%.2f, dedup=%.1f%%)\n",
                   (double)E->batch_uniq_exps / n_dec_toks,
                   (double)E->batch_uniq_hits / n_dec_toks,
                   (double)E->batch_uniq_misses / n_dec_toks,
                   E->cache.total_lookups ? (100.0 * (1.0 - (double)E->batch_uniq_exps / (double)E->cache.total_lookups)) : 0.0);
        }
        if (use_spec) {
            printf("  Spec stats (Prompt-Lookup N-gram): batches=%d | accepted=%d/%d (%.1f%%) | tok/step=%.2f\n",
                   n_spec_batches, n_spec_accepted, n_spec_drafted,
                   n_spec_drafted ? (100.0 * n_spec_accepted / n_spec_drafted) : 0.0,
                   n_dec_steps ? ((double)n_dec_toks / n_dec_steps) : 0.0);
        }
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

    if (E->trace.enabled) {
        ds41_trace_flush_all(&E->trace, (uint32_t)E->top_k, hist, (uint32_t)n_prompt,
                             first_tok_saved, (int32_t)E->meta.eos_id, hit_eos,
                             pf_ms, dec_ms, E->cache.total_lookups, E->cache.total_hits,
                             E->cache.total_ssd_bytes, E->io_short_reads);
        ds41_trace_free(&E->trace);
    }
    free(tok_lat_ms);
    free(rtoks.prompt_ids);
    free(rtoks.output_ids);

    int final_rc = E->io_fatal_error ? 2 : 0;
    a78_pool_destroy(&E->pool);
    a55_moe_pool_destroy(&E->a55_moe);
    if (!E->use_uring_moe) a55_io_pool_destroy(&E->io_pool);
    ds41_uring_destroy(&E->ring_pref);
    ds41_uring_destroy(&E->ring_moe);
    ds41_uring_destroy(&E->ring);
    npu_destroy(&E->npu);
    ds41_meta_free(&E->meta);
    ds41_gguf_close(&E->gguf);
    free(prompt_file_buf);
    free(hist);
    free(E);
    return final_rc;
}
