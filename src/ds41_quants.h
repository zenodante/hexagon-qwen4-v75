#ifndef DS41_QUANTS_H
#define DS41_QUANTS_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "ds41_iq_tables.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define DS41_QK_K 256
#define DS41_IQ1M_DELTA 0.125f

/* GGML type IDs used in DeepSeek-V4.1-Flash-1214 GSQ-RCO GGUF */
enum ds41_ggml_type {
    DS41_TYPE_F32     = 0,
    DS41_TYPE_F16     = 1,
    DS41_TYPE_Q4_0    = 2,
    DS41_TYPE_Q8_0    = 8,
    DS41_TYPE_Q5_K    = 13,
    DS41_TYPE_Q6_K    = 14,
    DS41_TYPE_IQ2_XXS = 16,
    DS41_TYPE_IQ2_XS  = 17,
    DS41_TYPE_IQ1_S   = 19,
    DS41_TYPE_IQ4_NL  = 20,
    DS41_TYPE_IQ1_M   = 29,
    DS41_TYPE_BF16    = 30,
};

typedef uint16_t ds41_fp16_t;

typedef struct __attribute__((packed)) {
    ds41_fp16_t d;
    uint16_t qs[DS41_QK_K / 8]; /* 64 B -> total 66 B */
} ds41_block_iq2_xxs_t;
_Static_assert(sizeof(ds41_block_iq2_xxs_t) == 66, "iq2_xxs=66B");

typedef struct __attribute__((packed)) {
    ds41_fp16_t d;
    uint16_t qs[DS41_QK_K / 8];     /* 64 B */
    uint8_t  scales[DS41_QK_K / 32]; /* 8 B -> total 74 B */
} ds41_block_iq2_xs_t;
_Static_assert(sizeof(ds41_block_iq2_xs_t) == 74, "iq2_xs=74B");

typedef struct __attribute__((packed)) {
    uint8_t qs[DS41_QK_K / 8];      /* 32 B */
    uint8_t qh[DS41_QK_K / 16];     /* 16 B */
    uint8_t scales[DS41_QK_K / 32]; /* 8 B -> total 56 B */
} ds41_block_iq1_m_t;
_Static_assert(sizeof(ds41_block_iq1_m_t) == 56, "iq1_m=56B");

typedef struct __attribute__((packed)) {
    ds41_fp16_t d;
    uint8_t qs[16]; /* 32 elems -> 18 B */
} ds41_block_iq4_nl_t;
_Static_assert(sizeof(ds41_block_iq4_nl_t) == 18, "iq4_nl=18B");

typedef struct __attribute__((packed)) {
    ds41_fp16_t d;
    int8_t qs[32]; /* 34 B */
} ds41_block_q8_0_t;
_Static_assert(sizeof(ds41_block_q8_0_t) == 34, "q8_0=34B");

typedef struct __attribute__((packed)) {
    ds41_fp16_t d;
    ds41_fp16_t dmin;
    uint8_t scales[12];
    uint8_t qh[DS41_QK_K / 8];
    uint8_t qs[DS41_QK_K / 2]; /* 176 B */
} ds41_block_q5_k_t;
_Static_assert(sizeof(ds41_block_q5_k_t) == 176, "q5_K=176B");

typedef struct {
    float   d;
    int8_t  qs[DS41_QK_K];
    int16_t bsums[DS41_QK_K / 16];
    int16_t bsums8[DS41_QK_K / 8]; /* 32 x 8-elem sums for zero-vdotq IQ1_M delta */
} ds41_block_q8_k_t;

/* 100% bit-exact LUT-free RAM-cache block for IQ1_M (76 B / 256 weights = 2.375 bpw, 10.50 MB/exp):
 * Every iq1s_grid weight is ternary {-1, 0, +1} -> stored as 2-bit {0, 1, 2} stride-16 packed! */
typedef struct __attribute__((packed)) {
    uint8_t  qs2[64];    /* 4 chunks x 16 B, stride-16 packed 2-bit (w+1 in 0..2) */
    uint32_t dsigns;     /* 32 bits: bit j = 1 iff 8-elem sub-block j has delta = -0.125 */
    uint8_t  scales[8];  /* exact original IQ1_M scales[8] (d16 + 16 x 3-bit scales) */
} ds41_block_t2_iq1m_t;
_Static_assert(sizeof(ds41_block_t2_iq1m_t) == 76, "t2_iq1m=76B");

/* 100% bit-exact LUT-free RAM-cache block for IQ2_XXS & IQ2_XS (106 B / 256 weights = 3.31 bpw, 14.65 MB/exp):
 * Every iq2xxs/iq2xs grid weight is in {+-8, +-25, +-43} (only 6 unique values!) ->
 * 2-bit magnitude {0,1,2} + 1-bit sign -> 1-cycle ARM NEON vqtbl1q_s8 register lookup! */
typedef struct __attribute__((packed)) {
    ds41_fp16_t d;       /* exact original fp16 super-scale */
    uint8_t  lo2[64];    /* 4 chunks x 16 B, stride-16 packed 2-bit magnitude {0:8, 1:25, 2:43} */
    uint8_t  sgn[32];    /* 4 chunks x 8 B, 1-bit sign (bit 2*p+hi -> w[p*16 + hi*8 + k]) */
    uint8_t  scales[8];  /* 16 x 4-bit scales (exact for IQ2_XS; duplicated lo/hi nibble for IQ2_XXS) */
} ds41_block_t3_iq2_t;
_Static_assert(sizeof(ds41_block_t3_iq2_t) == 106, "t3_iq2=106B");

static inline size_t ds41_type_row_bytes(int qtype, int64_t ncols) {
    switch (qtype) {
        case DS41_TYPE_F32:     return (size_t)ncols * 4u;
        case DS41_TYPE_F16:     return (size_t)ncols * 2u;
        case DS41_TYPE_BF16:    return (size_t)ncols * 2u;
        case DS41_TYPE_Q8_0:    return (size_t)(ncols / 32) * 34u;
        case DS41_TYPE_IQ4_NL:  return (size_t)(ncols / 32) * 18u;
        case DS41_TYPE_Q5_K:    return (size_t)(ncols / 256) * 176u;
        case DS41_TYPE_Q6_K:    return (size_t)(ncols / 256) * 210u;
        case DS41_TYPE_IQ2_XXS: return (size_t)(ncols / 256) * 66u;
        case DS41_TYPE_IQ2_XS:  return (size_t)(ncols / 256) * 74u;
        case DS41_TYPE_IQ1_S:   return (size_t)(ncols / 256) * 50u;
        case DS41_TYPE_IQ1_M:   return (size_t)(ncols / 256) * 56u;
        default: return 0u;
    }
}

static inline float ds41_fp16_to_f32(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    union { uint16_t u; __fp16 f; } u;
    u.u = h;
    return (float)u.f;
#else
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t v;
    if (e == 0) {
        if (m == 0) { v = s; }
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03ffu;
            v = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        v = s | 0x7f800000u | (m << 13);
    } else {
        v = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &v, 4);
    return out;
#endif
}

/* ---- Exact scalar dequantizers (reference validation & offline repacking) ---- */

static inline void ds41_dequant_iq2_xxs(const void *src, float *dst, int n) {
    const ds41_block_iq2_xxs_t *x = (const ds41_block_iq2_xxs_t *)src;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    for (int i = 0; i < nb; i++) {
        const float d = ds41_fp16_to_f32(x[i].d);
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux32[2];
            memcpy(aux32, q2, 8);
            q2 += 8;
            const uint8_t *aux8 = (const uint8_t *)aux32;
            const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t *grid = (const uint8_t *)&iq2xxs_grid[aux8[l]];
                const int8_t  *sgn  = (const int8_t  *)&signs64[(aux32[1] >> (7 * l)) & 127u];
                for (int j = 0; j < 8; j++) {
                    *dst++ = db * (float)((int)grid[j] * (int)sgn[j]);
                }
            }
        }
    }
}

static inline void ds41_dequant_iq2_xs(const void *src, float *dst, int n) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)src;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    for (int i = 0; i < nb; i++) {
        const float d = ds41_fp16_to_f32(x[i].d);
        const uint8_t *q2p = (const uint8_t *)x[i].qs;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint16_t q2[4];
            memcpy(q2, q2p, 8);
            q2p += 8;
            const float db0 = d * (0.5f + (float)(x[i].scales[ib32] & 0xf)) * 0.25f;
            const float db1 = d * (0.5f + (float)(x[i].scales[ib32] >> 4))  * 0.25f;
            for (int l = 0; l < 4; l++) {
                const float db = (l < 2) ? db0 : db1;
                const uint8_t *grid = (const uint8_t *)&iq2xs_grid[q2[l] & 511u];
                const int8_t  *sgn  = (const int8_t  *)&signs64[q2[l] >> 9];
                for (int j = 0; j < 8; j++) {
                    *dst++ = db * (float)((int)grid[j] * (int)sgn[j]);
                }
            }
        }
    }
}

static inline void ds41_dequant_iq1_m(const void *src, float *dst, int n) {
    const ds41_block_iq1_m_t *x = (const ds41_block_iq1_m_t *)src;
    const int nb = n / DS41_QK_K;
    for (int i = 0; i < nb; i++) {
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float d = ds41_fp16_to_f32(d16);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t s16 = sc[ib >> 1];
            int shift = (ib & 1) ? 6 : 0;
            float dl0 = d * (float)(2 * ((s16 >> (shift + 0)) & 7) + 1);
            float dl1 = d * (float)(2 * ((s16 >> (shift + 3)) & 7) + 1);
            for (int half = 0; half < 2; half++) {
                float dl = half ? dl1 : dl0;
                uint8_t hbyte = qh[ib * 2 + half];
                float delta0 = (hbyte & 0x08u) ? -DS41_IQ1M_DELTA : DS41_IQ1M_DELTA;
                float delta1 = (hbyte & 0x80u) ? -DS41_IQ1M_DELTA : DS41_IQ1M_DELTA;
                int idx0 = (int)qs[ib * 4 + half * 2 + 0] | (((int)hbyte << 8) & 0x700);
                int idx1 = (int)qs[ib * 4 + half * 2 + 1] | (((int)hbyte << 4) & 0x700);
                const int8_t *g0 = (const int8_t *)&iq1s_grid[idx0];
                const int8_t *g1 = (const int8_t *)&iq1s_grid[idx1];
                for (int j = 0; j < 8; j++) *dst++ = dl * ((float)g0[j] + delta0);
                for (int j = 0; j < 8; j++) *dst++ = dl * ((float)g1[j] + delta1);
            }
        }
    }
}

static inline void ds41_dequant_iq4_nl(const void *src, float *dst, int n) {
    const ds41_block_iq4_nl_t *x = (const ds41_block_iq4_nl_t *)src;
    const int nb = n / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ds41_fp16_to_f32(x[i].d);
        for (int j = 0; j < 16; j++) {
            dst[i * 32 + j]      = d * (float)ds41_kvalues_iq4nl[x[i].qs[j] & 0xf];
            dst[i * 32 + j + 16] = d * (float)ds41_kvalues_iq4nl[x[i].qs[j] >> 4];
        }
    }
}

static inline void ds41_dequant_q8_0(const void *src, float *dst, int n) {
    const ds41_block_q8_0_t *x = (const ds41_block_q8_0_t *)src;
    const int nb = n / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ds41_fp16_to_f32(x[i].d);
        for (int j = 0; j < 32; j++) {
            dst[i * 32 + j] = d * (float)x[i].qs[j];
        }
    }
}

static inline void ds41_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xfu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

static inline void ds41_dequant_q5_k(const void *src, float *dst, int n) {
    const ds41_block_q5_k_t *x = (const ds41_block_q5_k_t *)src;
    const int nb = n / DS41_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d    = ds41_fp16_to_f32(x[i].d);
        const float dmin = ds41_fp16_to_f32(x[i].dmin);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        float *y = dst + i * DS41_QK_K;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < DS41_QK_K; j += 64) {
            uint8_t sc, m;
            ds41_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * (float)sc, m1 = dmin * (float)m;
            ds41_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) {
                y[l]      = d1 * (float)((ql[l] & 0xfu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
                y[l + 32] = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - m2;
            }
            y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static inline void ds41_dequant_row(int qtype, const void *src, float *dst, int n) {
    if (qtype == DS41_TYPE_F32)      memcpy(dst, src, (size_t)n * 4u);
    else if (qtype == DS41_TYPE_BF16) {
        const uint16_t *p = (const uint16_t *)src;
        for (int i = 0; i < n; i++) { uint32_t u = (uint32_t)p[i] << 16; memcpy(&dst[i], &u, 4); }
    } else if (qtype == DS41_TYPE_Q8_0)    ds41_dequant_q8_0(src, dst, n);
    else if (qtype == DS41_TYPE_Q5_K)      ds41_dequant_q5_k(src, dst, n);
    else if (qtype == DS41_TYPE_IQ4_NL)    ds41_dequant_iq4_nl(src, dst, n);
    else if (qtype == DS41_TYPE_IQ1_M)     ds41_dequant_iq1_m(src, dst, n);
    else if (qtype == DS41_TYPE_IQ2_XXS)   ds41_dequant_iq2_xxs(src, dst, n);
    else if (qtype == DS41_TYPE_IQ2_XS)    ds41_dequant_iq2_xs(src, dst, n);
}

/* ---- Q8_K activation quantization (for IQ1_M / IQ2_XXS / IQ2_XS dot products) ---- */

static inline void ds41_quantize_q8_k(const float *x, ds41_block_q8_k_t *y, int n) {
    const int nb = n / DS41_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * DS41_QK_K;
        float maxv = 0.0f, amax = 0.0f;
        for (int j = 0; j < DS41_QK_K; j++) {
            float ax = fabsf(xb[j]);
            if (ax > amax) { amax = ax; maxv = xb[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, DS41_QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            memset(y[i].bsums8, 0, sizeof(y[i].bsums8));
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < DS41_QK_K; j++) {
            int v = (int)lrintf(iscale * xb[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < 32; j++) {
            int s = 0;
            for (int k = 0; k < 8; k++) s += y[i].qs[j * 8 + k];
            y[i].bsums8[j] = (int16_t)s;
        }
        for (int j = 0; j < 16; j++) {
            y[i].bsums[j] = (int16_t)(y[i].bsums8[2 * j] + y[i].bsums8[2 * j + 1]);
        }
        y[i].d = 1.0f / iscale;
    }
}

/* ---- ARMv8.2-A NEON DOTPROD (vdotq_s32) kernels: B=1 and weight-reused B=2/3 ---- */

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

static inline float ds41_dot_iq2_xxs_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    const ds41_block_iq2_xxs_t *x = (const ds41_block_iq2_xxs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t aux32[4];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const float d = ds41_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        const int8_t *q8 = y[i].qs;
        int32x4_t sumi = mzero;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;
            memcpy(aux32, q2, 16);
            q2 += 16;

            int8x16_t w0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[0])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[1]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127u)))));
            int8x16_t w1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[2])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[3]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127u)))));
            int8x16_t w2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[8])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[9]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  7) & 127u)))));
            int8x16_t w3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[10])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[11]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 21) & 127u)))));

            int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, w0, q8_0), w1, q8_1);
            int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, w2, q8_2), w3, q8_3);
            int32x4_t vsc = vcombine_s32(vdup_n_s32((int32_t)(((aux32[1] >> 28) << 1) | 1u)),
                                         vdup_n_s32((int32_t)(((aux32[3] >> 28) << 1) | 1u)));
            sumi = vmlaq_s32(sumi, vpaddq_s32(p1, p2), vsc);
        }
        sumf += d * (float)vaddvq_s32(sumi);
    }
    return 0.125f * sumf;
}

static inline void ds41_dot_iq2_xxs_b1_2r(int n, const void *vx0, const void *vx1,
                                          const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const ds41_block_iq2_xxs_t *x0 = (const ds41_block_iq2_xxs_t *)vx0;
    const ds41_block_iq2_xxs_t *x1 = (const ds41_block_iq2_xxs_t *)vx1;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t a32[4], b32[4];
    const uint8_t *a8 = (const uint8_t *)a32;
    const uint8_t *b8 = (const uint8_t *)b32;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const float yd = y[i].d;
        const float d0 = ds41_fp16_to_f32(x0[i].d) * yd;
        const float d1 = ds41_fp16_to_f32(x1[i].d) * yd;
        const uint8_t *p0 = (const uint8_t *)x0[i].qs;
        const uint8_t *p1 = (const uint8_t *)x1[i].qs;
        const int8_t *q8 = y[i].qs;
        int32x4_t sumi0 = mzero, sumi1 = mzero;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            memcpy(a32, p0, 16); p0 += 16;
            memcpy(b32, p1, 16); p1 += 16;

            int8x16_t wa0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + a8[0])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + a8[1]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((a32[1] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((a32[1] >>  7) & 127u)))));
            int8x16_t wa1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + a8[2])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + a8[3]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((a32[1] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((a32[1] >> 21) & 127u)))));
            int8x16_t wa2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + a8[8])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + a8[9]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((a32[3] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((a32[3] >>  7) & 127u)))));
            int8x16_t wa3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + a8[10])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + a8[11]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((a32[3] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((a32[3] >> 21) & 127u)))));

            int32x4_t pa1 = vdotq_s32(vdotq_s32(mzero, wa0, q8_0), wa1, q8_1);
            int32x4_t pa2 = vdotq_s32(vdotq_s32(mzero, wa2, q8_2), wa3, q8_3);
            int32x4_t vsca = vcombine_s32(vdup_n_s32((int32_t)(((a32[1] >> 28) << 1) | 1u)),
                                          vdup_n_s32((int32_t)(((a32[3] >> 28) << 1) | 1u)));
            sumi0 = vmlaq_s32(sumi0, vpaddq_s32(pa1, pa2), vsca);

            int8x16_t wb0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + b8[0])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + b8[1]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((b32[1] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((b32[1] >>  7) & 127u)))));
            int8x16_t wb1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + b8[2])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + b8[3]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((b32[1] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((b32[1] >> 21) & 127u)))));
            int8x16_t wb2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + b8[8])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + b8[9]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((b32[3] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((b32[3] >>  7) & 127u)))));
            int8x16_t wb3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + b8[10])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + b8[11]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((b32[3] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((b32[3] >> 21) & 127u)))));

            int32x4_t pb1 = vdotq_s32(vdotq_s32(mzero, wb0, q8_0), wb1, q8_1);
            int32x4_t pb2 = vdotq_s32(vdotq_s32(mzero, wb2, q8_2), wb3, q8_3);
            int32x4_t vscb = vcombine_s32(vdup_n_s32((int32_t)(((b32[1] >> 28) << 1) | 1u)),
                                          vdup_n_s32((int32_t)(((b32[3] >> 28) << 1) | 1u)));
            sumi1 = vmlaq_s32(sumi1, vpaddq_s32(pb1, pb2), vscb);
        }
        sumf0 += d0 * (float)vaddvq_s32(sumi0);
        sumf1 += d1 * (float)vaddvq_s32(sumi1);
    }
    *out0 = 0.125f * sumf0;
    *out1 = 0.125f * sumf1;
}

static inline void ds41_dot_iq2_xxs_bN(int n, int B, const void *vx,
                                       const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq2_xxs_t *x = (const ds41_block_iq2_xxs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t aux32[4];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const float dx = ds41_fp16_to_f32(x[i].d);
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        int32x4_t sumi[8] = {mzero, mzero, mzero, mzero, mzero, mzero, mzero, mzero};
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            memcpy(aux32, q2, 16);
            q2 += 16;
            int8x16_t w0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[0])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[1]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127u)))));
            int8x16_t w1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[2])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[3]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127u)))));
            int8x16_t w2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[8])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[9]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  0) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  7) & 127u)))));
            int8x16_t w3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xxs_grid + aux8[10])),
                            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[11]))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 14) & 127u))),
                            vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 21) & 127u)))));
            int32x4_t vsc = vcombine_s32(vdup_n_s32((int32_t)(((aux32[1] >> 28) << 1) | 1u)),
                                         vdup_n_s32((int32_t)(((aux32[3] >> 28) << 1) | 1u)));
            const int qoff = ib32 * 32;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, w0, vld1q_s8(q8 +  0)), w1, vld1q_s8(q8 + 16));
                int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, w2, vld1q_s8(q8 + 32)), w3, vld1q_s8(q8 + 48));
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(p1, p2), vsc);
            }
        }
        for (int b = 0; b < B; b++) sumf[b] += (dx * ys[b][i].d) * (float)vaddvq_s32(sumi[b]);
    }
    for (int b = 0; b < B; b++) out[b] = 0.125f * sumf[b];
}

static inline float ds41_dot_iq2_xs_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const float d = ds41_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *q2p = (const uint8_t *)x[i].qs;
        const int8_t *q8 = y[i].qs;
        const uint8x8_t sc8 = vld1_u8(x[i].scales);
        uint8x16_t sc = vcombine_u8(vzip1_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)),
                                    vzip2_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)));
        sc = vaddq_u8(vshlq_n_u8(sc, 1), vdupq_n_u8(1));
        uint16x8_t sc1 = vmovl_u8(vget_low_u8(sc));
        uint16x8_t sc2 = vmovl_u8(vget_high_u8(sc));
        int32x4_t scales32[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc2))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc2))),
        };
        int32x4_t sumi = mzero;
        for (int ib64 = 0; ib64 < 4; ib64++) {
            uint16_t q2[8];
            memcpy(q2, q2p, 16);
            q2p += 16;
            int8x16_t w0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[0] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[1] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[0] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[1] >> 9)))));
            int8x16_t w1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[2] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[3] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[2] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[3] >> 9)))));
            int8x16_t w2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[4] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[5] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[4] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[5] >> 9)))));
            int8x16_t w3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[6] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[7] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[6] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[7] >> 9)))));
            int32x4_t p1 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
            int32x4_t p2 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
            int32x4_t p3 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
            int32x4_t p4 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
            int32x4_t p  = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, scales32[ib64]);
            q8 += 64;
        }
        sumf += d * (float)vaddvq_s32(sumi);
    }
    return 0.125f * sumf;
}

static inline void ds41_dot_iq2_xs_b1_2r(int n, const void *vx0, const void *vx1,
                                         const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const ds41_block_iq2_xs_t *x0 = (const ds41_block_iq2_xs_t *)vx0;
    const ds41_block_iq2_xs_t *x1 = (const ds41_block_iq2_xs_t *)vx1;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t mzero = vdupq_n_s32(0);
    const uint8x8_t m0f8 = vdup_n_u8(0xf);
    const uint8x16_t one8 = vdupq_n_u8(1);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const float yd = y[i].d;
        const float d0 = ds41_fp16_to_f32(x0[i].d) * yd;
        const float d1 = ds41_fp16_to_f32(x1[i].d) * yd;
        const uint8_t *p0 = (const uint8_t *)x0[i].qs;
        const uint8_t *p1 = (const uint8_t *)x1[i].qs;
        const int8_t *q8 = y[i].qs;

        uint8x8_t sc8a = vld1_u8(x0[i].scales);
        uint8x16_t sca = vaddq_u8(vshlq_n_u8(vcombine_u8(vzip1_u8(vand_u8(sc8a, m0f8), vshr_n_u8(sc8a, 4)),
                                                         vzip2_u8(vand_u8(sc8a, m0f8), vshr_n_u8(sc8a, 4))), 1), one8);
        uint16x8_t sca1 = vmovl_u8(vget_low_u8(sca)), sca2 = vmovl_u8(vget_high_u8(sca));
        int32x4_t scales_a[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca1))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca2))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca2))),
        };

        uint8x8_t sc8b = vld1_u8(x1[i].scales);
        uint8x16_t scb = vaddq_u8(vshlq_n_u8(vcombine_u8(vzip1_u8(vand_u8(sc8b, m0f8), vshr_n_u8(sc8b, 4)),
                                                         vzip2_u8(vand_u8(sc8b, m0f8), vshr_n_u8(sc8b, 4))), 1), one8);
        uint16x8_t scb1 = vmovl_u8(vget_low_u8(scb)), scb2 = vmovl_u8(vget_high_u8(scb));
        int32x4_t scales_b[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb1))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb2))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb2))),
        };

        int32x4_t sumi0 = mzero, sumi1 = mzero;
        for (int ib64 = 0; ib64 < 4; ib64++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            uint16_t qa[8], qb[8];
            memcpy(qa, p0, 16); p0 += 16;
            memcpy(qb, p1, 16); p1 += 16;

            int8x16_t wa0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qa[0] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qa[1] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qa[0] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qa[1] >> 9)))));
            int8x16_t wa1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qa[2] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qa[3] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qa[2] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qa[3] >> 9)))));
            int8x16_t wa2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qa[4] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qa[5] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qa[4] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qa[5] >> 9)))));
            int8x16_t wa3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qa[6] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qa[7] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qa[6] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qa[7] >> 9)))));
            int32x4_t pa = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wa0, q8_0), vdotq_s32(mzero, wa1, q8_1)),
                                      vpaddq_s32(vdotq_s32(mzero, wa2, q8_2), vdotq_s32(mzero, wa3, q8_3)));
            sumi0 = vmlaq_s32(sumi0, pa, scales_a[ib64]);

            int8x16_t wb0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qb[0] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qb[1] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qb[0] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qb[1] >> 9)))));
            int8x16_t wb1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qb[2] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qb[3] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qb[2] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qb[3] >> 9)))));
            int8x16_t wb2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qb[4] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qb[5] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qb[4] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qb[5] >> 9)))));
            int8x16_t wb3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (qb[6] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (qb[7] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (qb[6] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (qb[7] >> 9)))));
            int32x4_t pb = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wb0, q8_0), vdotq_s32(mzero, wb1, q8_1)),
                                      vpaddq_s32(vdotq_s32(mzero, wb2, q8_2), vdotq_s32(mzero, wb3, q8_3)));
            sumi1 = vmlaq_s32(sumi1, pb, scales_b[ib64]);
        }
        sumf0 += d0 * (float)vaddvq_s32(sumi0);
        sumf1 += d1 * (float)vaddvq_s32(sumi1);
    }
    *out0 = 0.125f * sumf0;
    *out1 = 0.125f * sumf1;
}

static inline void ds41_dot_iq2_xs_bN(int n, int B, const void *vx,
                                      const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const float dx = ds41_fp16_to_f32(x[i].d);
        const uint8_t *q2p = (const uint8_t *)x[i].qs;
        const uint8x8_t sc8 = vld1_u8(x[i].scales);
        uint8x16_t sc = vcombine_u8(vzip1_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)),
                                    vzip2_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)));
        sc = vaddq_u8(vshlq_n_u8(sc, 1), vdupq_n_u8(1));
        uint16x8_t sc1 = vmovl_u8(vget_low_u8(sc));
        uint16x8_t sc2 = vmovl_u8(vget_high_u8(sc));
        int32x4_t scales32[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc2))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc2))),
        };
        int32x4_t sumi[8] = {mzero, mzero, mzero, mzero, mzero, mzero, mzero, mzero};
        for (int ib64 = 0; ib64 < 4; ib64++) {
            uint16_t q2[8];
            memcpy(q2, q2p, 16);
            q2p += 16;
            int8x16_t w0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[0] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[1] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[0] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[1] >> 9)))));
            int8x16_t w1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[2] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[3] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[2] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[3] >> 9)))));
            int8x16_t w2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[4] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[5] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[4] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[5] >> 9)))));
            int8x16_t w3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t *)(iq2xs_grid + (q2[6] & 511u))),
                            vld1_s8((const int8_t *)(iq2xs_grid + (q2[7] & 511u)))),
                vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q2[6] >> 9))),
                            vld1_s8((const int8_t *)(signs64 + (q2[7] >> 9)))));
            const int qoff = ib64 * 64;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p1 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
                int32x4_t p2 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
                int32x4_t p3 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
                int32x4_t p4 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
                int32x4_t p  = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
                sumi[b] = vmlaq_s32(sumi[b], p, scales32[ib64]);
            }
        }
        for (int b = 0; b < B; b++) sumf[b] += (dx * ys[b][i].d) * (float)vaddvq_s32(sumi[b]);
    }
    for (int b = 0; b < B; b++) out[b] = 0.125f * sumf[b];
}

static inline float ds41_dot_iq1_m_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    const ds41_block_iq1_m_t *x = (const ds41_block_iq1_m_t *)vx;
    const int nb = n / DS41_QK_K;
    static const int32_t sh3_arr[4]   = { 0, -3, -6, -9 };
    static const uint8_t bmask8_arr[8]= { 0x08, 0x80, 0x08, 0x80, 0x08, 0x80, 0x08, 0x80 };
    const int32x4_t vsh3    = vld1q_s32(sh3_arr);
    const uint8x8_t vbmask8 = vld1_u8(bmask8_arr);
    const int32x4_t mask    = vdupq_n_s32(0x7);
    const int32x4_t mone    = vdupq_n_s32(1);
    const int32x4_t mzero   = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const int8_t  *q8  = y[i].qs;
        const int16_t *bs8 = y[i].bsums8;
        const uint8_t *qs  = x[i].qs;
        const uint8_t *qh  = x[i].qh;
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        int32x4_t sumi1 = mzero, sumi2 = mzero;
        for (int ib = 0; ib < 4; ib++) {
            uint32_t qh4;
            memcpy(&qh4, qh, 4);
            int8x16_t q1_0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((qh4 <<  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((qh4 <<  4) & 0x700u)))));
            int8x16_t q1_1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((qh4      ) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((qh4 >>  4) & 0x700u)))));
            int8x16_t q1_2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((qh4 >>  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((qh4 >> 12) & 0x700u)))));
            int8x16_t q1_3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((qh4 >> 16) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((qh4 >> 20) & 0x700u)))));

            int32x4_t p1 = vpaddq_s32(vdotq_s32(mzero, q1_0, vld1q_s8(q8 +  0)), vdotq_s32(mzero, q1_1, vld1q_s8(q8 + 16)));
            int32x4_t p2 = vpaddq_s32(vdotq_s32(mzero, q1_2, vld1q_s8(q8 + 32)), vdotq_s32(mzero, q1_3, vld1q_s8(q8 + 48)));
            int32x4_t p12 = vpaddq_s32(p1, p2);
            q8 += 64;

            /* Pure-register delta mask (ZERO stack store-to-load forwarding stall!) */
            uint8x8_t qh8 = vreinterpret_u8_u32(vdup_n_u32(qh4));
            uint16x8_t mneg = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vtst_u8(vzip1_u8(qh8, qh8), vbmask8))));
            int16x8_t bv = vld1q_s16(bs8);
            int32x4_t p34 = vpaddlq_s16(vbslq_s16(mneg, vnegq_s16(bv), bv));
            bs8 += 8;

            int32x4_t scales_4 = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sc[ib]), vsh3), mask), 1), mone);
            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);
            qs += 8; qh += 4;
        }
        sumf += y[i].d * ds41_fp16_to_f32(d16) *
                ((float)vaddvq_s32(sumi1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sumi2));
    }
    return sumf;
}

static inline void ds41_dot_iq1_m_b1_2r(int n, const void *vx0, const void *vx1,
                                        const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const ds41_block_iq1_m_t *x0 = (const ds41_block_iq1_m_t *)vx0;
    const ds41_block_iq1_m_t *x1 = (const ds41_block_iq1_m_t *)vx1;
    const int nb = n / DS41_QK_K;
    static const int32_t sh3_arr[4]   = { 0, -3, -6, -9 };
    static const uint8_t bmask8_arr[8]= { 0x08, 0x80, 0x08, 0x80, 0x08, 0x80, 0x08, 0x80 };
    const int32x4_t vsh3    = vld1q_s32(sh3_arr);
    const uint8x8_t vbmask8 = vld1_u8(bmask8_arr);
    const int32x4_t mask    = vdupq_n_s32(0x7);
    const int32x4_t mone    = vdupq_n_s32(1);
    const int32x4_t mzero   = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const int8_t  *q8  = y[i].qs;
        const int16_t *bs8 = y[i].bsums8;
        const uint8_t *qsa = x0[i].qs, *qha = x0[i].qh;
        const uint8_t *qsb = x1[i].qs, *qhb = x1[i].qh;
        uint16_t sca[4], scb[4];
        memcpy(sca, x0[i].scales, 8);
        memcpy(scb, x1[i].scales, 8);
        uint16_t da16 = (uint16_t)((sca[0] >> 12) | ((sca[1] >> 8) & 0x00f0u) |
                                   ((sca[2] >> 4) & 0x0f00u) | (sca[3] & 0xf000u));
        uint16_t db16 = (uint16_t)((scb[0] >> 12) | ((scb[1] >> 8) & 0x00f0u) |
                                   ((scb[2] >> 4) & 0x0f00u) | (scb[3] & 0xf000u));
        int32x4_t sa1 = mzero, sa2 = mzero, sb1 = mzero, sb2 = mzero;
        for (int ib = 0; ib < 4; ib++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;
            int16x8_t bv = vld1q_s16(bs8);
            int16x8_t nbv = vnegq_s16(bv);
            bs8 += 8;

            uint32_t qha4, qhb4;
            memcpy(&qha4, qha, 4); qha += 4;
            memcpy(&qhb4, qhb, 4); qhb += 4;

            int8x16_t a0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[0] | ((qha4 <<  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[1] | ((qha4 <<  4) & 0x700u)))));
            int8x16_t a1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[2] | ((qha4      ) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[3] | ((qha4 >>  4) & 0x700u)))));
            int8x16_t a2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[4] | ((qha4 >>  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[5] | ((qha4 >> 12) & 0x700u)))));
            int8x16_t a3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[6] | ((qha4 >> 16) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsa[7] | ((qha4 >> 20) & 0x700u)))));
            qsa += 8;

            int32x4_t pa12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, a0, q8_0), vdotq_s32(mzero, a1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, a2, q8_2), vdotq_s32(mzero, a3, q8_3)));
            uint8x8_t qha8 = vreinterpret_u8_u32(vdup_n_u32(qha4));
            uint16x8_t ma = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vtst_u8(vzip1_u8(qha8, qha8), vbmask8))));
            int32x4_t pa34 = vpaddlq_s16(vbslq_s16(ma, nbv, bv));
            int32x4_t vsca = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sca[ib]), vsh3), mask), 1), mone);
            sa1 = vmlaq_s32(sa1, vsca, pa12);
            sa2 = vmlaq_s32(sa2, vsca, pa34);

            int8x16_t b0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[0] | ((qhb4 <<  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[1] | ((qhb4 <<  4) & 0x700u)))));
            int8x16_t b1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[2] | ((qhb4      ) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[3] | ((qhb4 >>  4) & 0x700u)))));
            int8x16_t b2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[4] | ((qhb4 >>  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[5] | ((qhb4 >> 12) & 0x700u)))));
            int8x16_t b3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[6] | ((qhb4 >> 16) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qsb[7] | ((qhb4 >> 20) & 0x700u)))));
            qsb += 8;

            int32x4_t pb12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, b0, q8_0), vdotq_s32(mzero, b1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, b2, q8_2), vdotq_s32(mzero, b3, q8_3)));
            uint8x8_t qhb8 = vreinterpret_u8_u32(vdup_n_u32(qhb4));
            uint16x8_t mb = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vtst_u8(vzip1_u8(qhb8, qhb8), vbmask8))));
            int32x4_t pb34 = vpaddlq_s16(vbslq_s16(mb, nbv, bv));
            int32x4_t vscb = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(scb[ib]), vsh3), mask), 1), mone);
            sb1 = vmlaq_s32(sb1, vscb, pb12);
            sb2 = vmlaq_s32(sb2, vscb, pb34);
        }
        const float yd = y[i].d;
        sumf0 += yd * ds41_fp16_to_f32(da16) * ((float)vaddvq_s32(sa1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sa2));
        sumf1 += yd * ds41_fp16_to_f32(db16) * ((float)vaddvq_s32(sb1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sb2));
    }
    *out0 = sumf0;
    *out1 = sumf1;
}

static inline void ds41_dot_iq1_m_bN(int n, int B, const void *vx,
                                     const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq1_m_t *x = (const ds41_block_iq1_m_t *)vx;
    const int nb = n / DS41_QK_K;
    static const int32_t sh3_arr[4]   = { 0, -3, -6, -9 };
    static const uint8_t bmask8_arr[8]= { 0x08, 0x80, 0x08, 0x80, 0x08, 0x80, 0x08, 0x80 };
    const int32x4_t vsh3    = vld1q_s32(sh3_arr);
    const uint8x8_t vbmask8 = vld1_u8(bmask8_arr);
    const int32x4_t mask    = vdupq_n_s32(0x7);
    const int32x4_t mone    = vdupq_n_s32(1);
    const int32x4_t mzero   = vdupq_n_s32(0);

    float sumf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&x[i + 2], 0, 0);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float dx = ds41_fp16_to_f32(d16);
        int32x4_t sumi1[8] = {mzero, mzero, mzero, mzero, mzero, mzero, mzero, mzero};
        int32x4_t sumi2[8] = {mzero, mzero, mzero, mzero, mzero, mzero, mzero, mzero};
        for (int ib = 0; ib < 4; ib++) {
            uint32_t qh4;
            memcpy(&qh4, qh, 4);
            int8x16_t q1_0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((qh4 <<  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((qh4 <<  4) & 0x700u)))));
            int8x16_t q1_1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((qh4      ) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((qh4 >>  4) & 0x700u)))));
            int8x16_t q1_2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((qh4 >>  8) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((qh4 >> 12) & 0x700u)))));
            int8x16_t q1_3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((qh4 >> 16) & 0x700u)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((qh4 >> 20) & 0x700u)))));
            uint8x8_t qh8 = vreinterpret_u8_u32(vdup_n_u32(qh4));
            uint16x8_t mneg = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vtst_u8(vzip1_u8(qh8, qh8), vbmask8))));
            int32x4_t scales_4 = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sc[ib]), vsh3), mask), 1), mone);
            const int qoff = ib * 64;
            const int boff = ib * 8;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p1 = vpaddq_s32(vdotq_s32(mzero, q1_0, vld1q_s8(q8 +  0)), vdotq_s32(mzero, q1_1, vld1q_s8(q8 + 16)));
                int32x4_t p2 = vpaddq_s32(vdotq_s32(mzero, q1_2, vld1q_s8(q8 + 32)), vdotq_s32(mzero, q1_3, vld1q_s8(q8 + 48)));
                sumi1[b] = vmlaq_s32(sumi1[b], scales_4, vpaddq_s32(p1, p2));
                int16x8_t bv = vld1q_s16(ys[b][i].bsums8 + boff);
                sumi2[b] = vmlaq_s32(sumi2[b], scales_4, vpaddlq_s16(vbslq_s16(mneg, vnegq_s16(bv), bv)));
            }
            qs += 8; qh += 4;
        }
        for (int b = 0; b < B; b++) {
            sumf[b] += (ys[b][i].d * dx) *
                       ((float)vaddvq_s32(sumi1[b]) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sumi2[b]));
        }
    }
    for (int b = 0; b < B; b++) out[b] = sumf[b];
}

#else
/* Scalar fallback for host compilation */
static inline float ds41_dot_iq2_xxs_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    float tmp[8192];
    ds41_dequant_iq2_xxs(vx, tmp, n);
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += tmp[i] * (y[i / 256].d * (float)y[i / 256].qs[i & 255]);
    return s;
}
static inline float ds41_dot_iq2_xs_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    float tmp[8192];
    ds41_dequant_iq2_xs(vx, tmp, n);
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += tmp[i] * (y[i / 256].d * (float)y[i / 256].qs[i & 255]);
    return s;
}
static inline float ds41_dot_iq1_m_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    float tmp[8192];
    ds41_dequant_iq1_m(vx, tmp, n);
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += tmp[i] * (y[i / 256].d * (float)y[i / 256].qs[i & 255]);
    return s;
}
static inline void ds41_dot_iq2_xxs_bN(int n, int B, const void *vx, const ds41_block_q8_k_t *const *ys, float *out) {
    for (int b = 0; b < B; b++) out[b] = ds41_dot_iq2_xxs_b1(n, vx, ys[b]);
}
static inline void ds41_dot_iq2_xs_bN(int n, int B, const void *vx, const ds41_block_q8_k_t *const *ys, float *out) {
    for (int b = 0; b < B; b++) out[b] = ds41_dot_iq2_xs_b1(n, vx, ys[b]);
}
static inline void ds41_dot_iq1_m_bN(int n, int B, const void *vx, const ds41_block_q8_k_t *const *ys, float *out) {
    for (int b = 0; b < B; b++) out[b] = ds41_dot_iq1_m_b1(n, vx, ys[b]);
}
#endif

/* ---- 100% Bit-Exact Unpackers: IQ1_M -> T2_IQ1M and IQ2_XXS/IQ2_XS -> T3_IQ2 ---- */

static inline void ds41_unpack_iq1m_to_t2(const void *src, ds41_block_t2_iq1m_t *dst, int n_blocks) {
    const ds41_block_iq1_m_t *x = (const ds41_block_iq1_m_t *)src;
    for (int i = 0; i < n_blocks; i++) {
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        uint32_t dsigns = 0u;
        uint8_t u64[64];
        for (int c = 0; c < 4; c++) {
            for (int sub = 0; sub < 8; sub++) {
                int j = c * 8 + sub;
                uint8_t hb = qh[j >> 1];
                int idx = (j & 1) ? ((int)qs[j] | (((int)hb << 4) & 0x700))
                                  : ((int)qs[j] | (((int)hb << 8) & 0x700));
                if ((j & 1) ? (hb & 0x80u) : (hb & 0x08u)) dsigns |= (1u << j);
                const int8_t *g = (const int8_t *)&iq1s_grid[idx];
                for (int k = 0; k < 8; k++) u64[sub * 8 + k] = (uint8_t)(g[k] + 1);
            }
            uint8_t *out = dst[i].qs2 + c * 16;
            for (int j = 0; j < 16; j++) {
                out[j] = (uint8_t)(u64[j] | (u64[j + 16] << 2) | (u64[j + 32] << 4) | (u64[j + 48] << 6));
            }
        }
        dst[i].dsigns = dsigns;
        memcpy(dst[i].scales, x[i].scales, 8);
    }
}

static inline uint8_t ds41_iq2_mag_code(uint8_t v) {
    /* Map {8, 25, 43} -> {0, 1, 2} branchlessly: 8>>4=0, 25>>4=1, 43>>4=2! */
    return (uint8_t)(v >> 4);
}

static inline void ds41_unpack_iq2xxs_to_t3(const void *src, ds41_block_t3_iq2_t *dst, int n_blocks) {
    const ds41_block_iq2_xxs_t *x = (const ds41_block_iq2_xxs_t *)src;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    for (int i = 0; i < n_blocks; i++) {
        dst[i].d = x[i].d;
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        uint8_t m64[64], s64[64];
        for (int c = 0; c < 4; c++) {
            uint32_t aux32[4];
            memcpy(aux32, q2 + c * 16, 16);
            const uint8_t *aux8 = (const uint8_t *)aux32;
            uint8_t sc0 = (uint8_t)(aux32[1] >> 28);
            uint8_t sc1 = (uint8_t)(aux32[3] >> 28);
            dst[i].scales[c * 2 + 0] = (uint8_t)(sc0 | (sc0 << 4));
            dst[i].scales[c * 2 + 1] = (uint8_t)(sc1 | (sc1 << 4));
            for (int l = 0; l < 4; l++) {
                const uint8_t *g0 = (const uint8_t *)&iq2xxs_grid[aux8[l]];
                const int8_t  *sn0 = (const int8_t *)&signs64[(aux32[1] >> (7 * l)) & 127u];
                const uint8_t *g1 = (const uint8_t *)&iq2xxs_grid[aux8[8 + l]];
                const int8_t  *sn1 = (const int8_t *)&signs64[(aux32[3] >> (7 * l)) & 127u];
                for (int k = 0; k < 8; k++) {
                    m64[l * 8 + k]      = ds41_iq2_mag_code(g0[k]);
                    s64[l * 8 + k]      = (uint8_t)(sn0[k] < 0);
                    m64[32 + l * 8 + k] = ds41_iq2_mag_code(g1[k]);
                    s64[32 + l * 8 + k] = (uint8_t)(sn1[k] < 0);
                }
            }
            uint8_t *lo2 = dst[i].lo2 + c * 16;
            for (int j = 0; j < 16; j++) {
                lo2[j] = (uint8_t)(m64[j] | (m64[j + 16] << 2) | (m64[j + 32] << 4) | (m64[j + 48] << 6));
            }
            uint8_t *sb = dst[i].sgn + c * 8;
            for (int k = 0; k < 8; k++) {
                sb[k] = (uint8_t)((s64[k +  0] << 0) | (s64[k +  8] << 1) |
                                  (s64[k + 16] << 2) | (s64[k + 24] << 3) |
                                  (s64[k + 32] << 4) | (s64[k + 40] << 5) |
                                  (s64[k + 48] << 6) | (s64[k + 56] << 7));
            }
        }
    }
}

static inline void ds41_unpack_iq2xs_to_t3(const void *src, ds41_block_t3_iq2_t *dst, int n_blocks) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)src;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    for (int i = 0; i < n_blocks; i++) {
        dst[i].d = x[i].d;
        memcpy(dst[i].scales, x[i].scales, 8);
        const uint8_t *q2p = (const uint8_t *)x[i].qs;
        uint8_t m64[64], s64[64];
        for (int c = 0; c < 4; c++) {
            uint16_t q2[8];
            memcpy(q2, q2p + c * 16, 16);
            for (int l = 0; l < 8; l++) {
                const uint8_t *g = (const uint8_t *)&iq2xs_grid[q2[l] & 511u];
                const int8_t  *sn = (const int8_t *)&signs64[q2[l] >> 9];
                for (int k = 0; k < 8; k++) {
                    m64[l * 8 + k] = ds41_iq2_mag_code(g[k]);
                    s64[l * 8 + k] = (uint8_t)(sn[k] < 0);
                }
            }
            uint8_t *lo2 = dst[i].lo2 + c * 16;
            for (int j = 0; j < 16; j++) {
                lo2[j] = (uint8_t)(m64[j] | (m64[j + 16] << 2) | (m64[j + 32] << 4) | (m64[j + 48] << 6));
            }
            uint8_t *sb = dst[i].sgn + c * 8;
            for (int k = 0; k < 8; k++) {
                sb[k] = (uint8_t)((s64[k +  0] << 0) | (s64[k +  8] << 1) |
                                  (s64[k + 16] << 2) | (s64[k + 24] << 3) |
                                  (s64[k + 32] << 4) | (s64[k + 40] << 5) |
                                  (s64[k + 48] << 6) | (s64[k + 56] << 7));
            }
        }
    }
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

static inline float ds41_dot_t2_iq1m_b1(int n, const ds41_block_t2_iq1m_t *x, const ds41_block_q8_k_t *y) {
    const int nb = n / DS41_QK_K;
    static const uint16_t bmask_arr[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    static const int32_t  sh3_arr[4]   = { 0, -3, -6, -9 };
    const uint16x8_t vbmask = vld1q_u16(bmask_arr);
    const int32x4_t  vsh3   = vld1q_s32(sh3_arr);
    const int32x4_t  v07    = vdupq_n_s32(7);
    const int32x4_t  vone32 = vdupq_n_s32(1);
    const uint8x16_t m03    = vdupq_n_u8(3);
    const int8x16_t  vone   = vdupq_n_s8(1);
    const int32x4_t  mzero  = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const uint32_t dsigns = x[i].dsigns;
        const int8_t  *q8  = y[i].qs;
        const int16_t *bs8 = y[i].bsums8;
        int32x4_t sumi1 = mzero;
        int32x4_t sumi2 = mzero;

        for (int c = 0; c < 4; c++) {
            uint8x16_t raw = vld1q_u8(x[i].qs2 + c * 16);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m03)), vone);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m03)), vone);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m03)), vone);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), vone);

            int32x4_t p0 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
            int32x4_t p1 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
            int32x4_t p2 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
            int32x4_t p3 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
            int32x4_t p12 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));

            int32x4_t vsc = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sc[c]), vsh3), v07), 1), vone32);
            sumi1 = vmlaq_s32(sumi1, vsc, p12);

            uint16x8_t mneg = vtstq_u16(vdupq_n_u16((uint16_t)(dsigns >> (c * 8))), vbmask);
            int16x8_t  bv   = vld1q_s16(bs8 + c * 8);
            int16x8_t  bsgn = vbslq_s16(mneg, vnegq_s16(bv), bv);
            sumi2 = vmlaq_s32(sumi2, vsc, vpaddlq_s16(bsgn));
            q8 += 64;
        }
        sumf += y[i].d * ds41_fp16_to_f32(d16) *
                ((float)vaddvq_s32(sumi1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sumi2));
    }
    return sumf;
}

static inline void ds41_dot_t2_iq1m_b1_2r(int n, const ds41_block_t2_iq1m_t *x0, const ds41_block_t2_iq1m_t *x1,
                                          const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const int nb = n / DS41_QK_K;
    static const uint16_t bmask_arr[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    static const int32_t  sh3_arr[4]   = { 0, -3, -6, -9 };
    const uint16x8_t vbmask = vld1q_u16(bmask_arr);
    const int32x4_t  vsh3   = vld1q_s32(sh3_arr);
    const int32x4_t  v07    = vdupq_n_s32(7);
    const int32x4_t  vone32 = vdupq_n_s32(1);
    const uint8x16_t m03    = vdupq_n_u8(3);
    const int8x16_t  vone   = vdupq_n_s8(1);
    const int32x4_t  mzero  = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        uint16_t sca[4], scb[4];
        memcpy(sca, x0[i].scales, 8);
        memcpy(scb, x1[i].scales, 8);
        uint16_t da16 = (uint16_t)((sca[0] >> 12) | ((sca[1] >> 8) & 0x00f0u) |
                                   ((sca[2] >> 4) & 0x0f00u) | (sca[3] & 0xf000u));
        uint16_t db16 = (uint16_t)((scb[0] >> 12) | ((scb[1] >> 8) & 0x00f0u) |
                                   ((scb[2] >> 4) & 0x0f00u) | (scb[3] & 0xf000u));
        const uint32_t dsa = x0[i].dsigns, dsb = x1[i].dsigns;
        const int8_t  *q8  = y[i].qs;
        const int16_t *bs8 = y[i].bsums8;
        int32x4_t sa1 = mzero, sa2 = mzero, sb1 = mzero, sb2 = mzero;

        for (int c = 0; c < 4; c++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;
            int16x8_t bv  = vld1q_s16(bs8 + c * 8);
            int16x8_t nbv = vnegq_s16(bv);

            uint8x16_t rawa = vld1q_u8(x0[i].qs2 + c * 16);
            int8x16_t wa0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(rawa, m03)), vone);
            int8x16_t wa1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(rawa, 2), m03)), vone);
            int8x16_t wa2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(rawa, 4), m03)), vone);
            int8x16_t wa3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(rawa, 6)), vone);
            int32x4_t pa12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wa0, q8_0), vdotq_s32(mzero, wa1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, wa2, q8_2), vdotq_s32(mzero, wa3, q8_3)));
            int32x4_t vsca = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sca[c]), vsh3), v07), 1), vone32);
            sa1 = vmlaq_s32(sa1, vsca, pa12);
            uint16x8_t ma = vtstq_u16(vdupq_n_u16((uint16_t)(dsa >> (c * 8))), vbmask);
            sa2 = vmlaq_s32(sa2, vsca, vpaddlq_s16(vbslq_s16(ma, nbv, bv)));

            uint8x16_t rawb = vld1q_u8(x1[i].qs2 + c * 16);
            int8x16_t wb0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(rawb, m03)), vone);
            int8x16_t wb1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(rawb, 2), m03)), vone);
            int8x16_t wb2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(rawb, 4), m03)), vone);
            int8x16_t wb3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(rawb, 6)), vone);
            int32x4_t pb12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wb0, q8_0), vdotq_s32(mzero, wb1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, wb2, q8_2), vdotq_s32(mzero, wb3, q8_3)));
            int32x4_t vscb = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(scb[c]), vsh3), v07), 1), vone32);
            sb1 = vmlaq_s32(sb1, vscb, pb12);
            uint16x8_t mb = vtstq_u16(vdupq_n_u16((uint16_t)(dsb >> (c * 8))), vbmask);
            sb2 = vmlaq_s32(sb2, vscb, vpaddlq_s16(vbslq_s16(mb, nbv, bv)));
        }
        const float yd = y[i].d;
        sumf0 += yd * ds41_fp16_to_f32(da16) * ((float)vaddvq_s32(sa1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sa2));
        sumf1 += yd * ds41_fp16_to_f32(db16) * ((float)vaddvq_s32(sb1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sb2));
    }
    *out0 = sumf0;
    *out1 = sumf1;
}

static inline void ds41_dot_t2_iq1m_bN(int n, int B, const ds41_block_t2_iq1m_t *x,
                                       const ds41_block_q8_k_t *const *ys, float *out) {
    const int nb = n / DS41_QK_K;
    static const uint16_t bmask_arr[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    static const int32_t  sh3_arr[4]   = { 0, -3, -6, -9 };
    const uint16x8_t vbmask = vld1q_u16(bmask_arr);
    const int32x4_t  vsh3   = vld1q_s32(sh3_arr);
    const int32x4_t  v07    = vdupq_n_s32(7);
    const int32x4_t  vone32 = vdupq_n_s32(1);
    const uint8x16_t m03    = vdupq_n_u8(3);
    const int8x16_t  vone   = vdupq_n_s8(1);
    const int32x4_t  mzero  = vdupq_n_s32(0);

    float sumf[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float dx = ds41_fp16_to_f32(d16);
        const uint32_t dsigns = x[i].dsigns;
        int32x4_t sumi1[4] = {mzero, mzero, mzero, mzero};
        int32x4_t sumi2[4] = {mzero, mzero, mzero, mzero};

        for (int c = 0; c < 4; c++) {
            uint8x16_t raw = vld1q_u8(x[i].qs2 + c * 16);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m03)), vone);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m03)), vone);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m03)), vone);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), vone);

            int32x4_t vsc = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sc[c]), vsh3), v07), 1), vone32);
            uint16x8_t mneg = vtstq_u16(vdupq_n_u16((uint16_t)(dsigns >> (c * 8))), vbmask);
            const int qoff = c * 64;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p0 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
                int32x4_t p1 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
                int32x4_t p2 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
                int32x4_t p3 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
                sumi1[b] = vmlaq_s32(sumi1[b], vsc, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)));
                int16x8_t bv = vld1q_s16(ys[b][i].bsums8 + c * 8);
                sumi2[b] = vmlaq_s32(sumi2[b], vsc, vpaddlq_s16(vbslq_s16(mneg, vnegq_s16(bv), bv)));
            }
        }
        for (int b = 0; b < B; b++) {
            sumf[b] += (ys[b][i].d * dx) * ((float)vaddvq_s32(sumi1[b]) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sumi2[b]));
        }
    }
    for (int b = 0; b < B; b++) out[b] = sumf[b];
}

static inline float ds41_dot_t3_iq2_b1(int n, const ds41_block_t3_iq2_t *x, const ds41_block_q8_k_t *y) {
    const int nb = n / DS41_QK_K;
    static const int8_t lut_arr[16] = { 8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    static const uint8_t m01_arr[16] = { 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2 };
    static const uint8_t m23_arr[16] = { 4,4,4,4,4,4,4,4, 8,8,8,8,8,8,8,8 };
    static const uint8_t m45_arr[16] = { 16,16,16,16,16,16,16,16, 32,32,32,32,32,32,32,32 };
    static const uint8_t m67_arr[16] = { 64,64,64,64,64,64,64,64, 128,128,128,128,128,128,128,128 };
    const int8x16_t  vlut  = vld1q_s8(lut_arr);
    const uint8x16_t m03   = vdupq_n_u8(3);
    const uint8x16_t vfour = vdupq_n_u8(4);
    const uint8x16_t vm01  = vld1q_u8(m01_arr);
    const uint8x16_t vm23  = vld1q_u8(m23_arr);
    const uint8x16_t vm45  = vld1q_u8(m45_arr);
    const uint8x16_t vm67  = vld1q_u8(m67_arr);
    const int32x4_t  mzero = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = ds41_fp16_to_f32(x[i].d) * y[i].d;
        const int8_t *q8 = y[i].qs;
        const uint8x8_t sc8 = vld1_u8(x[i].scales);
        uint8x16_t sc = vcombine_u8(vzip1_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)),
                                    vzip2_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)));
        sc = vaddq_u8(vshlq_n_u8(sc, 1), vdupq_n_u8(1));
        uint16x8_t sc1 = vmovl_u8(vget_low_u8(sc));
        uint16x8_t sc2 = vmovl_u8(vget_high_u8(sc));
        int32x4_t scales32[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc2))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc2))),
        };
        int32x4_t sumi = mzero;
        for (int c = 0; c < 4; c++) {
            uint8x16_t mraw = vld1q_u8(x[i].lo2 + c * 16);
            uint8x8_t  sb   = vld1_u8(x[i].sgn + c * 8);
            uint8x16_t s01  = vcombine_u8(sb, sb);

            int8x16_t w0 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(mraw, m03),               vandq_u8(vtstq_u8(s01, vm01), vfour)));
            int8x16_t w1 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mraw, 2), m03), vandq_u8(vtstq_u8(s01, vm23), vfour)));
            int8x16_t w2 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mraw, 4), m03), vandq_u8(vtstq_u8(s01, vm45), vfour)));
            int8x16_t w3 = vqtbl1q_s8(vlut, vorrq_u8(vshrq_n_u8(mraw, 6),                vandq_u8(vtstq_u8(s01, vm67), vfour)));

            int32x4_t p0 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
            int32x4_t p1 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
            int32x4_t p2 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
            int32x4_t p3 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
            sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), scales32[c]);
            q8 += 64;
        }
        sumf += d * (float)vaddvq_s32(sumi);
    }
    return 0.125f * sumf;
}

static inline void ds41_dot_t3_iq2_b1_2r(int n, const ds41_block_t3_iq2_t *x0, const ds41_block_t3_iq2_t *x1,
                                         const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const int nb = n / DS41_QK_K;
    static const int8_t lut_arr[16] = { 8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    static const uint8_t m01_arr[16] = { 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2 };
    static const uint8_t m23_arr[16] = { 4,4,4,4,4,4,4,4, 8,8,8,8,8,8,8,8 };
    static const uint8_t m45_arr[16] = { 16,16,16,16,16,16,16,16, 32,32,32,32,32,32,32,32 };
    static const uint8_t m67_arr[16] = { 64,64,64,64,64,64,64,64, 128,128,128,128,128,128,128,128 };
    const int8x16_t  vlut  = vld1q_s8(lut_arr);
    const uint8x16_t m03   = vdupq_n_u8(3);
    const uint8x16_t vfour = vdupq_n_u8(4);
    const uint8x16_t vm01  = vld1q_u8(m01_arr);
    const uint8x16_t vm23  = vld1q_u8(m23_arr);
    const uint8x16_t vm45  = vld1q_u8(m45_arr);
    const uint8x16_t vm67  = vld1q_u8(m67_arr);
    const uint8x8_t  m0f8  = vdup_n_u8(0xf);
    const uint8x16_t one8  = vdupq_n_u8(1);
    const int32x4_t  mzero = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const float yd = y[i].d;
        const float d0 = ds41_fp16_to_f32(x0[i].d) * yd;
        const float d1 = ds41_fp16_to_f32(x1[i].d) * yd;
        const int8_t *q8 = y[i].qs;

        uint8x8_t sc8a = vld1_u8(x0[i].scales);
        uint8x16_t sca = vaddq_u8(vshlq_n_u8(vcombine_u8(vzip1_u8(vand_u8(sc8a, m0f8), vshr_n_u8(sc8a, 4)),
                                                         vzip2_u8(vand_u8(sc8a, m0f8), vshr_n_u8(sc8a, 4))), 1), one8);
        uint16x8_t sca1 = vmovl_u8(vget_low_u8(sca)), sca2 = vmovl_u8(vget_high_u8(sca));
        int32x4_t scales_a[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca1))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca2))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca2))),
        };

        uint8x8_t sc8b = vld1_u8(x1[i].scales);
        uint8x16_t scb = vaddq_u8(vshlq_n_u8(vcombine_u8(vzip1_u8(vand_u8(sc8b, m0f8), vshr_n_u8(sc8b, 4)),
                                                         vzip2_u8(vand_u8(sc8b, m0f8), vshr_n_u8(sc8b, 4))), 1), one8);
        uint16x8_t scb1 = vmovl_u8(vget_low_u8(scb)), scb2 = vmovl_u8(vget_high_u8(scb));
        int32x4_t scales_b[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb1))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb2))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb2))),
        };

        int32x4_t sumi0 = mzero, sumi1 = mzero;
        for (int c = 0; c < 4; c++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            uint8x16_t mrawa = vld1q_u8(x0[i].lo2 + c * 16);
            uint8x8_t  sba   = vld1_u8(x0[i].sgn + c * 8);
            uint8x16_t s01a  = vcombine_u8(sba, sba);
            int8x16_t wa0 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(mrawa, m03),               vandq_u8(vtstq_u8(s01a, vm01), vfour)));
            int8x16_t wa1 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mrawa, 2), m03), vandq_u8(vtstq_u8(s01a, vm23), vfour)));
            int8x16_t wa2 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mrawa, 4), m03), vandq_u8(vtstq_u8(s01a, vm45), vfour)));
            int8x16_t wa3 = vqtbl1q_s8(vlut, vorrq_u8(vshrq_n_u8(mrawa, 6),                vandq_u8(vtstq_u8(s01a, vm67), vfour)));
            sumi0 = vmlaq_s32(sumi0, vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wa0, q8_0), vdotq_s32(mzero, wa1, q8_1)),
                                                vpaddq_s32(vdotq_s32(mzero, wa2, q8_2), vdotq_s32(mzero, wa3, q8_3))), scales_a[c]);

            uint8x16_t mrawb = vld1q_u8(x1[i].lo2 + c * 16);
            uint8x8_t  sbb   = vld1_u8(x1[i].sgn + c * 8);
            uint8x16_t s01b  = vcombine_u8(sbb, sbb);
            int8x16_t wb0 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(mrawb, m03),               vandq_u8(vtstq_u8(s01b, vm01), vfour)));
            int8x16_t wb1 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mrawb, 2), m03), vandq_u8(vtstq_u8(s01b, vm23), vfour)));
            int8x16_t wb2 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mrawb, 4), m03), vandq_u8(vtstq_u8(s01b, vm45), vfour)));
            int8x16_t wb3 = vqtbl1q_s8(vlut, vorrq_u8(vshrq_n_u8(mrawb, 6),                vandq_u8(vtstq_u8(s01b, vm67), vfour)));
            sumi1 = vmlaq_s32(sumi1, vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, wb0, q8_0), vdotq_s32(mzero, wb1, q8_1)),
                                                vpaddq_s32(vdotq_s32(mzero, wb2, q8_2), vdotq_s32(mzero, wb3, q8_3))), scales_b[c]);
        }
        sumf0 += d0 * (float)vaddvq_s32(sumi0);
        sumf1 += d1 * (float)vaddvq_s32(sumi1);
    }
    *out0 = 0.125f * sumf0;
    *out1 = 0.125f * sumf1;
}

static inline void ds41_dot_t3_iq2_bN(int n, int B, const ds41_block_t3_iq2_t *x,
                                      const ds41_block_q8_k_t *const *ys, float *out) {
    const int nb = n / DS41_QK_K;
    static const int8_t lut_arr[16] = { 8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    static const uint8_t m01_arr[16] = { 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2 };
    static const uint8_t m23_arr[16] = { 4,4,4,4,4,4,4,4, 8,8,8,8,8,8,8,8 };
    static const uint8_t m45_arr[16] = { 16,16,16,16,16,16,16,16, 32,32,32,32,32,32,32,32 };
    static const uint8_t m67_arr[16] = { 64,64,64,64,64,64,64,64, 128,128,128,128,128,128,128,128 };
    const int8x16_t  vlut  = vld1q_s8(lut_arr);
    const uint8x16_t m03   = vdupq_n_u8(3);
    const uint8x16_t vfour = vdupq_n_u8(4);
    const uint8x16_t vm01  = vld1q_u8(m01_arr);
    const uint8x16_t vm23  = vld1q_u8(m23_arr);
    const uint8x16_t vm45  = vld1q_u8(m45_arr);
    const uint8x16_t vm67  = vld1q_u8(m67_arr);
    const int32x4_t  mzero = vdupq_n_s32(0);

    float sumf[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        const float dx = ds41_fp16_to_f32(x[i].d);
        const uint8x8_t sc8 = vld1_u8(x[i].scales);
        uint8x16_t sc = vcombine_u8(vzip1_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)),
                                    vzip2_u8(vand_u8(sc8, vdup_n_u8(0xf)), vshr_n_u8(sc8, 4)));
        sc = vaddq_u8(vshlq_n_u8(sc, 1), vdupq_n_u8(1));
        uint16x8_t sc1 = vmovl_u8(vget_low_u8(sc));
        uint16x8_t sc2 = vmovl_u8(vget_high_u8(sc));
        int32x4_t scales32[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc2))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc2))),
        };
        int32x4_t sumi[4] = {mzero, mzero, mzero, mzero};
        for (int c = 0; c < 4; c++) {
            uint8x16_t mraw = vld1q_u8(x[i].lo2 + c * 16);
            uint8x8_t  sb   = vld1_u8(x[i].sgn + c * 8);
            uint8x16_t s01  = vcombine_u8(sb, sb);

            int8x16_t w0 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(mraw, m03),               vandq_u8(vtstq_u8(s01, vm01), vfour)));
            int8x16_t w1 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mraw, 2), m03), vandq_u8(vtstq_u8(s01, vm23), vfour)));
            int8x16_t w2 = vqtbl1q_s8(vlut, vorrq_u8(vandq_u8(vshrq_n_u8(mraw, 4), m03), vandq_u8(vtstq_u8(s01, vm45), vfour)));
            int8x16_t w3 = vqtbl1q_s8(vlut, vorrq_u8(vshrq_n_u8(mraw, 6),                vandq_u8(vtstq_u8(s01, vm67), vfour)));
            const int qoff = c * 64;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p0 = vdotq_s32(mzero, w0, vld1q_s8(q8 +  0));
                int32x4_t p1 = vdotq_s32(mzero, w1, vld1q_s8(q8 + 16));
                int32x4_t p2 = vdotq_s32(mzero, w2, vld1q_s8(q8 + 32));
                int32x4_t p3 = vdotq_s32(mzero, w3, vld1q_s8(q8 + 48));
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), scales32[c]);
            }
        }
        for (int b = 0; b < B; b++) sumf[b] += (dx * ys[b][i].d) * (float)vaddvq_s32(sumi[b]);
    }
    for (int b = 0; b < B; b++) out[b] = 0.125f * sumf[b];
}

/* V13 candidate: 12-bit folded IQ1_M LUT (4096 x 8 int8 = 32 KiB, 100% bitwise exact FP32).
 * T[id][j] = 8 * iq1s_grid[id & 2047][j] + ((id & 2048) ? -1 : +1), values in [-9, +9]. */
static uint64_t ds41_iq1m_folded[4096] __attribute__((aligned(64)));
static int ds41_iq1m_folded_ready = 0;

static inline void ds41_iq1m_folded_init(void) {
    if (ds41_iq1m_folded_ready) return;
    for (int i = 0; i < 4096; i++) {
        int8_t row[8];
        memcpy(row, &iq1s_grid[i & 2047], 8);
        for (int j = 0; j < 8; j++) {
            row[j] = (int8_t)(8 * row[j] + ((i & 2048) ? -1 : 1));
        }
        memcpy(&ds41_iq1m_folded[i], row, 8);
    }
    ds41_iq1m_folded_ready = 1;
}

static inline void ds41_dot_iq1_m_b1_2r_folded(int n, const void *vx0, const void *vx1,
                                               const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const ds41_block_iq1_m_t *x0 = (const ds41_block_iq1_m_t *)vx0;
    const ds41_block_iq1_m_t *x1 = (const ds41_block_iq1_m_t *)vx1;
    const int nb = n / DS41_QK_K;
    static const int32_t sh3_arr[4] = { 0, -3, -6, -9 };
    const int32x4_t vsh3  = vld1q_s32(sh3_arr);
    const int32x4_t mask  = vdupq_n_s32(0x7);
    const int32x4_t mone  = vdupq_n_s32(1);
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const int8_t  *q8  = y[i].qs;
        const uint8_t *qsa = x0[i].qs, *qha = x0[i].qh;
        const uint8_t *qsb = x1[i].qs, *qhb = x1[i].qh;
        uint16_t sca[4], scb[4];
        memcpy(sca, x0[i].scales, 8);
        memcpy(scb, x1[i].scales, 8);
        uint16_t da16 = (uint16_t)((sca[0] >> 12) | ((sca[1] >> 8) & 0x00f0u) |
                                   ((sca[2] >> 4) & 0x0f00u) | (sca[3] & 0xf000u));
        uint16_t db16 = (uint16_t)((scb[0] >> 12) | ((scb[1] >> 8) & 0x00f0u) |
                                   ((scb[2] >> 4) & 0x0f00u) | (scb[3] & 0xf000u));
        int32x4_t sa1 = mzero, sb1 = mzero;
        for (int ib = 0; ib < 4; ib++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            uint32_t qha4, qhb4;
            memcpy(&qha4, qha, 4); qha += 4;
            memcpy(&qhb4, qhb, 4); qhb += 4;

            int8x16_t a0 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[0] | ((qha4 <<  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[1] | ((qha4 <<  4) & 0xf00u)))));
            int8x16_t a1 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[2] | ((qha4      ) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[3] | ((qha4 >>  4) & 0xf00u)))));
            int8x16_t a2 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[4] | ((qha4 >>  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[5] | ((qha4 >> 12) & 0xf00u)))));
            int8x16_t a3 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[6] | ((qha4 >> 16) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsa[7] | ((qha4 >> 20) & 0xf00u)))));
            qsa += 8;

            int32x4_t pa12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, a0, q8_0), vdotq_s32(mzero, a1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, a2, q8_2), vdotq_s32(mzero, a3, q8_3)));
            int32x4_t vsca = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sca[ib]), vsh3), mask), 1), mone);
            sa1 = vmlaq_s32(sa1, vsca, pa12);

            int8x16_t b0 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[0] | ((qhb4 <<  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[1] | ((qhb4 <<  4) & 0xf00u)))));
            int8x16_t b1 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[2] | ((qhb4      ) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[3] | ((qhb4 >>  4) & 0xf00u)))));
            int8x16_t b2 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[4] | ((qhb4 >>  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[5] | ((qhb4 >> 12) & 0xf00u)))));
            int8x16_t b3 = vcombine_s8(
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[6] | ((qhb4 >> 16) & 0xf00u)))),
                vld1_s8((const int8_t *)(ds41_iq1m_folded + (qsb[7] | ((qhb4 >> 20) & 0xf00u)))));
            qsb += 8;

            int32x4_t pb12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, b0, q8_0), vdotq_s32(mzero, b1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, b2, q8_2), vdotq_s32(mzero, b3, q8_3)));
            int32x4_t vscb = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(scb[ib]), vsh3), mask), 1), mone);
            sb1 = vmlaq_s32(sb1, vscb, pb12);
        }
        const float yd = y[i].d;
        sumf0 += yd * ds41_fp16_to_f32(da16) * ((float)vaddvq_s32(sa1) * 0.125f);
        sumf1 += yd * ds41_fp16_to_f32(db16) * ((float)vaddvq_s32(sb1) * 0.125f);
    }
    *out0 = sumf0;
    *out1 = sumf1;
}

#endif /* NEON DOTPROD */

#define DS41_TYPE_T2_IQ1M      101
#define DS41_TYPE_T3_IQ2       102
#define DS41_TYPE_IQ1_M_FOLDED 103

static inline void ds41_gemv_iq_rows(int qtype, const uint8_t *W, int r0, int r1, int K,
                                     const ds41_block_q8_k_t *xq, float *y) {
    if (qtype == DS41_TYPE_T2_IQ1M) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t2_iq1m_t);
        int r = r0;
        for (; r + 1 < r1; r += 2)
            ds41_dot_t2_iq1m_b1_2r(K, (const ds41_block_t2_iq1m_t *)(W + (size_t)r * rb),
                                   (const ds41_block_t2_iq1m_t *)(W + (size_t)(r + 1) * rb), xq, &y[r], &y[r + 1]);
        for (; r < r1; r++) y[r] = ds41_dot_t2_iq1m_b1(K, (const ds41_block_t2_iq1m_t *)(W + (size_t)r * rb), xq);
#endif
        return;
    }
    if (qtype == DS41_TYPE_T3_IQ2) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t3_iq2_t);
        int r = r0;
        for (; r + 1 < r1; r += 2)
            ds41_dot_t3_iq2_b1_2r(K, (const ds41_block_t3_iq2_t *)(W + (size_t)r * rb),
                                  (const ds41_block_t3_iq2_t *)(W + (size_t)(r + 1) * rb), xq, &y[r], &y[r + 1]);
        for (; r < r1; r++) y[r] = ds41_dot_t3_iq2_b1(K, (const ds41_block_t3_iq2_t *)(W + (size_t)r * rb), xq);
#endif
        return;
    }
    if (qtype == DS41_TYPE_IQ1_M_FOLDED) {
        const size_t rb = ds41_type_row_bytes(DS41_TYPE_IQ1_M, K);
        int r = r0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        for (; r + 1 < r1; r += 2)
            ds41_dot_iq1_m_b1_2r_folded(K, W + (size_t)r * rb, W + (size_t)(r + 1) * rb, xq, &y[r], &y[r + 1]);
#endif
        for (; r < r1; r++) y[r] = ds41_dot_iq1_m_b1(K, W + (size_t)r * rb, xq);
        return;
    }
    const size_t rb = ds41_type_row_bytes(qtype, K);
    if (qtype == DS41_TYPE_IQ1_M) {
        int r = r0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        for (; r + 1 < r1; r += 2)
            ds41_dot_iq1_m_b1_2r(K, W + (size_t)r * rb, W + (size_t)(r + 1) * rb, xq, &y[r], &y[r + 1]);
#endif
        for (; r < r1; r++) y[r] = ds41_dot_iq1_m_b1(K, W + (size_t)r * rb, xq);
    } else if (qtype == DS41_TYPE_IQ2_XXS) {
        int r = r0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        for (; r + 1 < r1; r += 2)
            ds41_dot_iq2_xxs_b1_2r(K, W + (size_t)r * rb, W + (size_t)(r + 1) * rb, xq, &y[r], &y[r + 1]);
#endif
        for (; r < r1; r++) y[r] = ds41_dot_iq2_xxs_b1(K, W + (size_t)r * rb, xq);
    } else if (qtype == DS41_TYPE_IQ2_XS) {
        int r = r0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        for (; r + 1 < r1; r += 2)
            ds41_dot_iq2_xs_b1_2r(K, W + (size_t)r * rb, W + (size_t)(r + 1) * rb, xq, &y[r], &y[r + 1]);
#endif
        for (; r < r1; r++) y[r] = ds41_dot_iq2_xs_b1(K, W + (size_t)r * rb, xq);
    }
}

static inline void ds41_gemm_iq_rows_bN(int qtype, const uint8_t *W, int r0, int r1, int K,
                                        int B, const ds41_block_q8_k_t *const *xqs,
                                        float *const *ys) {
    float tmp[8];
    if (B == 1) {
        ds41_gemv_iq_rows(qtype, W, r0, r1, K, xqs[0], ys[0]);
        return;
    }
    if (qtype == DS41_TYPE_T2_IQ1M) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t2_iq1m_t);
        for (int r = r0; r < r1; r++) {
            ds41_dot_t2_iq1m_bN(K, B, (const ds41_block_t2_iq1m_t *)(W + (size_t)r * rb), xqs, tmp);
            for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
        }
#endif
        return;
    }
    if (qtype == DS41_TYPE_T3_IQ2) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t3_iq2_t);
        for (int r = r0; r < r1; r++) {
            ds41_dot_t3_iq2_bN(K, B, (const ds41_block_t3_iq2_t *)(W + (size_t)r * rb), xqs, tmp);
            for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
        }
#endif
        return;
    }
    const size_t rb = ds41_type_row_bytes(qtype, K);
    if (qtype == DS41_TYPE_IQ1_M) {
        if (B == 8) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq1_m_bN(K, 8, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 8; b++) ys[b][r] = tmp[b];
            }
        } else if (B == 4) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq1_m_bN(K, 4, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 4; b++) ys[b][r] = tmp[b];
            }
        } else {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq1_m_bN(K, B, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
            }
        }
    } else if (qtype == DS41_TYPE_IQ2_XXS) {
        if (B == 8) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xxs_bN(K, 8, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 8; b++) ys[b][r] = tmp[b];
            }
        } else if (B == 4) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xxs_bN(K, 4, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 4; b++) ys[b][r] = tmp[b];
            }
        } else {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xxs_bN(K, B, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
            }
        }
    } else if (qtype == DS41_TYPE_IQ2_XS) {
        if (B == 8) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xs_bN(K, 8, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 8; b++) ys[b][r] = tmp[b];
            }
        } else if (B == 4) {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xs_bN(K, 4, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < 4; b++) ys[b][r] = tmp[b];
            }
        } else {
            for (int r = r0; r < r1; r++) {
                ds41_dot_iq2_xs_bN(K, B, W + (size_t)r * rb, xqs, tmp);
                for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
            }
        }
    }
}

static inline void ds41_gemv_iq_gu_paired_rows(int qt_gu, const uint8_t *Wg, const uint8_t *Wu,
                                               int r0, int r1, int K,
                                               const ds41_block_q8_k_t *xq, float *yg, float *yu) {
    /* Pair (gate[r], up[r]) sharing xq_h in registers (ZERO extra RAM, ZERO repack!). */
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (qt_gu == DS41_TYPE_T2_IQ1M) {
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t2_iq1m_t);
        for (int r = r0; r < r1; r++)
            ds41_dot_t2_iq1m_b1_2r(K, (const ds41_block_t2_iq1m_t *)(Wg + (size_t)r * rb),
                                   (const ds41_block_t2_iq1m_t *)(Wu + (size_t)r * rb), xq, &yg[r], &yu[r]);
        return;
    }
    if (qt_gu == DS41_TYPE_T3_IQ2) {
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t3_iq2_t);
        for (int r = r0; r < r1; r++)
            ds41_dot_t3_iq2_b1_2r(K, (const ds41_block_t3_iq2_t *)(Wg + (size_t)r * rb),
                                  (const ds41_block_t3_iq2_t *)(Wu + (size_t)r * rb), xq, &yg[r], &yu[r]);
        return;
    }
    const size_t rb = ds41_type_row_bytes(qt_gu, K);
    if (qt_gu == DS41_TYPE_IQ1_M) {
        for (int r = r0; r < r1; r++)
            ds41_dot_iq1_m_b1_2r(K, Wg + (size_t)r * rb, Wu + (size_t)r * rb, xq, &yg[r], &yu[r]);
    } else if (qt_gu == DS41_TYPE_IQ2_XXS) {
        for (int r = r0; r < r1; r++)
            ds41_dot_iq2_xxs_b1_2r(K, Wg + (size_t)r * rb, Wu + (size_t)r * rb, xq, &yg[r], &yu[r]);
    } else if (qt_gu == DS41_TYPE_IQ2_XS) {
        for (int r = r0; r < r1; r++)
            ds41_dot_iq2_xs_b1_2r(K, Wg + (size_t)r * rb, Wu + (size_t)r * rb, xq, &yg[r], &yu[r]);
    }
#else
    ds41_gemv_iq_rows(qt_gu, Wg, r0, r1, K, xq, yg);
    ds41_gemv_iq_rows(qt_gu, Wu, r0, r1, K, xq, yu);
#endif
}

static inline void ds41_gemv_iq_gu_interleaved_rows(int qt_gu, const uint8_t *Wgu_inter,
                                                    int r0, int r1, int K,
                                                    const ds41_block_q8_k_t *xq, float *yg, float *yu) {
    /* Interleaved row layout: row r stores [gate_row_r | up_row_r] contiguously (single prefetch stream!). */
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (qt_gu == DS41_TYPE_T2_IQ1M) {
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t2_iq1m_t);
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = Wgu_inter + (size_t)r * (2u * rb);
            ds41_dot_t2_iq1m_b1_2r(K, (const ds41_block_t2_iq1m_t *)p,
                                   (const ds41_block_t2_iq1m_t *)(p + rb), xq, &yg[r], &yu[r]);
        }
        return;
    }
    if (qt_gu == DS41_TYPE_T3_IQ2) {
        const size_t rb = (size_t)(K / DS41_QK_K) * sizeof(ds41_block_t3_iq2_t);
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = Wgu_inter + (size_t)r * (2u * rb);
            ds41_dot_t3_iq2_b1_2r(K, (const ds41_block_t3_iq2_t *)p,
                                  (const ds41_block_t3_iq2_t *)(p + rb), xq, &yg[r], &yu[r]);
        }
        return;
    }
    const size_t rb = ds41_type_row_bytes(qt_gu, K);
    if (qt_gu == DS41_TYPE_IQ1_M) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = Wgu_inter + (size_t)r * (2u * rb);
            ds41_dot_iq1_m_b1_2r(K, p, p + rb, xq, &yg[r], &yu[r]);
        }
    } else if (qt_gu == DS41_TYPE_IQ2_XXS) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = Wgu_inter + (size_t)r * (2u * rb);
            ds41_dot_iq2_xxs_b1_2r(K, p, p + rb, xq, &yg[r], &yu[r]);
        }
    } else if (qt_gu == DS41_TYPE_IQ2_XS) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = Wgu_inter + (size_t)r * (2u * rb);
            ds41_dot_iq2_xs_b1_2r(K, p, p + rb, xq, &yg[r], &yu[r]);
        }
    }
#else
    (void)qt_gu; (void)Wgu_inter; (void)r0; (void)r1; (void)K; (void)xq; (void)yg; (void)yu;
#endif
}

/* L2-resident 64-row tiled Macro-Batch IQ GEMM: streams weight strip [r0..r1) ONCE across arbitrary T_e tokens! */
static inline void ds41_gemm_iq_rows_macro(int qtype, const uint8_t *W, int r0, int r1, int K,
                                           int T_e, const ds41_block_q8_k_t *const *xqs_all,
                                           float *const *ys_all) {
    for (int tb = 0; tb < T_e; tb += 8) {
        int cb = (tb + 8 <= T_e) ? 8 : (T_e - tb);
        ds41_gemm_iq_rows_bN(qtype, W, r0, r1, K, cb, xqs_all + tb, ys_all + tb);
    }
}

#endif /* DS41_QUANTS_H */
