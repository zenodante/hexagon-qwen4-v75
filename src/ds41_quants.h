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
} ds41_block_q8_k_t;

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
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < DS41_QK_K; j++) {
            int v = (int)lrintf(iscale * xb[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += y[i].qs[j * 16 + k];
            y[i].bsums[j] = (int16_t)s;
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
        const float d = ds41_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        const int8_t *q8 = y[i].qs;
        float sumf1 = 0.0f, sumf2 = 0.0f;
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
            sumf1 += (float)vaddvq_s32(p1) * (0.5f + (float)(aux32[1] >> 28));
            sumf2 += (float)vaddvq_s32(p2) * (0.5f + (float)(aux32[3] >> 28));
        }
        sumf += d * (sumf1 + sumf2);
    }
    return 0.25f * sumf;
}

static inline void ds41_dot_iq2_xxs_bN(int n, int B, const void *vx,
                                       const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq2_xxs_t *x = (const ds41_block_iq2_xxs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t aux32[4];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        const float dx = ds41_fp16_to_f32(x[i].d);
        const uint8_t *q2 = (const uint8_t *)x[i].qs;
        float sf1[4] = {0, 0, 0, 0}, sf2[4] = {0, 0, 0, 0};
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
            const float s1 = 0.5f + (float)(aux32[1] >> 28);
            const float s2 = 0.5f + (float)(aux32[3] >> 28);
            const int qoff = ib32 * 32;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, w0, vld1q_s8(q8 +  0)), w1, vld1q_s8(q8 + 16));
                int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, w2, vld1q_s8(q8 + 32)), w3, vld1q_s8(q8 + 48));
                sf1[b] += (float)vaddvq_s32(p1) * s1;
                sf2[b] += (float)vaddvq_s32(p2) * s2;
            }
        }
        for (int b = 0; b < B; b++) sumf[b] += (dx * ys[b][i].d) * (sf1[b] + sf2[b]);
    }
    for (int b = 0; b < B; b++) out[b] = 0.25f * sumf[b];
}

static inline float ds41_dot_iq2_xs_b1(int n, const void *vx, const ds41_block_q8_k_t *y) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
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

static inline void ds41_dot_iq2_xs_bN(int n, int B, const void *vx,
                                      const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq2_xs_t *x = (const ds41_block_iq2_xs_t *)vx;
    const int nb = n / DS41_QK_K;
    const uint64_t *signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t mzero = vdupq_n_s32(0);

    float sumf[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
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
        int32x4_t sumi[4] = {mzero, mzero, mzero, mzero};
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
    const int32x4_t mask  = vdupq_n_s32(0x7);
    const int32x4_t mone  = vdupq_n_s32(1);
    const int32x4_t mzero = vdupq_n_s32(0);
    const int8x16_t deltas[4] = {
        vcombine_s8(vdup_n_s8(+1), vdup_n_s8(+1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(+1)),
        vcombine_s8(vdup_n_s8(+1), vdup_n_s8(-1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1)),
    };

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const int8_t  *q8 = y[i].qs;
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        int32x4_t sumi1 = mzero, sumi2 = mzero;
        for (int ib = 0; ib < 8; ib += 2) {
            int8x16_t q1_0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | (((int)qh[0] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | (((int)qh[0] << 4) & 0x700)))));
            int8x16_t q1_1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | (((int)qh[1] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | (((int)qh[1] << 4) & 0x700)))));
            int8x16_t q1_2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | (((int)qh[2] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | (((int)qh[2] << 4) & 0x700)))));
            int8x16_t q1_3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | (((int)qh[3] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | (((int)qh[3] << 4) & 0x700)))));
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            int32x4_t p1 = vpaddq_s32(vdotq_s32(mzero, q1_0, q8_0), vdotq_s32(mzero, q1_1, q8_1));
            int32x4_t p2 = vpaddq_s32(vdotq_s32(mzero, q1_2, q8_2), vdotq_s32(mzero, q1_3, q8_3));
            int32x4_t p12 = vpaddq_s32(p1, p2);

            uint32_t qh32;
            memcpy(&qh32, qh, 4);
            uint32_t aux32 = ((qh32 >> 3) & 0x01010101u) | ((qh32 >> 6) & 0x02020202u);
            const uint8_t *aux8 = (const uint8_t *)&aux32;
            int32x4_t p3 = vpaddq_s32(vdotq_s32(mzero, deltas[aux8[0]], q8_0),
                                      vdotq_s32(mzero, deltas[aux8[1]], q8_1));
            int32x4_t p4 = vpaddq_s32(vdotq_s32(mzero, deltas[aux8[2]], q8_2),
                                      vdotq_s32(mzero, deltas[aux8[3]], q8_3));
            int32x4_t p34 = vpaddq_s32(p3, p4);

            uint16_t sv = sc[ib >> 1];
            int32_t sc_arr[4] = { sv & 7, (sv >> 3) & 7, (sv >> 6) & 7, (sv >> 9) & 7 };
            int32x4_t scales_4 = vaddq_s32(vshlq_n_s32(vandq_s32(vld1q_s32(sc_arr), mask), 1), mone);

            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);
            qs += 8; qh += 4;
        }
        sumf += y[i].d * ds41_fp16_to_f32(d16) *
                ((float)vaddvq_s32(sumi1) + DS41_IQ1M_DELTA * (float)vaddvq_s32(sumi2));
    }
    return sumf;
}

static inline void ds41_dot_iq1_m_bN(int n, int B, const void *vx,
                                     const ds41_block_q8_k_t *const *ys, float *out) {
    const ds41_block_iq1_m_t *x = (const ds41_block_iq1_m_t *)vx;
    const int nb = n / DS41_QK_K;
    const int32x4_t mask  = vdupq_n_s32(0x7);
    const int32x4_t mone  = vdupq_n_s32(1);
    const int32x4_t mzero = vdupq_n_s32(0);
    const int8x16_t deltas[4] = {
        vcombine_s8(vdup_n_s8(+1), vdup_n_s8(+1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(+1)),
        vcombine_s8(vdup_n_s8(+1), vdup_n_s8(-1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1)),
    };

    float sumf[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; i++) {
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        uint16_t sc[4];
        memcpy(sc, x[i].scales, 8);
        uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                  ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float dx = ds41_fp16_to_f32(d16);
        int32x4_t sumi1[4] = {mzero, mzero, mzero, mzero};
        int32x4_t sumi2[4] = {mzero, mzero, mzero, mzero};
        for (int ib = 0; ib < 8; ib += 2) {
            int8x16_t q1_0 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | (((int)qh[0] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | (((int)qh[0] << 4) & 0x700)))));
            int8x16_t q1_1 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | (((int)qh[1] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | (((int)qh[1] << 4) & 0x700)))));
            int8x16_t q1_2 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | (((int)qh[2] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | (((int)qh[2] << 4) & 0x700)))));
            int8x16_t q1_3 = vcombine_s8(
                vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | (((int)qh[3] << 8) & 0x700)))),
                vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | (((int)qh[3] << 4) & 0x700)))));
            uint32_t qh32;
            memcpy(&qh32, qh, 4);
            uint32_t aux32 = ((qh32 >> 3) & 0x01010101u) | ((qh32 >> 6) & 0x02020202u);
            const uint8_t *aux8 = (const uint8_t *)&aux32;
            uint16_t sv = sc[ib >> 1];
            int32_t sc_arr[4] = { sv & 7, (sv >> 3) & 7, (sv >> 6) & 7, (sv >> 9) & 7 };
            int32x4_t scales_4 = vaddq_s32(vshlq_n_s32(vandq_s32(vld1q_s32(sc_arr), mask), 1), mone);
            const int qoff = ib * 32;
            for (int b = 0; b < B; b++) {
                const int8_t *q8 = ys[b][i].qs + qoff;
                int8x16_t q8_0 = vld1q_s8(q8 +  0);
                int8x16_t q8_1 = vld1q_s8(q8 + 16);
                int8x16_t q8_2 = vld1q_s8(q8 + 32);
                int8x16_t q8_3 = vld1q_s8(q8 + 48);
                int32x4_t p1 = vpaddq_s32(vdotq_s32(mzero, q1_0, q8_0), vdotq_s32(mzero, q1_1, q8_1));
                int32x4_t p2 = vpaddq_s32(vdotq_s32(mzero, q1_2, q8_2), vdotq_s32(mzero, q1_3, q8_3));
                int32x4_t p3 = vpaddq_s32(vdotq_s32(mzero, deltas[aux8[0]], q8_0),
                                          vdotq_s32(mzero, deltas[aux8[1]], q8_1));
                int32x4_t p4 = vpaddq_s32(vdotq_s32(mzero, deltas[aux8[2]], q8_2),
                                          vdotq_s32(mzero, deltas[aux8[3]], q8_3));
                sumi1[b] = vmlaq_s32(sumi1[b], scales_4, vpaddq_s32(p1, p2));
                sumi2[b] = vmlaq_s32(sumi2[b], scales_4, vpaddq_s32(p3, p4));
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

static inline void ds41_gemv_iq_rows(int qtype, const uint8_t *W, int r0, int r1, int K,
                                     const ds41_block_q8_k_t *xq, float *y) {
    const size_t rb = ds41_type_row_bytes(qtype, K);
    if (qtype == DS41_TYPE_IQ1_M) {
        for (int r = r0; r < r1; r++) y[r] = ds41_dot_iq1_m_b1(K, W + (size_t)r * rb, xq);
    } else if (qtype == DS41_TYPE_IQ2_XXS) {
        for (int r = r0; r < r1; r++) y[r] = ds41_dot_iq2_xxs_b1(K, W + (size_t)r * rb, xq);
    } else if (qtype == DS41_TYPE_IQ2_XS) {
        for (int r = r0; r < r1; r++) y[r] = ds41_dot_iq2_xs_b1(K, W + (size_t)r * rb, xq);
    }
}

static inline void ds41_gemm_iq_rows_bN(int qtype, const uint8_t *W, int r0, int r1, int K,
                                        int B, const ds41_block_q8_k_t *const *xqs,
                                        float *const *ys) {
    const size_t rb = ds41_type_row_bytes(qtype, K);
    float tmp[4];
    if (qtype == DS41_TYPE_IQ1_M) {
        for (int r = r0; r < r1; r++) {
            ds41_dot_iq1_m_bN(K, B, W + (size_t)r * rb, xqs, tmp);
            for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
        }
    } else if (qtype == DS41_TYPE_IQ2_XXS) {
        for (int r = r0; r < r1; r++) {
            ds41_dot_iq2_xxs_bN(K, B, W + (size_t)r * rb, xqs, tmp);
            for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
        }
    } else if (qtype == DS41_TYPE_IQ2_XS) {
        for (int r = r0; r < r1; r++) {
            ds41_dot_iq2_xs_bN(K, B, W + (size_t)r * rb, xqs, tmp);
            for (int b = 0; b < B; b++) ys[b][r] = tmp[b];
        }
    }
}

#endif /* DS41_QUANTS_H */
