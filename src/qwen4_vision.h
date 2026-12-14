/*
 * Bare-metal Qwen4 Vision Encoder (qwen4_vision.h)
 * 27-layer ViT (hidden=1152, 16 heads, head_dim=72, inter=4304->4352, GELU tanh, 2D RoPE,
 * 48x48 bilinear pos_embed) + 2x2 PatchMerger (4608->4608->2048, exact GELU).
 *
 * Uses on-demand mmap of qwen4_vision.bin (~481 MB Q8 g64) and unmaps immediately after encoding:
 * 0 MB permanent RAM overhead during normal text chat!
 * Accelerated with pre-packed ARMv8.4 i8mm (vusmmlaq_s32) Q8 GEMM + NEON SDPA/LayerNorm.
 */
#ifndef QWEN4_VISION_H
#define QWEN4_VISION_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#define Q4VS_MAGIC     0x53563451u
#define Q4VS_VER       1u
#define Q4V_DEPTH      27
#define Q4V_HIDDEN     1152
#define Q4V_HEADS      16
#define Q4V_HD         72
#define Q4V_INTER      4304
#define Q4V_INTER_PAD  4352
#define Q4V_OUT_HIDDEN 2048
#define Q4V_POS_SIDE   48
#define Q4V_POS_N      2304
#define Q4V_PATCH_DIM  1536
#define Q4V_MERGER_DIM 4608
#define Q4V_GS         64

typedef struct {
    const uint8_t  *w;    /* [M, K] uint8 (Q8) or [M, K/2] uint8 (Q4) */
    const uint16_t *s;    /* [M, K/64] bf16 */
    const uint16_t *b;    /* [M, K/64] bf16 */
    const float    *bias; /* [M] fp32 (optional, may be NULL) */
    int M, K;
    int bits, K_in;       /* bits=8 or 4; K_in<=K (e.g. 1152 padded to 1280 for Q4) */
} q4v_q8mat_t;

typedef struct {
    const float *n1_w, *n1_b, *n2_w, *n2_b;
    q4v_q8mat_t qkv, proj, fc1, fc2;
} q4v_block_t;

typedef struct {
    void   *base;
    size_t  file_sz;
    int     fd;
    const uint16_t *pe_w; /* [1152, 1536] bf16 */
    const float    *pe_b; /* [1152] fp32 */
    const uint16_t *pos_w;/* [2304, 1152] bf16 */
    const float    *m_nw, *m_nb;
    q4v_q8mat_t     m_fc1, m_fc2;
    q4v_block_t     blocks[Q4V_DEPTH];
} q4v_model_t;

/* Map qwen4_vision.bin on demand (caller calls q4v_close immediately after encoding!) */
static int q4v_open(q4v_model_t *vm, const char *path) {
    memset(vm, 0, sizeof(*vm));
    vm->fd = open(path, O_RDONLY);
    if (vm->fd < 0) return -1;
    struct stat st;
    if (fstat(vm->fd, &st) != 0 || st.st_size < 16384) { close(vm->fd); vm->fd = -1; return -2; }
    vm->file_sz = (size_t)st.st_size;
    vm->base = mmap(NULL, vm->file_sz, PROT_READ, MAP_PRIVATE, vm->fd, 0);
    if (vm->base == MAP_FAILED) { close(vm->fd); vm->fd = -1; vm->base = NULL; return -3; }

    const uint8_t *p = (const uint8_t *)vm->base;
    const uint32_t *h32 = (const uint32_t *)p;
    if (h32[0] != Q4VS_MAGIC || (h32[1] != Q4VS_VER && h32[1] != 2u) ||
        h32[2] != Q4V_DEPTH || h32[3] != Q4V_HIDDEN || h32[4] != Q4V_HEADS ||
        h32[5] != Q4V_INTER || h32[6] != Q4V_INTER_PAD || h32[7] != Q4V_OUT_HIDDEN) {
        munmap(vm->base, vm->file_sz); close(vm->fd); vm->base = NULL; vm->fd = -1;
        return -4;
    }
    const int vbits = (h32[1] == 2u) ? 4 : 8;
    const int k_hid = (vbits == 4) ? ((Q4V_HIDDEN + 255) & ~255) : Q4V_HIDDEN; /* 1280 for Q4, 1152 for Q8 */
#ifdef MADV_SEQUENTIAL
    madvise(vm->base, vm->file_sz, MADV_SEQUENTIAL);
#endif
#ifdef MADV_WILLNEED
    madvise(vm->base, vm->file_sz, MADV_WILLNEED);
#endif

    const uint64_t *o = (const uint64_t *)(p + 12 * 4);
    vm->pe_w  = (const uint16_t *)(p + o[0]);
    vm->pe_b  = (const float    *)(p + o[1]);
    vm->pos_w = (const uint16_t *)(p + o[2]);
    o += 3;

    vm->m_nw = (const float *)(p + o[0]);
    vm->m_nb = (const float *)(p + o[1]);
    vm->m_fc1 = (q4v_q8mat_t){ p + o[2], (const uint16_t *)(p + o[3]), (const uint16_t *)(p + o[4]), (const float *)(p + o[5]), Q4V_MERGER_DIM, Q4V_MERGER_DIM, vbits, Q4V_MERGER_DIM };
    vm->m_fc2 = (q4v_q8mat_t){ p + o[6], (const uint16_t *)(p + o[7]), (const uint16_t *)(p + o[8]), (const float *)(p + o[9]), Q4V_OUT_HIDDEN, Q4V_MERGER_DIM, vbits, Q4V_MERGER_DIM };
    o += 10;

    for (int l = 0; l < Q4V_DEPTH; l++) {
        q4v_block_t *bk = &vm->blocks[l];
        bk->n1_w = (const float *)(p + o[0]);
        bk->n1_b = (const float *)(p + o[1]);
        bk->n2_w = (const float *)(p + o[2]);
        bk->n2_b = (const float *)(p + o[3]);
        bk->qkv  = (q4v_q8mat_t){ p + o[4],  (const uint16_t *)(p + o[5]),  (const uint16_t *)(p + o[6]),  (const float *)(p + o[7]),  3 * Q4V_HIDDEN, k_hid,         vbits, Q4V_HIDDEN };
        bk->proj = (q4v_q8mat_t){ p + o[8],  (const uint16_t *)(p + o[9]),  (const uint16_t *)(p + o[10]), (const float *)(p + o[11]), Q4V_HIDDEN,     k_hid,         vbits, Q4V_HIDDEN };
        bk->fc1  = (q4v_q8mat_t){ p + o[12], (const uint16_t *)(p + o[13]), (const uint16_t *)(p + o[14]), (const float *)(p + o[15]), Q4V_INTER,      k_hid,         vbits, Q4V_HIDDEN };
        bk->fc2  = (q4v_q8mat_t){ p + o[16], (const uint16_t *)(p + o[17]), (const uint16_t *)(p + o[18]), (const float *)(p + o[19]), Q4V_HIDDEN,     Q4V_INTER_PAD, vbits, Q4V_INTER_PAD };
        o += 20;
    }
    return 0;
}

static void q4v_close(q4v_model_t *vm) {
    if (vm->base) {
#ifdef MADV_DONTNEED
        madvise(vm->base, vm->file_sz, MADV_DONTNEED);
#endif
        munmap(vm->base, vm->file_sz);
        vm->base = NULL;
    }
    if (vm->fd >= 0) { close(vm->fd); vm->fd = -1; }
}

/* ---------------- Pre-Packed Q8 g64 i8mm GEMM with Fused Bias & Optional Output Stride ---------------- */
typedef struct {
    const q4v_q8mat_t *m;
    const float       *x_all;
    const xq_cpu_t    *xqs;
    const xpack_t     *pk;
    int                B;
    int                y_stride; /* row stride in floats (>= m->M) */
    float             *y_all;
} q4v_gemm_ctx_t;

static void q4v_gemm_q8_slice(int tid, int nt, void *vctx) {
    const q4v_gemm_ctx_t *c = (const q4v_gemm_ctx_t *)vctx;
    const q4v_q8mat_t *m = c->m;
    const int M = m->M, K = m->K, ng = K / 64, B = c->B, ys = c->y_stride;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w8 = m->w;
    const xq_cpu_t *xqs = c->xqs;
    const xpack_t *pk = c->pk;
    (void)pk;
    const float *bias = m->bias;

    int r = r0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2 && pk && pk->xp && pk->gs == 64 && pk->K == K) {
        const int n_pairs = B / 2;
        for (; r + 1 < r1; r += 2) {
            const uint8_t  *wr0 = w8 + (size_t)(r + 0) * (size_t)K;
            const uint8_t  *wr1 = w8 + (size_t)(r + 1) * (size_t)K;
            const uint16_t *sr0 = m->s + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *sr1 = m->s + (size_t)(r + 1) * (size_t)ng;
            const uint16_t *br0 = m->b + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *br1 = m->b + (size_t)(r + 1) * (size_t)ng;
            const float32x4_t vbias = bias
                ? vcombine_f32(vdup_n_f32(bias[r + 0]), vdup_n_f32(bias[r + 1]))
                : vdupq_n_f32(0.0f);

            int p = 0;
            for (; p + 3 < n_pairs; p += 4) {
                const int8_t *xp0 = pk->xp + (size_t)(p + 0) * (size_t)K * 2;
                const int8_t *xp1 = pk->xp + (size_t)(p + 1) * (size_t)K * 2;
                const int8_t *xp2 = pk->xp + (size_t)(p + 2) * (size_t)K * 2;
                const int8_t *xp3 = pk->xp + (size_t)(p + 3) * (size_t)K * 2;
                const float *s0 = pk->sc_p + (size_t)(p + 0) * ng * 2, *s1 = pk->sc_p + (size_t)(p + 1) * ng * 2;
                const float *s2 = pk->sc_p + (size_t)(p + 2) * ng * 2, *s3 = pk->sc_p + (size_t)(p + 3) * ng * 2;
                const float *x0 = pk->sx_p + (size_t)(p + 0) * ng * 2, *x1 = pk->sx_p + (size_t)(p + 1) * ng * 2;
                const float *x2 = pk->sx_p + (size_t)(p + 2) * ng * 2, *x3 = pk->sx_p + (size_t)(p + 3) * ng * 2;
                float32x4_t fa0 = vbias, fa1 = vbias, fa2 = vbias, fa3 = vbias;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 64, *wg1 = wr1 + g * 64;
                    const int go = g * 128;
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);

                    uint8x16_t a0 = vld1q_u8(wg0 +  0), b0 = vld1q_u8(wg1 +  0);
                    uint8x16_t a1 = vld1q_u8(wg0 + 16), b1 = vld1q_u8(wg1 + 16);
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(a0),  vget_low_u8(b0));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(a0), vget_high_u8(b0));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(a1),  vget_low_u8(b1));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(a1), vget_high_u8(b1));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go);
                    Q4_I8MM_STEP4_PK(d2, w0, w1, w2, w3, xp2, go);
                    Q4_I8MM_STEP4_PK(d3, w0, w1, w2, w3, xp3, go);

                    a0 = vld1q_u8(wg0 + 32); b0 = vld1q_u8(wg1 + 32);
                    a1 = vld1q_u8(wg0 + 48); b1 = vld1q_u8(wg1 + 48);
                    w0 = vcombine_u8(vget_low_u8(a0),  vget_low_u8(b0));
                    w1 = vcombine_u8(vget_high_u8(a0), vget_high_u8(b0));
                    w2 = vcombine_u8(vget_low_u8(a1),  vget_low_u8(b1));
                    w3 = vcombine_u8(vget_high_u8(a1), vget_high_u8(b1));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go + 64);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go + 64);
                    Q4_I8MM_STEP4_PK(d2, w0, w1, w2, w3, xp2, go + 64);
                    Q4_I8MM_STEP4_PK(d3, w0, w1, w2, w3, xp3, go + 64);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_PK(fa0, d0, vsr, vbr, s0, x0, g);
                    Q4_I8MM_ACC_PK(fa1, d1, vsr, vbr, s1, x1, g);
                    Q4_I8MM_ACC_PK(fa2, d2, vsr, vbr, s2, x2, g);
                    Q4_I8MM_ACC_PK(fa3, d3, vsr, vbr, s3, x3, g);
                }
                int b = p * 2;
                Q4_I8MM_STORE(fa0, b + 0, b + 1, r, ys, c->y_all);
                Q4_I8MM_STORE(fa1, b + 2, b + 3, r, ys, c->y_all);
                Q4_I8MM_STORE(fa2, b + 4, b + 5, r, ys, c->y_all);
                Q4_I8MM_STORE(fa3, b + 6, b + 7, r, ys, c->y_all);
            }
            for (; p < n_pairs; p++) {
                const int8_t *xp0 = pk->xp + (size_t)p * (size_t)K * 2;
                const float *s0 = pk->sc_p + (size_t)p * ng * 2, *x0 = pk->sx_p + (size_t)p * ng * 2;
                float32x4_t fa0 = vbias;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 64, *wg1 = wr1 + g * 64;
                    const int go = g * 128;
                    int32x4_t d0 = vdupq_n_s32(0);

                    uint8x16_t a0 = vld1q_u8(wg0 +  0), b0 = vld1q_u8(wg1 +  0);
                    uint8x16_t a1 = vld1q_u8(wg0 + 16), b1 = vld1q_u8(wg1 + 16);
                    Q4_I8MM_STEP4_PK(d0,
                        vcombine_u8(vget_low_u8(a0),  vget_low_u8(b0)),
                        vcombine_u8(vget_high_u8(a0), vget_high_u8(b0)),
                        vcombine_u8(vget_low_u8(a1),  vget_low_u8(b1)),
                        vcombine_u8(vget_high_u8(a1), vget_high_u8(b1)), xp0, go);

                    a0 = vld1q_u8(wg0 + 32); b0 = vld1q_u8(wg1 + 32);
                    a1 = vld1q_u8(wg0 + 48); b1 = vld1q_u8(wg1 + 48);
                    Q4_I8MM_STEP4_PK(d0,
                        vcombine_u8(vget_low_u8(a0),  vget_low_u8(b0)),
                        vcombine_u8(vget_high_u8(a0), vget_high_u8(b0)),
                        vcombine_u8(vget_low_u8(a1),  vget_low_u8(b1)),
                        vcombine_u8(vget_high_u8(a1), vget_high_u8(b1)), xp0, go + 64);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_PK(fa0, d0, vsr, vbr, s0, x0, g);
                }
                int b = p * 2;
                Q4_I8MM_STORE(fa0, b + 0, b + 1, r, ys, c->y_all);
            }
            if (B & 1) {
                const int b = B - 1;
                const xq_cpu_t *qb = &xqs[b];
                float acc0 = bias ? bias[r + 0] : 0.0f;
                float acc1 = bias ? bias[r + 1] : 0.0f;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 64, *wg1 = wr1 + g * 64;
                    const int8_t *qg = qb->q + g * 64;
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                    for (int i = 0; i < 64; i += 16) {
                        int8x16_t xv = vld1q_s8(qg + i);
                        d0 = vusdotq_s32(d0, vld1q_u8(wg0 + i), xv);
                        d1 = vusdotq_s32(d1, vld1q_u8(wg1 + i), xv);
                    }
                    acc0 += (bf16_to_f32(sr0[g]) * qb->sc[g]) * (float)vaddvq_s32(d0) + bf16_to_f32(br0[g]) * qb->sx[g];
                    acc1 += (bf16_to_f32(sr1[g]) * qb->sc[g]) * (float)vaddvq_s32(d1) + bf16_to_f32(br1[g]) * qb->sx[g];
                }
                c->y_all[(size_t)b * (size_t)ys + r + 0] = acc0;
                c->y_all[(size_t)b * (size_t)ys + r + 1] = acc1;
            }
        }
    }
#endif
    for (; r < r1; r++) {
        const uint8_t  *wr = w8 + (size_t)r * (size_t)K;
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float bval = bias ? bias[r] : 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
            float a0 = bval, a1 = bval, a2 = bval, a3 = bval;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 64;
                const int go = g * 64;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                for (int i = 0; i < 64; i += 16) {
                    uint8x16_t wv = vld1q_u8(wg + i);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    d0 = vusdotq_s32(d0, wv, vld1q_s8(q0->q + go + i));
                    d1 = vusdotq_s32(d1, wv, vld1q_s8(q1->q + go + i));
                    d2 = vusdotq_s32(d2, wv, vld1q_s8(q2->q + go + i));
                    d3 = vusdotq_s32(d3, wv, vld1q_s8(q3->q + go + i));
#else
                    int8x16_t ws = vreinterpretq_s8_u8(veorq_u8(wv, vdupq_n_u8(0x80)));
                    d0 = vdotq_s32(d0, ws, vld1q_s8(q0->q + go + i));
                    d1 = vdotq_s32(d1, ws, vld1q_s8(q1->q + go + i));
                    d2 = vdotq_s32(d2, ws, vld1q_s8(q2->q + go + i));
                    d3 = vdotq_s32(d3, ws, vld1q_s8(q3->q + go + i));
#endif
                }
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                a0 += (fs * q0->sc[g]) * (float)(vaddvq_s32(d0) + q4_u8_bias(q0->sq[g])) + fb * q0->sx[g];
                a1 += (fs * q1->sc[g]) * (float)(vaddvq_s32(d1) + q4_u8_bias(q1->sq[g])) + fb * q1->sx[g];
                a2 += (fs * q2->sc[g]) * (float)(vaddvq_s32(d2) + q4_u8_bias(q2->sq[g])) + fb * q2->sx[g];
                a3 += (fs * q3->sc[g]) * (float)(vaddvq_s32(d3) + q4_u8_bias(q3->sq[g])) + fb * q3->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)ys + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)ys + r] = a1;
            c->y_all[(size_t)(b + 2) * (size_t)ys + r] = a2;
            c->y_all[(size_t)(b + 3) * (size_t)ys + r] = a3;
        }
        for (; b < B; b++) {
            const xq_cpu_t *qb = &xqs[b];
            float acc = bval;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 64;
                const int8_t  *qg = qb->q + g * 64;
                int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0);
                for (int i = 0; i < 64; i += 32) {
                    vd0 = q4_usdot_u8(vd0, vld1q_u8(wg + i),      vld1q_s8(qg + i));
                    vd1 = q4_usdot_u8(vd1, vld1q_u8(wg + i + 16), vld1q_s8(qg + i + 16));
                }
                acc += (bf16_to_f32(sr[g]) * qb->sc[g]) * (float)(vaddvq_s32(vaddq_s32(vd0, vd1)) + q4_u8_bias(qb->sq[g])) + bf16_to_f32(br[g]) * qb->sx[g];
            }
            c->y_all[(size_t)b * (size_t)ys + r] = acc;
        }
#else
        (void)xqs; (void)pk;
        for (int b = 0; b < B; b++) {
            const float *x = c->x_all + (size_t)b * (size_t)K;
            float acc = bval;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
                for (int i = 0; i < 64; i++) { sw += (float)wr[g * 64 + i] * x[g * 64 + i]; sx += x[g * 64 + i]; }
                acc += sc * sw + bi * sx;
            }
            c->y_all[(size_t)b * (size_t)ys + r] = acc;
        }
#endif
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
typedef struct {
    const float *x_all;
    int B, K;
    xq_cpu_t *xqs;
    int8_t   *xp_buf;
    float    *sc_buf;
    float    *sx_buf;
} q4v_qpack_ctx_t;

static void q4v_qpack_worker(int tid, int nt, void *vctx) {
    const q4v_qpack_ctx_t *c = (const q4v_qpack_ctx_t *)vctx;
    const int K = c->K, ng = K / 64, n_pairs = c->B / 2;
    for (int p = tid; p < n_pairs; p += nt) {
        xq_cpu_t *q0 = &c->xqs[2 * p + 0];
        xq_cpu_t *q1 = &c->xqs[2 * p + 1];
        quantize_x_cpu(c->x_all + (size_t)(2 * p + 0) * (size_t)K, K, 64, q0);
        quantize_x_cpu(c->x_all + (size_t)(2 * p + 1) * (size_t)K, K, 64, q1);
        int8_t *dst = c->xp_buf + (size_t)p * (size_t)K * 2;
        float  *ds  = c->sc_buf + (size_t)p * (size_t)ng * 2;
        float  *dx  = c->sx_buf + (size_t)p * (size_t)ng * 2;
        for (int g = 0; g < ng; g++) {
            const int8_t *p0 = q0->q + g * 64;
            const int8_t *p1 = q1->q + g * 64;
            int8_t *dg = dst + g * 128;
            for (int i = 0; i < 64; i += 8) {
                vst1q_s8(dg + i * 2, vcombine_s8(vld1_s8(p0 + i), vld1_s8(p1 + i)));
            }
            ds[g * 2 + 0] = q0->sc[g];
            ds[g * 2 + 1] = q1->sc[g];
            dx[g * 2 + 0] = q0->sx[g];
            dx[g * 2 + 1] = q1->sx[g];
        }
    }
    if ((c->B & 1) && tid == 0) {
        int last = c->B - 1;
        quantize_x_cpu(c->x_all + (size_t)last * (size_t)K, K, 64, &c->xqs[last]);
    }
}
#endif

#ifdef Q4_HAS_HEXAGON_NPU
typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    size_t         len;
} q4v_copy_ctx_t;

static void q4v_copy_worker(int tid, int nt, void *vctx) {
    const q4v_copy_ctx_t *c = (const q4v_copy_ctx_t *)vctx;
    size_t o0 = (c->len * (size_t)tid) / (size_t)nt;
    size_t o1 = (c->len * (size_t)(tid + 1)) / (size_t)nt;
    if (o1 > o0) memcpy(c->dst + o0, c->src + o0, o1 - o0);
}

typedef struct {
    npu_ctx_t      *npu;
    expert_cache_t *ec;
    const float    *x_all;
    const float    *bias;
    float          *y_all;
    int             M, K, bits, B_npu, y_stride, r0, cm, max_b;
    size_t          s_off, b_off, tot_w;
} q4v_npu_thr_ctx_t;

static void *q4v_npu_tile_thread(void *arg) {
    const q4v_npu_thr_ctx_t *c = (const q4v_npu_thr_ctx_t *)arg;
    npu_ctx_t *npu = c->npu;
    expert_cache_t *ec = c->ec;
    for (int b0 = 0; b0 < c->B_npu; b0 += c->max_b) {
        int cb = c->B_npu - b0;
        if (cb > c->max_b) cb = c->max_b;
        size_t x_bytes = (size_t)cb * (size_t)c->K * sizeof(float);
        uint32_t y_off = ((uint32_t)x_bytes + 127u) & ~127u;
        memcpy(npu->io_buf, c->x_all + (size_t)b0 * (size_t)c->K, x_bytes);

        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op         = (c->bits == 4) ? Q4_OP_Q4_GEMM_LARGE : Q4_OP_Q8_GEMM_LARGE;
        cmd.gemv.in_dim     = (uint32_t)c->K;
        cmd.gemv.group_size = 64u;
        cmd.gemv.n_mats     = 1u;
        cmd.gemv.x_off      = 0u;
        cmd.gemv.batch      = (uint32_t)cb;
        cmd.gemv.mats[0]    = (q4_mat_desc_t){
            ec->miss_va,
            ec->miss_va + (uint32_t)c->s_off,
            ec->miss_va + (uint32_t)c->b_off,
            (uint32_t)c->cm,
            y_off
        };

        struct q4_dq_buffer txb[2];
        uint32_t n_txb = 1;
        txb[0] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, (uint32_t)x_bytes, 0u,
                                        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        if (b0 == 0) {
            txb[1] = (struct q4_dq_buffer){ (uint32_t)ec->miss_fd, (uint32_t)c->tot_w, 0u,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            n_txb = 2;
        }
        npu_dq_submit(npu, &cmd, txb, n_txb);
        q4_npu_resp_t r = npu_dq_wait(npu);
#ifdef Q4_EXPERIMENTAL_HMX
        if (c->bits == 4 && npu->hmx_mode && q4_hmx_batch((uint32_t)cb) && q4_hmx_shape((uint32_t)c->K, (uint32_t)c->cm)) {
            if (r.status != 0) {
                fprintf(stderr, "[ViT-HMX] WARNING M=%d K=%d B=%d mismatches=%d\n", c->cm, c->K, cb, r.status);
            }
        }
#else
        (void)r;
#endif

        const float *y_src = (const float *)(npu->io_buf + y_off);
        const float *bias  = c->bias ? (c->bias + c->r0) : NULL;
        for (int b = 0; b < cb; b++) {
            const float *ys = y_src + (size_t)b * (size_t)c->cm;
            float *yd = c->y_all + (size_t)(b0 + b) * (size_t)c->y_stride + c->r0;
            if (bias) {
                int r = 0;
#if defined(__aarch64__)
                for (; r + 3 < c->cm; r += 4) {
                    vst1q_f32(yd + r, vaddq_f32(vld1q_f32(ys + r), vld1q_f32(bias + r)));
                }
#endif
                for (; r < c->cm; r++) yd[r] = ys[r] + bias[r];
            } else {
                memcpy(yd, ys, (size_t)c->cm * sizeof(float));
            }
        }
    }
    return NULL;
}

static void q4v_gemm_q8_cpu_only(cpu_pool_t *pool, const q4v_q8mat_t *m, const float *x_all, int B,
                                 float *y_all, int y_stride);

static int q4v_gemm_q8_npu(cpu_pool_t *pool, const q4v_q8mat_t *m, const float *x_all, int B,
                           float *y_all, int y_stride) {
    if (!g_q4v_use_npu || !g_q4v_npu || !g_q4v_npu->enabled || !g_q4v_ec) return 0;
    expert_cache_t *ec = (expert_cache_t *)g_q4v_ec;
    npu_ctx_t *npu = g_q4v_npu;
    const int M = m->M, K = m->K, bits = m->bits;
    if (!ec->miss_buf || !ec->miss_va || K <= 0 || K > 8192 || M <= 0) return 0;
    if (bits == 4 && (K & 255) != 0) return 0;
    if (bits == 8 && (K & 127) != 0) return 0;
    const int ng = K / 64;
    const size_t w_row_b = (bits == 4) ? (size_t)(K / 2) : (size_t)K;
    const size_t row_bytes = w_row_b + (size_t)ng * 4u;
    int chunk_M = (int)((14ULL * 1024ULL * 1024ULL) / row_bytes);
    if (chunk_M > M) chunk_M = M;
    if (chunk_M < 4) return 0;
    if (chunk_M < M) chunk_M &= ~3;

    /* Dual-Chip split when entire matrix fits in 1 miss_buf chunk and B >= 128!
     * With HMX enabled on Q4 ViT, NPU runs ~3x faster so boost default 72% -> 86%! */
    int B_npu = B;
    int eff_pct = g_q4v_npu_pct;
#ifdef Q4_EXPERIMENTAL_HMX
    if (bits == 4 && npu->hmx_mode && eff_pct == 72) eff_pct = 90;
#endif
    if (chunk_M == M && B >= 128 && eff_pct > 0 && eff_pct < 100) {
        B_npu = ((B * eff_pct) / 100) & ~3;
        if (B_npu < 64) B_npu = 64;
        if (B_npu > B)  B_npu = B;
    }

    for (int r0 = 0; r0 < M; r0 += chunk_M) {
        int cm = M - r0;
        if (cm > chunk_M) cm = chunk_M;
        size_t w_bytes  = (size_t)cm * w_row_b;
        size_t sb_bytes = (size_t)cm * (size_t)ng * sizeof(uint16_t);
        size_t s_off = (w_bytes + 127u) & ~127u;
        size_t b_off = (s_off + sb_bytes + 127u) & ~127u;
        size_t tot_w = (b_off + sb_bytes + 127u) & ~127u;

        if (pool && pool->nt > 1 && w_bytes >= 1048576u) {
            q4v_copy_ctx_t cc = { m->w + (size_t)r0 * w_row_b, ec->miss_buf, w_bytes };
            cpu_pool_run(pool, q4v_copy_worker, &cc);
        } else {
            memcpy(ec->miss_buf, m->w + (size_t)r0 * w_row_b, w_bytes);
        }
        memcpy(ec->miss_buf + s_off, m->s + (size_t)r0 * (size_t)ng, sb_bytes);
        memcpy(ec->miss_buf + b_off, m->b + (size_t)r0 * (size_t)ng, sb_bytes);

        uint32_t per_tok = ((uint32_t)K + (uint32_t)cm) * 4u;
        int max_b = (int)((Q4_NPU_IO_TOTAL - 256u) / per_tok);
        if (max_b > Q4_GEMM_L_MAX_B) max_b = Q4_GEMM_L_MAX_B;
        if (max_b < 1) return 0;

        q4v_npu_thr_ctx_t tc = { npu, ec, x_all, m->bias, y_all, M, K, bits, B_npu, y_stride, r0, cm, max_b, s_off, b_off, tot_w };
        if (B_npu < B && chunk_M == M) {
            pthread_t th;
            pthread_create(&th, NULL, q4v_npu_tile_thread, &tc);
            q4v_gemm_q8_cpu_only(pool, m, x_all + (size_t)B_npu * (size_t)K, B - B_npu,
                                 y_all + (size_t)B_npu * (size_t)y_stride, y_stride);
            pthread_join(th, NULL);
        } else {
            q4v_npu_tile_thread(&tc);
        }
    }
    return 1;
}
#endif

static void q4v_gemm_q4_slice(int tid, int nt, void *vctx) {
    const q4v_gemm_ctx_t *c = (const q4v_gemm_ctx_t *)vctx;
    const q4v_q8mat_t *m = c->m;
    const int M = m->M, K = m->K, ng = K / 64, B = c->B, ys = c->y_stride;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w4 = m->w;
    const xq_cpu_t *xqs = c->xqs;
    const float *bias = m->bias;
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = w4 + (size_t)r * (size_t)(K / 2);
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float bval = bias ? bias[r] : 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        const uint8x16_t mask0f = vdupq_n_u8(0x0f);
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
            float a0 = bval, a1 = bval, a2 = bval, a3 = bval;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 32;
                const int go = g * 64;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                uint8x16_t p0 = vld1q_u8(wg), p1 = vld1q_u8(wg + 16);
                uint8x16x2_t z0 = vzipq_u8(vandq_u8(p0, mask0f), vshrq_n_u8(p0, 4));
                uint8x16x2_t z1 = vzipq_u8(vandq_u8(p1, mask0f), vshrq_n_u8(p1, 4));
                d0 = q4_usdot_u4_6(d0, z0.val[0], vld1q_s8(q0->q + go +  0));
                d1 = q4_usdot_u4_6(d1, z0.val[0], vld1q_s8(q1->q + go +  0));
                d2 = q4_usdot_u4_6(d2, z0.val[0], vld1q_s8(q2->q + go +  0));
                d3 = q4_usdot_u4_6(d3, z0.val[0], vld1q_s8(q3->q + go +  0));
                d0 = q4_usdot_u4_6(d0, z0.val[1], vld1q_s8(q0->q + go + 16));
                d1 = q4_usdot_u4_6(d1, z0.val[1], vld1q_s8(q1->q + go + 16));
                d2 = q4_usdot_u4_6(d2, z0.val[1], vld1q_s8(q2->q + go + 16));
                d3 = q4_usdot_u4_6(d3, z0.val[1], vld1q_s8(q3->q + go + 16));
                d0 = q4_usdot_u4_6(d0, z1.val[0], vld1q_s8(q0->q + go + 32));
                d1 = q4_usdot_u4_6(d1, z1.val[0], vld1q_s8(q1->q + go + 32));
                d2 = q4_usdot_u4_6(d2, z1.val[0], vld1q_s8(q2->q + go + 32));
                d3 = q4_usdot_u4_6(d3, z1.val[0], vld1q_s8(q3->q + go + 32));
                d0 = q4_usdot_u4_6(d0, z1.val[1], vld1q_s8(q0->q + go + 48));
                d1 = q4_usdot_u4_6(d1, z1.val[1], vld1q_s8(q1->q + go + 48));
                d2 = q4_usdot_u4_6(d2, z1.val[1], vld1q_s8(q2->q + go + 48));
                d3 = q4_usdot_u4_6(d3, z1.val[1], vld1q_s8(q3->q + go + 48));
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                a0 += (fs * q0->sc[g]) * (float)vaddvq_s32(d0) + fb * q0->sx[g];
                a1 += (fs * q1->sc[g]) * (float)vaddvq_s32(d1) + fb * q1->sx[g];
                a2 += (fs * q2->sc[g]) * (float)vaddvq_s32(d2) + fb * q2->sx[g];
                a3 += (fs * q3->sc[g]) * (float)vaddvq_s32(d3) + fb * q3->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)ys + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)ys + r] = a1;
            c->y_all[(size_t)(b + 2) * (size_t)ys + r] = a2;
            c->y_all[(size_t)(b + 3) * (size_t)ys + r] = a3;
        }
        for (; b < B; b++) {
            const xq_cpu_t *qb = &xqs[b];
            float acc = bval;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 32;
                const int8_t  *qg = qb->q + g * 64;
                uint8x16_t p0 = vld1q_u8(wg), p1 = vld1q_u8(wg + 16);
                uint8x16x2_t z0 = vzipq_u8(vandq_u8(p0, mask0f), vshrq_n_u8(p0, 4));
                uint8x16x2_t z1 = vzipq_u8(vandq_u8(p1, mask0f), vshrq_n_u8(p1, 4));
                int32x4_t vd = vdupq_n_s32(0);
                vd = q4_usdot_u4_6(vd, z0.val[0], vld1q_s8(qg +  0));
                vd = q4_usdot_u4_6(vd, z0.val[1], vld1q_s8(qg + 16));
                vd = q4_usdot_u4_6(vd, z1.val[0], vld1q_s8(qg + 32));
                vd = q4_usdot_u4_6(vd, z1.val[1], vld1q_s8(qg + 48));
                acc += (bf16_to_f32(sr[g]) * qb->sc[g]) * (float)vaddvq_s32(vd) + bf16_to_f32(br[g]) * qb->sx[g];
            }
            c->y_all[(size_t)b * (size_t)ys + r] = acc;
        }
#else
        (void)xqs;
        for (int b = 0; b < B; b++) {
            const float *x = c->x_all + (size_t)b * (size_t)K;
            float acc = bval;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
                for (int i = 0; i < 32; i++) {
                    uint8_t byte = wr[g * 32 + i];
                    float x0 = x[g * 64 + 2 * i], x1 = x[g * 64 + 2 * i + 1];
                    sw += (float)(byte & 0xf) * x0 + (float)(byte >> 4) * x1;
                    sx += x0 + x1;
                }
                acc += sc * sw + bi * sx;
            }
            c->y_all[(size_t)b * (size_t)ys + r] = acc;
        }
#endif
    }
}

static void q4v_gemm_q8_cpu_only(cpu_pool_t *pool, const q4v_q8mat_t *m, const float *x_all, int B,
                                 float *y_all, int y_stride) {
    /* 512-token L2-hot tile: reads all 27 layers' Q8 weights ONCE for N<=512 (<=2.2 MB xp_buf in 12 MB L2!) */
    const int tile = 512;
    const int alloc_b = (B < tile) ? B : tile;
    const int K = m->K, ng = K / 64;
#if defined(Q4_HAS_ARM_DOT)
    xq_cpu_t *xqs  = (xq_cpu_t *)malloc((size_t)alloc_b * sizeof(xq_cpu_t));
#if defined(__ARM_FEATURE_MATMUL_INT8)
    int8_t *xp_buf = (alloc_b >= 2) ? (int8_t *)malloc((size_t)(alloc_b / 2) * (size_t)K * 2) : NULL;
    float  *sc_buf = (alloc_b >= 2) ? (float  *)malloc((size_t)(alloc_b / 2) * (size_t)ng * 2 * sizeof(float)) : NULL;
    float  *sx_buf = (alloc_b >= 2) ? (float  *)malloc((size_t)(alloc_b / 2) * (size_t)ng * 2 * sizeof(float)) : NULL;
#else
    (void)ng;
#endif
#else
    xq_cpu_t *xqs  = NULL;
    (void)alloc_b; (void)ng;
#endif
    for (int b0 = 0; b0 < B; b0 += tile) {
        int cb = B - b0; if (cb > tile) cb = tile;
        const float *xb = x_all + (size_t)b0 * (size_t)K;
        xpack_t pk; memset(&pk, 0, sizeof(pk));
#if defined(__ARM_FEATURE_MATMUL_INT8)
        if (cb >= 2 && xp_buf && sc_buf && sx_buf) {
            q4v_qpack_ctx_t qp = { xb, cb, K, xqs, xp_buf, sc_buf, sx_buf };
            cpu_pool_run(pool, q4v_qpack_worker, &qp);
            pk.B = cb; pk.K = K; pk.gs = 64;
            pk.xp = xp_buf; pk.sc_p = sc_buf; pk.sx_p = sx_buf;
        } else {
            quantize_x_batch(xb, cb, K, 64, xqs);
        }
#elif defined(Q4_HAS_ARM_DOT)
        quantize_x_batch_par(pool, xb, cb, K, 64, xqs);
#endif
        q4v_gemm_ctx_t ctx = { m, xb, xqs, pk.xp ? &pk : NULL, cb, y_stride, y_all + (size_t)b0 * (size_t)y_stride };
        cpu_pool_run(pool, (m->bits == 4) ? q4v_gemm_q4_slice : q4v_gemm_q8_slice, &ctx);
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    free(xp_buf); free(sc_buf); free(sx_buf);
#endif
#if defined(Q4_HAS_ARM_DOT)
    free(xqs);
#endif
}

static void q4v_gemm_q8(cpu_pool_t *pool, const q4v_q8mat_t *m, const float *x_all, int B,
                        float *y_all, int y_stride) {
    float *x_pad = NULL;
    const float *x_use = x_all;
    if (m->K > m->K_in && m->K_in > 0) {
        x_pad = (float *)calloc((size_t)B * (size_t)m->K, sizeof(float));
        for (int b = 0; b < B; b++) {
            memcpy(x_pad + (size_t)b * (size_t)m->K, x_all + (size_t)b * (size_t)m->K_in,
                   (size_t)m->K_in * sizeof(float));
        }
        x_use = x_pad;
    }
#ifdef Q4_HAS_HEXAGON_NPU
    if (q4v_gemm_q8_npu(pool, m, x_use, B, y_all, y_stride)) { free(x_pad); return; }
#endif
    q4v_gemm_q8_cpu_only(pool, m, x_use, B, y_all, y_stride);
    free(x_pad);
}

/* ---------------- Parallel LayerNorm, Residual Add, PatchEmbed, 2D RoPE, Bidirectional SDPA ---------------- */
typedef struct {
    const float *x, *w, *b;
    int N, D;
    float *out;
} q4v_ln_ctx_t;

static void q4v_ln_worker(int tid, int nt, void *vctx) {
    const q4v_ln_ctx_t *c = (const q4v_ln_ctx_t *)vctx;
    const int i0 = (c->N * tid) / nt, i1 = (c->N * (tid + 1)) / nt;
    const int D = c->D;
    const float *w = c->w, *b = c->b;
    for (int i = i0; i < i1; i++) {
        const float *xi = c->x + (size_t)i * (size_t)D;
        float *yi = c->out + (size_t)i * (size_t)D;
        float sum = 0.0f;
#if defined(__aarch64__)
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < D; d += 8) {
            vs0 = vaddq_f32(vs0, vld1q_f32(xi + d));
            vs1 = vaddq_f32(vs1, vld1q_f32(xi + d + 4));
        }
        sum = vaddvq_f32(vaddq_f32(vs0, vs1));
#else
        for (int d = 0; d < D; d++) sum += xi[d];
#endif
        float mean = sum / (float)D;
        float var = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t vv0 = vdupq_n_f32(0.0f), vv1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < D; d += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xi + d), vm);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xi + d + 4), vm);
            vv0 = vfmaq_f32(vv0, d0, d0);
            vv1 = vfmaq_f32(vv1, d1, d1);
        }
        var = vaddvq_f32(vaddq_f32(vv0, vv1)) / (float)D;
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(var + 1e-6f));
        for (int d = 0; d < D; d += 8) {
            float32x4_t z0 = vmulq_f32(vsubq_f32(vld1q_f32(xi + d),     vm), vinv);
            float32x4_t z1 = vmulq_f32(vsubq_f32(vld1q_f32(xi + d + 4), vm), vinv);
            vst1q_f32(yi + d,     vfmaq_f32(vld1q_f32(b + d),     z0, vld1q_f32(w + d)));
            vst1q_f32(yi + d + 4, vfmaq_f32(vld1q_f32(b + d + 4), z1, vld1q_f32(w + d + 4)));
        }
#else
        for (int d = 0; d < D; d++) { float diff = xi[d] - mean; var += diff * diff; }
        float inv = 1.0f / sqrtf(var / (float)D + 1e-6f);
        for (int d = 0; d < D; d++) yi[d] = (xi[d] - mean) * inv * w[d] + b[d];
#endif
    }
}

static void q4v_layernorm_par(cpu_pool_t *pool, const float *x, const float *w, const float *b,
                              int N, int D, float *out) {
    q4v_ln_ctx_t ctx = { x, w, b, N, D, out };
    cpu_pool_run(pool, q4v_ln_worker, &ctx);
}

typedef struct {
    float *dst;
    const float *src;
    size_t n;
} q4v_add_ctx_t;

static void q4v_add_worker(int tid, int nt, void *vctx) {
    const q4v_add_ctx_t *c = (const q4v_add_ctx_t *)vctx;
    size_t i0 = ((c->n * (size_t)tid) / (size_t)nt) & ~7ULL;
    size_t i1 = (tid == nt - 1) ? c->n : (((c->n * (size_t)(tid + 1)) / (size_t)nt) & ~7ULL);
    size_t i = i0;
#if defined(__aarch64__)
    for (; i + 7 < i1; i += 8) {
        vst1q_f32(c->dst + i,     vaddq_f32(vld1q_f32(c->dst + i),     vld1q_f32(c->src + i)));
        vst1q_f32(c->dst + i + 4, vaddq_f32(vld1q_f32(c->dst + i + 4), vld1q_f32(c->src + i + 4)));
    }
#endif
    for (; i < i1; i++) c->dst[i] += c->src[i];
}

static void q4v_add_par(cpu_pool_t *pool, float *dst, const float *src, size_t n) {
    q4v_add_ctx_t ctx = { dst, src, n };
    cpu_pool_run(pool, q4v_add_worker, &ctx);
}

typedef struct {
    const q4v_model_t *vm;
    const float       *pe_w_sum; /* [1152, 768] pre-summed temporal t=0+t=1 */
    const uint8_t     *rgb;
    int W, H, gh, gw, mh, mw;
    float *H_out;                /* [gh * gw, 1152] */
} q4v_patch_ctx_t;

static void q4v_patch_worker(int tid, int nt, void *vctx) {
    const q4v_patch_ctx_t *c = (const q4v_patch_ctx_t *)vctx;
    const int N = c->gh * c->gw;
    const float scale = 2.0f / 255.0f;
    float pbuf[768] __attribute__((aligned(64)));

    for (int p = tid; p < N; p += nt) {
        int block_idx = p >> 2;
        int intra     = p & 3;
        int br = block_idx / c->mw, bc = block_idx % c->mw;
        int ir = intra >> 1,        ic = intra & 1;
        int row = br * 2 + ir;
        int col = bc * 2 + ic;

        /* Extract 16x16x3 normalized RGB patch in exact (pH, pW, C) order */
        int dst_i = 0;
        for (int py = 0; py < 16; py++) {
            const uint8_t *rp = c->rgb + ((size_t)(row * 16 + py) * (size_t)c->W + (size_t)(col * 16)) * 3u;
            for (int px = 0; px < 16 * 3; px++) {
                pbuf[dst_i++] = (float)rp[px] * scale - 1.0f;
            }
        }

        /* Bilinear pos_embed interpolation on 48x48 grid */
        float hr = (c->gh > 1) ? ((float)row * (float)(Q4V_POS_SIDE - 1) / (float)(c->gh - 1)) : 0.0f;
        float wc = (c->gw > 1) ? ((float)col * (float)(Q4V_POS_SIDE - 1) / (float)(c->gw - 1)) : 0.0f;
        int r0 = (int)hr, r1 = (r0 + 1 < Q4V_POS_SIDE) ? (r0 + 1) : (Q4V_POS_SIDE - 1);
        int c0 = (int)wc, c1 = (c0 + 1 < Q4V_POS_SIDE) ? (c0 + 1) : (Q4V_POS_SIDE - 1);
        float dh = hr - (float)r0, dw = wc - (float)c0;
        float w00 = (1.0f - dh) * (1.0f - dw);
        float w01 = (1.0f - dh) * dw;
        float w10 = dh * (1.0f - dw);
        float w11 = dh * dw;
        const uint16_t *p00 = c->vm->pos_w + (size_t)(r0 * Q4V_POS_SIDE + c0) * Q4V_HIDDEN;
        const uint16_t *p01 = c->vm->pos_w + (size_t)(r0 * Q4V_POS_SIDE + c1) * Q4V_HIDDEN;
        const uint16_t *p10 = c->vm->pos_w + (size_t)(r1 * Q4V_POS_SIDE + c0) * Q4V_HIDDEN;
        const uint16_t *p11 = c->vm->pos_w + (size_t)(r1 * Q4V_POS_SIDE + c1) * Q4V_HIDDEN;

        float *out = c->H_out + (size_t)p * Q4V_HIDDEN;
        for (int o = 0; o < Q4V_HIDDEN; o++) {
            const float *wr = c->pe_w_sum + (size_t)o * 768u;
            float acc = c->vm->pe_b[o];
#if defined(__aarch64__)
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < 768; k += 8) {
                v0 = vfmaq_f32(v0, vld1q_f32(wr + k),     vld1q_f32(pbuf + k));
                v1 = vfmaq_f32(v1, vld1q_f32(wr + k + 4), vld1q_f32(pbuf + k + 4));
            }
            acc += vaddvq_f32(vaddq_f32(v0, v1));
#else
            for (int k = 0; k < 768; k++) acc += wr[k] * pbuf[k];
#endif
            float pe = w00 * bf16_to_f32(p00[o]) + w01 * bf16_to_f32(p01[o])
                     + w10 * bf16_to_f32(p10[o]) + w11 * bf16_to_f32(p11[o]);
            out[o] = acc + pe;
        }
    }
}

typedef struct {
    int N;
    const float *qkv;      /* [N, 3 * 1152] */
    const float *rot_cos;  /* [N, 36] */
    const float *rot_sin;  /* [N, 36] */
    float       *attn_out; /* [N, 1152] */
} q4v_attn_ctx_t;

static void q4v_attn_worker(int tid, int nt, void *vctx) {
    const q4v_attn_ctx_t *c = (const q4v_attn_ctx_t *)vctx;
    const int N = c->N;
    const float scale = 1.0f / sqrtf((float)Q4V_HD);
    const int half = Q4V_HD / 2; /* 36 */

    float *qh = (float *)malloc((size_t)N * Q4V_HD * sizeof(float));
    float *kh = (float *)malloc((size_t)N * Q4V_HD * sizeof(float));
    float *vh = (float *)malloc((size_t)N * Q4V_HD * sizeof(float));
    float *sc = (float *)malloc((size_t)N * sizeof(float));

    for (int h = tid; h < Q4V_HEADS; h += nt) {
        /* 1. Gather Q, K, V for head h and apply 2D Vision RoPE to Q and K */
        for (int i = 0; i < N; i++) {
            const float *src = c->qkv + (size_t)i * (3 * Q4V_HIDDEN);
            const float *sq = src + 0 * Q4V_HIDDEN + h * Q4V_HD;
            const float *sk = src + 1 * Q4V_HIDDEN + h * Q4V_HD;
            const float *sv = src + 2 * Q4V_HIDDEN + h * Q4V_HD;
            const float *cs = c->rot_cos + (size_t)i * half;
            const float *sn = c->rot_sin + (size_t)i * half;
            float *dq = qh + (size_t)i * Q4V_HD;
            float *dk = kh + (size_t)i * Q4V_HD;
            float *dv = vh + (size_t)i * Q4V_HD;
#if defined(__aarch64__)
            for (int k = 0; k < half; k += 4) {
                float32x4_t cc = vld1q_f32(cs + k), ss = vld1q_f32(sn + k);
                float32x4_t qa = vld1q_f32(sq + k), qb = vld1q_f32(sq + k + half);
                vst1q_f32(dq + k,        vfmsq_f32(vmulq_f32(qa, cc), qb, ss));
                vst1q_f32(dq + k + half, vfmaq_f32(vmulq_f32(qb, cc), qa, ss));
                float32x4_t ka = vld1q_f32(sk + k), kb = vld1q_f32(sk + k + half);
                vst1q_f32(dk + k,        vfmsq_f32(vmulq_f32(ka, cc), kb, ss));
                vst1q_f32(dk + k + half, vfmaq_f32(vmulq_f32(kb, cc), ka, ss));
            }
#else
            for (int k = 0; k < half; k++) {
                float cc = cs[k], ss = sn[k];
                float qa = sq[k], qb = sq[k + half];
                dq[k]        = qa * cc - qb * ss;
                dq[k + half] = qb * cc + qa * ss;
                float ka = sk[k], kb = sk[k + half];
                dk[k]        = ka * cc - kb * ss;
                dk[k + half] = kb * cc + ka * ss;
            }
#endif
            memcpy(dv, sv, Q4V_HD * sizeof(float));
        }

        /* 2. Bidirectional SDPA across all N tokens for head h (4-key unrolled QK^T + NEON fast_expq!) */
        for (int i = 0; i < N; i++) {
            const float *qi = qh + (size_t)i * Q4V_HD;
            float max_s = -1e30f;
            int j = 0;
#if defined(__aarch64__)
            for (; j + 3 < N; j += 4) {
                const float *k0 = kh + (size_t)(j + 0) * Q4V_HD;
                const float *k1 = kh + (size_t)(j + 1) * Q4V_HD;
                const float *k2 = kh + (size_t)(j + 2) * Q4V_HD;
                const float *k3 = kh + (size_t)(j + 3) * Q4V_HD;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int d = 0; d < Q4V_HD; d += 4) {
                    float32x4_t qv = vld1q_f32(qi + d);
                    a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
                    a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
                    a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
                    a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
                }
                float s0 = vaddvq_f32(a0) * scale;
                float s1 = vaddvq_f32(a1) * scale;
                float s2 = vaddvq_f32(a2) * scale;
                float s3 = vaddvq_f32(a3) * scale;
                sc[j + 0] = s0; sc[j + 1] = s1; sc[j + 2] = s2; sc[j + 3] = s3;
                if (s0 > max_s) max_s = s0;
                if (s1 > max_s) max_s = s1;
                if (s2 > max_s) max_s = s2;
                if (s3 > max_s) max_s = s3;
            }
#endif
            for (; j < N; j++) {
                const float *kj = kh + (size_t)j * Q4V_HD;
                float dot = 0.0f;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < 64; d += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qi + d),     vld1q_f32(kj + d));
                    a1 = vfmaq_f32(a1, vld1q_f32(qi + d + 4), vld1q_f32(kj + d + 4));
                }
                a0 = vfmaq_f32(a0, vld1q_f32(qi + 64), vld1q_f32(kj + 64));
                a1 = vfmaq_f32(a1, vld1q_f32(qi + 68), vld1q_f32(kj + 68));
                dot = vaddvq_f32(vaddq_f32(a0, a1));
#else
                for (int d = 0; d < Q4V_HD; d++) dot += qi[d] * kj[d];
#endif
                float s = dot * scale;
                sc[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            int je = 0;
#if defined(__aarch64__)
            float32x4_t vmax = vdupq_n_f32(max_s);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (; je + 3 < N; je += 4) {
                float32x4_t ev = fast_expq_f32(vsubq_f32(vld1q_f32(sc + je), vmax));
                vst1q_f32(sc + je, ev);
                vsum = vaddq_f32(vsum, ev);
            }
            sum_e = vaddvq_f32(vsum);
#endif
            for (; je < N; je++) {
                float e = expf(sc[je] - max_s);
                sc[je] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            float *oi = c->attn_out + (size_t)i * Q4V_HIDDEN + h * Q4V_HD;
            memset(oi, 0, Q4V_HD * sizeof(float));
            for (int j = 0; j < N; j++) {
                float p = sc[j] * inv_e;
                if (p < 1e-7f) continue;
                const float *vj = vh + (size_t)j * Q4V_HD;
#if defined(__aarch64__)
                float32x4_t vp = vdupq_n_f32(p);
                for (int d = 0; d < Q4V_HD; d += 8) {
                    vst1q_f32(oi + d,     vfmaq_f32(vld1q_f32(oi + d),     vp, vld1q_f32(vj + d)));
                    vst1q_f32(oi + d + 4, vfmaq_f32(vld1q_f32(oi + d + 4), vp, vld1q_f32(vj + d + 4)));
                }
#else
                for (int d = 0; d < Q4V_HD; d++) oi[d] += p * vj[d];
#endif
            }
        }
    }

    free(qh); free(kh); free(vh); free(sc);
}

typedef struct {
    float *h1; /* [N, Q4V_INTER_PAD] */
    int N;
} q4v_gelu_ctx_t;

static void q4v_gelu_tanh_worker(int tid, int nt, void *vctx) {
    const q4v_gelu_ctx_t *c = (const q4v_gelu_ctx_t *)vctx;
    const int i0 = (c->N * tid) / nt, i1 = (c->N * (tid + 1)) / nt;
#if defined(__aarch64__)
    /* Exact algebraic identity: 0.5 * x * (1 + tanh(u)) == x * sigmoid(2 * u) */
    const float32x4_t v2k = vdupq_n_f32(2.0f * 0.7978845608028654f);
    const float32x4_t vc  = vdupq_n_f32(0.044715f);
    for (int i = i0; i < i1; i++) {
        float *row = c->h1 + (size_t)i * Q4V_INTER_PAD;
        for (int d = 0; d < Q4V_INTER; d += 8) {
            float32x4_t x0 = vld1q_f32(row + d);
            float32x4_t x1 = vld1q_f32(row + d + 4);
            float32x4_t u0 = vmulq_f32(v2k, vfmaq_f32(x0, vc, vmulq_f32(vmulq_f32(x0, x0), x0)));
            float32x4_t u1 = vmulq_f32(v2k, vfmaq_f32(x1, vc, vmulq_f32(vmulq_f32(x1, x1), x1)));
            vst1q_f32(row + d,     vmulq_f32(x0, fast_sigmoidq_f32(u0)));
            vst1q_f32(row + d + 4, vmulq_f32(x1, fast_sigmoidq_f32(u1)));
        }
        memset(row + Q4V_INTER, 0, (Q4V_INTER_PAD - Q4V_INTER) * sizeof(float));
    }
#else
    const float k_sqrt = 0.7978845608028654f; /* sqrt(2 / pi) */
    for (int i = i0; i < i1; i++) {
        float *row = c->h1 + (size_t)i * Q4V_INTER_PAD;
        for (int d = 0; d < Q4V_INTER; d++) {
            float x = row[d];
            float u = k_sqrt * (x + 0.044715f * x * x * x);
            row[d] = 0.5f * x * (1.0f + tanhf(u));
        }
        memset(row + Q4V_INTER, 0, (Q4V_INTER_PAD - Q4V_INTER) * sizeof(float));
    }
#endif
}

typedef struct {
    float *buf;
    size_t n;
} q4v_erf_ctx_t;

static void q4v_merger_gelu_worker(int tid, int nt, void *vctx) {
    const q4v_erf_ctx_t *c = (const q4v_erf_ctx_t *)vctx;
    size_t i0 = (c->n * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n * (size_t)(tid + 1)) / (size_t)nt;
    for (size_t i = i0; i < i1; i++) {
        float x = c->buf[i];
        c->buf[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
}

typedef struct {
    const uint8_t *rgb;
    int w;
    int h;
} q4_vis_img_in_t;

/* Internal helper: encodes one RGB24 image [H, W, 3] using an already-opened q4v_model_t and pre-summed pe_sum. */
static int q4v_encode_rgb_loaded(cpu_pool_t *pool, const q4v_model_t *vm, const float *pe_sum,
                                 const uint8_t *rgb, int W, int H,
                                 float **out_emb, int *out_gh, int *out_gw) {
    if (!rgb || W <= 0 || H <= 0 || (W % 32) != 0 || (H % 32) != 0) return -1;
    double t0 = now_s();
    const int gh = H / 16, gw = W / 16;
    const int mh = gh / 2, mw = gw / 2;
    const int N  = gh * gw;
    const int N_vis = mh * mw;

    float *H_cur   = (float *)malloc((size_t)N * Q4V_HIDDEN * sizeof(float));
    float *H_norm  = (float *)malloc((size_t)N * Q4V_HIDDEN * sizeof(float));
    float *qkv_buf = (float *)malloc((size_t)N * 3 * Q4V_HIDDEN * sizeof(float));
    float *att_buf = (float *)malloc((size_t)N * Q4V_HIDDEN * sizeof(float));
    float *mlp_h1  = (float *)malloc((size_t)N * Q4V_INTER_PAD * sizeof(float));
    float *rot_cos = (float *)malloc((size_t)N * (Q4V_HD / 2) * sizeof(float));
    float *rot_sin = (float *)malloc((size_t)N * (Q4V_HD / 2) * sizeof(float));

    if (!H_cur || !H_norm || !qkv_buf || !att_buf || !mlp_h1 || !rot_cos || !rot_sin) {
        free(H_cur); free(H_norm); free(qkv_buf); free(att_buf);
        free(mlp_h1); free(rot_cos); free(rot_sin);
        return -20;
    }

    /* 2. PatchEmbed + Bilinear pos_embed (8 threads) */
    q4v_patch_ctx_t pctx = { vm, pe_sum, rgb, W, H, gh, gw, mh, mw, H_cur };
    cpu_pool_run(pool, q4v_patch_worker, &pctx);

    /* 3. Precompute 2D Vision RoPE cos/sin for all N patches */
    float inv_freq[18];
    for (int k = 0; k < 18; k++) inv_freq[k] = 1.0f / powf(10000.0f, (float)(2 * k) / 36.0f);
    for (int p = 0; p < N; p++) {
        int block_idx = p >> 2, intra = p & 3;
        int row = (block_idx / mw) * 2 + (intra >> 1);
        int col = (block_idx % mw) * 2 + (intra & 1);
        float *cs = rot_cos + (size_t)p * 36u;
        float *sn = rot_sin + (size_t)p * 36u;
        for (int k = 0; k < 18; k++) {
            float ah = (float)row * inv_freq[k];
            float aw = (float)col * inv_freq[k];
            cs[k]      = cosf(ah); sn[k]      = sinf(ah);
            cs[k + 18] = cosf(aw); sn[k + 18] = sinf(aw);
        }
    }

    /* 4. 27 ViT Transformer Blocks */
    const size_t n_hidden = (size_t)N * Q4V_HIDDEN;
    for (int l = 0; l < Q4V_DEPTH; l++) {
        const q4v_block_t *bk = &vm->blocks[l];

        /* Attention sub-layer */
        q4v_layernorm_par(pool, H_cur, bk->n1_w, bk->n1_b, N, Q4V_HIDDEN, H_norm);
        q4v_gemm_q8(pool, &bk->qkv, H_norm, N, qkv_buf, 3 * Q4V_HIDDEN);

        q4v_attn_ctx_t actx = { N, qkv_buf, rot_cos, rot_sin, att_buf };
        cpu_pool_run(pool, q4v_attn_worker, &actx);

        q4v_gemm_q8(pool, &bk->proj, att_buf, N, H_norm, Q4V_HIDDEN);
        q4v_add_par(pool, H_cur, H_norm, n_hidden);

        /* MLP sub-layer */
        q4v_layernorm_par(pool, H_cur, bk->n2_w, bk->n2_b, N, Q4V_HIDDEN, H_norm);
        q4v_gemm_q8(pool, &bk->fc1, H_norm, N, mlp_h1, Q4V_INTER_PAD);
        q4v_gelu_ctx_t gctx = { mlp_h1, N };
        cpu_pool_run(pool, q4v_gelu_tanh_worker, &gctx);
        q4v_gemm_q8(pool, &bk->fc2, mlp_h1, N, H_norm, Q4V_HIDDEN);
        q4v_add_par(pool, H_cur, H_norm, n_hidden);
    }

    /* 5. PatchMerger: LayerNorm(1152) -> reshape [N_vis, 4608] -> fc1 -> exact GELU -> fc2 [N_vis, 2048] */
    q4v_layernorm_par(pool, H_cur, vm->m_nw, vm->m_nb, N, Q4V_HIDDEN, H_norm);
    float *m1  = (float *)malloc((size_t)N_vis * Q4V_MERGER_DIM * sizeof(float));
    float *emb = (float *)malloc((size_t)N_vis * Q4V_OUT_HIDDEN * sizeof(float));
    if (!m1 || !emb) {
        free(m1); free(emb);
        free(H_cur); free(H_norm); free(qkv_buf); free(att_buf);
        free(mlp_h1); free(rot_cos); free(rot_sin);
        return -21;
    }
    q4v_gemm_q8(pool, &vm->m_fc1, H_norm, N_vis, m1, Q4V_MERGER_DIM);
    q4v_erf_ctx_t ectx = { m1, (size_t)N_vis * Q4V_MERGER_DIM };
    cpu_pool_run(pool, q4v_merger_gelu_worker, &ectx);
    q4v_gemm_q8(pool, &vm->m_fc2, m1, N_vis, emb, Q4V_OUT_HIDDEN);

    free(m1); free(H_cur); free(H_norm); free(qkv_buf); free(att_buf);
    free(mlp_h1); free(rot_cos); free(rot_sin);

    double dt = now_s() - t0;
    fprintf(stderr, "[VISION] Encoded %dx%d -> %dx%d (%d visual tokens) in %.2fs\n",
            W, H, mw, mh, N_vis, dt);
    *out_emb = emb;
    if (out_gh) *out_gh = mh;
    if (out_gw) *out_gw = mw;
    return N_vis;
}

/* Batch entry point: maps qwen4_vision.bin ONCE, encodes n_imgs RGB24 images, unmaps cleanly.
 * Returns number of encoded images (== n_imgs) on success, <0 on error (all partial allocations freed). */
static int q4_vision_encode_rgb_multi(cpu_pool_t *pool, const char *vision_bin_path,
                                      const q4_vis_img_in_t *imgs, int n_imgs,
                                      float **out_embs, int *out_nvis,
                                      int *out_gh, int *out_gw) {
    if (!imgs || n_imgs <= 0 || !out_embs || !out_nvis) return -1;
    for (int i = 0; i < n_imgs; i++) {
        out_embs[i] = NULL;
        out_nvis[i] = 0;
        if (out_gh) out_gh[i] = 0;
        if (out_gw) out_gw[i] = 0;
        if (!imgs[i].rgb || imgs[i].w <= 0 || imgs[i].h <= 0 ||
            (imgs[i].w % 32) != 0 || (imgs[i].h % 32) != 0) return -1;
    }
    q4v_model_t vm;
    int rc = q4v_open(&vm, vision_bin_path);
    if (rc != 0) return rc - 10;

    float *pe_sum = (float *)malloc((size_t)Q4V_HIDDEN * 768u * sizeof(float));
    if (!pe_sum) {
        q4v_close(&vm);
        return -20;
    }
    /* 1. Pre-sum temporal halves of patch_embed.proj.weight once for all images */
    for (int o = 0; o < Q4V_HIDDEN; o++) {
        const uint16_t *w0 = vm.pe_w + (size_t)o * Q4V_PATCH_DIM;
        const uint16_t *w1 = w0 + 768;
        float *dst = pe_sum + (size_t)o * 768u;
        for (int k = 0; k < 768; k++) dst[k] = bf16_to_f32(w0[k]) + bf16_to_f32(w1[k]);
    }

    int err = 0;
    for (int i = 0; i < n_imgs; i++) {
        int gh = 0, gw = 0;
        int nv = q4v_encode_rgb_loaded(pool, &vm, pe_sum, imgs[i].rgb, imgs[i].w, imgs[i].h,
                                       &out_embs[i], &gh, &gw);
        if (nv <= 0 || !out_embs[i]) {
            err = (nv < 0) ? nv : -22;
            break;
        }
        out_nvis[i] = nv;
        if (out_gh) out_gh[i] = gh;
        if (out_gw) out_gw[i] = gw;
    }

    const int vbits = vm.blocks[0].qkv.bits;
    free(pe_sum);
    q4v_close(&vm);
    if (err != 0) {
        for (int i = 0; i < n_imgs; i++) {
            free(out_embs[i]);
            out_embs[i] = NULL;
            out_nvis[i] = 0;
        }
        return err;
    }
    const char *vbase = strrchr(vision_bin_path, '/');
    vbase = vbase ? (vbase + 1) : vision_bin_path;
    fprintf(stderr, "[VISION] Released %s (Q%d_g64) mmap after %d image(s)\n", vbase, vbits, n_imgs);
    return n_imgs;
}

/* Main entry point: encodes single RGB24 image [H, W, 3] (W, H multiples of 32) into out_emb [N_vis, 2048].
 * Returns N_vis on success, <0 on error. Automatically maps & unmaps qwen4_vision.bin! */
static int q4_vision_encode_rgb(cpu_pool_t *pool, const char *vision_bin_path,
                                const uint8_t *rgb, int W, int H,
                                float **out_emb, int *out_gh, int *out_gw) {
    q4_vis_img_in_t one = { rgb, W, H };
    float *emb = NULL;
    int nv = 0, gh = 0, gw = 0;
    int rc = q4_vision_encode_rgb_multi(pool, vision_bin_path, &one, 1, &emb, &nv, &gh, &gw);
    if (rc != 1) return (rc < 0) ? rc : -1;
    *out_emb = emb;
    if (out_gh) *out_gh = gh;
    if (out_gw) *out_gw = gw;
    return nv;
}

#endif /* QWEN4_VISION_H */
