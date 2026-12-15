/*
 * q4_skel_tvq.h — Optimized Hexagon v75 HVX vlut32 + vrmpyacc kernels for TARKH001 TVQ2p5 / TVQ3
 * (2.5 / 3.0 bpw 2D vector quantization + permuted block-256 Walsh-Hadamard Transform).
 *
 * v2 optimizations for physical Hexagon v75 (4xHVX-128B):
 *   - Uses ONLY 3 hardware predicate registers (q0, q1, q2) -> ZERO predicate spills in inner kb loop!
 *   - Software hex_l2fetch streaming on packed weights (4 strips ahead in gu, 8 strips ahead in down).
 *   - In-register 3-cycle HVX horizontal reduction + 8-strip deferred readback -> ZERO store-to-load stalls!
 *   - Specialized TVQ3 m==1 and m==2..4 fast loops.
 *
 * Clean-room MIT implementation included by src/qwen4_skel.c.
 */
#ifndef Q4_SKEL_TVQ_H
#define Q4_SKEL_TVQ_H

#define Q4_TVQ_CODE_2P5 2u
#define Q4_TVQ_CODE_3   3u

static q4_cmd_tvq_t     g_cur_tvq;
static q4_cmd_tvq_moe_t g_cur_tvq_moe;

typedef struct {
    uint8_t exp_idx;
    uint8_t tok_b;
    float   weight;
} tvq_moe_pair_t;

static tvq_moe_pair_t g_tvq_pairs[Q4_MOE_BATCH_MAX_PAIRS];
static int            g_tvq_n_pairs = 0;
static uint8_t        g_tvq_exp_off[Q4_MOE_BATCH_MAX_EXP + 1];
static int            g_tvq_b0 = 0;
static int            g_tvq_b_cnt = 0;

/* Precomputed HVX constant masks (128-byte aligned) — eliminates 7 predicate regs! */
static const uint8_t g_tvq_q_quarter[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3
};

static const uint8_t g_tvq_m_lo0f[128] __attribute__((aligned(128))) = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};

static const uint8_t g_tvq_m_hi0f[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};

static const uint8_t g_tvq_m_o0[128] __attribute__((aligned(128))) = {
    48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};

static const uint8_t g_tvq_m_o1[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};

static const uint8_t g_tvq_m_o2[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48, 0,0,0,0,0,0,0,0
};

static const uint8_t g_tvq_m_o3[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 48,48,48,48,48,48,48,48
};

static const uint8_t g_tvq_idx_2p5[128] __attribute__((aligned(128))) = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
};

static const uint8_t g_tvq_bitmask8[128] __attribute__((aligned(128))) = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
};

static const uint8_t g_tvq_m_n0[128] __attribute__((aligned(128))) = {
    255,255,255,255, 0,0,0,0, 0,0,0,0, 0,0,0,0
};
static const uint8_t g_tvq_m_n1[128] __attribute__((aligned(128))) = {
    0,0,0,0, 255,255,255,255, 0,0,0,0, 0,0,0,0
};
static const uint8_t g_tvq_m_n2[128] __attribute__((aligned(128))) = {
    0,0,0,0, 0,0,0,0, 255,255,255,255, 0,0,0,0
};
static const uint8_t g_tvq_m_n3[128] __attribute__((aligned(128))) = {
    0,0,0,0, 0,0,0,0, 0,0,0,0, 255,255,255,255
};

static inline float tvq_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline HVX_Vector tvq_vldu(const uint8_t *p) {
    const HVX_Vector *vp = (const HVX_Vector *)((uintptr_t)p & ~(uintptr_t)127u);
    uintptr_t off = (uintptr_t)p & 127u;
    if (off == 0u) return vp[0];
    return Q6_V_valign_VVR(vp[1], vp[0], (int)off);
}

static inline HVX_Vector tvq_vld_tail(const uint8_t *p, int nbytes) {
    uint8_t tmp[128] __attribute__((aligned(128)));
    const uint64_t *src = (const uint64_t *)p;
    uint64_t *dst = (uint64_t *)tmp;
    int nw = nbytes >> 3;
    for (int i = 0; i < nw; i++) dst[i] = src[i];
    return *(const HVX_Vector *)tmp;
}

static inline void tvq_load_cb(const int8_t *cb, uint32_t code, HVX_Vector *vL0, HVX_Vector *vL1) {
    int8_t L0[128] __attribute__((aligned(128)));
    int8_t L1[128] __attribute__((aligned(128)));
    int kc = (code == Q4_TVQ_CODE_3) ? 64 : 32;
    for (int i = 0; i < 128; i++) { L0[i] = 0; L1[i] = 0; }
    for (int k = 0; k < kc; k++) {
        L0[2 * k] = cb[k];
        L1[2 * k] = cb[kc + k];
    }
    *vL0 = *(const HVX_Vector *)L0;
    *vL1 = *(const HVX_Vector *)L1;
}

/* Zero-predicate-spill TVQ3 unpack: uses ONLY q0, q1, q2 (3 of 4 hardware Q regs!) */
static inline HVX_Vector tvq_unpack_tvq3_fast(
    HVX_Vector v0,
    HVX_Vector m_lo0f, HVX_Vector m_hi0f,
    HVX_Vector m_o0, HVX_Vector m_o1, HVX_Vector m_o2, HVX_Vector m_o3,
    HVX_VectorPred q0, HVX_VectorPred q1, HVX_VectorPred q2)
{
    HVX_Vector r1 = Q6_V_vror_VR(v0, 120);
    HVX_Vector r2 = Q6_V_vror_VR(v0, 112);
    HVX_Vector r3 = Q6_V_vror_VR(v0, 104);

    HVX_Vector v_lo = Q6_V_vmux_QVV(q0, v0,
                      Q6_V_vmux_QVV(q1, r1,
                      Q6_V_vmux_QVV(q2, r2, r3)));
    HVX_Vector v_hi = Q6_V_vror_VR(v_lo, 112);
    HVX_Vector v4   = Q6_V_vor_VV(Q6_V_vand_VV(v_lo, m_lo0f),
                                  Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_hi, 4), m_hi0f));

    HVX_Vector vh0 = Q6_V_vmux_QVV(q0, Q6_V_vror_VR(v0, 16),
                     Q6_V_vmux_QVV(q1, Q6_V_vror_VR(v0, 8),
                     Q6_V_vmux_QVV(q2, v0, r1)));
    HVX_Vector h01 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vh_vasl_VhR(vh0, 4), m_o0),
                                 Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vror_VR(vh0, 120), 2), m_o1));
    HVX_Vector h23 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vror_VR(vh0, 112), m_o2),
                                 Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(Q6_V_vror_VR(vh0, 104), 2), m_o3));
    return Q6_V_vor_VV(v4, Q6_V_vor_VV(h01, h23));
}

/* Zero-predicate-spill TVQ2p5 unpack: uses q0, q1, q2 + transient q_bit (fits in 4 hardware Q regs!) */
static inline HVX_Vector tvq_unpack_tvq2p5_fast(
    HVX_Vector v0,
    HVX_Vector m_lo0f, HVX_Vector m_hi0f, HVX_Vector v10, HVX_Vector vzero,
    HVX_Vector v_idx2p5, HVX_Vector v_bitmask,
    HVX_Vector m_n0, HVX_Vector m_n1, HVX_Vector m_n2, HVX_Vector m_n3,
    HVX_VectorPred q0, HVX_VectorPred q1, HVX_VectorPred q2)
{
    HVX_Vector r1 = Q6_V_vror_VR(v0, 116);
    HVX_Vector r2 = Q6_V_vror_VR(v0, 104);
    HVX_Vector r3 = Q6_V_vror_VR(v0, 92);

    HVX_Vector v_lo = Q6_V_vmux_QVV(q0, v0,
                      Q6_V_vmux_QVV(q1, r1,
                      Q6_V_vmux_QVV(q2, r2, r3)));
    HVX_Vector v_hi = Q6_V_vror_VR(v_lo, 112);
    HVX_Vector v4   = Q6_V_vor_VV(Q6_V_vand_VV(v_lo, m_lo0f),
                                  Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_hi, 4), m_hi0f));

    HVX_Vector vm16 = Q6_V_vor_VV(
        Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vror_VR(v0, 16), m_n0),
                    Q6_V_vand_VV(Q6_V_vror_VR(v0, 32), m_n1)),
        Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vror_VR(v0, 48), m_n2),
                    Q6_V_vand_VV(Q6_V_vror_VR(v0, 64), m_n3)));
    HVX_Vector vm_even = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(vm16));
    HVX_Vector v_rep   = Q6_Vb_vlut32_VbVbI(v_idx2p5, vm_even, 0);
    HVX_VectorPred q_bit = Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(v_rep, v_bitmask), vzero);
    HVX_Vector v_msb   = Q6_V_vmux_QVV(q_bit, v10, vzero);
    return Q6_V_vor_VV(v4, v_msb);
}

/* 3-cycle in-register HVX horizontal sum per 32-byte quarter -> words 0, 8, 16, 24 hold d[0..3]! */
static inline HVX_Vector tvq_hsum4_vec(HVX_Vector acc) {
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 16));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 8));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 4));
    return acc;
}

static inline void tvq_hsum4_extract(const HVX_Vector *vred, int32_t out4[4]) {
    const int32_t *w = (const int32_t *)vred;
    out4[0] = w[0];
    out4[1] = w[8];
    out4[2] = w[16];
    out4[3] = w[24];
}

/* Pre-broadcast x_q2d[b0 .. b0+b_cnt-1][K] into VTCM g_sc->xq_l (512 KB) */
static void exec_tvq_pack_x(int tid) {
    const int K     = (int)g_cur_tvq.in_dim;
    const int n_kb  = K >> 6;
    const int b0    = g_tvq_b0;
    const int b_cnt = g_tvq_b_cnt;
    const int8_t *x_base = (const int8_t *)(g_io_base + g_cur_tvq.x_off + Q4_TVQ_X_DATA_OFF);
    HVX_Vector *vx_vtcm  = (HVX_Vector *)g_sc->xq_l;

    const int total = b_cnt * n_kb;
    const int chunk = (total + N_HVX_THREADS - 1) / N_HVX_THREADS;
    const int i0 = tid * chunk;
    int i1 = i0 + chunk;
    if (i1 > total) i1 = total;

    for (int idx = i0; idx < i1; idx++) {
        int br = idx / n_kb;
        int kb = idx - br * n_kb;
        const uint64_t *xq = (const uint64_t *)(x_base + (size_t)(b0 + br) * (size_t)K + (size_t)kb * 64u);
        uint64_t *d0 = (uint64_t *)(&vx_vtcm[idx * 2 + 0]);
        uint64_t *d1 = (uint64_t *)(&vx_vtcm[idx * 2 + 1]);
        uint64_t e0a = xq[0], e0b = xq[1];
        uint64_t o0a = xq[2], o0b = xq[3];
        uint64_t e1a = xq[4], e1b = xq[5];
        uint64_t o1a = xq[6], o1b = xq[7];
        for (int q = 0; q < 4; q++) {
            d0[q * 4 + 0] = e0a; d0[q * 4 + 1] = e0b; d0[q * 4 + 2] = e1a; d0[q * 4 + 3] = e1b;
            d1[q * 4 + 0] = o0a; d1[q * 4 + 1] = o0b; d1[q * 4 + 2] = o1a; d1[q * 4 + 3] = o1b;
        }
    }
}

/* Core TVQ GEMM worker for Q4_OP_TVQ_GEMM (handles 1..4 matrices, B_tile = 1..16, TVQ2p5 & TVQ3) */
static void exec_tvq_gemm(int tid) {
    const int K     = (int)g_cur_tvq.in_dim;
    const int n_kb  = K >> 6;
    const int b0    = g_tvq_b0;
    const int b_cnt = g_tvq_b_cnt;
    const int n_mats = (int)g_cur_tvq.n_mats;
    const float *x_scales = (const float *)(g_io_base + g_cur_tvq.x_off) + b0;
    const HVX_Vector *vx_vtcm = (const HVX_Vector *)g_sc->xq_l;

    const HVX_Vector vzero  = Q6_V_vzero();
    const HVX_Vector m_lo0f = *(const HVX_Vector *)g_tvq_m_lo0f;
    const HVX_Vector m_hi0f = *(const HVX_Vector *)g_tvq_m_hi0f;
    const HVX_Vector v_q    = *(const HVX_Vector *)g_tvq_q_quarter;
    const HVX_VectorPred q0 = Q6_Q_vcmp_eq_VbVb(v_q, vzero);
    const HVX_VectorPred q1 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x01010101u));
    const HVX_VectorPred q2 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x02020202u));

    for (int m = 0; m < n_mats; m++) {
        const q4_tvq_mat_desc_t *md = &g_cur_tvq.mats[m];
        const int N = (int)Q4_TVQ_DESC_N(md->out_code);
        const uint32_t code = Q4_TVQ_DESC_CODE(md->out_code);
        const int n_strips = N >> 2;
        const int strip_kb = (code == Q4_TVQ_CODE_3) ? 96 : 80;
        const size_t strip_bytes = (size_t)n_kb * (size_t)strip_kb;

        const uint8_t  *packed = (const uint8_t  *)(uintptr_t)md->packed_va;
        const int8_t   *cb     = (const int8_t   *)(uintptr_t)md->cb_va;
        const uint16_t *s_row  = (const uint16_t *)(uintptr_t)md->s_row_va;
        const float     unit   = md->unit;
        float          *y_base = (float *)(g_io_base + md->y_off) + (size_t)b0 * (size_t)N;

        HVX_Vector vL0, vL1;
        tvq_load_cb(cb, code, &vL0, &vL1);

        const int s_per_t = (n_strips + N_HVX_THREADS - 1) / N_HVX_THREADS;
        const int s0 = tid * s_per_t;
        int s1 = s0 + s_per_t;
        if (s1 > n_strips) s1 = n_strips;
        if (s0 >= s1) continue;

        if (s0 < s1) {
            int pf_h = (s1 - s0 < 4) ? (s1 - s0) : 4;
            hex_l2fetch(packed + (size_t)s0 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, (uint32_t)pf_h);
        }

        if (code == Q4_TVQ_CODE_3) {
            const HVX_Vector m_o0 = *(const HVX_Vector *)g_tvq_m_o0;
            const HVX_Vector m_o1 = *(const HVX_Vector *)g_tvq_m_o1;
            const HVX_Vector m_o2 = *(const HVX_Vector *)g_tvq_m_o2;
            const HVX_Vector m_o3 = *(const HVX_Vector *)g_tvq_m_o3;

            for (int sb = s0; sb < s1; sb += 4) {
                int sc = s1 - sb;
                if (sc > 4) sc = 4;
                HVX_Vector red[4][16] __attribute__((aligned(128)));
                for (int si = 0; si < sc; si++) {
                    int s = sb + si;
                    const uint8_t *sp = packed + (size_t)s * strip_bytes;
                    if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                    const int is_last_strip = (s == n_strips - 1);
                    if (b_cnt == 1) {
                        HVX_Vector a0 = vzero;
                        for (int kb = 0; kb < n_kb; kb++) {
                            const uint8_t *p = sp + (size_t)kb * 96u;
                            HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == n_kb - 1, 0))
                                            ? tvq_vld_tail(p, 96) : tvq_vldu(p);
                            HVX_Vector vidx = tvq_unpack_tvq3_fast(v0, m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2);
                            HVX_Vector vw0 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL0, 0), vidx, vL0, 1);
                            HVX_Vector vw1 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL1, 0), vidx, vL1, 1);
                            a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw0, vx_vtcm[kb * 2 + 0]);
                            a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw1, vx_vtcm[kb * 2 + 1]);
                        }
                        red[si][0] = tvq_hsum4_vec(a0);
                    } else {
                        HVX_Vector acc[16];
                        for (int b = 0; b < b_cnt; b++) acc[b] = vzero;
                        for (int kb = 0; kb < n_kb; kb++) {
                            const uint8_t *p = sp + (size_t)kb * 96u;
                            HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == n_kb - 1, 0))
                                            ? tvq_vld_tail(p, 96) : tvq_vldu(p);
                            HVX_Vector vidx = tvq_unpack_tvq3_fast(v0, m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2);
                            HVX_Vector vw0 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL0, 0), vidx, vL0, 1);
                            HVX_Vector vw1 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL1, 0), vidx, vL1, 1);
                            for (int b = 0; b < b_cnt; b++) {
                                int xi = (b * n_kb + kb) * 2;
                                acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw0, vx_vtcm[xi + 0]);
                                acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw1, vx_vtcm[xi + 1]);
                            }
                        }
                        for (int b = 0; b < b_cnt; b++) red[si][b] = tvq_hsum4_vec(acc[b]);
                    }
                }
                for (int si = 0; si < sc; si++) {
                    int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 1]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 2]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 3]) * unit
                    };
                    for (int b = 0; b < b_cnt; b++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][b], d);
                        float *yb = y_base + (size_t)b * (size_t)N + r0;
                        float xs = x_scales[b];
                        yb[0] = (float)d[0] * (sr[0] * xs);
                        yb[1] = (float)d[1] * (sr[1] * xs);
                        yb[2] = (float)d[2] * (sr[2] * xs);
                        yb[3] = (float)d[3] * (sr[3] * xs);
                    }
                }
            }
        } else {
            const HVX_Vector v10       = Q6_V_vsplat_R(0x10101010u);
            const HVX_Vector v_idx2p5  = *(const HVX_Vector *)g_tvq_idx_2p5;
            const HVX_Vector v_bitmask = *(const HVX_Vector *)g_tvq_bitmask8;
            const HVX_Vector m_n0      = *(const HVX_Vector *)g_tvq_m_n0;
            const HVX_Vector m_n1      = *(const HVX_Vector *)g_tvq_m_n1;
            const HVX_Vector m_n2      = *(const HVX_Vector *)g_tvq_m_n2;
            const HVX_Vector m_n3      = *(const HVX_Vector *)g_tvq_m_n3;

            for (int sb = s0; sb < s1; sb += 4) {
                int sc = s1 - sb;
                if (sc > 4) sc = 4;
                HVX_Vector red[4][16] __attribute__((aligned(128)));
                for (int si = 0; si < sc; si++) {
                    int s = sb + si;
                    const uint8_t *sp = packed + (size_t)s * strip_bytes;
                    if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                    const int is_last_strip = (s == n_strips - 1);
                    HVX_Vector acc[16];
                    for (int b = 0; b < b_cnt; b++) acc[b] = vzero;
                    for (int kb = 0; kb < n_kb; kb++) {
                        const uint8_t *p = sp + (size_t)kb * 80u;
                        HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == n_kb - 1, 0))
                                        ? tvq_vld_tail(p, 80) : tvq_vldu(p);
                        HVX_Vector vidx = tvq_unpack_tvq2p5_fast(v0, m_lo0f, m_hi0f, v10, vzero, v_idx2p5, v_bitmask,
                                                                 m_n0, m_n1, m_n2, m_n3, q0, q1, q2);
                        HVX_Vector vw0 = Q6_Vb_vlut32_VbVbI(vidx, vL0, 0);
                        HVX_Vector vw1 = Q6_Vb_vlut32_VbVbI(vidx, vL1, 0);
                        for (int b = 0; b < b_cnt; b++) {
                            int xi = (b * n_kb + kb) * 2;
                            acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw0, vx_vtcm[xi + 0]);
                            acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw1, vx_vtcm[xi + 1]);
                        }
                    }
                    for (int b = 0; b < b_cnt; b++) red[si][b] = tvq_hsum4_vec(acc[b]);
                }
                for (int si = 0; si < sc; si++) {
                    int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 1]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 2]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 3]) * unit
                    };
                    for (int b = 0; b < b_cnt; b++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][b], d);
                        float *yb = y_base + (size_t)b * (size_t)N + r0;
                        float xs = x_scales[b];
                        yb[0] = (float)d[0] * (sr[0] * xs);
                        yb[1] = (float)d[1] * (sr[1] * xs);
                        yb[2] = (float)d[2] * (sr[2] * xs);
                        yb[3] = (float)d[3] * (sr[3] * xs);
                    }
                }
            }
        }
    }
}

/* Fused TVQ3 lm_head + per-thread Top-48 merge (B = 1..4) */
static void exec_tvq_top48(int tid) {
    const int K     = (int)g_cur_tvq.in_dim;
    const int n_kb  = K >> 6;
    const int B     = (int)g_cur_tvq.batch;
    const int n_mats = (int)g_cur_tvq.n_mats;
    const float *x_scales = (const float *)(g_io_base + g_cur_tvq.x_off);
    const HVX_Vector *vx_vtcm = (const HVX_Vector *)g_sc->xq_l;

    const HVX_Vector vzero  = Q6_V_vzero();
    const HVX_Vector m_lo0f = *(const HVX_Vector *)g_tvq_m_lo0f;
    const HVX_Vector m_hi0f = *(const HVX_Vector *)g_tvq_m_hi0f;
    const HVX_Vector m_o0   = *(const HVX_Vector *)g_tvq_m_o0;
    const HVX_Vector m_o1   = *(const HVX_Vector *)g_tvq_m_o1;
    const HVX_Vector m_o2   = *(const HVX_Vector *)g_tvq_m_o2;
    const HVX_Vector m_o3   = *(const HVX_Vector *)g_tvq_m_o3;
    const HVX_Vector v_q    = *(const HVX_Vector *)g_tvq_q_quarter;
    const HVX_VectorPred q0 = Q6_Q_vcmp_eq_VbVb(v_q, vzero);
    const HVX_VectorPred q1 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x01010101u));
    const HVX_VectorPred q2 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x02020202u));

    float th[4];
    int   mi[4];
    for (int b = 0; b < B; b++) {
        for (int k = 0; k < Q4_LM_TOPK; k++) {
            g_sc->lm_top[tid][b][k].id  = -1;
            g_sc->lm_top[tid][b][k].val = -1e30f;
        }
        th[b] = -1e30f;
        mi[b] = 0;
    }

    int row_base = 0;
    for (int m = 0; m < n_mats; m++) {
        const q4_tvq_mat_desc_t *md = &g_cur_tvq.mats[m];
        const int N = (int)Q4_TVQ_DESC_N(md->out_code);
        const int n_strips = N >> 2;
        const size_t strip_bytes = (size_t)n_kb * 96u;
        const uint8_t  *packed = (const uint8_t  *)(uintptr_t)md->packed_va;
        const int8_t   *cb     = (const int8_t   *)(uintptr_t)md->cb_va;
        const uint16_t *s_row  = (const uint16_t *)(uintptr_t)md->s_row_va;
        const float     unit   = md->unit;

        HVX_Vector vL0, vL1;
        tvq_load_cb(cb, Q4_TVQ_CODE_3, &vL0, &vL1);

        const int s_per_t = (n_strips + N_HVX_THREADS - 1) / N_HVX_THREADS;
        const int s0 = tid * s_per_t;
        int s1 = s0 + s_per_t;
        if (s1 > n_strips) s1 = n_strips;

        if (s0 < s1) {
            int pf_h = (s1 - s0 < 4) ? (s1 - s0) : 4;
            hex_l2fetch(packed + (size_t)s0 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, (uint32_t)pf_h);
        }

        for (int sb = s0; sb < s1; sb += 4) {
            int sc = s1 - sb;
            if (sc > 4) sc = 4;
            HVX_Vector red[4][4] __attribute__((aligned(128)));
            for (int si = 0; si < sc; si++) {
                int s = sb + si;
                const uint8_t *sp = packed + (size_t)s * strip_bytes;
                if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                const int is_last_strip = (s == n_strips - 1);
                HVX_Vector acc[4];
                for (int b = 0; b < B; b++) acc[b] = vzero;
                for (int kb = 0; kb < n_kb; kb++) {
                    const uint8_t *p = sp + (size_t)kb * 96u;
                    HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == n_kb - 1, 0))
                                    ? tvq_vld_tail(p, 96) : tvq_vldu(p);
                    HVX_Vector vidx = tvq_unpack_tvq3_fast(v0, m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2);
                    HVX_Vector vw0 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL0, 0), vidx, vL0, 1);
                    HVX_Vector vw1 = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx, vL1, 0), vidx, vL1, 1);
                    for (int b = 0; b < B; b++) {
                        int xi = (b * n_kb + kb) * 2;
                        acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw0, vx_vtcm[xi + 0]);
                        acc[b] = Q6_Vw_vrmpyacc_VwVbVb(acc[b], vw1, vx_vtcm[xi + 1]);
                    }
                }
                for (int b = 0; b < B; b++) red[si][b] = tvq_hsum4_vec(acc[b]);
            }
            for (int si = 0; si < sc; si++) {
                const int r0 = (sb + si) * 4;
                float sr[4] = {
                    tvq_f16_to_f32(s_row[r0 + 0]) * unit,
                    tvq_f16_to_f32(s_row[r0 + 1]) * unit,
                    tvq_f16_to_f32(s_row[r0 + 2]) * unit,
                    tvq_f16_to_f32(s_row[r0 + 3]) * unit
                };
                for (int b = 0; b < B; b++) {
                    int32_t d[4];
                    tvq_hsum4_extract(&red[si][b], d);
                    const float xs = x_scales[b];
                    for (int lr = 0; lr < 4; lr++) {
                        float v = (float)d[lr] * (sr[lr] * xs);
                        if (v > th[b]) {
                            top48_insert(g_sc->lm_top[tid][b], &th[b], &mi[b], row_base + r0 + lr, v);
                        }
                    }
                }
            }
        }
        row_base += N;
    }
}

/* ---------------- Fused TVQ2p5 / TVQ3 Routed MoE Batch (Q4_OP_TVQ_MOE_BATCH) ---------------- */
static void exec_tvq_moe_gu(int tid) {
    const int n_exp = (int)g_cur_tvq_moe.n_exp;
    const int n_kb  = Q4_D >> 6; /* 32 */
    const float *x_scales = (const float *)(g_io_base + g_cur_tvq_moe.x_off);
    const q4_tvq_moe_exp_t *exps = (const q4_tvq_moe_exp_t *)(g_io_base + g_cur_tvq_moe.desc_off);
    const HVX_Vector *vx_vtcm = (const HVX_Vector *)g_sc->xq_l;

    const HVX_Vector vzero  = Q6_V_vzero();
    const HVX_Vector m_lo0f = *(const HVX_Vector *)g_tvq_m_lo0f;
    const HVX_Vector m_hi0f = *(const HVX_Vector *)g_tvq_m_hi0f;
    const HVX_Vector m_o0   = *(const HVX_Vector *)g_tvq_m_o0;
    const HVX_Vector m_o1   = *(const HVX_Vector *)g_tvq_m_o1;
    const HVX_Vector m_o2   = *(const HVX_Vector *)g_tvq_m_o2;
    const HVX_Vector m_o3   = *(const HVX_Vector *)g_tvq_m_o3;
    const HVX_Vector v_q    = *(const HVX_Vector *)g_tvq_q_quarter;
    const HVX_VectorPred q0 = Q6_Q_vcmp_eq_VbVb(v_q, vzero);
    const HVX_VectorPred q1 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x01010101u));
    const HVX_VectorPred q2 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x02020202u));

    const int s0 = tid * 64;
    const int s1 = s0 + 64;

    for (int e = 0; e < n_exp; e++) {
        const int p0 = g_tvq_exp_off[e];
        const int p1 = g_tvq_exp_off[e + 1];
        const int m  = p1 - p0;
        if (m <= 0) continue;

        const q4_tvq_moe_exp_t *ex = &exps[e];
        const uint32_t code = ex->code;
        const int strip_kb  = (code == Q4_TVQ_CODE_3) ? 96 : 80;
        const size_t strip_bytes = (size_t)n_kb * (size_t)strip_kb;
        const uint8_t  *packed = (const uint8_t  *)(uintptr_t)ex->gu_packed_va;
        const int8_t   *cb     = (const int8_t   *)(uintptr_t)ex->gu_cb_va;
        const uint16_t *s_row  = (const uint16_t *)(uintptr_t)ex->gu_s_row_va;
        const float     unit   = ex->gu_unit;

        hex_l2fetch(packed + (size_t)s0 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 4);

        HVX_Vector vL0, vL1;
        tvq_load_cb(cb, code, &vL0, &vL1);

        int tok_idx[4];
        for (int j = 0; j < m; j++) tok_idx[j] = g_tvq_pairs[p0 + j].tok_b;

        if (code == Q4_TVQ_CODE_3) {
            for (int sb = s0; sb < s1; sb += 8) {
                HVX_Vector red[8][4] __attribute__((aligned(128)));
                if (m == 1) {
                    const HVX_Vector *vx0 = vx_vtcm + (size_t)tok_idx[0] * 64u;
                    for (int si = 0; si < 8; si++) {
                        int s = sb + si;
                        const uint8_t *sp = packed + (size_t)s * strip_bytes;
                        if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                        HVX_Vector a0 = vzero;
                        const HVX_Vector *vp = (const HVX_Vector *)sp;
#define TVQ3_GU_STEP_M1(vsrc_, kb_) do { \
    HVX_Vector vidx_ = tvq_unpack_tvq3_fast((vsrc_), m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2); \
    HVX_Vector vw0_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL0, 0), vidx_, vL0, 1); \
    HVX_Vector vw1_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL1, 0), vidx_, vL1, 1); \
    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw0_, vx0[(kb_) * 2 + 0]); \
    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw1_, vx0[(kb_) * 2 + 1]); \
} while (0)
                        for (int kb4 = 0; kb4 < 32; kb4 += 4, vp += 3) {
                            HVX_Vector va = vp[0], vb = vp[1], vc = vp[2];
                            TVQ3_GU_STEP_M1(va, kb4 + 0);
                            TVQ3_GU_STEP_M1(Q6_V_valign_VVR(vb, va, 96), kb4 + 1);
                            TVQ3_GU_STEP_M1(Q6_V_valign_VVR(vc, vb, 64), kb4 + 2);
                            TVQ3_GU_STEP_M1(Q6_V_vror_VR(vc, 32),        kb4 + 3);
                        }
#undef TVQ3_GU_STEP_M1
                        red[si][0] = tvq_hsum4_vec(a0);
                    }
                } else {
                    for (int si = 0; si < 8; si++) {
                        int s = sb + si;
                        const uint8_t *sp = packed + (size_t)s * strip_bytes;
                        if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                        HVX_Vector acc[4];
                        for (int j = 0; j < m; j++) acc[j] = vzero;
                        const HVX_Vector *vp = (const HVX_Vector *)sp;
#define TVQ3_GU_STEP_MN(vsrc_, kb_) do { \
    HVX_Vector vidx_ = tvq_unpack_tvq3_fast((vsrc_), m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2); \
    HVX_Vector vw0_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL0, 0), vidx_, vL0, 1); \
    HVX_Vector vw1_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL1, 0), vidx_, vL1, 1); \
    for (int j = 0; j < m; j++) { \
        int xi = (tok_idx[j] * 32 + (kb_)) * 2; \
        acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw0_, vx_vtcm[xi + 0]); \
        acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw1_, vx_vtcm[xi + 1]); \
    } \
} while (0)
                        for (int kb4 = 0; kb4 < 32; kb4 += 4, vp += 3) {
                            HVX_Vector va = vp[0], vb = vp[1], vc = vp[2];
                            TVQ3_GU_STEP_MN(va, kb4 + 0);
                            TVQ3_GU_STEP_MN(Q6_V_valign_VVR(vb, va, 96), kb4 + 1);
                            TVQ3_GU_STEP_MN(Q6_V_valign_VVR(vc, vb, 64), kb4 + 2);
                            TVQ3_GU_STEP_MN(Q6_V_vror_VR(vc, 32),        kb4 + 3);
                        }
#undef TVQ3_GU_STEP_MN
                        for (int j = 0; j < m; j++) red[si][j] = tvq_hsum4_vec(acc[j]);
                    }
                }
                for (int si = 0; si < 8; si++) {
                    const int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 1]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 2]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 3]) * unit
                    };
                    const int is_up = (r0 >= Q4_MOE_INTER);
                    const int out_r = is_up ? (r0 - Q4_MOE_INTER) : r0;
                    for (int j = 0; j < m; j++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][j], d);
                        float *dst = is_up ? &g_sc->moe_up_b[p0 + j][out_r] : &g_sc->moe_gate_b[p0 + j][out_r];
                        float xs = x_scales[tok_idx[j]];
                        dst[0] = (float)d[0] * (sr[0] * xs);
                        dst[1] = (float)d[1] * (sr[1] * xs);
                        dst[2] = (float)d[2] * (sr[2] * xs);
                        dst[3] = (float)d[3] * (sr[3] * xs);
                    }
                }
            }
        } else {
            const HVX_Vector v10       = Q6_V_vsplat_R(0x10101010u);
            const HVX_Vector v_idx2p5  = *(const HVX_Vector *)g_tvq_idx_2p5;
            const HVX_Vector v_bitmask = *(const HVX_Vector *)g_tvq_bitmask8;
            const HVX_Vector m_n0      = *(const HVX_Vector *)g_tvq_m_n0;
            const HVX_Vector m_n1      = *(const HVX_Vector *)g_tvq_m_n1;
            const HVX_Vector m_n2      = *(const HVX_Vector *)g_tvq_m_n2;
            const HVX_Vector m_n3      = *(const HVX_Vector *)g_tvq_m_n3;

            for (int sb = s0; sb < s1; sb += 8) {
                HVX_Vector red[8][4] __attribute__((aligned(128)));
                for (int si = 0; si < 8; si++) {
                    int s = sb + si;
                    const uint8_t *sp = packed + (size_t)s * strip_bytes;
                    if (s + 4 < s1) hex_l2fetch(sp + 4 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 1);
                    const int is_last_strip = (s == 255);
                    HVX_Vector acc[4];
                    for (int j = 0; j < m; j++) acc[j] = vzero;
                    for (int kb = 0; kb < 32; kb++) {
                        const uint8_t *p = sp + (size_t)kb * 80u;
                        HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == 31, 0))
                                        ? tvq_vld_tail(p, 80) : tvq_vldu(p);
                        HVX_Vector vidx = tvq_unpack_tvq2p5_fast(v0, m_lo0f, m_hi0f, v10, vzero, v_idx2p5, v_bitmask,
                                                                 m_n0, m_n1, m_n2, m_n3, q0, q1, q2);
                        HVX_Vector vw0 = Q6_Vb_vlut32_VbVbI(vidx, vL0, 0);
                        HVX_Vector vw1 = Q6_Vb_vlut32_VbVbI(vidx, vL1, 0);
                        for (int j = 0; j < m; j++) {
                            int xi = (tok_idx[j] * 32 + kb) * 2;
                            acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw0, vx_vtcm[xi + 0]);
                            acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw1, vx_vtcm[xi + 1]);
                        }
                    }
                    for (int j = 0; j < m; j++) red[si][j] = tvq_hsum4_vec(acc[j]);
                }
                for (int si = 0; si < 8; si++) {
                    const int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 1]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 2]) * unit,
                        tvq_f16_to_f32(s_row[r0 + 3]) * unit
                    };
                    const int is_up = (r0 >= Q4_MOE_INTER);
                    const int out_r = is_up ? (r0 - Q4_MOE_INTER) : r0;
                    for (int j = 0; j < m; j++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][j], d);
                        float *dst = is_up ? &g_sc->moe_up_b[p0 + j][out_r] : &g_sc->moe_gate_b[p0 + j][out_r];
                        float xs = x_scales[tok_idx[j]];
                        dst[0] = (float)d[0] * (sr[0] * xs);
                        dst[1] = (float)d[1] * (sr[1] * xs);
                        dst[2] = (float)d[2] * (sr[2] * xs);
                        dst[3] = (float)d[3] * (sr[3] * xs);
                    }
                }
            }
        }
    }
}

/* SwiGLU + Perm + Sign + 2x block-256 FWHT + INT8 + 2D deinterleave -> pre-broadcast HVX vectors in VTCM */
static void exec_tvq_moe_silu_rht(int tid) {
    const uint16_t *dn_perm = g_cur_tvq_moe.dn_perm_va ? (const uint16_t *)(uintptr_t)g_cur_tvq_moe.dn_perm_va : 0;
    const uint32_t *dn_sign = g_cur_tvq_moe.dn_sign_va ? (const uint32_t *)(uintptr_t)g_cur_tvq_moe.dn_sign_va : 0;
    HVX_Vector *vh_vtcm = (HVX_Vector *)g_sc->xq_l;

    for (int pi = tid; pi < g_tvq_n_pairs; pi += N_HVX_THREADS) {
        const float *g = g_sc->moe_gate_b[pi];
        const float *u = g_sc->moe_up_b[pi];
        float h[Q4_MOE_INTER];
        for (int i = 0; i < Q4_MOE_INTER; i++) {
            float gv = g[i];
            h[i] = (gv / (1.0f + fast_expf(-gv))) * u[i];
        }
        float buf[Q4_MOE_INTER];
        if (dn_perm) {
            for (int i = 0; i < Q4_MOE_INTER; i++) buf[i] = h[dn_perm[i]];
        } else {
            for (int i = 0; i < Q4_MOE_INTER; i++) buf[i] = h[i];
        }
        if (dn_sign) {
            for (int i = 0; i < Q4_MOE_INTER; i++) {
                if ((dn_sign[i >> 5] >> (i & 31)) & 1u) buf[i] = -buf[i];
            }
        }
        for (int base = 0; base < Q4_MOE_INTER; base += 256) {
            float *blk = buf + base;
            for (int step_h = 1; step_h < 256; step_h <<= 1) {
                int step = step_h << 1;
                for (int i = 0; i < 256; i += step) {
                    for (int j = 0; j < step_h; j++) {
                        float a = blk[i + j], b = blk[i + j + step_h];
                        blk[i + j]          = a + b;
                        blk[i + j + step_h] = a - b;
                    }
                }
            }
            for (int i = 0; i < 256; i++) blk[i] *= 0.0625f;
        }
        float amax = 1e-8f;
        for (int i = 0; i < Q4_MOE_INTER; i++) {
            float a = buf[i] < 0.0f ? -buf[i] : buf[i];
            if (a > amax) amax = a;
        }
        const float inv_s = 127.0f / amax;
        g_sc->hsc_wb[pi][0] = amax / 127.0f;

        int8_t q[Q4_MOE_INTER];
        for (int i = 0; i < Q4_MOE_INTER; i++) {
            float fv = buf[i] * inv_s;
            int iv = (int)(fv >= 0.0f ? (fv + 0.5f) : (fv - 0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            q[i] = (int8_t)iv;
        }
        for (int kb = 0; kb < 8; kb++) {
            int8_t e32[32] __attribute__((aligned(8)));
            int8_t o32[32] __attribute__((aligned(8)));
            const int8_t *qk = q + kb * 64;
            for (int j = 0; j < 32; j++) {
                e32[j] = qk[2 * j + 0];
                o32[j] = qk[2 * j + 1];
            }
            uint64_t *d0 = (uint64_t *)(&vh_vtcm[(pi * 8 + kb) * 2 + 0]);
            uint64_t *d1 = (uint64_t *)(&vh_vtcm[(pi * 8 + kb) * 2 + 1]);
            const uint64_t *es = (const uint64_t *)e32;
            const uint64_t *os = (const uint64_t *)o32;
            for (int qr = 0; qr < 4; qr++) {
                d0[qr * 4 + 0] = es[0]; d0[qr * 4 + 1] = es[1]; d0[qr * 4 + 2] = es[2]; d0[qr * 4 + 3] = es[3];
                d1[qr * 4 + 0] = os[0]; d1[qr * 4 + 1] = os[1]; d1[qr * 4 + 2] = os[2]; d1[qr * 4 + 3] = os[3];
            }
        }
    }
}

/* Down projection (2048 x 512) + weighted accumulate across all NPU experts into y_all[B][2048] */
static void exec_tvq_moe_down(int tid) {
    const int B     = (int)g_cur_tvq_moe.batch;
    const int n_exp = (int)g_cur_tvq_moe.n_exp;
    const int accum = (int)(g_cur_tvq_moe.flags & 1u);
    const q4_tvq_moe_exp_t *exps = (const q4_tvq_moe_exp_t *)(g_io_base + g_cur_tvq_moe.desc_off);
    const HVX_Vector *vh_vtcm = (const HVX_Vector *)g_sc->xq_l;
    float *y_io = (float *)(g_io_base + g_cur_tvq_moe.y_off);

    const HVX_Vector vzero  = Q6_V_vzero();
    const HVX_Vector m_lo0f = *(const HVX_Vector *)g_tvq_m_lo0f;
    const HVX_Vector m_hi0f = *(const HVX_Vector *)g_tvq_m_hi0f;
    const HVX_Vector m_o0   = *(const HVX_Vector *)g_tvq_m_o0;
    const HVX_Vector m_o1   = *(const HVX_Vector *)g_tvq_m_o1;
    const HVX_Vector m_o2   = *(const HVX_Vector *)g_tvq_m_o2;
    const HVX_Vector m_o3   = *(const HVX_Vector *)g_tvq_m_o3;
    const HVX_Vector v_q    = *(const HVX_Vector *)g_tvq_q_quarter;
    const HVX_VectorPred q0 = Q6_Q_vcmp_eq_VbVb(v_q, vzero);
    const HVX_VectorPred q1 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x01010101u));
    const HVX_VectorPred q2 = Q6_Q_vcmp_eq_VbVb(v_q, Q6_V_vsplat_R(0x02020202u));

    const int s0 = tid * 128;
    const int s1 = s0 + 128;
    const int r_start = s0 * 4;
    const int r_end   = s1 * 4;

    for (int b = 0; b < B; b++) {
        float *dst = &g_sc->y_sub_b[b][r_start];
        if (accum) {
            const float *src = y_io + (size_t)b * Q4_D + r_start;
            for (int r = 0; r < 512; r++) dst[r] = src[r];
        } else {
            for (int r = 0; r < 512; r++) dst[r] = 0.0f;
        }
    }

    for (int e = 0; e < n_exp; e++) {
        const int p0 = g_tvq_exp_off[e];
        const int p1 = g_tvq_exp_off[e + 1];
        const int m  = p1 - p0;
        if (m <= 0) continue;

        const q4_tvq_moe_exp_t *ex = &exps[e];
        const uint32_t code = ex->code;
        const int strip_kb  = (code == Q4_TVQ_CODE_3) ? 96 : 80;
        const size_t strip_bytes = 8u * (size_t)strip_kb;
        const uint8_t  *packed = (const uint8_t  *)(uintptr_t)ex->dn_packed_va;
        const int8_t   *cb     = (const int8_t   *)(uintptr_t)ex->dn_cb_va;
        const uint16_t *s_row  = (const uint16_t *)(uintptr_t)ex->dn_s_row_va;
        const float     unit   = ex->dn_unit;

        hex_l2fetch(packed + (size_t)s0 * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 16);

        HVX_Vector vL0, vL1;
        tvq_load_cb(cb, code, &vL0, &vL1);

        int tok_idx[4];
        float eff_sc[4];
        for (int j = 0; j < m; j++) {
            tok_idx[j] = g_tvq_pairs[p0 + j].tok_b;
            eff_sc[j]  = unit * g_sc->hsc_wb[p0 + j][0] * g_tvq_pairs[p0 + j].weight;
        }

        if (code == Q4_TVQ_CODE_3) {
            for (int sb = s0; sb < s1; sb += 8) {
                if (sb + 16 < s1) hex_l2fetch(packed + (size_t)(sb + 16) * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 8);
                HVX_Vector red[8][4] __attribute__((aligned(128)));
                if (m == 1) {
                    const HVX_Vector *vh0 = vh_vtcm + (size_t)p0 * 16u;
                    for (int si = 0; si < 8; si++) {
                        int s = sb + si;
                        const uint8_t *sp = packed + (size_t)s * strip_bytes;
                        HVX_Vector a0 = vzero;
                        const HVX_Vector *vp = (const HVX_Vector *)sp;
#define TVQ3_DN_STEP_M1(vsrc_, kb_) do { \
    HVX_Vector vidx_ = tvq_unpack_tvq3_fast((vsrc_), m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2); \
    HVX_Vector vw0_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL0, 0), vidx_, vL0, 1); \
    HVX_Vector vw1_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL1, 0), vidx_, vL1, 1); \
    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw0_, vh0[(kb_) * 2 + 0]); \
    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw1_, vh0[(kb_) * 2 + 1]); \
} while (0)
                        for (int kb4 = 0; kb4 < 8; kb4 += 4, vp += 3) {
                            HVX_Vector va = vp[0], vb = vp[1], vc = vp[2];
                            TVQ3_DN_STEP_M1(va, kb4 + 0);
                            TVQ3_DN_STEP_M1(Q6_V_valign_VVR(vb, va, 96), kb4 + 1);
                            TVQ3_DN_STEP_M1(Q6_V_valign_VVR(vc, vb, 64), kb4 + 2);
                            TVQ3_DN_STEP_M1(Q6_V_vror_VR(vc, 32),        kb4 + 3);
                        }
#undef TVQ3_DN_STEP_M1
                        red[si][0] = tvq_hsum4_vec(a0);
                    }
                } else {
                    for (int si = 0; si < 8; si++) {
                        int s = sb + si;
                        const uint8_t *sp = packed + (size_t)s * strip_bytes;
                        HVX_Vector acc[4];
                        for (int j = 0; j < m; j++) acc[j] = vzero;
                        const HVX_Vector *vp = (const HVX_Vector *)sp;
#define TVQ3_DN_STEP_MN(vsrc_, kb_) do { \
    HVX_Vector vidx_ = tvq_unpack_tvq3_fast((vsrc_), m_lo0f, m_hi0f, m_o0, m_o1, m_o2, m_o3, q0, q1, q2); \
    HVX_Vector vw0_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL0, 0), vidx_, vL0, 1); \
    HVX_Vector vw1_  = Q6_Vb_vlut32or_VbVbVbI(Q6_Vb_vlut32_VbVbI(vidx_, vL1, 0), vidx_, vL1, 1); \
    for (int j = 0; j < m; j++) { \
        int hi = ((p0 + j) * 8 + (kb_)) * 2; \
        acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw0_, vh_vtcm[hi + 0]); \
        acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw1_, vh_vtcm[hi + 1]); \
    } \
} while (0)
                        for (int kb4 = 0; kb4 < 8; kb4 += 4, vp += 3) {
                            HVX_Vector va = vp[0], vb = vp[1], vc = vp[2];
                            TVQ3_DN_STEP_MN(va, kb4 + 0);
                            TVQ3_DN_STEP_MN(Q6_V_valign_VVR(vb, va, 96), kb4 + 1);
                            TVQ3_DN_STEP_MN(Q6_V_valign_VVR(vc, vb, 64), kb4 + 2);
                            TVQ3_DN_STEP_MN(Q6_V_vror_VR(vc, 32),        kb4 + 3);
                        }
#undef TVQ3_DN_STEP_MN
                        for (int j = 0; j < m; j++) red[si][j] = tvq_hsum4_vec(acc[j]);
                    }
                }
                for (int si = 0; si < 8; si++) {
                    const int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]),
                        tvq_f16_to_f32(s_row[r0 + 1]),
                        tvq_f16_to_f32(s_row[r0 + 2]),
                        tvq_f16_to_f32(s_row[r0 + 3])
                    };
                    for (int j = 0; j < m; j++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][j], d);
                        float *dst = &g_sc->y_sub_b[tok_idx[j]][r0];
                        float es = eff_sc[j];
                        dst[0] += (float)d[0] * (sr[0] * es);
                        dst[1] += (float)d[1] * (sr[1] * es);
                        dst[2] += (float)d[2] * (sr[2] * es);
                        dst[3] += (float)d[3] * (sr[3] * es);
                    }
                }
            }
        } else {
            const HVX_Vector v10       = Q6_V_vsplat_R(0x10101010u);
            const HVX_Vector v_idx2p5  = *(const HVX_Vector *)g_tvq_idx_2p5;
            const HVX_Vector v_bitmask = *(const HVX_Vector *)g_tvq_bitmask8;
            const HVX_Vector m_n0      = *(const HVX_Vector *)g_tvq_m_n0;
            const HVX_Vector m_n1      = *(const HVX_Vector *)g_tvq_m_n1;
            const HVX_Vector m_n2      = *(const HVX_Vector *)g_tvq_m_n2;
            const HVX_Vector m_n3      = *(const HVX_Vector *)g_tvq_m_n3;

            for (int sb = s0; sb < s1; sb += 8) {
                if (sb + 16 < s1) hex_l2fetch(packed + (size_t)(sb + 16) * strip_bytes, (uint32_t)strip_bytes, (uint32_t)strip_bytes, 8);
                HVX_Vector red[8][4] __attribute__((aligned(128)));
                for (int si = 0; si < 8; si++) {
                    int s = sb + si;
                    const uint8_t *sp = packed + (size_t)s * strip_bytes;
                    const int is_last_strip = (s == 511);
                    HVX_Vector acc[4];
                    for (int j = 0; j < m; j++) acc[j] = vzero;
                    for (int kb = 0; kb < 8; kb++) {
                        const uint8_t *p = sp + (size_t)kb * 80u;
                        HVX_Vector v0 = (__builtin_expect(is_last_strip && kb == 7, 0))
                                        ? tvq_vld_tail(p, 80) : tvq_vldu(p);
                        HVX_Vector vidx = tvq_unpack_tvq2p5_fast(v0, m_lo0f, m_hi0f, v10, vzero, v_idx2p5, v_bitmask,
                                                                 m_n0, m_n1, m_n2, m_n3, q0, q1, q2);
                        HVX_Vector vw0 = Q6_Vb_vlut32_VbVbI(vidx, vL0, 0);
                        HVX_Vector vw1 = Q6_Vb_vlut32_VbVbI(vidx, vL1, 0);
                        for (int j = 0; j < m; j++) {
                            int hi = ((p0 + j) * 8 + kb) * 2;
                            acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw0, vh_vtcm[hi + 0]);
                            acc[j] = Q6_Vw_vrmpyacc_VwVbVb(acc[j], vw1, vh_vtcm[hi + 1]);
                        }
                    }
                    for (int j = 0; j < m; j++) red[si][j] = tvq_hsum4_vec(acc[j]);
                }
                for (int si = 0; si < 8; si++) {
                    const int r0 = (sb + si) * 4;
                    float sr[4] = {
                        tvq_f16_to_f32(s_row[r0 + 0]),
                        tvq_f16_to_f32(s_row[r0 + 1]),
                        tvq_f16_to_f32(s_row[r0 + 2]),
                        tvq_f16_to_f32(s_row[r0 + 3])
                    };
                    for (int j = 0; j < m; j++) {
                        int32_t d[4];
                        tvq_hsum4_extract(&red[si][j], d);
                        float *dst = &g_sc->y_sub_b[tok_idx[j]][r0];
                        float es = eff_sc[j];
                        dst[0] += (float)d[0] * (sr[0] * es);
                        dst[1] += (float)d[1] * (sr[1] * es);
                        dst[2] += (float)d[2] * (sr[2] * es);
                        dst[3] += (float)d[3] * (sr[3] * es);
                    }
                }
            }
        }
    }

    for (int b = 0; b < B; b++) {
        float *dst = y_io + (size_t)b * Q4_D + r_start;
        const float *src = &g_sc->y_sub_b[b][r_start];
        for (int r = 0; r < r_end - r_start; r++) dst[r] = src[r];
    }
}

#endif /* Q4_SKEL_TVQ_H */
