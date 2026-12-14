/* Experimental v75 prefill only. Included by qwen4_skel.c.
 * Multiply W[32,64] by X[64,32] transposed relative to the host view.
 * Every plane is integral and bounded by 64*8*3 = 1536, including partial
 * sums. The original g64 scaling and FP32 reduction stay on HVX. */
enum { HMX_WORKERS = N_HVX_THREADS-1, HMX_SLOTS = 2*HMX_WORKERS };
typedef struct {
    uint16_t w[32][2048];
    uint16_t y[2][32][3][1024];
} hmx_slot_t;

typedef struct {
    hmx_slot_t slot[HMX_SLOTS];
    uint16_t x[2][32][3][2048];
    uint16_t bias[128];
    int32_t correction[2][32][32];
    float scale[2][32][32], sum[2][32][32];
    HVX_Vector terms[HMX_WORKERS][16][32];
    uint16_t digits[256][3];
} hmx_scratch_t;

static hmx_scratch_t *g_hmx;
static uint32_t g_hmx_mode, g_hmx_io_size;
static atomic_uint hmx_ready[HMX_SLOTS], hmx_done[HMX_SLOTS];
static unsigned hmx_bad[HMX_WORKERS];

static int hmx_power(int up) {
    HAP_power_request_t p = {0};
    p.type = HAP_power_set_HMX_v2;
    p.hmx_v2.set_power = 1;
    p.hmx_v2.power_up = p.hmx_v2.set_clock = up;
    p.hmx_v2.min_corner = p.hmx_v2.target_corner = p.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_TUR;
    p.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    return HAP_power_set(&g_pwr_ctx, &p);
}

static void hmx_shutdown(void) {
    if (g_hmx_mode) hmx_power(0);
    g_hmx_mode = 0;
    g_hmx = 0;
}

static void hmx_request(void *attr, uint32_t mode) {
    if ((mode == Q4_HMX_RUN || mode == Q4_HMX_CHECK) && HAP_power_set &&
        compute_resource_attr_set_hmx_param && compute_resource_hmx_lock &&
        compute_resource_hmx_unlock && qurt_sysclock_get_hw_ticks && !hmx_power(1)) {
        g_hmx_mode = mode;
        if (compute_resource_attr_set_hmx_param(attr, 1)) hmx_shutdown();
    }
}

static void hmx_init(uint32_t io_size) {
    if (!g_hmx_mode) return;
    uintptr_t start = ((uintptr_t)(g_sc+1) + 4095u) & ~4095u;
    if (!g_vtcm_rctx || start - (uintptr_t)g_sc + sizeof(*g_hmx) > g_vtcm_sz) {
        hmx_shutdown();
        return;
    }
    g_hmx = (hmx_scratch_t *)start;
    g_hmx_io_size = io_size;
    for (int i = 0; i < 128; i++) g_hmx->bias[i] = (i < 64 && !(i & 1)) ? 0x3c00 : 0;
    static const uint16_t half[7] = {0xc200,0xc000,0xbc00,0,0x3c00,0x4000,0x4200};
    for (int i = -128; i < 128; i++) {
        int q = i;
        for (int p = 0; p < 3; p++) {
            int d = q % 7;
            if (d < -3) d += 7;
            if (d > 3) d -= 7;
            g_hmx->digits[i+128][p] = half[d+3];
            q = (q-d)/7;
        }
    }
}

static void hmx_pack_x(int tid) {
    const int B = g_cur_gemv.batch;
    for (int g = tid; g < 32; g += N_HVX_THREADS) {
        for (int b = 0; b < ((B+31)&~31); b++) {
            int bt = b/32, t = b%32;
            int sum = 0;
            for (int h = 0; h < 2; h++) {
                const int8_t *src = (h ? g_sc->xod_l[b] : g_sc->xev_l[b]) + 32*g;
                for (int j = 0; j < 32; j++) {
                    int x = b < B ? src[j] : 0;
                    int idx = 1024*h + (j/2)*64 + t*2 + (j&1);
                    for (int p = 0; p < 3; p++)
                        g_hmx->x[bt][g][p][idx] = g_hmx->digits[x+128][p];
                    sum += x;
                }
            }
            g_hmx->correction[bt][g][t] = 8*sum;
            g_hmx->scale[bt][g][t] = b < B ? g_sc->xsc_l[b][g] : 0;
            g_hmx->sum[bt][g][t] = b < B ? g_sc->xsx_l[b][g] : 0;
        }
    }
}

static inline void hmx_store_w(uint16_t *dst, HVX_Vector v) {
    HVX_Vector center = Q6_V_vsplat_R(0x00080008);
    HVX_Vector lo = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x000f000f));
    HVX_Vector hi = Q6_Vuh_vlsr_VuhR(v, 4);
    *(HVX_Vector *)dst = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(lo, center));
    *(HVX_Vector *)(dst+1024) = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(hi, center));
}

static void hmx_pack_w(int tile, hmx_slot_t *slot) {
    const HVX_Vector *w = (const HVX_Vector *)(uintptr_t)g_cur_gemv.mats[0].w_va + tile*256;
    for (int r = 0; r < 32; r += 2) {
        if (r+4 < 32) hex_l2fetch(w+(r+4)*8, 1024, 1024, 2);
        for (int j = 0; j < 8; j++) {
            HVX_VectorPair v = Q6_W_vshuff_VVR(w[(r+1)*8+j], w[r*8+j], -1);
            HVX_VectorPair lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
            HVX_VectorPair hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
            hmx_store_w(slot->w[4*j  ]+r*32, Q6_V_lo_W(lo));
            hmx_store_w(slot->w[4*j+1]+r*32, Q6_V_hi_W(lo));
            hmx_store_w(slot->w[4*j+2]+r*32, Q6_V_lo_W(hi));
            hmx_store_w(slot->w[4*j+3]+r*32, Q6_V_hi_W(hi));
        }
    }
}

static inline HVX_Vector hmx_scale(HVX_Vector d, HVX_Vector correction, HVX_Vector scale,
                                    HVX_Vector sum, uint16_t s, uint16_t z) {
    HVX_Vector dot = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(d, correction));
    HVX_Vector gain = Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R((uint32_t)s<<16), scale);
    HVX_Vector bias = Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R((uint32_t)z<<16), sum);
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(dot, gain), bias);
}

static unsigned hmx_consume(int worker, int tile) {
    int idx = tile % HMX_SLOTS;
    while (atomic_load_explicit(&hmx_done[idx], memory_order_acquire) != tile+1u)
        __asm__ volatile("pause(#8)" ::: "memory");
    const hmx_slot_t *slot = &g_hmx->slot[idx];
    const q4_mat_desc_t *m = &g_cur_gemv.mats[0];
    const uint16_t *s = (const uint16_t *)(uintptr_t)m->s_va + tile*1024;
    const uint16_t *z = (const uint16_t *)(uintptr_t)m->b_va + tile*1024;
    HVX_Vector *y = (HVX_Vector *)(g_io_base + m->y_off) + tile;
    HVX_Vector (*a)[32] = g_hmx->terms[worker];
    const int B = g_cur_gemv.batch;
    HVX_Vector errors = Q6_V_vzero();
    hex_l2fetch(s, 2048, 2048, 1);
    hex_l2fetch(z, 2048, 2048, 1);
    for (int bt = 0; bt*32 < B; bt++) {
        for (int g = 0; g < 32; g++) {
            HVX_Vector correction = *(HVX_Vector *)g_hmx->correction[bt][g];
            HVX_Vector scale = *(HVX_Vector *)g_hmx->scale[bt][g];
            HVX_Vector sum = *(HVX_Vector *)g_hmx->sum[bt][g];
            HVX_Vector *dst = a[g&15];
            for (int r = 0; r < 32; r += 2) {
                const HVX_Vector *src = (const HVX_Vector *)slot->y[bt][g]+r/2;
                HVX_VectorPair v = Q6_Ww_vmpy_VhRh(Q6_Vh_vcvt_Vhf(src[0]), 0x00010001);
                v = Q6_Ww_vmpyacc_WwVhRh(v, Q6_Vh_vcvt_Vhf(src[16]), 0x00070007);
                v = Q6_Ww_vmpyacc_WwVhRh(v, Q6_Vh_vcvt_Vhf(src[32]), 0x00310031);
                int k = r*32+g;
                HVX_Vector v0 = hmx_scale(Q6_V_lo_W(v), correction, scale, sum, s[k], z[k]);
                HVX_Vector v1 = hmx_scale(Q6_V_hi_W(v), correction, scale, sum, s[k+32], z[k+32]);
                dst[r] = g < 16 ? v0 : Q6_Vsf_vadd_VsfVsf(dst[r], v0);
                dst[r+1] = g < 16 ? v1 : Q6_Vsf_vadd_VsfVsf(dst[r+1], v1);
            }
        }
        /* Same addition tree as hvx_reduce_sf32, lanes now represent tokens. */
        for (int step = 8; step; step >>= 1)
            for (int g = 0; g < step; g++)
                for (int r = 0; r < 32; r++)
                    a[g][r] = Q6_Vsf_vadd_VsfVsf(a[g][r], a[g+step][r]);
        /* Transpose back to token-major with five perfect shuffles. */
        for (int p = 0; p < 5; p++) {
            HVX_Vector *in = a[p&1], *out = a[(p+1)&1];
            for (int j = 0; j < 16; j++) {
                HVX_VectorPair v = Q6_W_vshuff_VVR(in[j+16], in[j], -4);
                out[2*j] = Q6_V_lo_W(v);
                out[2*j+1] = Q6_V_hi_W(v);
            }
        }
        for (int t = 0; t < 32 && bt*32+t < B; t++) {
            HVX_Vector *dst = y+(bt*32+t)*256;
            if (g_hmx_mode == Q4_HMX_CHECK) {
                HVX_VectorPred eq = Q6_Q_vcmp_eq_VwVw(*dst, a[1][t]);
                errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vmux_QVV(eq, Q6_V_vzero(), Q6_V_vsplat_R(1)));
            } else *dst = a[1][t];
        }
    }
    if (g_hmx_mode != Q4_HMX_CHECK) return 0;
    for (int shift = 64; shift >= 4; shift >>= 1) {
        errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vror_VR(errors, shift));
    }
    return errors[0];
}

/* Thread zero owns the HMX context. Each other thread alternates two
 * private slots, packing the next tile before consuming the previous one. */
static void hmx_pipeline(int tid) {
    if (tid) {
        unsigned bad = 0;
        for (int i = tid-1; i < 256; i += HMX_WORKERS) {
            int idx = i % HMX_SLOTS;
            hmx_pack_w(i, &g_hmx->slot[idx]);
            atomic_store_explicit(&hmx_ready[idx], i+1, memory_order_release);
            if (i >= HMX_WORKERS) bad += hmx_consume(tid-1, i-HMX_WORKERS);
            if (i+HMX_WORKERS >= 256) bad += hmx_consume(tid-1, i);
        }
        hmx_bad[tid-1] = bad;
        return;
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(g_hmx->bias) : "memory");
    for (unsigned i = 0; i < 256; i++) {
        unsigned idx = i % HMX_SLOTS;
        hmx_slot_t *slot = &g_hmx->slot[idx];
        while (atomic_load_explicit(&hmx_ready[idx], memory_order_acquire) != i+1)
            __asm__ volatile("pause(#8)" ::: "memory");
        for (unsigned bt = 0; bt*32 < g_cur_gemv.batch; bt++)
            for (int g = 0; g < 32; g++)
                for (int p = 0; p < 3; p++)
                    __asm__ volatile(
                        "mxclracc.hf\n"
                        "{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }\n"
                        "mxmem(%3,%4):after.hf = acc\n"
                        :: "r"(slot->w[g]), "r"(g_hmx->x[bt][g][p]), "r"(4095),
                           "r"(slot->y[bt][g][p]), "r"(0) : "memory");
        atomic_store_explicit(&hmx_done[idx], i+1, memory_order_release);
    }
}

static int hmx_gemm(q4_npu_resp_t *resp) {
    const q4_mat_desc_t *m = &g_cur_gemv.mats[0];
    if (!g_hmx_mode || g_cur_gemv.in_dim != 2048 || g_cur_gemv.group_size != 64 ||
        g_cur_gemv.n_mats != 1 || m->out_dim != 8192 || !q4_hmx_batch(g_cur_gemv.batch) ||
        ((m->w_va | m->y_off) & 127) || m->y_off > g_hmx_io_size ||
        g_cur_gemv.batch*8192*4 > g_hmx_io_size-m->y_off) return 0;
    if (g_hmx_mode == Q4_HMX_CHECK) dispatch_hvx(JOB_Q4_GEMM_L);
    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) return g_hmx_mode == Q4_HMX_CHECK;
    for (int i = 0; i < HMX_SLOTS; i++) {
        atomic_store_explicit(&hmx_ready[i], 0, memory_order_relaxed);
        atomic_store_explicit(&hmx_done[i], 0, memory_order_relaxed);
    }
    dispatch_hvx(JOB_HMX_PACK);
    dispatch_hvx(JOB_HMX_PIPE);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks()-start)*1000u)/19200u);
    for (int i = 0; i < HMX_WORKERS; i++) resp->status += hmx_bad[i];
    return 1;
}
