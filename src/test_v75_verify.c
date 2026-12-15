/*
 * Comprehensive Hexagon v75 (4xHVX-128B) + Cortex-A78C DOTPROD verification harness for VENTUNO Q.
 * Verifies:
 *   1. Unsigned PD load, Turbo+ power vote, 8 MB VTCM, dspqueue spin-poll latency
 *   2. Core v75 NPU ops vs CPU FP32 reference:
 *      Q8_GEMV, Q4_GEMV, Q4_GEMM (B=3), Q4_GEMM_LARGE (B=16),
 *      Q6_GEMV + Q6_TOP48, MOE_Q4 (8-exp), MOE_Q4_BATCH (B=3),
 *      MOE_Q4_MACRO (B=16), HC_COLLAPSE (B=1) & HC_COLLAPSE_LARGE (B=16)
 *   3. ARMv8.2 DOTPROD (vdotq_s32) Q4/Q6/Q8 exactness & speedup vs scalar FP32
 *   4. Multi-chunk 256 MiB FastRPC HAP_mmap2 IOVA capacity ceiling on VENTUNO Q
 */
#include <arm_neon.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "q4_npu_cmd.h"
#include "q4_tile32.h"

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

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16);
}
static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

static void cpu_q8(const uint8_t *W, const uint16_t *S, const uint16_t *B, int M, int K, int gs, const float *x, float *y) {
    int ng = K / gs;
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint8_t *wr = W + (size_t)r * K;
        const uint16_t *sr = S + (size_t)r * ng, *br = B + (size_t)r * ng;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0, sx = 0;
            for (int i = 0; i < gs; i++) { sw += (float)wr[g*gs + i] * x[g*gs + i]; sx += x[g*gs + i]; }
            acc += sc * sw + bi * sx;
        }
        y[r] = acc;
    }
}

static void cpu_q4(const uint8_t *W, const uint16_t *S, const uint16_t *B, int M, int K, const float *x, float *y) {
    int ng = K / 64;
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint8_t *wr = W + (size_t)r * (K / 2);
        const uint16_t *sr = S + (size_t)r * ng, *br = B + (size_t)r * ng;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0, sx = 0;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = wr[g*32 + i];
                sw += (float)(byte & 0xf) * x[g*64 + 2*i] + (float)(byte >> 4) * x[g*64 + 2*i + 1];
                sx += x[g*64 + 2*i] + x[g*64 + 2*i + 1];
            }
            acc += sc * sw + bi * sx;
        }
        y[r] = acc;
    }
}

static void cpu_q4_exp(const uint8_t *base, int M, int K, const float *x, float *y) {
    cpu_q4(base, (const uint16_t *)(base + 524288u), (const uint16_t *)(base + 524288u + 32768u), M, K, x, y);
}

static void cpu_bf16(const uint16_t *W, int M, int K, const float *x, float *y) {
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint16_t *wr = W + (size_t)r * K;
        for (int k = 0; k < K; k++) acc += bf16_to_f32(wr[k]) * x[k];
        y[r] = acc;
    }
}

static int g_failures = 0;

static void check_rel(const char *name, const float *ref, const float *got, int n, float tol_pct) {
    double max_e = 0, max_r = 0, dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        double a = ref[i], b = got[i];
        double e = fabs(a - b);
        if (!isfinite(a) || !isfinite(b)) {
            max_e = INFINITY;
            continue;
        }
        if (e > max_e) max_e = e;
        if (fabs(a) > max_r) max_r = fabs(a);
        dot += a * b; na += a * a; nb += b * b;
    }
    double rel = (max_r > 1e-6) ? (100.0 * max_e / max_r) : 0.0;
    double cos_s = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    int pass = (isfinite(max_e) && rel <= tol_pct && cos_s > 0.995);
    if (!pass) g_failures++;
    printf("  [%s] %-22s max_err=%.5f max_ref=%.4f rel=%.3f%% cos=%.6f\n",
           pass ? "PASS" : "FAIL", name, max_e, max_r, rel, cos_s);
}

static int (*dq_write_fn)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
static int (*dq_read_fn)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
static int (*dq_read_nb_fn)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);

static q4_npu_resp_t dq_call_bufs(dspqueue_t q, const q4_npu_cmd_t *cmd, struct q4_dq_buffer *txb, uint32_t ntx) {
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (ntx ? Q4_DQ_PKT_BUFFERS : 0u);
    dq_write_fn(q, fl, ntx, ntx ? txb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    if (dq_read_nb_fn) {
        for (int spin = 0; spin < 100000; spin++) {
            rc = dq_read_nb_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
            if (rc == 0) break;
            __asm__ volatile("yield" ::: "memory");
        }
    }
    if (rc != 0) rc = dq_read_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    if (rc != 0) {
        fprintf(stderr, "  [dq_call_bufs] op=%u dq_read rc=0x%x\n", cmd->hdr.op, (unsigned)rc);
        resp.status = -9999;
    }
    return resp;
}

static q4_npu_resp_t dq_call(dspqueue_t q, const q4_npu_cmd_t *cmd, int io_fd, uint32_t x_off, uint32_t x_sz) {
    struct q4_dq_buffer txb = { (uint32_t)io_fd, x_sz, x_off, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    return dq_call_bufs(q, cmd, x_sz ? &txb : NULL, x_sz ? 1 : 0);
}

/* Verify Cortex-A78C ARMv8.2 DOTPROD (vdotq_s32) Q4 & Q8 kernels vs FP32 reference */
static void test_arm_dotprod(void) {
    printf("\n=== ARMv8.2-A DOTPROD (vdotq_s32) Verification on Cortex-A78C ===\n");
    const int M = 256, K = 2048, ng = K / 64;
    uint8_t  *w4 = malloc((size_t)M * (K / 2));
    uint8_t  *w8 = malloc((size_t)M * K);
    uint16_t *s  = malloc((size_t)M * ng * 2);
    uint16_t *b  = malloc((size_t)M * ng * 2);
    float    *x  = malloc((size_t)K * 4);
    float    *ref4 = malloc((size_t)M * 4), *got4 = malloc((size_t)M * 4);
    float    *ref8 = malloc((size_t)M * 4), *got8 = malloc((size_t)M * 4);
    srand(123);
    for (int i = 0; i < M * (K / 2); i++) w4[i] = (uint8_t)(rand() & 0xff);
    for (int i = 0; i < M * K; i++) w8[i] = (uint8_t)(rand() & 0xff);
    for (int i = 0; i < M * ng; i++) { s[i] = f32_to_bf16(0.01f); b[i] = f32_to_bf16(-0.15f); }
    for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.07f) * 0.8f;

    /* Quantize x with exact sq[g] */
    int8_t xq[2048]; float xsc[32], xsx[32]; int32_t xsq[32];
    for (int g = 0; g < ng; g++) {
        float ma = 0, sx = 0;
        for (int i = 0; i < 64; i++) { float v = x[g*64+i]; sx += v; if (fabsf(v) > ma) ma = fabsf(v); }
        xsc[g] = ma / 127.0f; xsx[g] = sx;
        float inv = 127.0f / ma;
        int32_t sq = 0;
        for (int i = 0; i < 64; i++) { int iv = (int)lrintf(x[g*64+i] * inv); xq[g*64+i] = (int8_t)iv; sq += iv; }
        xsq[g] = sq;
    }

    double t0 = now_us();
    for (int it = 0; it < 20; it++) cpu_q4(w4, s, b, M, K, x, ref4);
    double sc4_us = (now_us() - t0) / 20.0;

    t0 = now_us();
    for (int it = 0; it < 20; it++) {
        const uint8x16_t m0f = vdupq_n_u8(0x0f);
        for (int r = 0; r < M; r++) {
            const uint8_t *wr = w4 + (size_t)r * (K / 2);
            const uint16_t *sr = s + r * ng, *br = b + r * ng;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 32;
                const int8_t *qg = xq + g * 64;
                uint8x16_t r0 = vld1q_u8(wg), r1 = vld1q_u8(wg + 16);
                uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0, m0f), vshrq_n_u8(r0, 4));
                uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1, m0f), vshrq_n_u8(r1, 4));
                int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(z0.val[0]), vld1q_s8(qg));
                int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(z0.val[1]), vld1q_s8(qg + 16));
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(z1.val[0]), vld1q_s8(qg + 32));
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(z1.val[1]), vld1q_s8(qg + 48));
                acc += (bf16_to_f32(sr[g]) * xsc[g]) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + bf16_to_f32(br[g]) * xsx[g];
            }
            got4[r] = acc;
        }
    }
    double dp4_us = (now_us() - t0) / 20.0;
    check_rel("ARM SDOT Q4_g64", ref4, got4, M, 1.5f);
    printf("    Q4_g64 1-thread: scalar=%.1f us vs SDOT=%.1f us (%.2fx speedup)\n", sc4_us, dp4_us, sc4_us / dp4_us);

    t0 = now_us();
    for (int it = 0; it < 20; it++) cpu_q8(w8, s, b, M, K, 64, x, ref8);
    double sc8_us = (now_us() - t0) / 20.0;

    t0 = now_us();
    for (int it = 0; it < 20; it++) {
        const uint8x16_t x80 = vdupq_n_u8(0x80);
        for (int r = 0; r < M; r++) {
            const uint8_t *wr = w8 + (size_t)r * K;
            const uint16_t *sr = s + r * ng, *br = b + r * ng;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 64;
                const int8_t *qg = xq + g * 64;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                for (int i = 0; i < 64; i += 32) {
                    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(wg + i), x80)), vld1q_s8(qg + i));
                    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(wg + i + 16), x80)), vld1q_s8(qg + i + 16));
                }
                int32_t dot = vaddvq_s32(vaddq_s32(d0, d1)) + (xsq[g] << 7);
                acc += (bf16_to_f32(sr[g]) * xsc[g]) * (float)dot + bf16_to_f32(br[g]) * xsx[g];
            }
            got8[r] = acc;
        }
    }
    double dp8_us = (now_us() - t0) / 20.0;
    check_rel("ARM SDOT Q8_g64", ref8, got8, M, 1.5f);
    printf("    Q8_g64 1-thread: scalar=%.1f us vs SDOT=%.1f us (%.2fx speedup)\n", sc8_us, dp8_us, sc8_us / dp8_us);

    free(w4); free(w8); free(s); free(b); free(x); free(ref4); free(got4); free(ref8); free(got8);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static int run_la_tile32_ab(const char *fixture_path, dspqueue_t q, uint8_t *io_buf, int io_fd,
                            remote_handle64 h,
                            int (*h_invoke)(remote_handle64, uint32_t, remote_arg *),
                            void *(*rpcmem_alloc)(int, uint32_t, int),
                            void (*rpcmem_free)(void *),
                            int (*rpcmem_to_fd)(void *),
                            int (*fastrpc_mmap)(int, int, void *, int, size_t, int),
                            int (*fastrpc_munmap)(int, int, void *, size_t),
                            uint32_t *in, uint32_t *out) {
    enum {
        LAYERS = 30, MAPS = 3, LAYERS_PER_MAP = 10,
        K = 2048, QKV_ROWS = 8192, Z_ROWS = 4096,
        QKV_BYTES = QKV_ROWS * (K / 2 + K / 16),
        Z_BYTES   = Z_ROWS   * (K / 2 + K / 16),
        LAYER_BYTES = QKV_BYTES + Z_BYTES,
        MAP_BYTES = LAYERS_PER_MAP * LAYER_BYTES,
        TOTAL_BYTES = LAYERS * LAYER_BYTES,
        ROUNDS = 10,
    };
    const size_t map_alloc = (size_t)MAP_BYTES + 4096u; /* guard zero page for row-major BF16 loader */

    FILE *fp = fopen(fixture_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open fixture: %s\n", fixture_path); return 1; }

    uint8_t *rm_bufs[MAPS] = {0}, *t32_bufs[MAPS] = {0};
    int rm_fds[MAPS] = {-1,-1,-1}, t32_fds[MAPS] = {-1,-1,-1};
    uint32_t rm_va[MAPS] = {0}, t32_va[MAPS] = {0};
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };

    double t_pack0 = now_us();
    for (int m = 0; m < MAPS; m++) {
        rm_bufs[m]  = rpcmem_alloc(25, 1, (int)map_alloc);
        t32_bufs[m] = rpcmem_alloc(25, 1, (int)MAP_BYTES);
        if (!rm_bufs[m] || !t32_bufs[m]) { fprintf(stderr, "rpcmem_alloc failed map=%d\n", m); return 1; }
        memset(rm_bufs[m] + MAP_BYTES, 0, 4096u);
        if (fread(rm_bufs[m], 1, MAP_BYTES, fp) != MAP_BYTES) {
            fprintf(stderr, "short read on fixture map=%d\n", m);
            return 1;
        }
        /* Pack all 10 layers in this map into 32-row tile32 layout (exact same byte size!) */
        for (int l = 0; l < LAYERS_PER_MAP; l++) {
            const uint8_t *src_l = rm_bufs[m] + (size_t)l * LAYER_BYTES;
            uint8_t       *dst_l = t32_bufs[m] + (size_t)l * LAYER_BYTES;
            /* QKV: 8192 x 2048 */
            q4_tile32_pack_matrix(src_l,
                                  (const uint16_t *)(src_l + (size_t)QKV_ROWS * (K / 2)),
                                  (const uint16_t *)(src_l + (size_t)QKV_ROWS * (K / 2 + K / 32)),
                                  QKV_ROWS, K, dst_l);
            /* Z: 4096 x 2048 */
            const uint8_t *src_z = src_l + QKV_BYTES;
            uint8_t       *dst_z = dst_l + QKV_BYTES;
            q4_tile32_pack_matrix(src_z,
                                  (const uint16_t *)(src_z + (size_t)Z_ROWS * (K / 2)),
                                  (const uint16_t *)(src_z + (size_t)Z_ROWS * (K / 2 + K / 32)),
                                  Z_ROWS, K, dst_z);
        }
        rm_fds[m] = rpcmem_to_fd(rm_bufs[m]);
        t32_fds[m] = rpcmem_to_fd(t32_bufs[m]);
        if (fastrpc_mmap(CDSP_DOMAIN_ID, rm_fds[m], rm_bufs[m], 0, map_alloc, 3) != 0 ||
            fastrpc_mmap(CDSP_DOMAIN_ID, t32_fds[m], t32_bufs[m], 0, MAP_BYTES, 3) != 0) {
            fprintf(stderr, "fastrpc_mmap failed map=%d\n", m);
            return 1;
        }
        in[0] = (uint32_t)rm_fds[m]; in[1] = (uint32_t)map_alloc;
        if (h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || out[0] != 0 || !out[1]) {
            fprintf(stderr, "HAP_mmap2 rm failed map=%d\n", m); return 1;
        }
        rm_va[m] = out[1];
        in[0] = (uint32_t)t32_fds[m]; in[1] = (uint32_t)MAP_BYTES;
        if (h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || out[0] != 0 || !out[1]) {
            fprintf(stderr, "HAP_mmap2 t32 failed map=%d\n", m); return 1;
        }
        t32_va[m] = out[1];
        struct q4_dq_buffer fl[2] = {
            { (uint32_t)rm_fds[m],  (uint32_t)map_alloc, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
            { (uint32_t)t32_fds[m], (uint32_t)MAP_BYTES, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        };
        q4_npu_cmd_t nop = {0}; nop.hdr.op = Q4_OP_NOP;
        dq_call_bufs(q, &nop, fl, 2);
    }
    fclose(fp);
    printf("[TILE32 AB] Loaded + packed 405 MiB (30 layers) in %.1f ms\n", (now_us() - t_pack0) / 1000.0);

    float *x_all = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    for (int b = 0; b < 8; b++)
        for (int i = 0; i < K; i++)
            x_all[b * K + i] = sinf((float)(b * 131 + i) * 0.073f) * 0.5f;

    const uint32_t batches[] = { 1, 2, 3, 4, 6, 8 };
    const int n_batches = (int)(sizeof(batches) / sizeof(batches[0]));
    float *ref_y = (float *)malloc(8u * (QKV_ROWS + Z_ROWS) * sizeof(float));
    int rc_all = 0;

    printf("\n=== Real 405 MiB Qwen4 LA (QKV+Z, 30L) Tile32 vs Row-Major A/B ===\n");
    for (int bi = 0; bi < n_batches; bi++) {
        uint32_t B = batches[bi];
        const size_t y_floats = (size_t)B * (QKV_ROWS + Z_ROWS);
        /* 1. Accuracy check across all 30 layers: tile32-dma vs row-major HVX */
        double max_rel = 0.0, max_abs = 0.0;
        for (int l = 0; l < LAYERS; l++) {
            uint32_t rva = rm_va[l / LAYERS_PER_MAP] + (uint32_t)(l % LAYERS_PER_MAP) * LAYER_BYTES;
            uint32_t tva = t32_va[l / LAYERS_PER_MAP] + (uint32_t)(l % LAYERS_PER_MAP) * LAYER_BYTES;
            q4_npu_cmd_t cmd = {0};
            cmd.gemv.op = (B == 1) ? Q4_OP_Q4_GEMV : (B <= 4 ? Q4_OP_Q4_GEMM : Q4_OP_Q4_GEMM_LARGE);
            cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 2; cmd.gemv.batch = B;
            cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ rva, rva + QKV_ROWS * (K/2), rva + QKV_ROWS * (K/2 + K/32), QKV_ROWS, Q4_NPU_IO_Y_OFF };
            cmd.gemv.mats[1] = (q4_mat_desc_t){ rva + QKV_BYTES, rva + QKV_BYTES + Z_ROWS * (K/2), rva + QKV_BYTES + Z_ROWS * (K/2 + K/32), Z_ROWS, Q4_NPU_IO_Y_OFF + B * QKV_ROWS * 4u };
            q4_npu_resp_t r0 = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * K * 4u);
            if (r0.status != 0) { fprintf(stderr, "rm check fail B=%u l=%d\n", B, l); rc_all = 1; break; }
            memcpy(ref_y, io_buf + Q4_NPU_IO_Y_OFF, y_floats * sizeof(float));

            memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
            cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 2; cmd.gemv.batch = B;
            cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ tva, 0, 0, QKV_ROWS, Q4_NPU_IO_Y_OFF };
            cmd.gemv.mats[1] = (q4_mat_desc_t){ tva + QKV_BYTES, 0, 0, Z_ROWS, Q4_NPU_IO_Y_OFF + B * QKV_ROWS * 4u };
            q4_npu_resp_t r1 = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * K * 4u);
            if (r1.status != 0 || r1.reserved != 1u) {
                fprintf(stderr, "tile32 check fail B=%u l=%d st=%d res=%u\n", B, l, r1.status, r1.reserved);
                rc_all = 1; break;
            }
            const float *got_y = (const float *)(io_buf + Q4_NPU_IO_Y_OFF);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < y_floats; i++) {
                double d = (double)got_y[i] - (double)ref_y[i];
                if (fabs(d) > max_abs) max_abs = fabs(d);
                num += d * d;
                den += (double)ref_y[i] * (double)ref_y[i];
            }
            double rel = sqrt(num / (den + 1e-18));
            if (rel > max_rel) max_rel = rel;
        }
        printf("[TILE32 check] B=%u layers=30 max_rel_l2=%.7f max_abs=%.7f (%s)\n",
               B, max_rel, max_abs, (max_rel < 1e-4) ? "PASS" : "FAIL");
        if (max_rel >= 1e-4) rc_all = 1;

        /* 2. Interleaved speed benchmark */
        const char *mnames[4] = { "rowmajor-hvx", "rowmajor-dma", "tile32-l2   ", "tile32-dma  " };
        const int n_arms = (B == 1) ? 4 : 3;
        const int arm_ids[4] = { 0, (B == 1) ? 1 : 2, (B == 1) ? 2 : 3, 3 };
        double wall_ms[4][ROUNDS], dsp_ms[4][ROUNDS];

        for (int rd = -1; rd < ROUNDS; rd++) {
            for (int pos = 0; pos < n_arms; pos++) {
                int ai = (rd + 1 + pos) % n_arms;
                int method = arm_ids[ai];
                uint64_t dsp_sum = 0;
                double t0 = now_us();
                for (int l = 0; l < LAYERS; l++) {
                    uint32_t rva = rm_va[l / LAYERS_PER_MAP] + (uint32_t)(l % LAYERS_PER_MAP) * LAYER_BYTES;
                    uint32_t tva = t32_va[l / LAYERS_PER_MAP] + (uint32_t)(l % LAYERS_PER_MAP) * LAYER_BYTES;
                    q4_npu_cmd_t cmd = {0};
                    cmd.gemv.in_dim = K; cmd.gemv.n_mats = 2; cmd.gemv.batch = B;
                    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
                    if (method == 0 || method == 1) {
                        cmd.gemv.op = (method == 1) ? Q4_OP_Q4_GEMV_DMA :
                                      ((B == 1) ? Q4_OP_Q4_GEMV : (B <= 4 ? Q4_OP_Q4_GEMM : Q4_OP_Q4_GEMM_LARGE));
                        cmd.gemv.group_size = 64;
                        cmd.gemv.mats[0] = (q4_mat_desc_t){ rva, rva + QKV_ROWS * (K/2), rva + QKV_ROWS * (K/2 + K/32), QKV_ROWS, Q4_NPU_IO_Y_OFF };
                        cmd.gemv.mats[1] = (q4_mat_desc_t){ rva + QKV_BYTES, rva + QKV_BYTES + Z_ROWS * (K/2), rva + QKV_BYTES + Z_ROWS * (K/2 + K/32), Z_ROWS, Q4_NPU_IO_Y_OFF + B * QKV_ROWS * 4u };
                    } else {
                        cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
                        cmd.gemv.group_size = (method == 2) ? (64u | Q4_T32_F_NO_DMA) : 64u;
                        cmd.gemv.mats[0] = (q4_mat_desc_t){ tva, 0, 0, QKV_ROWS, Q4_NPU_IO_Y_OFF };
                        cmd.gemv.mats[1] = (q4_mat_desc_t){ tva + QKV_BYTES, 0, 0, Z_ROWS, Q4_NPU_IO_Y_OFF + B * QKV_ROWS * 4u };
                    }
                    q4_npu_resp_t resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * K * 4u);
                    if (resp.status != 0 || ((method == 1 || method >= 2) && resp.reserved != 1u)) {
                        fprintf(stderr, "bench fail B=%u m=%d l=%d st=%d res=%u\n", B, method, l, resp.status, resp.reserved);
                        rc_all = 1;
                    }
                    dsp_sum += resp.dsp_us;
                }
                double w = (now_us() - t0) / 1000.0;
                if (rd >= 0) {
                    wall_ms[ai][rd] = w;
                    dsp_ms[ai][rd]  = (double)dsp_sum / 1000.0;
                }
            }
        }
        for (int ai = 0; ai < n_arms; ai++) {
            int method = arm_ids[ai];
            qsort(wall_ms[ai], ROUNDS, sizeof(double), cmp_double);
            qsort(dsp_ms[ai],  ROUNDS, sizeof(double), cmp_double);
            double med_w = 0.5 * (wall_ms[ai][ROUNDS/2 - 1] + wall_ms[ai][ROUNDS/2]);
            double med_d = 0.5 * (dsp_ms[ai][ROUNDS/2 - 1]  + dsp_ms[ai][ROUNDS/2]);
            double bw_w = ((double)TOTAL_BYTES / 1e9) / (med_w * 1e-3);
            double bw_d = ((double)TOTAL_BYTES / 1e9) / (med_d * 1e-3);
            printf("  B=%u  %s : host=%6.3f ms (%5.2f GB/s)  dsp=%6.3f ms (%5.2f GB/s)\n",
                   B, mnames[method], med_w, bw_w, med_d, bw_d);
        }
        fflush(stdout);
    }

    free(ref_y);
    for (int m = 0; m < MAPS; m++) {
        if (rm_fds[m] >= 0)  fastrpc_munmap(CDSP_DOMAIN_ID, rm_fds[m], rm_bufs[m], map_alloc);
        if (t32_fds[m] >= 0) fastrpc_munmap(CDSP_DOMAIN_ID, t32_fds[m], t32_bufs[m], MAP_BYTES);
        if (rm_bufs[m])  rpcmem_free(rm_bufs[m]);
        if (t32_bufs[m]) rpcmem_free(t32_bufs[m]);
    }
    return rc_all;
}

int main(int argc, char **argv) {
    const char *la_tile32_fixture = NULL;
    if (argc >= 3 && strcmp(argv[1], "--la-tile32-ab") == 0) {
        la_tile32_fixture = argv[2];
    }
    if (!la_tile32_fixture) test_arm_dotprod();

    printf("\n=== Hexagon v75 (4xHVX-128B) All-Op Hardware Verification ===\n");
    void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen libcdsprpc failed: %s\n", dlerror()); return 1; }

    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
    void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
    int (*rpcmem_to_fd)(void *) = dlsym(lib, "rpcmem_to_fd");
    int (*fastrpc_mmap)(int, int, void *, int, size_t, int) = dlsym(lib, "fastrpc_mmap");
    int (*fastrpc_munmap)(int, int, void *, size_t) = dlsym(lib, "fastrpc_munmap");
    int (*dq_create)(int, uint32_t, uint32_t, uint32_t, dspqueue_cb_t, dspqueue_cb_t, void *, dspqueue_t *) = dlsym(lib, "dspqueue_create");
    int (*dq_export)(dspqueue_t, uint64_t *) = dlsym(lib, "dspqueue_export");
    int (*dq_close)(dspqueue_t) = dlsym(lib, "dspqueue_close");
    dq_write_fn   = dlsym(lib, "dspqueue_write");
    dq_read_fn    = dlsym(lib, "dspqueue_read");
    dq_read_nb_fn = dlsym(lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) { fprintf(stderr, "unsigned pd failed\n"); return 2; }
    remote_handle64 h = 0;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) { fprintf(stderr, "h_open failed\n"); return 3; }

    rpcmem_init();
    uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    int io_fd = rpcmem_to_fd(io_buf);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) return 4;

    dspqueue_t q = NULL; uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
    dq_export(q, &qid);

    uint32_t *in = rpcmem_alloc(25, 1, 64), *out = rpcmem_alloc(25, 1, 64);
    in[0] = (uint32_t)(qid & 0xffffffffu); in[1] = (uint32_t)(qid >> 32);
    in[2] = (uint32_t)io_fd; in[3] = Q4_NPU_IO_TOTAL;
#ifdef Q4_EXPERIMENTAL_HMX
    in[4] = Q4_HMX_CHECK;
    out[6] = 0;
#else
    in[4] = 0;
#endif
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
    printf("  [INIT] threads=%u vtcm=%.1fMB pwr_rc=0x%x dq_rc=0x%x io_va=0x%08x\n",
           out[0], out[1] / (1024.0 * 1024.0), out[2], out[3], out[4]);
    if (out[0] != 4 || out[1] < 8u * 1024u * 1024u || out[2] != 0 || out[3] != 0) g_failures++;

    if (la_tile32_fixture) {
        int ab_rc = run_la_tile32_ab(la_tile32_fixture, q, io_buf, io_fd, h, h_invoke,
                                     rpcmem_alloc, rpcmem_free, rpcmem_to_fd,
                                     fastrpc_mmap, fastrpc_munmap, in, out);
        if (ab_rc != 0) g_failures++;
        q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
        dq_call(q, &stop, io_fd, 0, 0);
        h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
        dq_close(q);
        fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
        rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
        h_close(h);
        printf("\n=== SUMMARY: failures=%d ===\n", g_failures);
        return g_failures ? 1 : 0;
    }

#ifdef Q4_EXPERIMENTAL_HMX
    if (out[5] != Q4_HMX_CHECK) {
        fprintf(stderr, "HMX verification unavailable (status=%x)\n", out[5]);
        g_failures++;
    }
    if (out[6] != Q4_HMX_QSA_MASK_CAP) {
        fprintf(stderr, "DSP skeleton did not advertise sparse QSA masks\n");
        g_failures++;
    }
#endif
    /* Map 64 MB workspace */
    size_t wsz = 64ULL * 1024 * 1024;
    uint8_t *wbuf = rpcmem_alloc(25, 1, (int)wsz);
    int wfd = rpcmem_to_fd(wbuf);
    fastrpc_mmap(CDSP_DOMAIN_ID, wfd, wbuf, 0, wsz, 3);
    in[0] = (uint32_t)wfd; in[1] = (uint32_t)wsz;
    h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
    uint32_t wva = out[1];

    srand(42);
    for (size_t i = 0; i < wsz; i += 4) *(uint32_t *)(wbuf + i) = (uint32_t)rand();

    float *x_all = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    for (int b = 0; b < 16; b++)
        for (int i = 0; i < 8192 && (b * 2048 + i) < 65536; i++)
            x_all[b * 2048 + i] = sinf((float)(b * 131 + i) * 0.11f) * 0.5f;

    /* 1. Q4_OP_Q4_GEMV + Q4_OP_Q4_GEMM (B=3) + Q4_OP_Q4_GEMM_LARGE (B=16) */
    const int M = 2048, K = 2048;
    size_t off_w = 0, off_s = (size_t)M * (K / 2), off_b = off_s + (size_t)M * 32 * 2;
    uint16_t *sp = (uint16_t *)(wbuf + off_s), *bp = (uint16_t *)(wbuf + off_b);
    for (int i = 0; i < M * 32; i++) { sp[i] = f32_to_bf16(0.015f); bp[i] = f32_to_bf16(-0.12f); }
    struct q4_dq_buffer flw = { (uint32_t)wfd, (uint32_t)wsz, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
    dq_call_bufs(q, &cmd, &flw, 1);

    float *ref = malloc(16 * 2048 * 4);
    for (int b = 0; b < 16; b++) cpu_q4(wbuf + off_w, sp, bp, M, K, x_all + b * K, ref + b * M);

    /* Q4_GEMV (B=1) */
    memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_GEMV; cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 1; cmd.gemv.batch = 1;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ wva + (uint32_t)off_w, wva + (uint32_t)off_s, wva + (uint32_t)off_b, M, Q4_NPU_IO_Y_OFF };
    dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, K * 4);
    check_rel("Q4_OP_Q4_GEMV", ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), M, 1.5f);

    /* Q4_GEMM (B=3) */
    cmd.gemv.op = Q4_OP_Q4_GEMM; cmd.gemv.batch = 3;
    dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 3 * K * 4);
    check_rel("Q4_OP_Q4_GEMM (B=3)", ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 3 * M, 1.5f);

    /* Q4_GEMM_LARGE (B=16) */
    cmd.gemv.op = Q4_OP_Q4_GEMM_LARGE; cmd.gemv.batch = 16;
    double t0 = now_us();
    q4_npu_resp_t resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 16 * K * 4);
    double dt_ms = (now_us() - t0) / 1000.0;
    check_rel("Q4_OP_Q4_GEMM_L (B=16)", ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 16 * M, 1.5f);
    printf("    Q4_GEMM_LARGE 2048x2048 B=16: wall=%.2f ms dsp=%.2f ms (%.1f GMAC/s)\n",
           dt_ms, resp.dsp_us / 1000.0, (16.0 * M * K / 1e9) / (dt_ms / 1000.0));

    /* 1b. Q4_OP_Q4_TILE32_DMA (B=1,2,3,4,5,6,7,8) exactness vs FP32 reference */
    {
        const size_t off_t32 = 48ULL * 1024 * 1024;
        const size_t t32_sz  = q4_tile32_mat_bytes((uint32_t)M, (uint32_t)K);
        q4_tile32_pack_matrix(wbuf + off_w, sp, bp, (uint32_t)M, (uint32_t)K, wbuf + off_t32);
        struct q4_dq_buffer flt = { (uint32_t)wfd, (uint32_t)t32_sz, (uint32_t)off_t32,
                                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
        dq_call_bufs(q, &cmd, &flt, 1);

        const uint32_t bs[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        for (int bi = 0; bi < 8; bi++) {
            uint32_t B = bs[bi];
            memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
            cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 1; cmd.gemv.batch = B;
            cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ wva + (uint32_t)off_t32, 0, 0, M, Q4_NPU_IO_Y_OFF };
            q4_npu_resp_t r = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * K * 4u);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "Q4_OP_Q4_TILE32_DMA (B=%u)", B);
            if (r.status != 0 || r.reserved != 1u) {
                printf("  [FAIL] %s status=%d reserved=%u\n", lbl, r.status, r.reserved);
                g_failures++;
            } else {
                check_rel(lbl, ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), (int)(B * M), 1.5f);
            }
        }

        /* 1c. Q4_OP_PRELOAD_VTCM + Q4_OP_Q4_TILE32_DMA (B=1, B=3) */
        const uint32_t pbs[2] = { 1u, 3u };
        for (int bi = 0; bi < 2; bi++) {
            uint32_t B = pbs[bi];
            memset(&cmd, 0, sizeof(cmd));
            cmd.preload.op     = Q4_OP_PRELOAD_VTCM;
            cmd.preload.src_va = wva + (uint32_t)off_t32;
            cmd.preload.bytes  = (uint32_t)t32_sz;
            q4_npu_resp_t rp = dq_call(q, &cmd, io_fd, 0, 0);
            memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
            cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 1; cmd.gemv.batch = B;
            cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ wva + (uint32_t)off_t32, 0, 0, M, Q4_NPU_IO_Y_OFF };
            q4_npu_resp_t r = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * K * 4u);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "Q4_OP_PRELOAD_VTCM+T32 (B=%u)", B);
            if (rp.status != 0 || r.status != 0 || r.reserved != 2u) {
                printf("  [FAIL] %s pre_st=%d st=%d reserved=%u (expected 2)\n", lbl, rp.status, r.status, r.reserved);
                g_failures++;
            } else {
                printf("    %s: preload=%u us gemm=%u us\n", lbl, rp.dsp_us, r.dsp_us);
                check_rel(lbl, ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), (int)(B * M), 1.5f);
            }
        }

        /* 1d. Q4_OP_HC_TILE32_DMA (B=1, B=3) vs FP32 reference */
        {
            const uint32_t dw_off = 32u * 1024u * 1024u;
            const uint32_t ds_off = dw_off + 256u * 4096u;
            const uint32_t db_off = ds_off + 256u * 128u * 2u;
            const uint32_t uw_off = (db_off + 256u * 128u * 2u + 127u) & ~127u;
            const uint32_t us_off = uw_off + 8192u * 128u;
            const uint32_t ub_off = us_off + 8192u * 4u * 2u;
            const uint32_t iw_off = (ub_off + 8192u * 4u * 2u + 127u) & ~127u;
            const uint32_t is_off = iw_off + 4u * 8192u;
            const uint32_t ib_off = is_off + 4u * 128u * 2u;
            const uint32_t dt_off = 48u * 1024u * 1024u;
            const uint32_t ut_off = dt_off + (uint32_t)q4_tile32_mat_bytes(256u, 8192u);
            uint16_t *ds_p = (uint16_t *)(wbuf + ds_off), *db_p = (uint16_t *)(wbuf + db_off);
            uint16_t *us_p = (uint16_t *)(wbuf + us_off), *ub_p = (uint16_t *)(wbuf + ub_off);
            uint16_t *is_p = (uint16_t *)(wbuf + is_off), *ib_p = (uint16_t *)(wbuf + ib_off);
            for (uint32_t i = 0; i < 256u * 128u; i++) {
                ds_p[i] = f32_to_bf16(0.0012f * (float)(1 + (int)(i % 17u)));
                db_p[i] = f32_to_bf16(-0.002f * (float)((int)(i % 19u) - 9));
            }
            for (uint32_t i = 0; i < 8192u * 4u; i++) {
                us_p[i] = f32_to_bf16(0.0025f * (float)(1 + (int)(i % 13u)));
                ub_p[i] = f32_to_bf16(-0.004f * (float)((int)(i % 23u) - 11));
            }
            for (uint32_t i = 0; i < 4u * 128u; i++) {
                is_p[i] = f32_to_bf16(0.00015f * (float)(1 + (int)(i % 11u)));
                ib_p[i] = f32_to_bf16(-0.015f * (float)(1 + (int)(i % 5u)));
            }
            q4_tile32_pack_matrix(wbuf + dw_off, ds_p, db_p, 256u, 8192u, wbuf + dt_off);
            q4_tile32_pack_matrix(wbuf + uw_off, us_p, ub_p, 8192u, 256u, wbuf + ut_off);
            struct q4_dq_buffer flhc = { (uint32_t)wfd, (uint32_t)(wsz - dw_off), dw_off,
                                         Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
            dq_call_bufs(q, &cmd, &flhc, 1);

            float *hc_ref = (float *)malloc(3u * 2048u * sizeof(float));
            float hc_inj_ref[3 * 4];
            float *hn_in = (float *)malloc(3u * 8192u * sizeof(float));
            for (int b = 0; b < 3; b++) {
                for (int k = 0; k < 8192; k++) hn_in[b * 8192 + k] = 0.35f * sinf(0.009f * (float)(b * 1009 + k));
                float z_tmp[256], mv_tmp[8192], ri[4];
                cpu_q4(wbuf + dw_off, ds_p, db_p, 256, 8192, hn_in + b * 8192, z_tmp);
                for (int i = 0; i < 256; i++) z_tmp[i] = silu_f(0.25f * z_tmp[i]);
                cpu_q4(wbuf + uw_off, us_p, ub_p, 8192, 256, z_tmp, mv_tmp);
                for (int d = 0; d < 2048; d++) {
                    float acc = 0.0f;
                    for (int s = 0; s < 4; s++) acc += sigmoid_f(mv_tmp[s * 2048 + d]) * hn_in[b * 8192 + s * 2048 + d];
                    hc_ref[b * 2048 + d] = 0.25f * acc;
                }
                cpu_q8(wbuf + iw_off, is_p, ib_p, 4, 8192, 64, hn_in + b * 8192, ri);
                for (int s = 0; s < 4; s++) hc_inj_ref[b * 4 + s] = 2.0f * sigmoid_f(0.25f * ri[s]);
            }
            for (int bi = 0; bi < 2; bi++) {
                uint32_t B = pbs[bi];
                memcpy(io_buf + Q4_NPU_IO_X_OFF, hn_in, (size_t)B * 8192u * sizeof(float));
                memset(&cmd, 0, sizeof(cmd));
                cmd.hc.op        = Q4_OP_HC_TILE32_DMA;
                cmd.hc.batch     = B;
                cmd.hc.down_w_va = wva + dt_off;
                cmd.hc.up_w_va   = wva + ut_off;
                cmd.hc.inj_w_va  = wva + iw_off; cmd.hc.inj_s_va = wva + is_off; cmd.hc.inj_b_va = wva + ib_off;
                cmd.hc.x_off     = Q4_NPU_IO_X_OFF;
                cmd.hc.y_off     = Q4_NPU_IO_Y_OFF;
                q4_npu_resp_t r = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * 8192u * 4u);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "Q4_OP_HC_TILE32_DMA x_in (B=%u)", B);
                if (r.status != 0) {
                    printf("  [FAIL] %s status=%d\n", lbl, r.status);
                    g_failures++;
                } else {
                    printf("    Q4_OP_HC_TILE32_DMA (B=%u): dsp=%u us\n", B, r.dsp_us);
                    check_rel(lbl, hc_ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), (int)(B * 2048u), 1.5f);
                    snprintf(lbl, sizeof(lbl), "Q4_OP_HC_TILE32_DMA inj  (B=%u)", B);
                    check_rel(lbl, hc_inj_ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF + B * 2048u * 4u), (int)(B * 4u), 1.0f);
                }
            }
            free(hc_ref); free(hn_in);
            /* Restore x_all for subsequent tests */
            for (int b = 0; b < 16; b++)
                for (int i = 0; i < 8192 && (b * 2048 + i) < 65536; i++)
                    x_all[b * 2048 + i] = sinf((float)(b * 131 + i) * 0.11f) * 0.5f;
        }

        /* 1e. Q4_OP_Q6_TILE32_DMA (Step 2B): Exact 6-bit 32-row lane-parallel VTCM DMA + Top-K */
        {
            const uint32_t V_TOT  = 16384u;
            const uint32_t V_HALF = 8192u;
            const uint32_t mat_sz = (uint32_t)q6_tile32_mat_bytes(V_HALF, 2048u); /* 13,631,488 B */
            const uint32_t w0_off = 32u * 1024u * 1024u;
            const uint32_t w1_off = (w0_off + mat_sz + 127u) & ~127u;
            const uint32_t end_off = (w1_off + mat_sz + 127u) & ~127u; /* ~58 MB < 64 MB */

            float *x_q6t   = (float *)malloc(4u * 2048u * sizeof(float));
            float *ref_lgt = (float *)malloc(4u * (size_t)V_TOT * sizeof(float));
            for (int b = 0; b < 4; b++) {
                double ss = 0.0;
                for (int k = 0; k < 2048; k++) {
                    float v = sinf(0.037f * (float)(b * 521 + k)) + 0.4f * cosf(0.113f * (float)(k * 3 + b * 17));
                    x_q6t[b * 2048 + k] = v;
                    ss += (double)v * (double)v;
                }
                float sc = 45.0f / (float)sqrt(ss);
                for (int k = 0; k < 2048; k++) x_q6t[b * 2048 + k] *= sc;
            }

            uint32_t rng = 0x12345678u;
            uint32_t w_row[384];
            uint16_t s_row[32], b_row[32];
            for (uint32_t r = 0; r < V_TOT; r++) {
                int half = (r >= V_HALF) ? 1 : 0;
                uint32_t lr = half ? (r - V_HALF) : r;
                uint8_t *td = (half ? (wbuf + w1_off) : (wbuf + w0_off)) + (size_t)(lr >> 5) * 32u * Q6_T32_GRP_BYTES;

                int spike_b = -1;
                float spike_amp = 0.0f;
                if (r < 256u) {
                    spike_b = (int)(r & 3u);
                    spike_amp = 0.008f + 0.00025f * (float)(r >> 2); /* frequent shortlist prefix! */
                } else if (r >= V_TOT - 64u) {
                    spike_b = (int)(r & 3u);
                    spike_amp = 0.018f + 0.0006f * (float)((r - (V_TOT - 64u)) >> 2); /* strong tail rows */
                }

                double dot[4] = { 0.0, 0.0, 0.0, 0.0 };
                for (int g = 0; g < 32; g++) {
                    float w_tgt[64], wmin = 1e30f, wmax = -1e30f;
                    for (int k = 0; k < 64; k++) {
                        rng = rng * 1664525u + 1013904223u;
                        float rnd = ((float)((int32_t)(rng >> 8) - 8388608) / 8388608.0f) * 0.038f;
                        float wv = rnd + (spike_b >= 0 ? spike_amp * x_q6t[spike_b * 2048 + g * 64 + k] : 0.0f);
                        w_tgt[k] = wv;
                        if (wv < wmin) wmin = wv;
                        if (wv > wmax) wmax = wv;
                    }
                    float s6_f = (wmax - wmin) / 63.0f;
                    if (s6_f < 1e-6f) s6_f = 1e-6f;
                    s_row[g] = f32_to_bf16(s6_f);
                    b_row[g] = f32_to_bf16(wmin);
                    float s6 = bf16_to_f32(s_row[g]), b6 = bf16_to_f32(b_row[g]);
                    uint8_t q6[64];
                    for (int k = 0; k < 64; k++) {
                        int qv = (int)lroundf((w_tgt[k] - b6) / s6);
                        if (qv < 0) qv = 0;
                        if (qv > 63) qv = 63;
                        q6[k] = (uint8_t)qv;
                        float w_ex = (float)qv * s6 + b6;
                        for (int b = 0; b < 4; b++) dot[b] += (double)w_ex * (double)x_q6t[b * 2048 + g * 64 + k];
                    }
                    uint32_t *wg = w_row + (size_t)g * 12u;
                    for (int k = 0; k < 4; k++) {
                        const uint8_t *q = q6 + k * 16;
                        wg[3 * k + 0] = (uint32_t)q[0] | ((uint32_t)q[1] << 6) | ((uint32_t)q[2] << 12) |
                                        ((uint32_t)q[3] << 18) | ((uint32_t)q[4] << 24) | ((uint32_t)(q[5] & 3u) << 30);
                        wg[3 * k + 1] = (uint32_t)(q[5] >> 2) | ((uint32_t)q[6] << 4) | ((uint32_t)q[7] << 10) |
                                        ((uint32_t)q[8] << 16) | ((uint32_t)q[9] << 22) | ((uint32_t)(q[10] & 15u) << 28);
                        wg[3 * k + 2] = (uint32_t)(q[10] >> 4) | ((uint32_t)q[11] << 2) | ((uint32_t)q[12] << 8) |
                                        ((uint32_t)q[13] << 14) | ((uint32_t)q[14] << 20) | ((uint32_t)q[15] << 26);
                    }
                }
                q6_tile32_pack_row(w_row, s_row, b_row, 2048u, lr & 31u, td);
                for (int b = 0; b < 4; b++) ref_lgt[(size_t)b * V_TOT + r] = (float)dot[b];
            }

            struct q4_dq_buffer flq6 = { (uint32_t)wfd, end_off - w0_off, w0_off,
                                         Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
            dq_call_bufs(q, &cmd, &flq6, 1);

            int32_t ref_top_id[4][48];
            float   ref_top_val[4][48];
            for (int b = 0; b < 4; b++) {
                for (int k = 0; k < 48; k++) { ref_top_id[b][k] = -1; ref_top_val[b][k] = -1e30f; }
                const float *rl = ref_lgt + (size_t)b * V_TOT;
                for (uint32_t r = 0; r < V_TOT; r++) {
                    float v = rl[r];
                    if (v > ref_top_val[b][47]) {
                        int pos = 47;
                        while (pos > 0 && v > ref_top_val[b][pos - 1]) {
                            ref_top_val[b][pos] = ref_top_val[b][pos - 1];
                            ref_top_id[b][pos]  = ref_top_id[b][pos - 1];
                            pos--;
                        }
                        ref_top_val[b][pos] = v;
                        ref_top_id[b][pos]  = (int32_t)r;
                    }
                }
            }

            const uint32_t test_ks[2] = { 2u, 48u };
            for (int ki = 0; ki < 2; ki++) {
                uint32_t Ktop = test_ks[ki];
                for (uint32_t B = 1u; B <= 4u; B++) {
                    memcpy(io_buf + Q4_NPU_IO_X_OFF, x_q6t, (size_t)B * 2048u * sizeof(float));
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
                    cmd.gemv.in_dim     = 2048u;
                    cmd.gemv.group_size = 64u | (Ktop << 8);
                    cmd.gemv.batch      = B;
                    cmd.gemv.n_mats     = 2u;
                    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
                    cmd.gemv.mats[0]    = (q4_mat_desc_t){ wva + w0_off, 0u,     0u, V_HALF, Q4_NPU_IO_Y_OFF };
                    cmd.gemv.mats[1]    = (q4_mat_desc_t){ wva + w1_off, V_HALF, 0u, V_HALF, Q4_NPU_IO_Y_OFF };
                    q4_npu_resp_t r = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * 2048u * 4u);
                    const q4_top_ent_t *got = (const q4_top_ent_t *)(io_buf + Q4_NPU_IO_Y_OFF);
                    int bad = (r.status != 0 || r.reserved != 1u);
                    float max_err = 0.0f, max_ref = 1e-6f;
                    for (uint32_t b = 0; b < B && !bad; b++) {
                        const q4_top_ent_t *gb = got + (size_t)b * Q4_LM_TOPK;
                        if (gb[0].id != ref_top_id[b][0]) {
                            printf("  [FAIL] Q6_T32 K=%u B=%u b=%u top1 got=(%d,%.4f) ref=(%d,%.4f)\n",
                                   Ktop, B, b, gb[0].id, gb[0].val, ref_top_id[b][0], ref_top_val[b][0]);
                            bad = 1;
                        }
                        for (uint32_t k = 0; k < Ktop; k++) {
                            int32_t gid = gb[k].id;
                            if (gid < 0 || (uint32_t)gid >= V_TOT) { bad = 1; break; }
                            float rv = ref_lgt[(size_t)b * V_TOT + (uint32_t)gid];
                            float e = fabsf(gb[k].val - rv);
                            if (e > max_err) max_err = e;
                            if (fabsf(rv) > max_ref) max_ref = fabsf(rv);
                        }
                    }
                    double rel = 100.0 * (double)max_err / (double)max_ref;
                    double gb_s = (r.dsp_us > 0) ? ((double)(2u * mat_sz) / 1e9) / ((double)r.dsp_us * 1e-6) : 0.0;
                    if (bad || rel > 1.0) {
                        printf("  [FAIL] Q4_OP_Q6_TILE32_DMA K=%2u B=%u status=%d dsp=%u us rel=%.3f%%\n",
                               Ktop, B, r.status, r.dsp_us, rel);
                        g_failures++;
                    } else {
                        printf("  [PASS] Q4_OP_Q6_TILE32_DMA K=%2u B=%u: dsp=%4u us (%.1f GB/s) top1=EXACT max_err=%.4f rel=%.3f%%\n",
                               Ktop, B, r.dsp_us, gb_s, max_err, rel);
                    }
                }
            }
            free(x_q6t); free(ref_lgt);
            for (int b = 0; b < 16; b++)
                for (int i = 0; i < 8192 && (b * 2048 + i) < 65536; i++)
                    x_all[b * 2048 + i] = sinf((float)(b * 131 + i) * 0.11f) * 0.5f;
        }
    }

    /* 2. MOE_Q4_BATCH (B=3, 12 unique experts -> tests y_acc[4][512] fix!) */
    const size_t ESTRIDE = 1769472;
    for (int e = 0; e < 12; e++) {
        uint8_t *eb = wbuf + (size_t)e * ESTRIDE;
        for (int p = 0; p < 3; p++) {
            uint16_t *es = (uint16_t *)(eb + p * 589824u + 524288u);
            uint16_t *eb_ = (uint16_t *)(eb + p * 589824u + 524288u + 32768u);
            for (int i = 0; i < 16384; i++) { es[i] = f32_to_bf16(0.02f); eb_[i] = f32_to_bf16(-0.15f); }
        }
    }
    memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
    dq_call_bufs(q, &cmd, &flw, 1);

    /* The next macro test reuses all 16 inputs. Descriptors inside
     * those floats could turn a DSP address into a NaN activation. */
    uint32_t desc_off = Q4_NPU_IO_X_OFF + 16u * K * sizeof(float);
    q4_moe_batch_exp_t *descs = (q4_moe_batch_exp_t *)(io_buf + desc_off);
    memset(ref, 0, 3 * 2048 * 4);
    for (int e = 0; e < 12; e++) {
        uint32_t mask = (e < 4) ? 0x7u : ((e < 8) ? 0x3u : 0x5u);
        descs[e].exp_va = wva + (uint32_t)(e * ESTRIDE);
        descs[e].tok_mask = mask;
        for (int b = 0; b < 3; b++) {
            descs[e].w[b] = (mask & (1u << b)) ? 0.1f : 0.0f;
            if (mask & (1u << b)) {
                const uint8_t *eb = wbuf + (size_t)e * ESTRIDE;
                float g[512], u[512], hb[512], d[2048];
                cpu_q4_exp(eb, 512, 2048, x_all + b * 2048, g);
                cpu_q4_exp(eb + 589824u, 512, 2048, x_all + b * 2048, u);
                for (int i = 0; i < 512; i++) hb[i] = silu_f(g[i]) * u[i];
                cpu_q4_exp(eb + 2 * 589824u, 2048, 512, hb, d);
                for (int i = 0; i < 2048; i++) ref[b * 2048 + i] += 0.1f * d[i];
            }
        }
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.moe_b.op = Q4_OP_MOE_Q4_BATCH; cmd.moe_b.batch = 3; cmd.moe_b.n_exp = 12;
    cmd.moe_b.x_off = Q4_NPU_IO_X_OFF; cmd.moe_b.desc_off = desc_off; cmd.moe_b.y_off = Q4_NPU_IO_Y_OFF;
    t0 = now_us();
    resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, desc_off + 12 * sizeof(q4_moe_batch_exp_t));
    dt_ms = (now_us() - t0) / 1000.0;
    check_rel("Q4_OP_MOE_Q4_BATCH B=3", ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 3 * 2048, 2.5f);
    printf("    MOE_Q4_BATCH 12-exp B=3: wall=%.2f ms dsp=%.2f ms\n", dt_ms, resp.dsp_us / 1000.0);

    /* 3. MOE_Q4_MACRO (B=16 single expert VTCM fused SwiGLU!) */
    for (int b = 0; b < 16; b++) {
        const uint8_t *eb = wbuf;
        float g[512], u[512], hb[512];
        cpu_q4_exp(eb, 512, 2048, x_all + b * 2048, g);
        cpu_q4_exp(eb + 589824u, 512, 2048, x_all + b * 2048, u);
        for (int i = 0; i < 512; i++) hb[i] = silu_f(g[i]) * u[i];
        cpu_q4_exp(eb + 2 * 589824u, 2048, 512, hb, ref + b * 2048);
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.moe_macro.op = Q4_OP_MOE_Q4_MACRO; cmd.moe_macro.exp_va = wva;
    cmd.moe_macro.batch = 16; cmd.moe_macro.x_off = Q4_NPU_IO_X_OFF; cmd.moe_macro.y_off = Q4_NPU_IO_Y_OFF;
    t0 = now_us();
    resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 16 * 2048 * 4);
    dt_ms = (now_us() - t0) / 1000.0;
    check_rel("Q4_OP_MOE_Q4_MACRO B=16", ref, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 16 * 2048, 2.5f);
    printf("    MOE_Q4_MACRO 1-exp B=16: wall=%.2f ms dsp=%.2f ms\n", dt_ms, resp.dsp_us / 1000.0);

#ifdef Q4_EXPERIMENTAL_HMX
    /* Exercise all supported batches, one-token tails and the HVX-only boundary.
     * Vary scale and bias across rows and groups to catch layout errors. */
    {
        enum { rows = 8192, cols = 2048, groups = cols/64, scales = rows*cols/2,
               biases = scales+rows*groups*2, yoff = 64*cols*4 };
        uint16_t *s = (uint16_t *)(wbuf + scales), *z = (uint16_t *)(wbuf + biases);
        for (int i = 0; i < rows*groups; i++) {
            s[i] = f32_to_bf16(0.001f * (1+i%23));
            z[i] = f32_to_bf16(-0.005f * (i%31));
        }
        for (int i = 0; i < 64*cols; i++)
            x_all[i] = i < cols ? 0.f : i < 2*cols ? -1.f : sinf(0.017f*i);
        memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_NOP;
        dq_call_bufs(q, &cmd, &flw, 1);
        cmd.gemv.op = Q4_OP_Q4_GEMM_LARGE;
        cmd.gemv.in_dim = cols;
        cmd.gemv.group_size = 64;
        cmd.gemv.n_mats = 1;
        cmd.gemv.mats[0] = (q4_mat_desc_t){wva, wva+scales, wva+biases, rows, yoff};
        const int fast_only = (getenv("Q4_FAST_TEST") != NULL);
        for (int b = 19; b <= 64; b++) {
            if (fast_only && b != 19 && b != 32 && b != 64) continue;
            cmd.gemv.batch = b;
            resp = dq_call(q, &cmd, io_fd, 0, b*cols*4);
            printf("  [HMX 2048x8192] B=%d dsp_us=%u hmx_us=%u mismatches=%d\n",
                   b, resp.dsp_us, resp.reserved, resp.status);
            if (!resp.dsp_us || resp.status || (resp.reserved != 0) != (b >= 20))
                g_failures++;
        }
        /* Generalized shapes: 2048->4096 (la_z), 4096->2048 (la_out/fa_o), and MOE_Q4_MACRO (gu + down) */
        const uint32_t g_shapes[][2] = { {2048, 4096}, {4096, 2048} };
        for (int si = 0; si < 2; si++) {
            uint32_t K = g_shapes[si][0], M = g_shapes[si][1];
            uint32_t ng = K / 64, sc_off = M * K / 2, bi_off = sc_off + M * ng * 2, yo = 64 * K * 4;
            uint16_t *sg = (uint16_t *)(wbuf + sc_off), *zg = (uint16_t *)(wbuf + bi_off);
            for (uint32_t i = 0; i < M * ng; i++) {
                sg[i] = f32_to_bf16(0.001f * (1 + i % 19));
                zg[i] = f32_to_bf16(-0.004f * (i % 29));
            }
            for (uint32_t i = 0; i < 64 * K; i++)
                x_all[i] = i < K ? 0.f : sinf(0.013f * i);
            memset(&cmd, 0, sizeof(cmd));
            cmd.hdr.op = Q4_OP_NOP;
            dq_call_bufs(q, &cmd, &flw, 1);
            cmd.gemv.op = Q4_OP_Q4_GEMM_LARGE;
            cmd.gemv.in_dim = K; cmd.gemv.group_size = 64; cmd.gemv.n_mats = 1;
            cmd.gemv.mats[0] = (q4_mat_desc_t){wva, wva + sc_off, wva + bi_off, M, yo};
            const int bs[] = {32, 48, 64};
            for (int bi = 0; bi < 3; bi++) {
                cmd.gemv.batch = bs[bi];
                resp = dq_call(q, &cmd, io_fd, 0, (uint32_t)bs[bi] * K * 4);
                printf("  [HMX %ux%u] B=%d dsp_us=%u hmx_us=%u mismatches=%d\n",
                       K, M, bs[bi], resp.dsp_us, resp.reserved, resp.status);
                if (!resp.dsp_us || resp.status || resp.reserved == 0) g_failures++;
            }
        }
        /* Q4_OP_MOE_Q4_MACRO HMX bit-exact check (2048->512 x 2 + silu + 512->2048) */
        for (int p = 0; p < 3; p++) {
            uint16_t *sm = (uint16_t *)(wbuf + (size_t)p * 589824u + 524288u);
            uint16_t *zm = (uint16_t *)(wbuf + (size_t)p * 589824u + 524288u + 32768u);
            for (int i = 0; i < 16384; i++) {
                sm[i] = f32_to_bf16(0.0015f * (1 + (i + p * 7) % 17));
                zm[i] = f32_to_bf16(-0.003f * ((i + p * 5) % 23));
            }
        }
        memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_NOP;
        dq_call_bufs(q, &cmd, &flw, 1);
        for (int bi = 0; bi < 3; bi++) {
            const int bs[] = {32, 48, 64};
            int b = bs[bi];
            for (int i = 0; i < b * 2048; i++) x_all[i] = sinf(0.011f * i);
            memset(&cmd, 0, sizeof(cmd));
            cmd.moe_macro.op = Q4_OP_MOE_Q4_MACRO;
            cmd.moe_macro.exp_va = wva;
            cmd.moe_macro.batch = (uint32_t)b;
            cmd.moe_macro.x_off = 0u;
            cmd.moe_macro.y_off = 64u * 2048u * 4u;
            resp = dq_call(q, &cmd, io_fd, 0, (uint32_t)b * 2048u * 4u);
            printf("  [HMX MOE_MACRO] B=%d dsp_us=%u hmx_us=%u mismatches=%d\n",
                   b, resp.dsp_us, resp.reserved, resp.status);
            if (!resp.dsp_us || resp.status || resp.reserved == 0) g_failures++;
        }
        /* Q4_OP_HC_COLLAPSE_LARGE HMX bit-exact check (8192->256 + silu + fused 256->8192 collapse) */
        {
            const uint32_t dw_off = 0u, ds_off = 256u * 4096u, db_off = ds_off + 256u * 128u * 2u;
            const uint32_t uw_off = (db_off + 256u * 128u * 2u + 127u) & ~127u;
            const uint32_t us_off = uw_off + 8192u * 128u, ub_off = us_off + 8192u * 4u * 2u;
            uint16_t *ds = (uint16_t *)(wbuf + ds_off), *db = (uint16_t *)(wbuf + db_off);
            uint16_t *us = (uint16_t *)(wbuf + us_off), *ub = (uint16_t *)(wbuf + ub_off);
            for (uint32_t i = 0; i < 256u * 128u; i++) {
                ds[i] = f32_to_bf16(0.0012f * (1 + i % 17));
                db[i] = f32_to_bf16(-0.002f * (i % 19));
            }
            for (uint32_t i = 0; i < 8192u * 4u; i++) {
                us[i] = f32_to_bf16(0.0025f * (1 + i % 13));
                ub[i] = f32_to_bf16(-0.004f * (i % 23));
            }
            memset(&cmd, 0, sizeof(cmd));
            cmd.hdr.op = Q4_OP_NOP;
            dq_call_bufs(q, &cmd, &flw, 1);
            const int bs[] = {32, 48, 64};
            for (int bi = 0; bi < 3; bi++) {
                int b = bs[bi];
                for (int i = 0; i < b * 8192; i++) x_all[i] = sinf(0.009f * i) * 0.5f;
                uint32_t x_bytes = (uint32_t)b * 8192u * 4u;
                uint32_t y_off   = (x_bytes + 127u) & ~127u;
                memset(&cmd, 0, sizeof(cmd));
                cmd.hc.op = Q4_OP_HC_COLLAPSE_LARGE;
                cmd.hc.batch = (uint32_t)b;
                cmd.hc.down_w_va = wva + dw_off; cmd.hc.down_s_va = wva + ds_off; cmd.hc.down_b_va = wva + db_off;
                cmd.hc.up_w_va   = wva + uw_off; cmd.hc.up_s_va   = wva + us_off; cmd.hc.up_b_va   = wva + ub_off;
                cmd.hc.x_off = 0u; cmd.hc.y_off = y_off;
                resp = dq_call(q, &cmd, io_fd, 0, x_bytes);
                printf("  [HMX HC_COLLAPSE] B=%d dsp_us=%u hmx_us=%u mismatches=%d\n",
                       b, resp.dsp_us, resp.reserved, resp.status);
                if (!resp.dsp_us || resp.status || resp.reserved == 0) g_failures++;
            }
        }

        /* Direct FP16 HMX (Q4_OP_HMX_FP16_GEMM) accuracy & TFLOPS verification */
        {
            printf("\n=== Direct FP16 HMX (Q4_OP_HMX_FP16_GEMM) Accuracy & Throughput ===\n");
            /* 1. Q4 g64 2048 -> 8192: B=64 FP32, B=128 FP16-X (l2fetch vs User DMA) */
            const uint32_t K = 2048u, M = 8192u, ng = K / 64u;
            const uint32_t s_off = M * (K / 2u), b_off = s_off + M * ng * 2u;
            uint16_t *sp2 = (uint16_t *)(wbuf + s_off), *bp2 = (uint16_t *)(wbuf + b_off);
            for (uint32_t i = 0; i < M * ng; i++) {
                sp2[i] = f32_to_bf16(0.0012f * (float)(1 + (int)(i % 23u)));
                bp2[i] = f32_to_bf16(-0.008f * (float)((int)(i % 19u) - 9));
            }
            memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
            dq_call_bufs(q, &cmd, &flw, 1);

            float *x_f32 = (float *)malloc(128u * 8192u * sizeof(float));
            float *ref_y = (float *)malloc(128u * 8192u * sizeof(float));
            for (uint32_t b = 0; b < 128u; b++) {
                float scale_tok = (b == 0) ? 0.0f : (b == 1) ? 0.01f : (b == 2) ? 25.0f : 1.0f;
                for (uint32_t k = 0; k < 8192u; k++)
                    x_f32[b * 8192u + k] = scale_tok * sinf(0.017f * (float)(b * 97u + k));
            }
            /* Compute CPU reference for 8 sample tokens (0,1,2,31,32,63,64,127) */
            const int sample_b[8] = { 0, 1, 2, 31, 32, 63, 64, 127 };
            for (int si = 0; si < 8; si++) {
                int b = sample_b[si];
                cpu_q4(wbuf, sp2, bp2, (int)M, (int)K, x_f32 + (size_t)b * K, ref_y + (size_t)si * M);
            }

            /* 1a. Q4 2048->8192 B=64 FP32 X, FP32 Y */
            memcpy(io_buf, x_f32, 64u * K * 4u);
            memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = K;
            cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, 0);
            cmd.gemv.n_mats = 1; cmd.gemv.batch = 64; cmd.gemv.x_off = 0;
            uint32_t y64_off = 64u * K * 4u;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, wva + s_off, wva + b_off, M, y64_off };
            resp = dq_call(q, &cmd, io_fd, 0, 64u * K * 4u);
            double tf = (2.0 * 64.0 * M * K) / ((double)resp.dsp_us * 1e6);
            printf("  [FP16-HMX Q4 2048x8192 B=64  l2f] status=%d dsp_us=%u hmx_us=%u (%.2f TFLOPS)\n",
                   resp.status, resp.dsp_us, resp.reserved, tf);
            if (resp.status != 0) g_failures++;
            float *got_sample = (float *)malloc(8u * M * sizeof(float));
            const float *y_got = (const float *)(io_buf + y64_off);
            for (int si = 0; si < 6; si++) memcpy(got_sample + (size_t)si * M, y_got + (size_t)sample_b[si] * M, M * 4u);
            check_rel("HMX-FP16 Q4 B=64", ref_y, got_sample, 6 * (int)M, 1.0f);

            /* 1b. Q4 2048->8192 B=128 FP16 X, FP32 Y (l2fetch vs User DMA!) */
            __fp16 *x_h = (__fp16 *)io_buf;
            for (uint32_t i = 0; i < 128u * K; i++) x_h[i] = (__fp16)x_f32[i];
            uint32_t y128_off = 128u * K * 2u; /* 512 KB, leaving 4.0 MB for Y! */
            for (int use_dma = 0; use_dma <= 1; use_dma++) {
                memset(&cmd, 0, sizeof(cmd));
                cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = K;
                cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16 | (use_dma ? Q4_HMX_F_USE_DMA : 0));
                cmd.gemv.n_mats = 1; cmd.gemv.batch = 128; cmd.gemv.x_off = 0;
                cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, wva + s_off, wva + b_off, M, y128_off };
                /* Warmup + timed */
                resp = dq_call(q, &cmd, io_fd, 0, y128_off);
                double t0_f = now_us();
                uint64_t sum_dsp = 0, sum_hmx = 0;
                for (int it = 0; it < 5; it++) {
                    resp = dq_call(q, &cmd, io_fd, 0, y128_off);
                    sum_dsp += resp.dsp_us; sum_hmx += resp.reserved;
                }
                double wall_us = (now_us() - t0_f) / 5.0;
                double dsp_avg = (double)sum_dsp / 5.0;
                double tf128 = (2.0 * 128.0 * M * K) / (dsp_avg * 1e6);
                printf("  [FP16-HMX Q4 2048x8192 B=128 %s] status=%d wall=%.0fus dsp=%.0fus hmx=%.0fus (%.2f TFLOPS)\n",
                       use_dma ? "DMA" : "l2f", resp.status, wall_us, dsp_avg, (double)sum_hmx / 5.0, tf128);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)(io_buf + y128_off);
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * M, y_got + (size_t)sample_b[si] * M, M * 4u);
                check_rel(use_dma ? "HMX-FP16 Q4 B=128 DMA" : "HMX-FP16 Q4 B=128 l2f", ref_y, got_sample, 8 * (int)M, 1.0f);
            }
            /* 1c. HMX-FP16 Q4 B=128 Tile32 (s_va=0, b_va=0) exactness vs row-major HMX (l2f & DMA) */
            {
                float *rm_hmx = (float *)malloc(8u * M * sizeof(float));
                memcpy(rm_hmx, got_sample, 8u * M * sizeof(float));
                const uint32_t t32_off = 48u * 1024u * 1024u;
                const uint32_t t32_sz  = (uint32_t)q4_tile32_mat_bytes(M, K);
                q4_tile32_pack_matrix(wbuf, sp2, bp2, M, K, wbuf + t32_off);
                struct q4_dq_buffer flt = { (uint32_t)wfd, t32_sz, t32_off,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flt, 1);
                for (int use_dma = 0; use_dma <= 1; use_dma++) {
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = K;
                    cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16 | (use_dma ? Q4_HMX_F_USE_DMA : 0));
                    cmd.gemv.n_mats = 1; cmd.gemv.batch = 128; cmd.gemv.x_off = 0;
                    cmd.gemv.mats[0] = (q4_mat_desc_t){ wva + t32_off, 0u, 0u, M, y128_off };
                    resp = dq_call(q, &cmd, io_fd, 0, y128_off);
                    printf("  [FP16-HMX Q4 Tile32 B=128 %s] status=%d dsp_us=%u hmx_us=%u\n",
                           use_dma ? "DMA" : "l2f", resp.status, resp.dsp_us, resp.reserved);
                    if (resp.status != 0) g_failures++;
                    y_got = (const float *)(io_buf + y128_off);
                    for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * M, y_got + (size_t)sample_b[si] * M, M * 4u);
                    check_rel(use_dma ? "HMX-FP16 Q4 Tile32 vs RM (DMA)" : "HMX-FP16 Q4 Tile32 vs RM (l2f)",
                              rm_hmx, got_sample, 8 * (int)M, 0.001f);
                }
                free(rm_hmx);
            }

            /* 2. Q4 g64 multi-chunk K=4096 -> M=2048 B=128 (la_out / fa_o!) */
            {
                const uint32_t K4 = 4096u, M4 = 2048u, ng4 = K4 / 64u;
                const uint32_t s4_off = M4 * (K4 / 2u), b4_off = s4_off + M4 * ng4 * 2u;
                uint16_t *s4 = (uint16_t *)(wbuf + s4_off), *b4 = (uint16_t *)(wbuf + b4_off);
                for (uint32_t i = 0; i < M4 * ng4; i++) {
                    s4[i] = f32_to_bf16(0.0011f * (float)(1 + (int)(i % 17u)));
                    b4[i] = f32_to_bf16(-0.006f * (float)((int)(i % 15u) - 7));
                }
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flw, 1);
                for (int si = 0; si < 8; si++) {
                    int b = sample_b[si];
                    cpu_q4(wbuf, s4, b4, (int)M4, (int)K4, x_f32 + (size_t)b * K4, ref_y + (size_t)si * M4);
                }
                for (uint32_t i = 0; i < 128u * K4; i++) x_h[i] = (__fp16)x_f32[i];
                uint32_t y4_off = 128u * K4 * 2u; /* 1.0 MB */
                memset(&cmd, 0, sizeof(cmd));
                cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = K4;
                cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16);
                cmd.gemv.n_mats = 1; cmd.gemv.batch = 128; cmd.gemv.x_off = 0;
                cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, wva + s4_off, wva + b4_off, M4, y4_off };
                resp = dq_call(q, &cmd, io_fd, 0, y4_off);
                double tf4 = (2.0 * 128.0 * M4 * K4) / ((double)resp.dsp_us * 1e6);
                printf("  [FP16-HMX Q4 4096x2048 B=128 l2f] status=%d dsp_us=%u hmx_us=%u (%.2f TFLOPS)\n",
                       resp.status, resp.dsp_us, resp.reserved, tf4);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)(io_buf + y4_off);
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * M4, y_got + (size_t)sample_b[si] * M4, M4 * 4u);
                check_rel("HMX-FP16 Q4 4096x2048", ref_y, got_sample, 8 * (int)M4, 1.0f);
            }

            /* 3. Q8 g64 2048 -> 512 B=128 (fa_k / fa_v) */
            {
                const uint32_t K8 = 2048u, M8 = 512u, ng8 = K8 / 64u;
                const uint32_t s8_off = M8 * K8, b8_off = s8_off + M8 * ng8 * 2u;
                uint16_t *s8 = (uint16_t *)(wbuf + s8_off), *b8 = (uint16_t *)(wbuf + b8_off);
                for (uint32_t i = 0; i < M8 * ng8; i++) {
                    s8[i] = f32_to_bf16(0.0002f * (float)(1 + (int)(i % 19u)));
                    b8[i] = f32_to_bf16(-0.025f * (float)(1 + (int)(i % 7u)));
                }
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flw, 1);
                for (int si = 0; si < 8; si++) {
                    int b = sample_b[si];
                    cpu_q8(wbuf, s8, b8, (int)M8, (int)K8, 64, x_f32 + (size_t)b * K8, ref_y + (size_t)si * M8);
                }
                for (uint32_t i = 0; i < 128u * K8; i++) x_h[i] = (__fp16)x_f32[i];
                uint32_t y8_off = 128u * K8 * 2u;
                memset(&cmd, 0, sizeof(cmd));
                cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = K8;
                cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 8, Q4_HMX_F_X_FP16 | Q4_HMX_F_USE_DMA);
                cmd.gemv.n_mats = 1; cmd.gemv.batch = 128; cmd.gemv.x_off = 0;
                cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, wva + s8_off, wva + b8_off, M8, y8_off };
                resp = dq_call(q, &cmd, io_fd, 0, y8_off);
                printf("  [FP16-HMX Q8 2048x512  B=128 DMA] status=%d dsp_us=%u hmx_us=%u\n",
                       resp.status, resp.dsp_us, resp.reserved);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)(io_buf + y8_off);
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * M8, y_got + (size_t)sample_b[si] * M8, M8 * 4u);
                check_rel("HMX-FP16 Q8 2048x512", ref_y, got_sample, 8 * (int)M8, 1.0f);
            }

            /* 4. BF16 2048 -> 256 B=128 (MoE router!) + Y_FP16 check */
            {
                const uint32_t Kb = 2048u, Mb = 256u;
                uint16_t *wb = (uint16_t *)wbuf;
                for (uint32_t i = 0; i < Mb * Kb; i++) wb[i] = f32_to_bf16(0.04f * sinf(0.031f * (float)i));
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flw, 1);
                for (int si = 0; si < 8; si++) {
                    int b = sample_b[si];
                    cpu_bf16(wb, (int)Mb, (int)Kb, x_f32 + (size_t)b * Kb, ref_y + (size_t)si * Mb);
                }
                for (uint32_t i = 0; i < 128u * Kb; i++) x_h[i] = (__fp16)x_f32[i];
                uint32_t yb_off = 128u * Kb * 2u;
                memset(&cmd, 0, sizeof(cmd));
                cmd.gemv.op = Q4_OP_HMX_FP16_GEMM; cmd.gemv.in_dim = Kb;
                cmd.gemv.group_size = Q4_HMX_GS_PACK(0, 16, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16 | Q4_HMX_F_USE_DMA);
                cmd.gemv.n_mats = 1; cmd.gemv.batch = 128; cmd.gemv.x_off = 0;
                cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, 0, 0, Mb, yb_off };
                resp = dq_call(q, &cmd, io_fd, 0, yb_off);
                printf("  [FP16-HMX BF16 2048x256 B=128 DMA] status=%d dsp_us=%u hmx_us=%u\n",
                       resp.status, resp.dsp_us, resp.reserved);
                if (resp.status != 0) g_failures++;
                const __fp16 *yh_got = (const __fp16 *)(io_buf + yb_off);
                for (int si = 0; si < 8; si++) {
                    for (uint32_t r = 0; r < Mb; r++) got_sample[(size_t)si * Mb + r] = (float)yh_got[(size_t)sample_b[si] * Mb + r];
                }
                check_rel("HMX-FP16 BF16 2048x256", ref_y, got_sample, 8 * (int)Mb, 1.0f);
            }

            /* 5. Fused Direct FP16 HMX mHC Collapse (B=128, FP16 Hn, down+inj+silu+up+collapse) */
            {
                const uint32_t dw_off = 0u, ds_off = 256u * 4096u, db_off = ds_off + 256u * 128u * 2u;
                const uint32_t uw_off = (db_off + 256u * 128u * 2u + 127u) & ~127u;
                const uint32_t us_off = uw_off + 8192u * 128u, ub_off = us_off + 8192u * 4u * 2u;
                const uint32_t iw_off = (ub_off + 8192u * 4u * 2u + 127u) & ~127u;
                const uint32_t is_off = iw_off + 4u * 8192u, ib_off = is_off + 4u * 128u * 2u;
                uint16_t *ds = (uint16_t *)(wbuf + ds_off), *db = (uint16_t *)(wbuf + db_off);
                uint16_t *us = (uint16_t *)(wbuf + us_off), *ub = (uint16_t *)(wbuf + ub_off);
                uint16_t *is_ = (uint16_t *)(wbuf + is_off), *ib_ = (uint16_t *)(wbuf + ib_off);
                for (uint32_t i = 0; i < 256u * 128u; i++) {
                    ds[i] = f32_to_bf16(0.0012f * (float)(1 + (int)(i % 17u)));
                    db[i] = f32_to_bf16(-0.002f * (float)((int)(i % 19u) - 9));
                }
                for (uint32_t i = 0; i < 8192u * 4u; i++) {
                    us[i] = f32_to_bf16(0.0025f * (float)(1 + (int)(i % 13u)));
                    ub[i] = f32_to_bf16(-0.004f * (float)((int)(i % 23u) - 11));
                }
                for (uint32_t i = 0; i < 4u * 128u; i++) {
                    is_[i] = f32_to_bf16(0.00015f * (float)(1 + (int)(i % 11u)));
                    ib_[i] = f32_to_bf16(-0.015f * (float)(1 + (int)(i % 5u)));
                }
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flw, 1);

                /* Pack 128 x 8192 FP16 Hn */
                for (uint32_t i = 0; i < 128u * 8192u; i++) x_h[i] = (__fp16)(0.3f * sinf(0.009f * (float)i));
                float ref_inj[8 * 4];
                float z_tmp[256], mv_tmp[8192], hn_tmp[8192];
                for (int si = 0; si < 8; si++) {
                    int b = sample_b[si];
                    for (int k = 0; k < 8192; k++) hn_tmp[k] = (float)x_h[(size_t)b * 8192u + k];
                    cpu_q4(wbuf + dw_off, ds, db, 256, 8192, hn_tmp, z_tmp);
                    for (int i = 0; i < 256; i++) z_tmp[i] = silu_f(0.25f * z_tmp[i]);
                    cpu_q4(wbuf + uw_off, us, ub, 8192, 256, z_tmp, mv_tmp);
                    float *yo = ref_y + (size_t)si * 2048u;
                    for (int d = 0; d < 2048; d++) {
                        float acc = 0.0f;
                        for (int s = 0; s < 4; s++) acc += sigmoid_f(mv_tmp[s * 2048 + d]) * hn_tmp[s * 2048 + d];
                        yo[d] = 0.25f * acc;
                    }
                    float ri[4];
                    cpu_q8(wbuf + iw_off, is_, ib_, 4, 8192, 64, hn_tmp, ri);
                    for (int s = 0; s < 4; s++) ref_inj[si * 4 + s] = 2.0f * sigmoid_f(0.25f * ri[s]);
                }

                uint32_t x_bytes = 128u * 8192u * 2u; /* 2.0 MB */
                uint32_t y_off   = x_bytes;
                memset(&cmd, 0, sizeof(cmd));
                cmd.hc.op        = Q4_OP_HMX_FP16_HC;
                cmd.hc.batch     = 128;
                cmd.hc.down_w_va = wva + dw_off; cmd.hc.down_s_va = wva + ds_off; cmd.hc.down_b_va = wva + db_off;
                cmd.hc.up_w_va   = wva + uw_off; cmd.hc.up_s_va   = wva + us_off; cmd.hc.up_b_va   = wva + ub_off;
                cmd.hc.inj_w_va  = wva + iw_off; cmd.hc.inj_s_va  = wva + is_off; cmd.hc.inj_b_va  = wva + ib_off;
                cmd.hc.x_off     = 0u; cmd.hc.y_off = y_off;
                cmd.hc.sh_exp_va = Q4_HMX_F_X_FP16 | 0x80u;
                resp = dq_call(q, &cmd, io_fd, 0, x_bytes);
                const uint32_t *hcp = (const uint32_t *)(io_buf + y_off + 128u * 2048u * 4u + 128u * 16u);
                printf("  [FP16-HMX Fused HC B=128] status=%d dsp_us=%u hmx_us=%u (pre=%u down=%u dma=%u silu=%u up=%u store=%u)\n",
                       resp.status, resp.dsp_us, resp.reserved, hcp[0], hcp[1], hcp[2], hcp[3], hcp[4], hcp[5]);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)(io_buf + y_off);
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * 2048u, y_got + (size_t)sample_b[si] * 2048u, 2048u * 4u);
                check_rel("HMX-FP16 HC x_in B=128", ref_y, got_sample, 8 * 2048, 1.0f);
                const float *inj_got = (const float *)(io_buf + y_off + 128u * 2048u * 4u);
                float got_inj[8 * 4];
                for (int si = 0; si < 8; si++) memcpy(got_inj + si * 4, inj_got + sample_b[si] * 4, 16u);
                check_rel("HMX-FP16 HC inj  B=128", ref_inj, got_inj, 8 * 4, 0.5f);

                /* 5b. HMX-FP16 Fused HC Tile32 (s_va=0, b_va=0) exactness vs row-major HMX HC */
                float *rm_hc = (float *)malloc(8u * 2048u * sizeof(float));
                memcpy(rm_hc, got_sample, 8u * 2048u * sizeof(float));
                const uint32_t dt_off = 48u * 1024u * 1024u;
                const uint32_t ut_off = dt_off + (uint32_t)q4_tile32_mat_bytes(256u, 8192u);
                const uint32_t tt_sz  = (uint32_t)(q4_tile32_mat_bytes(256u, 8192u) + q4_tile32_mat_bytes(8192u, 256u));
                q4_tile32_pack_matrix(wbuf + dw_off, ds, db, 256u, 8192u, wbuf + dt_off);
                q4_tile32_pack_matrix(wbuf + uw_off, us, ub, 8192u, 256u, wbuf + ut_off);
                struct q4_dq_buffer flt = { (uint32_t)wfd, tt_sz, dt_off,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flt, 1);
                memset(&cmd, 0, sizeof(cmd));
                cmd.hc.op        = Q4_OP_HMX_FP16_HC;
                cmd.hc.batch     = 128;
                cmd.hc.down_w_va = wva + dt_off;
                cmd.hc.up_w_va   = wva + ut_off;
                cmd.hc.inj_w_va  = wva + iw_off; cmd.hc.inj_s_va = wva + is_off; cmd.hc.inj_b_va = wva + ib_off;
                cmd.hc.x_off     = 0u; cmd.hc.y_off = y_off;
                cmd.hc.sh_exp_va = Q4_HMX_F_X_FP16 | 0x80u;
                resp = dq_call(q, &cmd, io_fd, 0, x_bytes);
                printf("  [FP16-HMX Fused HC Tile32 B=128] status=%d dsp_us=%u hmx_us=%u\n",
                       resp.status, resp.dsp_us, resp.reserved);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)(io_buf + y_off);
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * 2048u, y_got + (size_t)sample_b[si] * 2048u, 2048u * 4u);
                check_rel("HMX-FP16 HC Tile32 vs RM B=128", rm_hc, got_sample, 8 * 2048, 0.001f);
                free(rm_hc);
            }

            /* (f) Q4_OP_HMX_FP16_MOE B=128 (indirect x_idx into 256-row FP16 table) */
            {
                const uint32_t exp_one = 589824u; /* Q4_EXPERT_ONE: 524288 W + 32768 S + 32768 B */
                const uint32_t exp_off = 0u;
                uint8_t *ebase = wbuf + exp_off;
                for (int p = 0; p < 3; p++) {
                    uint8_t *pb = ebase + (size_t)p * exp_one;
                    int rows = (p < 2) ? 512 : 2048;
                    int cols = (p < 2) ? 2048 : 512;
                    size_t w_bytes = (size_t)rows * (size_t)(cols / 2);
                    size_t n_sb    = (size_t)rows * (size_t)(cols / 64);
                    for (size_t i = 0; i < w_bytes; i++) pb[i] = (uint8_t)((i * 29u + (size_t)p * 73u + 11u) & 0xffu);
                    uint16_t *sp = (uint16_t *)(pb + 524288u);
                    uint16_t *bp = (uint16_t *)(pb + 524288u + 32768u);
                    for (size_t i = 0; i < n_sb; i++) {
                        sp[i] = f32_to_bf16(0.01f * (float)((int)((i + (size_t)p * 3u) % 7u) + 1));
                        bp[i] = f32_to_bf16(-0.075f * (float)((int)((i + (size_t)p * 5u) % 5u) + 1));
                    }
                }
                /* Put FP16 x_table[256][2048] (1 MiB) in wbuf at offset 2 MiB (acts as miss_va + Q4_MISS_QX_OFF!) */
                const uint32_t qx_off = 2u * 1024u * 1024u;
                uint16_t *xt_f16 = (uint16_t *)(wbuf + qx_off);
                float *xt_f32 = (float *)malloc(256u * 2048u * sizeof(float));
                for (size_t i = 0; i < 256u * 2048u; i++) {
                    float v = ((float)((int)(i % 37u) - 18)) * 0.08f;
                    if ((i / 2048u) % 5u == 0u) v *= 3.0f;
                    __fp16 h = (__fp16)v;
                    memcpy(&xt_f16[i], &h, 2);
                    xt_f32[i] = (float)h;
                }
                struct q4_dq_buffer flw2 = { (uint32_t)wfd, 3u * 1024u * 1024u, 0,
                                             Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                memset(&cmd, 0, sizeof(cmd));
                cmd.hdr.op = Q4_OP_NOP;
                dq_call_bufs(q, &cmd, &flw2, 1);

                const uint32_t idx_off = 2097152u;
                uint16_t *idxs = (uint16_t *)(io_buf + idx_off);
                for (int b = 0; b < 128; b++) idxs[b] = (uint16_t)((b * 2 + 1) & 255);

                const int sample_b[8] = { 0, 1, 31, 32, 63, 64, 95, 127 };
                float fg[512], fu[512];
                for (int si = 0; si < 8; si++) {
                    const float *xb = xt_f32 + (size_t)idxs[sample_b[si]] * 2048u;
                    cpu_q4(ebase, (const uint16_t *)(ebase + 524288u), (const uint16_t *)(ebase + 524288u + 32768u), 512, 2048, xb, fg);
                    const uint8_t *eu = ebase + exp_one;
                    cpu_q4(eu,    (const uint16_t *)(eu    + 524288u), (const uint16_t *)(eu    + 524288u + 32768u), 512, 2048, xb, fu);
                    for (int i = 0; i < 512; i++) fg[i] = (fg[i] / (1.0f + expf(-fg[i]))) * fu[i];
                    const uint8_t *ed = ebase + 2u * exp_one;
                    cpu_q4(ed,    (const uint16_t *)(ed    + 524288u), (const uint16_t *)(ed    + 524288u + 32768u), 2048, 512, fg, ref_y + (size_t)si * 2048u);
                }

                memset(&cmd, 0, sizeof(cmd));
                cmd.moe_macro.op     = Q4_OP_HMX_FP16_MOE;
                cmd.moe_macro.exp_va = wva + exp_off;
                cmd.moe_macro.batch  = 128;
                cmd.moe_macro.x_off  = idx_off;
                cmd.moe_macro.y_off  = 0u;
                cmd.moe_macro.qx_va  = wva + qx_off;
                resp = dq_call(q, &cmd, io_fd, idx_off, 256u);
                printf("  [FP16-HMX Macro-MoE B=128] status=%d dsp_us=%u hmx_us=%u\n",
                       resp.status, resp.dsp_us, resp.reserved);
                if (resp.status != 0) g_failures++;
                y_got = (const float *)io_buf;
                for (int si = 0; si < 8; si++) memcpy(got_sample + (size_t)si * 2048u, y_got + (size_t)sample_b[si] * 2048u, 2048u * 4u);
                check_rel("HMX-FP16 Macro-MoE B=128", ref_y, got_sample, 8 * 2048, 1.5f);

                // End the individual submissions with B=8 to catch stale batch sizes in the list.
                const uint32_t batches[] = {128, 31, 33, 8};
                const uint32_t list_idx_off = 4u * 1024u * 1024u;
                float *expected = malloc(200u * 2048u * sizeof(float));
                if (!expected) exit(1);
                q4_npu_cmd_t list = {0};
                list.moe_list.op = Q4_OP_MOE_MACRO_LIST;
                list.moe_list.qx_va = wva + qx_off;
                list.moe_list.qx_rows = 256;
                list.moe_list.x_off = list_idx_off;
                list.moe_list.count = Q4_MOE_LIST_MAX;
                uint32_t total = 0;
                for (uint32_t i = 0; i < Q4_MOE_LIST_MAX; i++) {
                    list.moe_list.items[i].exp_va = wva + exp_off;
                    list.moe_list.items[i].batch = batches[i];
                    cmd.moe_macro.batch = batches[i];
                    for (uint32_t b = 0; b < batches[i]; b++) idxs[b] = (uint16_t)((b * 2u + i) & 255u);
                    memcpy(io_buf + list_idx_off + i * Q4_MOE_LIST_INDEX_STRIDE, idxs,
                           batches[i] * sizeof(*idxs));
                    resp = dq_call(q, &cmd, io_fd, idx_off, Q4_MOE_LIST_INDEX_STRIDE);
                    if (resp.status || !resp.reserved) g_failures++;
                    memcpy(expected + (size_t)total * 2048u, io_buf, batches[i] * 2048u * sizeof(float));
                    total += batches[i];
                }
                resp = dq_call(q, &list, io_fd, list_idx_off, Q4_MOE_LIST_MAX * Q4_MOE_LIST_INDEX_STRIDE);
                int match = !resp.status && resp.reserved &&
                            !memcmp(expected, io_buf, total * 2048u * sizeof(float));
                printf("  [%s] HMX-FP16 Macro-MoE list B=128/31/33/8 vs. individual submissions\n",
                       match ? "PASS" : "FAIL");
                if (!match) g_failures++;

                *(uint16_t *)(io_buf + list_idx_off) = 256u;
                resp = dq_call(q, &list, io_fd, list_idx_off, Q4_MOE_LIST_MAX * Q4_MOE_LIST_INDEX_STRIDE);
                if (resp.status != -3) g_failures++;
                free(expected);
                free(xt_f32);
            }

            /* (g) Q4_OP_HMX_DELTANET B=128, 32 heads (2 WY chunks of C=64) vs exact token-by-token FP32 recurrence! */
            {
                const int B_dn = 128;
                const uint32_t q_off    = 0u;
                const uint32_t k_off    = 524288u;
                const uint32_t v_off    = 1048576u;
                const uint32_t z_off    = 2097152u;
                const uint32_t s_off    = 3145728u;
                const uint32_t meta_off = 4194304u;
                const uint32_t tot_fl   = 4194304u + 36864u;

                __fp16 *Q_h = (__fp16 *)(wbuf + q_off);
                __fp16 *K_h = (__fp16 *)(wbuf + k_off);
                __fp16 *V_h = (__fp16 *)(wbuf + v_off);
                __fp16 *Z_h = (__fp16 *)(wbuf + z_off);
                __fp16 *S_h = (__fp16 *)(wbuf + s_off);
                float *g_step = (float *)(wbuf + meta_off);
                float *beta_m = (float *)(wbuf + meta_off + 128u * 32u * 4u);
                float *lnorm  = (float *)(wbuf + meta_off + 2u * 128u * 32u * 4u);

                /* Normalized Q (norm = 1/sqrt(128)) and K (norm = 1.0) matching real model distributions */
                const float q_scale = 1.0f / sqrtf(128.0f);
                for (int t = 0; t < B_dn; t++) {
                    for (int hk = 0; hk < 16; hk++) {
                        float qs = 0.0f, ks = 0.0f;
                        float qt[128], kt[128];
                        for (int d = 0; d < 128; d++) {
                            qt[d] = ((float)(((t * 31 + hk * 17 + d * 13) % 41) - 20)) * 0.05f;
                            kt[d] = ((float)(((t * 23 + hk * 29 + d * 7)  % 41) - 20)) * 0.05f;
                            qs += qt[d] * qt[d]; ks += kt[d] * kt[d];
                        }
                        float qi = q_scale / sqrtf(qs + 1e-6f);
                        float ki = 1.0f / sqrtf(ks + 1e-6f);
                        for (int d = 0; d < 128; d++) {
                            Q_h[((size_t)hk * (size_t)B_dn + (size_t)t) * 128u + (size_t)d] = (__fp16)(qt[d] * qi);
                            K_h[((size_t)hk * (size_t)B_dn + (size_t)t) * 128u + (size_t)d] = (__fp16)(kt[d] * ki);
                        }
                    }
                    for (int hv = 0; hv < 32; hv++) {
                        for (int d = 0; d < 128; d++) {
                            V_h[((size_t)hv * (size_t)B_dn + (size_t)t) * 128u + (size_t)d] = (__fp16)(((float)(((t * 19 + hv * 11 + d * 5) % 37) - 18)) * 0.08f);
                            Z_h[((size_t)hv * (size_t)B_dn + (size_t)t) * 128u + (size_t)d] = (__fp16)(((float)(((t * 13 + hv * 23 + d * 3) % 31) - 15)) * 0.12f);
                        }
                        g_step[t * 32 + hv] = -0.02f * (float)(((t + hv * 3) % 9) + 1);
                        beta_m[t * 32 + hv] = 0.05f + 0.06f * (float)((t * 5 + hv) % 10);
                    }
                }
                for (int d = 0; d < 128; d++) lnorm[d] = 0.8f + 0.05f * (float)(d % 9);
                for (size_t i = 0; i < 32u * 128u * 128u; i++) {
                    S_h[i] = (__fp16)(((float)((int)(i % 29u) - 14)) * 0.04f);
                }

                /* Exact token-by-token FP32 reference for 4 sample heads (0, 7, 18, 31) */
                const int shv[4] = { 0, 7, 18, 31 };
                float *dn_ref_y = (float *)malloc((size_t)4 * (size_t)B_dn * 128u * sizeof(float));
                float *dn_ref_s = (float *)malloc((size_t)4 * 128u * 128u * sizeof(float));
                for (int si = 0; si < 4; si++) {
                    int hv = shv[si], hk = hv >> 1;
                    float *Sr = dn_ref_s + (size_t)si * 16384u;
                    for (int i = 0; i < 16384; i++) Sr[i] = (float)S_h[(size_t)hv * 16384u + (size_t)i];
                    for (int t = 0; t < B_dn; t++) {
                        float dec = expf(g_step[t * 32 + hv]);
                        float bet = beta_m[t * 32 + hv];
                        float qf[128], kf[128], vf[128], zf[128], yf[128];
                        for (int d = 0; d < 128; d++) {
                            qf[d] = (float)Q_h[((size_t)hk * (size_t)B_dn + (size_t)t) * 128u + (size_t)d];
                            kf[d] = (float)K_h[((size_t)hk * (size_t)B_dn + (size_t)t) * 128u + (size_t)d];
                            vf[d] = (float)V_h[((size_t)hv * (size_t)B_dn + (size_t)t) * 128u + (size_t)d];
                            zf[d] = (float)Z_h[((size_t)hv * (size_t)B_dn + (size_t)t) * 128u + (size_t)d];
                        }
                        float ss = 0.0f;
                        for (int dv = 0; dv < 128; dv++) {
                            float *row = Sr + dv * 128;
                            float kv_mem = 0.0f;
                            for (int dk = 0; dk < 128; dk++) { row[dk] *= dec; kv_mem += row[dk] * kf[dk]; }
                            float delta = (vf[dv] - kv_mem) * bet;
                            float yv = 0.0f;
                            for (int dk = 0; dk < 128; dk++) { row[dk] += delta * kf[dk]; yv += row[dk] * qf[dk]; }
                            yf[dv] = yv; ss += yv * yv;
                        }
                        float inv_rms = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
                        float *yo = dn_ref_y + ((size_t)si * (size_t)B_dn + (size_t)t) * 128u;
                        for (int dv = 0; dv < 128; dv++) yo[dv] = (yf[dv] * inv_rms * lnorm[dv]) * sigmoid_f(zf[dv]);
                    }
                }

                struct q4_dq_buffer fldn = { (uint32_t)wfd, tot_fl, 0,
                                             Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                memset(&cmd, 0, sizeof(cmd));
                cmd.dn.op           = Q4_OP_HMX_DELTANET;
                cmd.dn.batch        = (uint32_t)B_dn;
                cmd.dn.base_va      = wva;
                cmd.dn.q_off        = q_off;
                cmd.dn.k_off        = k_off;
                cmd.dn.v_off        = v_off;
                cmd.dn.z_off        = z_off;
                cmd.dn.s_off        = s_off;
                cmd.dn.meta_off     = meta_off;
                cmd.dn.y_off        = 0u;
                cmd.dn.s_out_io_off = 2097152u;
                cmd.dn.flags        = Q4_DN_F_EXPORT_S; /* FP32 Y + export FP16 S */
                cmd.dn.head_range   = 0u;
                resp = dq_call_bufs(q, &cmd, &fldn, 1);
                printf("  [FP16-HMX DeltaNet B=128 32H] status=%d dsp_us=%u hmx_us=%u\n",
                       resp.status, resp.dsp_us, resp.reserved);
                {
                    const uint32_t *pr = (const uint32_t *)(io_buf + 2097152u + 1048576u);
                    printf("    [DN prof us] s1=%u hmx1=%u s3=%u hmx2=%u s5=%u hmx3=%u s7=%u\n",
                           pr[0], pr[1], pr[2], pr[3], pr[4], pr[5], pr[6]);
                }
                if (resp.status != 0) g_failures++;

                float *dn_got_y = (float *)malloc((size_t)4 * (size_t)B_dn * 128u * sizeof(float));
                float *dn_got_s = (float *)malloc((size_t)4 * 128u * 128u * sizeof(float));
                const float *yg = (const float *)io_buf;
                const __fp16 *sg = (const __fp16 *)(io_buf + 2097152u);
                for (int si = 0; si < 4; si++) {
                    int hv = shv[si];
                    for (int t = 0; t < B_dn; t++) {
                        memcpy(dn_got_y + ((size_t)si * (size_t)B_dn + (size_t)t) * 128u,
                               yg + (size_t)t * 4096u + (size_t)hv * 128u, 128u * sizeof(float));
                    }
                    for (int i = 0; i < 16384; i++) {
                        dn_got_s[(size_t)si * 16384u + (size_t)i] = (float)sg[(size_t)hv * 16384u + (size_t)i];
                    }
                }
                check_rel("HMX-FP16 DeltaNet Y B=128", dn_ref_y, dn_got_y, 4 * B_dn * 128, 1.5f);
                for (int si = 0; si < 4; si++) {
                    float mxe = 0.0f; int mt = -1, md = -1;
                    for (int t = 0; t < B_dn; t++) {
                        for (int d = 0; d < 128; d++) {
                            float r = dn_ref_y[((size_t)si * B_dn + t) * 128 + d];
                            float g = dn_got_y[((size_t)si * B_dn + t) * 128 + d];
                            float e = fabsf(r - g);
                            if (e > mxe) { mxe = e; mt = t; md = d; }
                        }
                    }
                    printf("    [DN head=%2d] worst t=%3d d=%3d ref=%.5f got=%.5f err=%.5f\n",
                           shv[si], mt, md,
                           dn_ref_y[((size_t)si * B_dn + mt) * 128 + md],
                           dn_got_y[((size_t)si * B_dn + mt) * 128 + md], mxe);
                }
                check_rel("HMX-FP16 DeltaNet S B=128", dn_ref_s, dn_got_s, 4 * 16384, 1.5f);
                free(dn_ref_y); free(dn_ref_s); free(dn_got_y); free(dn_got_s);
            }

            /* (h) Q4_OP_HMX_FA B=128, base_pos=896, kv_len=1024 (16 KV blocks, causal + sigmoid gate!) */
            {
                const int B_fa = 128, base_p = 896, kv_len = 1024;
                const uint32_t q_off    = 0u;
                const uint32_t gate_off = 1048576u;
                const uint32_t k_off    = 2097152u;
                const uint32_t v_off    = 4194304u;
                const uint32_t tot_fl   = 6291456u;
                __fp16 *Q_h = (__fp16 *)(wbuf + q_off);
                __fp16 *G_h = (__fp16 *)(wbuf + gate_off);
                __fp16 *K_h = (__fp16 *)(wbuf + k_off);
                __fp16 *V_h = (__fp16 *)(wbuf + v_off);

                for (int h = 0; h < 16; h++) {
                    for (int t = 0; t < B_fa; t++) {
                        for (int d = 0; d < 256; d++) {
                            Q_h[((size_t)h * B_fa + t) * 256u + d] = (__fp16)(((float)(((h * 29 + t * 17 + d * 13) % 41) - 20)) * 0.06f);
                            G_h[((size_t)h * B_fa + t) * 256u + d] = (__fp16)(((float)(((h * 19 + t * 23 + d * 7)  % 37) - 18)) * 0.10f);
                        }
                    }
                }
                for (int k = 0; k < kv_len; k++) {
                    int blk = k >> 6, lk = k & 63;
                    for (int kv = 0; kv < 2; kv++) {
                        __fp16 *kp = K_h + (((size_t)blk * 2u + (size_t)kv) * 64u + (size_t)lk) * 256u;
                        __fp16 *vp = V_h + (((size_t)blk * 2u + (size_t)kv) * 64u + (size_t)lk) * 256u;
                        for (int d = 0; d < 256; d++) {
                            kp[d] = (__fp16)(((float)(((k * 31 + kv * 11 + d * 5) % 41) - 20)) * 0.06f);
                            vp[d] = (__fp16)(((float)(((k * 13 + kv * 23 + d * 9) % 37) - 18)) * 0.08f);
                        }
                    }
                }

                /* Exact FP32 causal FlashAttention reference for 4 sample (h, t) pairs across both kv heads & diagonal block */
                const int sh[4] = { 0, 5, 8, 15 };
                const int st[4] = { 0, 31, 64, 127 };
                float *fa_ref = (float *)malloc(16u * 256u * sizeof(float));
                float *fa_got = (float *)malloc(16u * 256u * sizeof(float));
                uint16_t *mask = (uint16_t *)(wbuf + tot_fl);
                for (int blk = 0; blk < kv_len / 64; blk++) {
                    for (int t = 0; t < B_fa; t++) {
                        mask[blk * B_fa + t] = (blk % 5 == t % 5 || (blk == 0 && t % 2 == 0))
                            ? 0u : (t % 2 ? 0x5a5au : 0xa5a5u);
                    }
                }
                for (int masked = 0; masked <= 1; masked++) {
                    for (int hi = 0; hi < 4; hi++) {
                        int h = sh[hi], kv = h >> 3;
                        for (int ti = 0; ti < 4; ti++) {
                            int t = st[ti], qpos = base_p + t;
                            float qf[256], sc[1024], mx = -1e30f;
                            for (int d = 0; d < 256; d++) qf[d] = (float)Q_h[((size_t)h * B_fa + t) * 256u + d] * 0.0625f;
                            for (int k = 0; k <= qpos; k++) {
                                int blk = k >> 6, lk = k & 63;
                                if (masked && !(mask[blk * B_fa + t] & (1u << (lk / 4)))) {
                                    sc[k] = -INFINITY;
                                    continue;
                                }
                                const __fp16 *kp = K_h + (((size_t)blk * 2u + (size_t)kv) * 64u + (size_t)lk) * 256u;
                                float s = 0.0f;
                                for (int d = 0; d < 256; d++) s += qf[d] * (float)kp[d];
                                sc[k] = s; if (s > mx) mx = s;
                            }
                            float lsum = 0.0f, acc[256] = {0};
                            for (int k = 0; k <= qpos; k++) {
                                float p = expf(sc[k] - mx);
                                lsum += p;
                                int blk = k >> 6, lk = k & 63;
                                const __fp16 *vp = V_h + (((size_t)blk * 2u + (size_t)kv) * 64u + (size_t)lk) * 256u;
                                for (int d = 0; d < 256; d++) acc[d] += p * (float)vp[d];
                            }
                            float *ro = fa_ref + ((size_t)hi * 4u + (size_t)ti) * 256u;
                            for (int d = 0; d < 256; d++) {
                                float g = (float)G_h[((size_t)h * B_fa + t) * 256u + d];
                                ro[d] = (acc[d] / lsum) * sigmoid_f(g);
                            }
                        }
                    }

                    struct q4_dq_buffer flfa = { (uint32_t)wfd, tot_fl, 0,
                                                 Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.fa.op       = Q4_OP_HMX_FA;
                    cmd.fa.batch    = (uint32_t)B_fa;
                    cmd.fa.base_pos = (uint32_t)base_p;
                    cmd.fa.kv_len   = (uint32_t)kv_len;
                    cmd.fa.base_va  = wva;
                    cmd.fa.q_off    = q_off;
                    cmd.fa.gate_off = gate_off;
                    cmd.fa.k_off    = k_off;
                    cmd.fa.v_off    = v_off;
                    cmd.fa.o_off    = 0u;
                    cmd.fa.flags    = masked ? Q4_FA_F_QSA_MASK : 0u;
                    cmd.fa.mask_off = tot_fl;
                    if (masked) flfa.size += (uint32_t)(kv_len / 64 * B_fa * sizeof(*mask));
                    resp = dq_call_bufs(q, &cmd, &flfa, 1);
                    printf("  [FP16-HMX FlashAttn B=128 kv=1024 mask=%d] status=%d dsp_us=%u hmx_us=%u\n",
                           masked, resp.status, resp.dsp_us, resp.reserved);
                    if (resp.status != 0) g_failures++;

                    const float *og = (const float *)io_buf;
                    for (int hi = 0; hi < 4; hi++) {
                        for (int ti = 0; ti < 4; ti++) {
                            memcpy(fa_got + ((size_t)hi * 4u + (size_t)ti) * 256u,
                                   og + (size_t)st[ti] * 4096u + (size_t)sh[hi] * 256u, 256u * sizeof(float));
                        }
                    }
                    check_rel(masked ? "HMX-FP16 masked FlashAttn" : "HMX-FP16 FlashAttn B=128 kv=1024",
                              fa_ref, fa_got, 16 * 256, 1.5f);
                }
                free(fa_ref); free(fa_got);
            }

            free(got_sample); free(x_f32); free(ref_y);
        }
    }
#endif

    /* 3b. Hexagon v75 User DMA Correctness & Bandwidth Probe (DDR -> idle HMX VTCM) */
    uint8_t *dma_probe_buf = NULL; int dma_probe_fd = -1; const size_t dma_probe_sz = 16u * 1024u * 1024u;
    {
        printf("\n=== Hexagon v75 User DMA Probe (DDR -> VTCM) ===\n");
        const size_t dsz = dma_probe_sz;
        uint8_t *dbuf = (uint8_t *)rpcmem_alloc(25, 1, (int)dsz);
        if (!dbuf) {
            printf("  [FAIL] rpcmem_alloc(16 MiB) for DMA probe failed\n");
            g_failures++;
        } else {
            dma_probe_buf = dbuf;
            uint32_t *dw = (uint32_t *)dbuf;
            for (uint32_t i = 0; i < (uint32_t)(dsz / 4u); i++)
                dw[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
            int dfd = rpcmem_to_fd(dbuf);
            if (fastrpc_mmap(CDSP_DOMAIN_ID, dfd, dbuf, 0, dsz, 3) != 0) {
                printf("  [FAIL] fastrpc_mmap for DMA probe failed\n");
                g_failures++;
            } else {
                dma_probe_fd = dfd;
                in[0] = (uint32_t)dfd; in[1] = (uint32_t)dsz;
                if (h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || out[0] != 0 || out[1] == 0) {
                    printf("  [FAIL] HAP_mmap2 for DMA probe failed\n");
                    g_failures++;
                } else {
                    uint32_t dva = out[1];
                    struct q4_dq_buffer fld = { (uint32_t)dfd, (uint32_t)dsz, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.hdr.op = Q4_OP_NOP;
                    dq_call_bufs(q, &cmd, &fld, 1);

                    uint32_t *res = (uint32_t *)(io_buf + Q4_NPU_IO_Y_OFF);
                    const uint32_t sz_4p5m = 4718592u; /* 4.5 MiB = 4096->2048 Q4+S+B projection */

                    /* Mode 11: Verify op + VTCM + qurt_user_dma_dmsyncht (NO dm* insns) */
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.dma_probe.op = Q4_OP_DMA_PROBE;
                    cmd.dma_probe.src_va = dva;
                    cmd.dma_probe.total_sz = (uint32_t)dsz;
                    cmd.dma_probe.tile_sz = 4096u;
                    cmd.dma_probe.mode = 11u;
                    cmd.dma_probe.iters = 1u;
                    cmd.dma_probe.y_off = Q4_NPU_IO_Y_OFF;
                    resp = dq_call(q, &cmd, io_fd, 0, 0);
                    printf("  [DMA stepA no-dm] rc=%d dsp_us=%u v_base=0x%08x v_sz=%u KiB src=0x%08x magic=0x%08x has_syncht=%u syncht_rc=0x%x\n",
                           resp.status, resp.dsp_us, res[0], res[1] >> 10, res[2], res[3], res[4], res[5]);
                    fflush(stdout);

                    /* Mode 12: ONLY dmpoll + dmwait */
                    if (resp.status == 0) {
                        cmd.dma_probe.mode = 12u;
                        resp = dq_call(q, &cmd, io_fd, 0, 0);
                        printf("  [DMA stepB poll ] rc=%d dsp_us=%u magic=0x%08x dmpoll=0x%x dmwait=0x%x\n",
                               resp.status, resp.dsp_us, res[0], res[1], res[2]);
                        fflush(stdout);
                    }

                    /* Mode 13: 4 KiB DDR->DDR with desc in .bss */
                    if (resp.status == 0) {
                        cmd.dma_probe.mode = 13u;
                        cmd.dma_probe.tile_sz = 4096u;
                        resp = dq_call(q, &cmd, io_fd, 0, 0);
                        printf("  [DMA stepC1 bss DDR->DDR] rc=%d dsp_us=%u dm_st=0x%x mis=%u first_bad=0x%x desc=0x%08x dst=0x%08x us=%u\n",
                               resp.status, resp.dsp_us, res[2], res[0], res[1], res[4], res[5], res[3]);
                        fflush(stdout);
                    }

                    /* Mode 14: 4 KiB DDR->VTCM with desc in .bss */
                    if (resp.status == 0) {
                        cmd.dma_probe.mode = 14u;
                        cmd.dma_probe.tile_sz = 4096u;
                        resp = dq_call(q, &cmd, io_fd, 0, 0);
                        printf("  [DMA stepC2 bss DDR->VTC] rc=%d dsp_us=%u dm_st=0x%x mis=%u first_bad=0x%x desc=0x%08x dst=0x%08x us=%u\n",
                               resp.status, resp.dsp_us, res[2], res[0], res[1], res[4], res[5], res[3]);
                        fflush(stdout);
                    }

                    /* Mode 0: First-access verify (NO DSP touch, offset 0!) */
                    if (resp.status == 0) {
                        cmd.dma_probe.src_va = dva;
                        cmd.dma_probe.tile_sz = sz_4p5m;
                        cmd.dma_probe.mode = 0u;
                        resp = dq_call(q, &cmd, io_fd, 0, 0);
                        printf("  [DMA verify no-touch] rc=%d xfer=%u B vtcm_free=%u KiB dm_st=0x%x mis=%u first_bad=0x%x us=%u\n",
                               resp.status, res[6], res[4], res[2], res[0], res[1], res[3]);
                        fflush(stdout);
                    }

                    /* Mode 1: Verify WITH DSP 4K page touch + odd-sized tail (65536+384) */
                    if (resp.status == 0) {
                        cmd.dma_probe.src_va = dva;
                        cmd.dma_probe.tile_sz = sz_4p5m;
                        cmd.dma_probe.mode = 1u;
                        resp = dq_call(q, &cmd, io_fd, 0, 0);
                        printf("  [DMA verify touched ] rc=%d xfer=%u B + 65920 B dm_st=0x%x mis=%u first_bad=0x%x us=%u\n",
                               resp.status, res[6], res[2], res[0], res[1], res[3]);
                        fflush(stdout);
                        if (res[0] != 0 || res[2] != 0) g_failures++;
                    } else {
                        g_failures++;
                    }

                    /* Bandwidth benchmarks (only if DMA succeeded) */
                    if (resp.status == 0 && res[2] == 0) {
                        const struct { uint32_t mode; uint32_t tile; uint32_t iters; double total_mb; const char *name; } bms[] = {
                            { 2u, 1024u,   4u, 64.0, "4x HVX l2fetch (baseline) " },
                            { 3u, 65536u,  4u, 64.0, "1x UDMA 64K ring (byp=0)  " },
                            { 4u, 65536u,  4u, 64.0, "1x UDMA 64K ring (byp=1)  " },
                            { 5u, 65536u,  4u, 64.0, "4x UDMA 64K ring (byp=0)  " },
                            { 6u, 65536u,  4u, 64.0, "4x UDMA 64K ring (byp=1)  " },
                            { 7u, sz_4p5m, 16u, 72.0, "1x UDMA 4.5M proj (byp=0) " },
                            { 8u, sz_4p5m, 16u, 72.0, "1x UDMA 4.5M proj (byp=1) " },
                        };
                        for (int bi = 0; bi < 7; bi++) {
                            cmd.dma_probe.mode = bms[bi].mode;
                            cmd.dma_probe.tile_sz = bms[bi].tile;
                            cmd.dma_probe.iters = bms[bi].iters;
                            resp = dq_call(q, &cmd, io_fd, 0, 0);
                            double gb_s = (resp.dsp_us > 0) ? (bms[bi].total_mb / 1024.0) / (resp.dsp_us * 1e-6) : 0.0;
                            double per_it = (double)resp.dsp_us / (double)bms[bi].iters;
                            printf("  [BW] %s : dsp=%5u us  %5.2f GB/s  (%.1f us/iter, dm_st=0x%x)\n",
                                   bms[bi].name, resp.dsp_us, gb_s, per_it, res[2]);
                        }
                    }
                }
            }
        }
    }

    /* 4. Multi-chunk 256 MiB HAP_mmap2 IOVA ceiling probe */
    printf("\n=== VENTUNO Q Multi-Chunk 256 MiB FastRPC + HAP_mmap2 Capacity Probe ===\n");
    void *c_ptrs[16] = {0}; int c_fds[16]; int mapped = 0;
    const size_t C256 = 256ULL * 1024 * 1024;
    for (int i = 0; i < 14; i++) {
        void *p = rpcmem_alloc(25, 1, (int)C256);
        if (!p) { printf("  chunk %d: rpcmem_alloc failed\n", i); break; }
        int fd = rpcmem_to_fd(p);
        if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, C256, 3) != 0) {
            printf("  chunk %d: fastrpc_mmap failed (total mapped = %.2f GiB)\n", i, (wsz + mapped * C256) / (1024.0*1024*1024));
            rpcmem_free(p); break;
        }
        in[0] = (uint32_t)fd; in[1] = (uint32_t)C256;
        if (h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa) != 0 || out[0] != 0 || out[1] == 0) {
            printf("  chunk %d: HAP_mmap2 failed (total mapped = %.2f GiB)\n", i, (wsz + mapped * C256) / (1024.0*1024*1024));
            fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, C256); rpcmem_free(p); break;
        }
        c_ptrs[mapped] = p; c_fds[mapped] = fd; mapped++;
        printf("  chunk %2d: 256 MiB OK -> dsp_va=0x%08x (cum=%.2f GiB)\n",
               mapped, out[1], (wsz + mapped * C256) / (1024.0*1024*1024));
    }

    /* Clean shutdown */
    memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_STOP;
    dq_call(q, &cmd, io_fd, 0, 0);
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    dq_close(q);
    for (int i = 0; i < mapped; i++) {
        fastrpc_munmap(CDSP_DOMAIN_ID, c_fds[i], c_ptrs[i], C256);
        rpcmem_free(c_ptrs[i]);
    }
    if (dma_probe_fd >= 0) fastrpc_munmap(CDSP_DOMAIN_ID, dma_probe_fd, dma_probe_buf, dma_probe_sz);
    if (dma_probe_buf) rpcmem_free(dma_probe_buf);
    fastrpc_munmap(CDSP_DOMAIN_ID, wfd, wbuf, wsz);
    fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
    rpcmem_free(wbuf); rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
    h_close(h);
    free(ref);

    printf("\n=== SUMMARY: failures=%d ===\n", g_failures);
    return g_failures ? 1 : 0;
}
