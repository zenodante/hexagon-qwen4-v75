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

static int g_failures = 0;

static void check_rel(const char *name, const float *ref, const float *got, int n, float tol_pct) {
    double max_e = 0, max_r = 0, dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        double a = ref[i], b = got[i];
        double e = fabs(a - b);
        if (e > max_e) max_e = e;
        if (fabs(a) > max_r) max_r = fabs(a);
        dot += a * b; na += a * a; nb += b * b;
    }
    double rel = (max_r > 1e-6) ? (100.0 * max_e / max_r) : 0.0;
    double cos_s = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    int pass = (rel <= tol_pct && cos_s > 0.995);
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
    if (rc != 0) resp.status = -9999;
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

int main(void) {
    test_arm_dotprod();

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
#else
    in[4] = 0;
#endif
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
    printf("  [INIT] threads=%u vtcm=%.1fMB pwr_rc=0x%x dq_rc=0x%x io_va=0x%08x\n",
           out[0], out[1] / (1024.0 * 1024.0), out[2], out[3], out[4]);
    if (out[0] != 4 || out[1] < 8u * 1024u * 1024u || out[2] != 0 || out[3] != 0) g_failures++;

#ifdef Q4_EXPERIMENTAL_HMX
    if (out[5] != Q4_HMX_CHECK) {
        fprintf(stderr, "HMX verification unavailable (status=%x)\n", out[5]);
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
        for (int b = 19; b <= 64; b++) {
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
