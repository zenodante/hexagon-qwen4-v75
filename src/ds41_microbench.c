/*
 * Bare-metal DeepSeek-V4.1-Flash-1214 2-bit (GSQ-RCO IQ2_XXS) Hardware Microbenchmark
 * for Arduino VENTUNO Q (QCS8275, 4xA78C + 4xA55, Hexagon v75 4xHVX + HMX, PCIe Gen4 NVMe).
 *
 * Zero llama.cpp / zero liburing dependencies. Directly indexes real unmodified GGUF shards.
 *
 * Subtests (--only cpu|io|overlap|npu|all):
 *   1. cpu     : Exactness & 4xA78C DOTPROD speed of IQ1_M / IQ2_XXS / IQ2_XS experts (B=1,2,3)
 *   2. io      : Real 8.62 MB 3-slice expert O_DIRECT reads (pread 1-4T vs raw io_uring QD1-16)
 *                + Layer-Major sequential scan + 48x4KiB Engram IQ4_NL random lookup
 *   3. overlap : Real concurrent NVMe io_uring (A55) + 4xA78C piece-wise expert compute across 40L
 *   4. npu     : Physical Hexagon v75 Q4_TILE32_DMA (all DS4.1 dense shapes) + Q6_TILE32_DMA
 *                lm_head [129280 x 5120] + Direct FP16 HMX (B=128)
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

#include "ds41_gguf.h"
#include "ds41_iouring.h"
#include "ds41_quants.h"
#include "q4_npu_cmd.h"
#include "q4_tile32.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void pin_cpu_mask(int c0, int c1) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = c0; c <= c1; c++) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void *alloc_4k(size_t sz) {
    void *p = NULL;
    size_t asz = (sz + 4095u) & ~(size_t)4095u;
    if (posix_memalign(&p, 4096, asz) != 0) return NULL;
    return p;
}

static inline float silu_limit10(float g, float u) {
    float sg = g / (1.0f + expf(-g));
    if (sg > 10.0f) sg = 10.0f;
    if (u > 10.0f) u = 10.0f;
    if (u < -10.0f) u = -10.0f;
    return sg * u;
}

static int read_exact_at(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = len;
    uint64_t cur = off;
    while (rem > 0) {
        ssize_t n = pread(fd, p, rem, (off_t)cur);
        if (n <= 0) return -1;
        p += n;
        cur += (uint64_t)n;
        rem -= (size_t)n;
    }
    return 0;
}

/* ============================================================================
 * 4-to-7 core big.LITTLE atomic spin-pool for expert compute (CPUs 0..3 A78C, 4..6 A55)
 * Uses dynamic row chunks (64 rows) so heterogeneous big/little cores load-balance!
 * ============================================================================ */
typedef struct {
    int qtype;
    const uint8_t *W;
    int M, K, B;
    const ds41_block_q8_k_t *xqs[8];
    float *ys[8];
    int kind; /* 0=standard GEMV/GEMM, 1=fused GU separate+SiLU+Q8K, 2=GU paired, 3=GU interleaved */
    int qtype2;
    const uint8_t *W2;
    ds41_block_q8_k_t *xq_mid;
    int blk_done[16];
} mat_job_t;

typedef struct {
    pthread_t th[8];
    int nthreads;
    volatile int stop;
    volatile uint64_t gen;
    volatile int done_cnt;
    volatile int next_row;
    mat_job_t job;
} a78_pool_t;

static void a78_exec_job_one(a78_pool_t *p) {
    mat_job_t j = p->job;
    if (j.kind == 0) {
        for (;;) {
            int r0 = __atomic_fetch_add(&p->next_row, 64, __ATOMIC_RELAXED);
            if (r0 >= j.M) break;
            int r1 = r0 + 64;
            if (r1 > j.M) r1 = j.M;
            if (j.B == 1) {
                ds41_gemv_iq_rows(j.qtype, j.W, r0, r1, j.K, j.xqs[0], j.ys[0]);
            } else {
                ds41_gemm_iq_rows_bN(j.qtype, j.W, r0, r1, j.K, j.B, j.xqs, j.ys);
            }
        }
    } else {
        const int nchunks = j.M / 64;
        float hbuf[DS41_QK_K];
        for (;;) {
            int ch = __atomic_fetch_add(&p->next_row, 1, __ATOMIC_RELAXED);
            if (ch >= nchunks) break;
            int r0 = ch * 64;
            if (j.kind == 1) {
                ds41_gemv_iq_rows(j.qtype,  j.W,  r0, r0 + 64, j.K, j.xqs[0], j.ys[0]);
                ds41_gemv_iq_rows(j.qtype2, j.W2, r0, r0 + 64, j.K, j.xqs[0], j.ys[1]);
            } else if (j.kind == 2) {
                ds41_gemv_iq_gu_paired_rows(j.qtype, j.W, j.W2, r0, r0 + 64, j.K, j.xqs[0], j.ys[0], j.ys[1]);
            } else if (j.kind == 3) {
                ds41_gemv_iq_gu_interleaved_rows(j.qtype, j.W, r0, r0 + 64, j.K, j.xqs[0], j.ys[0], j.ys[1]);
            }
            int b = ch >> 2;
            if (__atomic_fetch_add(&p->job.blk_done[b], 1, __ATOMIC_ACQ_REL) == 3) {
                int br0 = b * DS41_QK_K;
                for (int i = 0; i < DS41_QK_K; i++) hbuf[i] = silu_limit10(j.ys[0][br0 + i], j.ys[1][br0 + i]);
                ds41_quantize_q8_k(hbuf, &j.xq_mid[b], DS41_QK_K);
            }
        }
    }
}

static void *a78_worker_fn(void *arg) {
    a78_pool_t *p = (a78_pool_t *)arg;
    int tid = 0;
    pthread_t self = pthread_self();
    while (!__atomic_load_n(&p->nthreads, __ATOMIC_ACQUIRE)) __asm__ volatile("yield");
    for (int i = 0; i < p->nthreads - 1; i++) {
        if (pthread_equal(p->th[i], self)) { tid = i; break; }
    }
    pin_cpu_mask(tid, tid); /* CPUs 0..2 = Cortex-A78C workers; caller on CPU 3 = tid 3 (zero contention!) */

    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g;
        while ((g = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE)) == my_gen) {
            if (__atomic_load_n(&p->stop, __ATOMIC_RELAXED)) return NULL;
            __asm__ volatile("yield" ::: "memory");
        }
        my_gen = g;
        a78_exec_job_one(p);
        __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void a78_pool_init(a78_pool_t *p, int nt) {
    memset(p, 0, sizeof(*p));
    if (nt > 4) nt = 4;
    if (nt < 1) nt = 1;
    for (int i = 0; i < nt - 1; i++) pthread_create(&p->th[i], NULL, a78_worker_fn, p);
    __atomic_store_n(&p->nthreads, nt, __ATOMIC_RELEASE);
}

static void a78_pool_run(a78_pool_t *p, const mat_job_t *j) {
    p->job = *j;
    __atomic_store_n(&p->next_row, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done_cnt, 0, __ATOMIC_RELAXED);
    if (p->nthreads > 1) __atomic_fetch_add(&p->gen, 1, __ATOMIC_RELEASE);
    a78_exec_job_one(p);
    while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < p->nthreads - 1) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void a78_pool_destroy(a78_pool_t *p) {
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < p->nthreads - 1; i++) pthread_join(p->th[i], NULL);
}

/* ============================================================================
 * SUBTEST 1: CPU 4xA78C DOTPROD Correctness & Expert Compute Speed
 * ============================================================================ */
static void run_bench_cpu(ds41_gguf_index_t *idx, int nthreads) {
    printf("\n=== [EXP 1] 4xA78C ARMv8.2 DOTPROD: IQ1_M / IQ2_XXS / IQ2_XS Verification & Speed ===\n");
    a78_pool_t pool;
    a78_pool_init(&pool, nthreads);

    const int qtypes[3] = { DS41_TYPE_IQ1_M, DS41_TYPE_IQ2_XXS, DS41_TYPE_IQ2_XS };
    const char *qnames[3] = { "IQ1_M (1.75bpw)", "IQ2_XXS (2.06bpw)", "IQ2_XS (2.31bpw)" };

    float *x_in[3], *y_g[3], *y_u[3], *y_d[3], *h_mid[3];
    ds41_block_q8_k_t *xq_in[3], *xq_mid[3];
    for (int b = 0; b < 3; b++) {
        x_in[b]   = (float *)alloc_4k(DS41_H * sizeof(float));
        y_g[b]    = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
        y_u[b]    = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
        h_mid[b]  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
        y_d[b]    = (float *)alloc_4k(DS41_H * sizeof(float));
        xq_in[b]  = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
        xq_mid[b] = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
        for (int i = 0; i < DS41_H; i++) x_in[b][i] = sinf((float)(i * 13 + b * 71) * 0.017f) * 0.6f;
        ds41_quantize_q8_k(x_in[b], xq_in[b], DS41_H);
    }

    float *row_f32 = (float *)alloc_4k(DS41_H * sizeof(float));

    for (int qi = 0; qi < 3; qi++) {
        int qt = qtypes[qi];
        /* Locate a real loaded expert matrix of this qtype (gate or down) */
        int found_l = -1, found_k = -1;
        for (int l = 0; l < DS41_N_LAYERS && found_l < 0; l++) {
            for (int k = 0; k < 3; k++) {
                if (idx->exp_banks[l][k].shard_idx >= 0 && (int)idx->exp_banks[l][k].qtype == qt) {
                    found_l = l; found_k = k; break;
                }
            }
        }
        size_t sz_gu = ds41_type_row_bytes(qt, DS41_H) * DS41_MOE_INTER;
        size_t sz_dn = ds41_type_row_bytes(qt, DS41_MOE_INTER) * DS41_H;
        uint8_t *w_g = (uint8_t *)alloc_4k(sz_gu);
        uint8_t *w_u = (uint8_t *)alloc_4k(sz_gu);
        uint8_t *w_d = (uint8_t *)alloc_4k(sz_dn);

        if (found_l >= 0) {
            ds41_exp_bank_t *eb = &idx->exp_banks[found_l][found_k];
            int fd = idx->fds_buf[eb->shard_idx];
            if (found_k < 2) {
                read_exact_at(fd, w_g, sz_gu, eb->base_offset);
                read_exact_at(fd, w_u, sz_gu, eb->base_offset + eb->exp_stride);
                memcpy(w_d, w_g, sz_dn); /* same bytes/blocks for timing */
            } else {
                read_exact_at(fd, w_d, sz_dn, eb->base_offset);
                memcpy(w_g, w_d, sz_gu);
                memcpy(w_u, w_d, sz_gu);
            }
            printf("  [%s] Real weights from blk.%d.%s (1 expert = %.2f MB)\n",
                   qnames[qi], found_l, found_k == 0 ? "gate" : (found_k == 1 ? "up" : "down"),
                   (double)(sz_gu * 2 + sz_dn) / 1e6);
        } else {
            srand(42 + qi);
            for (size_t i = 0; i < sz_gu; i++) w_g[i] = (uint8_t)(rand() & 0xff);
            memcpy(w_u, w_g, sz_gu);
            memcpy(w_d, w_g, sz_dn);
            printf("  [%s] Synthetic weights (shard not yet present, 1 expert = %.2f MB)\n",
                   qnames[qi], (double)(sz_gu * 2 + sz_dn) / 1e6);
        }

        /* 1. Exact numerical parity check on first 64 rows vs scalar FP32 dequant */
        const int check_rows = 64;
        size_t rb = ds41_type_row_bytes(qt, DS41_H);
        double dot_ab = 0, na = 0, nb = 0, max_e = 0, max_r = 0;
        ds41_gemv_iq_rows(qt, w_g, 0, check_rows, DS41_H, xq_in[0], y_g[0]);
        for (int r = 0; r < check_rows; r++) {
            const uint8_t *rp = w_g + (size_t)r * rb;
            if (qt == DS41_TYPE_IQ1_M) ds41_dequant_iq1_m(rp, row_f32, DS41_H);
            else if (qt == DS41_TYPE_IQ2_XXS) ds41_dequant_iq2_xxs(rp, row_f32, DS41_H);
            else ds41_dequant_iq2_xs(rp, row_f32, DS41_H);
            double ref = 0.0;
            for (int c = 0; c < DS41_H; c++) ref += (double)row_f32[c] * (double)x_in[0][c];
            double got = (double)y_g[0][r];
            double e = fabs(ref - got);
            if (e > max_e) max_e = e;
            if (fabs(ref) > max_r) max_r = fabs(ref);
            dot_ab += ref * got; na += ref * ref; nb += got * got;
        }
        double cos_s = dot_ab / (sqrt(na) * sqrt(nb) + 1e-12);
        double rel_pct = max_r > 1e-6 ? (100.0 * max_e / max_r) : 0.0;
        printf("    Parity (64 rows vs FP32 dequant): cos=%.6f rel=%.3f%% [%s]\n",
               cos_s, rel_pct, cos_s > 0.999 ? "PASS" : "WARN");

        /* 2. Benchmark full expert (gate + up + SwiGLU + down) for B = 1, 2, 3 */
        const double exp_mb = (double)(sz_gu * 2 + sz_dn) / 1e6;
        const int iters = 15;
        for (int B = 1; B <= 3; B++) {
            /* Warmup */
            mat_job_t jg = { qt, w_g, DS41_MOE_INTER, DS41_H, B, {xq_in[0], xq_in[1], xq_in[2], NULL}, {y_g[0], y_g[1], y_g[2], NULL}, 0, 0, NULL, NULL, {0} };
            mat_job_t ju = { qt, w_u, DS41_MOE_INTER, DS41_H, B, {xq_in[0], xq_in[1], xq_in[2], NULL}, {y_u[0], y_u[1], y_u[2], NULL}, 0, 0, NULL, NULL, {0} };
            mat_job_t jd = { qt, w_d, DS41_H, DS41_MOE_INTER, B, {xq_mid[0], xq_mid[1], xq_mid[2], NULL}, {y_d[0], y_d[1], y_d[2], NULL}, 0, 0, NULL, NULL, {0} };
            a78_pool_run(&pool, &jg);
            a78_pool_run(&pool, &ju);
            for (int b = 0; b < B; b++) {
                for (int i = 0; i < DS41_MOE_INTER; i++) h_mid[b][i] = silu_limit10(y_g[b][i], y_u[b][i]);
                ds41_quantize_q8_k(h_mid[b], xq_mid[b], DS41_MOE_INTER);
            }
            a78_pool_run(&pool, &jd);

            double t0 = now_us();
            for (int it = 0; it < iters; it++) {
                a78_pool_run(&pool, &jg);
                a78_pool_run(&pool, &ju);
                for (int b = 0; b < B; b++) {
                    for (int i = 0; i < DS41_MOE_INTER; i++) h_mid[b][i] = silu_limit10(y_g[b][i], y_u[b][i]);
                    ds41_quantize_q8_k(h_mid[b], xq_mid[b], DS41_MOE_INTER);
                }
                a78_pool_run(&pool, &jd);
            }
            double ms = (now_us() - t0) / (iters * 1000.0);
            double bw_gbs = (exp_mb / 1000.0) / (ms / 1000.0);
            printf("    B=%d (%dT A78C): %.3f ms/expert  (eff weight BW = %5.2f GB/s, 120-exp=%.0f ms)\n",
                   B, nthreads, ms, bw_gbs, ms * 120.0);
        }
        /* 3. Benchmark 100% bit-exact LUT-free RAM-cache unpacked format (T2_IQ1M / T3_IQ2) on 4xA78C! */
        {
            int fast_qt = (qt == DS41_TYPE_IQ1_M) ? DS41_TYPE_T2_IQ1M : DS41_TYPE_T3_IQ2;
            size_t bsz = (qt == DS41_TYPE_IQ1_M) ? sizeof(ds41_block_t2_iq1m_t) : sizeof(ds41_block_t3_iq2_t);
            int nblk_gu = (DS41_MOE_INTER * DS41_H) / DS41_QK_K;
            int nblk_dn = (DS41_H * DS41_MOE_INTER) / DS41_QK_K;
            uint8_t *fg = (uint8_t *)alloc_4k((size_t)nblk_gu * bsz);
            uint8_t *fu = (uint8_t *)alloc_4k((size_t)nblk_gu * bsz);
            uint8_t *fd = (uint8_t *)alloc_4k((size_t)nblk_dn * bsz);

            double tu0 = now_us();
            if (qt == DS41_TYPE_IQ1_M) {
                ds41_unpack_iq1m_to_t2(w_g, (ds41_block_t2_iq1m_t *)fg, nblk_gu);
                ds41_unpack_iq1m_to_t2(w_u, (ds41_block_t2_iq1m_t *)fu, nblk_gu);
                ds41_unpack_iq1m_to_t2(w_d, (ds41_block_t2_iq1m_t *)fd, nblk_dn);
            } else if (qt == DS41_TYPE_IQ2_XXS) {
                ds41_unpack_iq2xxs_to_t3(w_g, (ds41_block_t3_iq2_t *)fg, nblk_gu);
                ds41_unpack_iq2xxs_to_t3(w_u, (ds41_block_t3_iq2_t *)fu, nblk_gu);
                ds41_unpack_iq2xxs_to_t3(w_d, (ds41_block_t3_iq2_t *)fd, nblk_dn);
            } else {
                ds41_unpack_iq2xs_to_t3(w_g, (ds41_block_t3_iq2_t *)fg, nblk_gu);
                ds41_unpack_iq2xs_to_t3(w_u, (ds41_block_t3_iq2_t *)fu, nblk_gu);
                ds41_unpack_iq2xs_to_t3(w_d, (ds41_block_t3_iq2_t *)fd, nblk_dn);
            }
            double unpack_1t_ms = (now_us() - tu0) / 1000.0;

            /* Exact parity check vs FP32 dequant on 64 rows */
            ds41_gemv_iq_rows(fast_qt, fg, 0, check_rows, DS41_H, xq_in[0], y_g[0]);
            double d2 = 0, a2 = 0, b2 = 0, me2 = 0, mr2 = 0;
            for (int r = 0; r < check_rows; r++) {
                const uint8_t *rp = w_g + (size_t)r * rb;
                if (qt == DS41_TYPE_IQ1_M) ds41_dequant_iq1_m(rp, row_f32, DS41_H);
                else if (qt == DS41_TYPE_IQ2_XXS) ds41_dequant_iq2_xxs(rp, row_f32, DS41_H);
                else ds41_dequant_iq2_xs(rp, row_f32, DS41_H);
                double ref = 0.0;
                for (int c = 0; c < DS41_H; c++) ref += (double)row_f32[c] * (double)x_in[0][c];
                double got = (double)y_g[0][r];
                double e = fabs(ref - got);
                if (e > me2) me2 = e;
                if (fabs(ref) > mr2) mr2 = fabs(ref);
                d2 += ref * got; a2 += ref * ref; b2 += got * got;
            }
            double cs2 = d2 / (sqrt(a2) * sqrt(b2) + 1e-12);
            double fast_mb = (double)((size_t)(nblk_gu * 2 + nblk_dn) * bsz) / 1e6;
            printf("    [LUT-FREE %s %.2f MB] Parity cos=%.6f rel=%.3f%% [%s] (1T unpack=%.2f ms)\n",
                   qt == DS41_TYPE_IQ1_M ? "T2_IQ1M" : "T3_IQ2", fast_mb,
                   cs2, mr2 > 1e-6 ? (100.0 * me2 / mr2) : 0.0, cs2 > 0.999 ? "PASS" : "FAIL", unpack_1t_ms);

            for (int B = 1; B <= 3; B++) {
                mat_job_t jg = { fast_qt, fg, DS41_MOE_INTER, DS41_H, B, {xq_in[0], xq_in[1], xq_in[2], NULL}, {y_g[0], y_g[1], y_g[2], NULL}, 0, 0, NULL, NULL, {0} };
                mat_job_t ju = { fast_qt, fu, DS41_MOE_INTER, DS41_H, B, {xq_in[0], xq_in[1], xq_in[2], NULL}, {y_u[0], y_u[1], y_u[2], NULL}, 0, 0, NULL, NULL, {0} };
                mat_job_t jd = { fast_qt, fd, DS41_H, DS41_MOE_INTER, B, {xq_mid[0], xq_mid[1], xq_mid[2], NULL}, {y_d[0], y_d[1], y_d[2], NULL}, 0, 0, NULL, NULL, {0} };
                a78_pool_run(&pool, &jg); a78_pool_run(&pool, &ju); a78_pool_run(&pool, &jd);
                double t0 = now_us();
                for (int it = 0; it < iters; it++) {
                    a78_pool_run(&pool, &jg);
                    a78_pool_run(&pool, &ju);
                    for (int b = 0; b < B; b++) {
                        for (int i = 0; i < DS41_MOE_INTER; i++) h_mid[b][i] = silu_limit10(y_g[b][i], y_u[b][i]);
                        ds41_quantize_q8_k(h_mid[b], xq_mid[b], DS41_MOE_INTER);
                    }
                    a78_pool_run(&pool, &jd);
                }
                double ms = (now_us() - t0) / (iters * 1000.0);
                printf("      LUT-FREE B=%d (%dT A78C): %.3f ms/expert  (eff BW=%5.2f GB/s, 120-exp=%.0f ms, 240-exp=%.0f ms)\n",
                       B, nthreads, ms, (fast_mb / 1000.0) / (ms / 1000.0), ms * 120.0, ms * 240.0);
            }
            free(fg); free(fu); free(fd);
        }
        free(w_g); free(w_u); free(w_d);
    }

    free(row_f32);
    for (int b = 0; b < 3; b++) {
        free(x_in[b]); free(y_g[b]); free(y_u[b]); free(h_mid[b]); free(y_d[b]);
        free(xq_in[b]); free(xq_mid[b]);
    }
    a78_pool_destroy(&pool);
}

/* ============================================================================
 * SUBTEST 2: NVMe O_DIRECT io_uring vs multi-thread pread on real 8.62 MB experts
 * ============================================================================ */
typedef struct {
    int fd;
    uint64_t off_aligned;
    uint32_t len_aligned;
    uint32_t lead_pad;
    uint32_t raw_len;
    int layer;
    int exp_id;
    int kind; /* 0=gate, 1=up, 2=down */
    int qtype;
} slice_req_t;

typedef struct {
    const slice_req_t *reqs;
    int n_reqs;
    int *cursor;
    uint8_t *buf;
    size_t buf_sz;
    int cpu_id;
} pread_arg_t;

static void *pread_worker(void *arg) {
    pread_arg_t *a = (pread_arg_t *)arg;
    pin_cpu_mask(a->cpu_id, a->cpu_id);
    for (;;) {
        int i = __atomic_fetch_add(a->cursor, 1, __ATOMIC_RELAXED);
        if (i >= a->n_reqs) break;
        const slice_req_t *r = &a->reqs[i];
        ssize_t n = pread(r->fd, a->buf, r->len_aligned, (off_t)r->off_aligned);
        if (n != (ssize_t)r->len_aligned) {
            fprintf(stderr, "pread short/err i=%d got=%zd expect=%u errno=%d\n", i, n, r->len_aligned, errno);
            break;
        }
    }
    return NULL;
}

static int build_real_slice_list(ds41_gguf_index_t *idx, slice_req_t *out, int max_exps, int sequential) {
    int avail_layers[DS41_N_LAYERS], n_avail = 0;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        if (idx->exp_banks[l][0].shard_idx >= 0 &&
            idx->exp_banks[l][1].shard_idx >= 0 &&
            idx->exp_banks[l][2].shard_idx >= 0) {
            avail_layers[n_avail++] = l;
        }
    }
    if (n_avail == 0) return 0;

    uint32_t rng = 0x9e3779b9u;
    int cnt = 0;
    for (int e_i = 0; e_i < max_exps; e_i++) {
        int l = avail_layers[e_i % n_avail];
        int eid;
        if (sequential) {
            eid = (e_i / n_avail) % DS41_N_EXPERTS;
        } else {
            rng = rng * 1664525u + 1013904223u;
            eid = (int)((rng >> 16) % DS41_N_EXPERTS);
        }
        for (int k = 0; k < 3; k++) {
            const ds41_exp_bank_t *eb = &idx->exp_banks[l][k];
            uint64_t raw_off = eb->base_offset + (uint64_t)eid * eb->exp_stride;
            uint64_t al_off  = raw_off & ~(uint64_t)4095u;
            uint32_t lead    = (uint32_t)(raw_off - al_off);
            uint32_t al_len  = (uint32_t)((lead + eb->exp_stride + 4095u) & ~(uint64_t)4095u);
            out[cnt++] = (slice_req_t){
                .fd = idx->fds_direct[eb->shard_idx],
                .off_aligned = al_off,
                .len_aligned = al_len,
                .lead_pad = lead,
                .raw_len = (uint32_t)eb->exp_stride,
                .layer = l, .exp_id = eid, .kind = k, .qtype = (int)eb->qtype
            };
        }
    }
    return cnt;
}

static void run_bench_io(ds41_gguf_index_t *idx) {
    printf("\n=== [EXP 2] NVMe O_DIRECT: Real 8.62 MB 3-Slice Experts (pread vs raw io_uring) ===\n");
    const int n_exps = 120; /* 40L x 3 misses (~1.03 GB) */
    slice_req_t *reqs_rand = (slice_req_t *)malloc((size_t)n_exps * 3u * sizeof(slice_req_t));
    slice_req_t *reqs_seq  = (slice_req_t *)malloc((size_t)n_exps * 3u * sizeof(slice_req_t));
    int n_rand = build_real_slice_list(idx, reqs_rand, n_exps, 0);
    int n_seq  = build_real_slice_list(idx, reqs_seq,  n_exps, 1);
    if (n_rand == 0) {
        printf("  [SKIP] No complete routed-expert layers loaded in --dir yet.\n");
        free(reqs_rand); free(reqs_seq);
        return;
    }

    uint64_t total_bytes = 0;
    size_t max_slice = 0;
    for (int i = 0; i < n_rand; i++) {
        total_bytes += reqs_rand[i].len_aligned;
        if (reqs_rand[i].len_aligned > max_slice) max_slice = reqs_rand[i].len_aligned;
    }
    printf("  Workload: %d experts (%d slices, %.3f GB aligned O_DIRECT, max slice %.2f MiB)\n",
           n_exps, n_rand, (double)total_bytes / 1e9, (double)max_slice / 1048576.0);

    /* A. Multi-thread pread O_DIRECT on A55 cores 4..7 */
    const int pthreads_list[3] = { 1, 2, 4 };
    for (int pi = 0; pi < 3; pi++) {
        int nt = pthreads_list[pi];
        pthread_t th[4];
        pread_arg_t args[4];
        int cursor = 0;
        for (int t = 0; t < nt; t++) {
            args[t] = (pread_arg_t){ reqs_rand, n_rand, &cursor, (uint8_t *)alloc_4k(max_slice), max_slice, 4 + t };
        }
        double t0 = now_us();
        for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, pread_worker, &args[t]);
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        double ms = (now_us() - t0) / 1000.0;
        printf("  [pread  O_DIRECT random %dT A55] %6.1f ms -> %5.3f GB/s\n",
               nt, ms, ((double)total_bytes / 1e9) / (ms / 1000.0));
        for (int t = 0; t < nt; t++) free(args[t].buf);
    }

    /* B. Raw Linux io_uring O_DIRECT (1 thread on A55) at QD=1,2,4,8,12,16 */
    ds41_uring_t ring;
    int rc = ds41_uring_init(&ring, 64);
    if (rc != 0) {
        printf("  [io_uring] init failed rc=%d (%s)\n", rc, strerror(-rc));
    } else {
        pin_cpu_mask(4, 7);
        const int qds[] = { 1, 2, 4, 8, 12, 16 };
        uint8_t *slot_bufs[16];
        for (int s = 0; s < 16; s++) slot_bufs[s] = (uint8_t *)alloc_4k(max_slice);

        for (int mode = 0; mode < 2; mode++) {
            const slice_req_t *reqs = (mode == 0) ? reqs_rand : reqs_seq;
            const int n_req = (mode == 0) ? n_rand : n_seq;
            uint64_t tot_b = 0;
            for (int i = 0; i < n_req; i++) tot_b += reqs[i].len_aligned;
            for (int qi = 0; qi < 6; qi++) {
                int qd = qds[qi];
                if (mode == 1 && (qd != 4 && qd != 8 && qd != 16)) continue;
                int next_i = 0, inflight = 0, bad = 0;
                double t0 = now_us();
                while (next_i < n_req || inflight > 0) {
                    while (inflight < qd && next_i < n_req) {
                        int slot = next_i % qd;
                        const slice_req_t *r = &reqs[next_i];
                        ds41_uring_prep_read(&ring, r->fd, slot_bufs[slot], r->len_aligned,
                                             r->off_aligned, (uint64_t)next_i);
                        next_i++;
                        inflight++;
                    }
                    ds41_uring_submit(&ring, 1u);
                    uint64_t ud = 0; int32_t res = 0;
                    while (ds41_uring_peek_cqe(&ring, &ud, &res)) {
                        if (res != (int32_t)reqs[ud].len_aligned) bad++;
                        inflight--;
                    }
                }
                double ms = (now_us() - t0) / 1000.0;
                printf("  [io_uring O_DIRECT %-6s QD=%2d] %6.1f ms -> %5.3f GB/s (err=%d)\n",
                       mode == 0 ? "random" : "seq", qd, ms, ((double)tot_b / 1e9) / (ms / 1000.0), bad);
            }
        }

        /* C. Engram IQ4_NL 48 x 4 KiB random io_uring lookup (1 decode token) */
        if (idx->engram_fd_direct >= 0 && idx->engram_nrows > 0) {
            uint8_t *ebuf = (uint8_t *)alloc_4k(48u * 4096u);
            uint32_t rng = 0x13579bdfu;
            const int reps = 50;
            double sum_us = 0.0;
            for (int rep = 0; rep < reps; rep++) {
                double t0 = now_us();
                int next_i = 0, inflight = 0;
                while (next_i < 48 || inflight > 0) {
                    while (inflight < 16 && next_i < 48) {
                        rng = rng * 1664525u + 1013904223u;
                        uint64_t row = ((uint64_t)rng * idx->engram_nrows) >> 32;
                        uint64_t off = (idx->engram_data_off + row * 144u) & ~(uint64_t)4095u;
                        ds41_uring_prep_read(&ring, idx->engram_fd_direct, ebuf + (size_t)next_i * 4096u,
                                             4096u, off, (uint64_t)next_i);
                        next_i++; inflight++;
                    }
                    ds41_uring_submit(&ring, 1u);
                    uint64_t ud = 0; int32_t res = 0;
                    while (ds41_uring_peek_cqe(&ring, &ud, &res)) inflight--;
                }
                sum_us += (now_us() - t0);
            }
            printf("  [Engram IQ4_NL 48x4KiB io_uring QD=16] avg %.2f ms/token (across %d reps, %.1f GB table)\n",
                   (sum_us / reps) / 1000.0, reps, (double)(idx->engram_nrows * 144ull) / 1e9);
            free(ebuf);
        } else {
            printf("  [Engram IQ4_NL] file not yet present (skipped)\n");
        }

        for (int s = 0; s < 16; s++) free(slot_bufs[s]);
        ds41_uring_destroy(&ring);
    }

    free(reqs_rand);
    free(reqs_seq);
}

/* ============================================================================
 * SUBTEST 3: Concurrent NVMe io_uring (A55) + 4xA78C Piece-wise MoE Simulation
 * ============================================================================ */
typedef struct {
    slice_req_t slices[3]; /* gate, up, down */
    uint8_t *buf[3];
    int ready_mask; /* bit 0=gate, 1=up, 2=down */
} cold_exp_slot_t;

typedef struct {
    ds41_uring_t *ring;
    cold_exp_slot_t *slots;
    int n_miss;
    int qd;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int all_done;
} io_feeder_t;

static void *io_feeder_thread(void *arg) {
    io_feeder_t *f = (io_feeder_t *)arg;
    pin_cpu_mask(4, 4); /* A55 core 4 */
    /* Submit all gate slices first, then up, then down -> earliest gate compute start! */
    int total_s = f->n_miss * 3;
    int next_s = 0, inflight = 0;
    while (next_s < total_s || inflight > 0) {
        while (inflight < f->qd && next_s < total_s) {
            /* Order: exp 0 gate, exp 0 up, exp 1 gate, exp 1 up, ..., then downs (or per-expert g->u->d) */
            int ei = next_s / 3;
            int ki = next_s % 3;
            const slice_req_t *r = &f->slots[ei].slices[ki];
            ds41_uring_prep_read(f->ring, r->fd, f->slots[ei].buf[ki], r->len_aligned,
                                 r->off_aligned, (uint64_t)next_s);
            next_s++;
            inflight++;
        }
        ds41_uring_submit(f->ring, 1u);
        uint64_t ud = 0; int32_t res = 0;
        while (ds41_uring_peek_cqe(f->ring, &ud, &res)) {
            int ei = (int)(ud / 3);
            int ki = (int)(ud % 3);
            pthread_mutex_lock(&f->mu);
            f->slots[ei].ready_mask |= (1 << ki);
            pthread_cond_broadcast(&f->cv);
            pthread_mutex_unlock(&f->mu);
            inflight--;
        }
    }
    pthread_mutex_lock(&f->mu);
    f->all_done = 1;
    pthread_cond_broadcast(&f->cv);
    pthread_mutex_unlock(&f->mu);
    return NULL;
}

static void run_bench_overlap(ds41_gguf_index_t *idx, int nthreads) {
    printf("\n=== [EXP 3] Real Concurrent NVMe io_uring (A55) + 4xA78C Piece-wise MoE (40L Equivalent) ===\n");
    slice_req_t all_s[240 * 3];
    int n_s = build_real_slice_list(idx, all_s, 240, 0);
    if (n_s < 60 * 3) {
        printf("  [SKIP] Not enough routed-expert layers loaded yet.\n");
        return;
    }

    ds41_uring_t ring;
    if (ds41_uring_init(&ring, 64) != 0) { printf("  [SKIP] io_uring init failed\n"); return; }

    a78_pool_t pool;
    a78_pool_init(&pool, nthreads);

    /* Preload 6 RAM-hit experts from real shards */
    size_t max_slice = 0;
    for (int i = 0; i < n_s; i++) if (all_s[i].len_aligned > max_slice) max_slice = all_s[i].len_aligned;

    uint8_t *ram_buf[6][3];
    int ram_qt[6][3];
    for (int e = 0; e < 6; e++) {
        for (int k = 0; k < 3; k++) {
            ram_buf[e][k] = (uint8_t *)alloc_4k(max_slice);
            const slice_req_t *r = &all_s[e * 3 + k];
            pread(r->fd, ram_buf[e][k], r->len_aligned, (off_t)r->off_aligned);
            ram_qt[e][k] = r->qtype;
        }
    }
    cold_exp_slot_t cold[6];
    for (int e = 0; e < 6; e++)
        for (int k = 0; k < 3; k++) cold[e].buf[k] = (uint8_t *)alloc_4k(max_slice);

    float *x_f = (float *)alloc_4k(DS41_H * sizeof(float));
    float *yg  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *yu  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *hm  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *yd  = (float *)alloc_4k(DS41_H * sizeof(float));
    ds41_block_q8_k_t *xq = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *hq = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    for (int i = 0; i < DS41_H; i++) x_f[i] = sinf((float)i * 0.031f) * 0.5f;
    ds41_quantize_q8_k(x_f, xq, DS41_H);

    /* Test realistic (k, n_miss_per_layer) pairs over 20 layers, scaled x2 to 40L */
    const struct { int k; int miss; const char *label; } cases[] = {
        { 6, 4, "k=6, hit=33% (cold/topic-switch)" },
        { 6, 3, "k=6, hit=50% (warm steady)      " },
        { 6, 2, "k=6, hit=67% (high-hit / Coder) " },
        { 5, 2, "k=5, hit=60% (LUMI drop-1)      " },
        { 4, 2, "k=4, hit=50% (Eq.4 fast)        " },
    };

    const int n_sim_layers = 20;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        int k_act = cases[ci].k;
        int n_miss = cases[ci].miss;
        int n_hit = k_act - n_miss;
        uint64_t bytes_read = 0;
        double t0 = now_us();

        for (int l = 0; l < n_sim_layers; l++) {
            for (int m = 0; m < n_miss; m++) {
                int idx_e = (l * n_miss + m) % (n_s / 3);
                cold[m].ready_mask = 0;
                for (int s = 0; s < 3; s++) {
                    cold[m].slices[s] = all_s[idx_e * 3 + s];
                    bytes_read += cold[m].slices[s].len_aligned;
                }
            }

            io_feeder_t feeder;
            feeder.ring = &ring; feeder.slots = cold; feeder.n_miss = n_miss;
            feeder.qd = 8; feeder.all_done = 0;
            pthread_mutex_init(&feeder.mu, NULL);
            pthread_cond_init(&feeder.cv, NULL);
            pthread_t io_th;
            pthread_create(&io_th, NULL, io_feeder_thread, &feeder);

            /* 1. Immediately compute RAM-hit experts on 4xA78C while NVMe reads cold experts! */
            for (int h = 0; h < n_hit; h++) {
                mat_job_t jg = { .qtype = ram_qt[h][0], .W = ram_buf[h][0] + all_s[h*3+0].lead_pad, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq}, .ys = {yg} };
                mat_job_t ju = { .qtype = ram_qt[h][1], .W = ram_buf[h][1] + all_s[h*3+1].lead_pad, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq}, .ys = {yu} };
                a78_pool_run(&pool, &jg);
                a78_pool_run(&pool, &ju);
                for (int i = 0; i < DS41_MOE_INTER; i++) hm[i] = silu_limit10(yg[i], yu[i]);
                ds41_quantize_q8_k(hm, hq, DS41_MOE_INTER);
                mat_job_t jd = { .qtype = ram_qt[h][2], .W = ram_buf[h][2] + all_s[h*3+2].lead_pad, .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {hq}, .ys = {yd} };
                a78_pool_run(&pool, &jd);
            }

            /* 2. Piece-wise stream cold experts as slices land (gate -> up+SwiGLU -> down) */
            for (int m = 0; m < n_miss; m++) {
                pthread_mutex_lock(&feeder.mu);
                while (!(cold[m].ready_mask & 1)) pthread_cond_wait(&feeder.cv, &feeder.mu);
                pthread_mutex_unlock(&feeder.mu);
                mat_job_t jg = { .qtype = cold[m].slices[0].qtype, .W = cold[m].buf[0] + cold[m].slices[0].lead_pad, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq}, .ys = {yg} };
                a78_pool_run(&pool, &jg);

                pthread_mutex_lock(&feeder.mu);
                while (!(cold[m].ready_mask & 2)) pthread_cond_wait(&feeder.cv, &feeder.mu);
                pthread_mutex_unlock(&feeder.mu);
                mat_job_t ju = { .qtype = cold[m].slices[1].qtype, .W = cold[m].buf[1] + cold[m].slices[1].lead_pad, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq}, .ys = {yu} };
                a78_pool_run(&pool, &ju);
                for (int i = 0; i < DS41_MOE_INTER; i++) hm[i] = silu_limit10(yg[i], yu[i]);
                ds41_quantize_q8_k(hm, hq, DS41_MOE_INTER);

                pthread_mutex_lock(&feeder.mu);
                while (!(cold[m].ready_mask & 4)) pthread_cond_wait(&feeder.cv, &feeder.mu);
                pthread_mutex_unlock(&feeder.mu);
                mat_job_t jd = { .qtype = cold[m].slices[2].qtype, .W = cold[m].buf[2] + cold[m].slices[2].lead_pad, .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {hq}, .ys = {yd} };
                a78_pool_run(&pool, &jd);
            }

            pthread_join(io_th, NULL);
            pthread_mutex_destroy(&feeder.mu);
            pthread_cond_destroy(&feeder.cv);
        }

        double ms_20l = (now_us() - t0) / 1000.0;
        double ms_40l = ms_20l * (40.0 / n_sim_layers);
        double gb_40l = ((double)bytes_read / 1e9) * (40.0 / n_sim_layers);
        printf("  [%s] 40L MoE = %6.1f ms/tok (SSD %.2f GB/tok, eff %.2f GB/s)\n",
               cases[ci].label, ms_40l, gb_40l, gb_40l / (ms_40l / 1000.0));
    }

    for (int e = 0; e < 6; e++)
        for (int k = 0; k < 3; k++) { free(ram_buf[e][k]); free(cold[e].buf[k]); }
    free(x_f); free(yg); free(yu); free(hm); free(yd); free(xq); free(hq);
    a78_pool_destroy(&pool);
    ds41_uring_destroy(&ring);
}

/* ============================================================================
 * SUBTEST 4: Physical Hexagon v75 NPU DS4.1 Dense Trunk & Q6 lm_head Benchmark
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

static int (*g_dq_write)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
static int (*g_dq_read)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
static int (*g_dq_read_nb)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);

static q4_npu_resp_t npu_call_bufs(dspqueue_t q, const q4_npu_cmd_t *cmd, struct q4_dq_buffer *txb, uint32_t ntx) {
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (ntx ? Q4_DQ_PKT_BUFFERS : 0u);
    g_dq_write(q, fl, ntx, ntx ? txb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    if (g_dq_read_nb) {
        for (int spin = 0; spin < 100000; spin++) {
            rc = g_dq_read_nb(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
            if (rc == 0) break;
            __asm__ volatile("yield" ::: "memory");
        }
    }
    if (rc != 0) rc = g_dq_read(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    if (rc != 0) resp.status = -9999;
    return resp;
}

static q4_npu_resp_t npu_call(dspqueue_t q, const q4_npu_cmd_t *cmd, int io_fd, uint32_t x_off, uint32_t x_sz) {
    struct q4_dq_buffer txb = { (uint32_t)io_fd, x_sz, x_off, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    return npu_call_bufs(q, cmd, x_sz ? &txb : NULL, x_sz ? 1 : 0);
}

static void run_bench_npu(void) {
    printf("\n=== [EXP 4] Physical Hexagon v75 NPU: DS4.1 Dense Q4_TILE32_DMA & Q6_TILE32_DMA lm_head (K=5120) ===\n");
    void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("  [SKIP] libcdsprpc not found\n"); return; }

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
    g_dq_write   = dlsym(lib, "dspqueue_write");
    g_dq_read    = dlsym(lib, "dspqueue_read");
    g_dq_read_nb = dlsym(lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) { printf("  unsigned pd fail\n"); return; }
    remote_handle64 h = 0;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) { printf("  h_open fail\n"); return; }

    rpcmem_init();
    uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    int io_fd = rpcmem_to_fd(io_buf);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) { printf("  io mmap fail\n"); return; }

    dspqueue_t q = NULL; uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
    dq_export(q, &qid);
    uint32_t *in = rpcmem_alloc(25, 1, 64), *out = rpcmem_alloc(25, 1, 64);
    in[0] = (uint32_t)(qid & 0xffffffffu); in[1] = (uint32_t)(qid >> 32);
    in[2] = (uint32_t)io_fd; in[3] = Q4_NPU_IO_TOTAL;
    in[4] = Q4_HMX_FP16;
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
    printf("  [NPU INIT] threads=%u vtcm=%.1fMB pwr=0x%x dq=0x%x\n",
           out[0], out[1] / 1048576.0, out[2], out[3]);

    /* Allocate 96 MiB for 1 full DS4.1 layer Q4_TILE32_DMA (~86.9 MiB) + 3 chunks <=240 MiB for full Q6 lm_head (512.9 MiB).
     * Keeping every rpcmem chunk strictly < 256 MiB avoids FastRPC SMMU 512 MiB IOVA bucket rounding! */
    const size_t dense_sz = 96u * 1024u * 1024u;
    const uint32_t lm_rows[3] = { 57344u, 57344u, 14592u }; /* sum = 129,280 */
    const uint32_t lm_base[3] = { 0u, 57344u, 114688u };
    const size_t lm_sz[3] = {
        q6_tile32_mat_bytes(lm_rows[0], 5120u), /* 227.50 MiB */
        q6_tile32_mat_bytes(lm_rows[1], 5120u), /* 227.50 MiB */
        q6_tile32_mat_bytes(lm_rows[2], 5120u), /*  57.89 MiB */
    };
    uint8_t *dense_buf = rpcmem_alloc(25, 1, (int)dense_sz);
    uint8_t *lm_buf[3] = {
        rpcmem_alloc(25, 1, (int)lm_sz[0]),
        rpcmem_alloc(25, 1, (int)lm_sz[1]),
        rpcmem_alloc(25, 1, (int)lm_sz[2]),
    };
    if (!dense_buf || !lm_buf[0] || !lm_buf[1] || !lm_buf[2]) { printf("  rpcmem_alloc fail\n"); return; }

    /* Fill with deterministic non-zero valid BF16 scales/weights */
    memset(dense_buf, 0x35, dense_sz);
    for (int c = 0; c < 3; c++) memset(lm_buf[c], 0x35, lm_sz[c]);
    /* Set clean small BF16 scales (0x3c00 = 0.0078125f, bias -0.0078125f) so values stay finite */
    for (size_t off = 1024; off + 128 <= dense_sz; off += Q4_T32_GRP_BYTES) {
        uint16_t *sb = (uint16_t *)(dense_buf + off);
        for (int i = 0; i < 32; i++) { sb[i] = 0x3c00u; sb[32 + i] = 0xbc00u; }
    }
    for (int c = 0; c < 3; c++) {
        for (size_t off = 1536; off + 128 <= lm_sz[c]; off += Q6_T32_GRP_BYTES) {
            uint16_t *sb = (uint16_t *)(lm_buf[c] + off);
            for (int i = 0; i < 32; i++) { sb[i] = 0x3b00u; sb[32 + i] = 0xbb00u; } /* ~0.00195f */
        }
    }

    /* Plant 6 known sentinel rows across all 3 Q6 lm_head chunks to verify exact K=5120 Top-K math!
     * For sentinel row r in tile t, set all 6-bit codes = 63, scale = 0x3f80*(val), bias = 0.
     * With x = positive constant (0.5f) for parity check, logit = sum_g 64 * 0.5 * (63 * s + 0) = 2560 * 63 * s. */
    const struct { int chunk; uint32_t local_row; uint16_t s_bf16; float s_f32; } sentinels[6] = {
        { 0,    17u, 0x3e00u, 0.12500f }, /* global row     17 -> rank 5 */
        { 0, 57315u, 0x3e40u, 0.18750f }, /* global row  57315 -> rank 3 */
        { 1,     3u, 0x3e20u, 0.15625f }, /* global row  57347 -> rank 4 */
        { 1, 57340u, 0x3e80u, 0.25000f }, /* global row 114684 -> rank 1 */
        { 2,    31u, 0x3ea0u, 0.31250f }, /* global row 114719 -> rank 0 (highest!) */
        { 2, 14580u, 0x3e60u, 0.21875f }, /* global row 129268 -> rank 2 */
    };
    const uint32_t q6_tb = (uint32_t)q6_tile32_tile_bytes(5120u);
    for (int si = 0; si < 6; si++) {
        uint32_t t  = sentinels[si].local_row >> 5;
        uint32_t rr = sentinels[si].local_row & 31u;
        uint8_t *tile = lm_buf[sentinels[si].chunk] + (size_t)t * q6_tb;
        for (uint32_t g = 0; g < 80u; g++) {
            uint8_t *grp = tile + (size_t)g * Q6_T32_GRP_BYTES;
            for (uint32_t p = 0; p < 8u; p++) {
                uint8_t *w4 = grp + (size_t)p * 128u + (size_t)rr * 4u;
                w4[0] = w4[1] = w4[2] = w4[3] = 0xffu; /* hi4 = 15 */
            }
            for (uint32_t q = 0; q < 4u; q++) {
                uint8_t *l4 = grp + Q6_T32_HI_PER_GRP + (size_t)q * 128u + (size_t)rr * 4u;
                l4[0] = l4[1] = l4[2] = l4[3] = 0xffu; /* lo2 = 3 -> q6 = 63 */
            }
            uint16_t *sb = (uint16_t *)(grp + Q6_T32_HI_PER_GRP + Q6_T32_LO_PER_GRP);
            sb[rr] = sentinels[si].s_bf16;
            sb[32u + rr] = 0u;
        }
    }

    int dfd = rpcmem_to_fd(dense_buf);
    int lfd[3] = { rpcmem_to_fd(lm_buf[0]), rpcmem_to_fd(lm_buf[1]), rpcmem_to_fd(lm_buf[2]) };
    uint32_t dva = 0, lva[3] = {0, 0, 0};
    if (fastrpc_mmap(CDSP_DOMAIN_ID, dfd, dense_buf, 0, dense_sz, 3) != 0) { printf("  dense mmap fail\n"); return; }
    for (int c = 0; c < 3; c++) {
        if (fastrpc_mmap(CDSP_DOMAIN_ID, lfd[c], lm_buf[c], 0, lm_sz[c], 3) != 0) {
            printf("  lm[%d] mmap fail\n", c); return;
        }
    }

    in[0] = (uint32_t)dfd; in[1] = (uint32_t)dense_sz; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa); dva = out[1];
    for (int c = 0; c < 3; c++) {
        in[0] = (uint32_t)lfd[c]; in[1] = (uint32_t)lm_sz[c];
        h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
        lva[c] = out[1];
    }

    struct q4_dq_buffer fl[4] = {
        { (uint32_t)dfd,    (uint32_t)dense_sz, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        { (uint32_t)lfd[0], (uint32_t)lm_sz[0], 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        { (uint32_t)lfd[1], (uint32_t)lm_sz[1], 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        { (uint32_t)lfd[2], (uint32_t)lm_sz[2], 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
    };
    q4_npu_cmd_t nop = {0}; nop.hdr.op = Q4_OP_NOP;
    npu_call_bufs(q, &nop, fl, 4);

    float *x_io = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    /* First run exact Q6_TILE32_DMA K=5120 3-chunk parity verification with x = 0.5f */
    for (int i = 0; i < 5120; i++) x_io[i] = 0.5f;
    {
        q4_npu_cmd_t cmd = {0};
        cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
        cmd.gemv.in_dim     = 5120u;
        cmd.gemv.group_size = 64u | (8u << 8);
        cmd.gemv.batch      = 1u;
        cmd.gemv.n_mats     = 3u;
        cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
        for (int c = 0; c < 3; c++) {
            cmd.gemv.mats[c] = (q4_mat_desc_t){ lva[c], lm_base[c], 0u, lm_rows[c], Q4_NPU_IO_Y_OFF };
        }
        q4_npu_resp_t r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 5120u * 4u);
        const q4_top_ent_t *top = (const q4_top_ent_t *)(io_buf + Q4_NPU_IO_Y_OFF);
        const int32_t exp_ids[6]  = { 114719, 114684, 129268, 57315, 57347, 17 };
        const float   exp_vals[6] = { 2560.0f*63.0f*0.31250f, 2560.0f*63.0f*0.25000f, 2560.0f*63.0f*0.21875f,
                                      2560.0f*63.0f*0.18750f, 2560.0f*63.0f*0.15625f, 2560.0f*63.0f*0.12500f };
        int pass = (r.status == 0 && r.reserved == 1u);
        double max_rel = 0.0;
        for (int k = 0; k < 6; k++) {
            if (top[k].id != exp_ids[k]) pass = 0;
            double rel = fabs((double)top[k].val - (double)exp_vals[k]) / (double)exp_vals[k];
            if (rel > max_rel) max_rel = rel;
        }
        printf("  [Q6_TILE32_DMA K=5120 3-chunk Parity] %s (top0=%d:%.1f vs %d:%.1f, max_rel=%.4f%%)\n",
               pass ? "PASS" : "FAIL", top[0].id, top[0].val, exp_ids[0], exp_vals[0], max_rel * 100.0);
        if (!pass) {
            for (int k = 0; k < 6; k++)
                printf("    rank %d: got id=%d val=%.2f  expect id=%d val=%.2f\n",
                       k, top[k].id, top[k].val, exp_ids[k], exp_vals[k]);
        }
    }

    for (int i = 0; i < 8 * 8192; i++) x_io[i] = sinf((float)i * 0.013f) * 0.4f;

    /* All 7 DS4.1 per-layer dense projections (packed contiguously inside 96 MiB dense_buf, no L2 reuse!) */
    const struct { const char *name; uint32_t M; uint32_t K; int reps; } projs[] = {
        { "attn_kv  (512x5120)    ",   512u, 5120u, 1 },
        { "attn_q_a (1280x5120)   ",  1280u, 5120u, 1 },
        { "attn_q_b (32768x1280)  ", 32768u, 1280u, 1 },
        { "attn_o_a (8x1024x4096) ",  1024u, 4096u, 8 },
        { "attn_o_b (5120x8192)   ",  5120u, 8192u, 1 },
        { "shexp_gu (4608x5120)   ",  4608u, 5120u, 1 },
        { "shexp_dn (5120x2304)   ",  5120u, 2304u, 1 },
    };

    for (uint32_t B = 1; B <= 3; B++) {
        double layer_host_ms = 0.0, layer_dsp_ms = 0.0, layer_mb = 0.0;
        uint32_t cur_off = 0u;
        printf("  --- DS4.1 Full Layer Q4_TILE32_DMA (B=%u) ---\n", B);
        for (size_t pi = 0; pi < sizeof(projs) / sizeof(projs[0]); pi++) {
            uint32_t sz = (uint32_t)q4_tile32_mat_bytes(projs[pi].M, projs[pi].K);
            q4_npu_cmd_t cmd = {0};
            cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
            cmd.gemv.in_dim = projs[pi].K;
            cmd.gemv.group_size = 64u;
            cmd.gemv.n_mats = 1u;
            cmd.gemv.batch = B;
            cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            cmd.gemv.mats[0] = (q4_mat_desc_t){ dva + cur_off, 0u, 0u, projs[pi].M, Q4_NPU_IO_Y_OFF };
            /* Warmup */
            q4_npu_resp_t r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * projs[pi].K * 4u);
            if (r.status != 0) {
                printf("    [FAIL] %s B=%u status=%d\n", projs[pi].name, B, r.status);
                continue;
            }
            const int iters = (projs[pi].reps > 1) ? 4 : 10;
            double dsp_sum = 0.0;
            double t0 = now_us();
            for (int it = 0; it < iters; it++) {
                for (int rp = 0; rp < projs[pi].reps; rp++) {
                    cmd.gemv.mats[0].w_va = dva + cur_off + (uint32_t)rp * sz;
                    r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * projs[pi].K * 4u);
                    dsp_sum += r.dsp_us;
                }
            }
            double h_us = (now_us() - t0) / iters;
            double d_us = dsp_sum / iters;
            double mb   = ((double)sz * projs[pi].reps) / 1e6;
            layer_host_ms += h_us / 1000.0;
            layer_dsp_ms  += d_us / 1000.0;
            layer_mb      += mb;
            if (B == 1 || B == 3) {
                printf("    %s: %5.2f MB | host=%5.2f ms dsp=%5.2f ms (%5.2f GB/s)\n",
                       projs[pi].name, mb, h_us / 1000.0, d_us / 1000.0,
                       (mb / 1000.0) / (h_us * 1e-6));
            }
            cur_off += sz * (uint32_t)projs[pi].reps;
        }
        printf("  => 1 Layer (%.2f MB): host=%.2f ms, dsp=%.2f ms (%.2f GB/s) | 40L NPU-equiv=%.1f ms (28L NPU=%.1f ms)\n",
               layer_mb, layer_host_ms, layer_dsp_ms, (layer_mb / 1000.0) / (layer_host_ms * 1e-3),
               layer_host_ms * 40.0, layer_host_ms * 28.0);
    }

    /* Full DS4.1 Q6_TILE32_DMA lm_head (129,280 x 5,120 = 537.8 MB across 3x <=228 MiB chunks) */
    const size_t lm_tot_sz = lm_sz[0] + lm_sz[1] + lm_sz[2];
    printf("  --- DS4.1 Full Q6_TILE32_DMA lm_head (129280 x 5120 = %.2f MB, 3 chunks) ---\n",
           (double)lm_tot_sz / 1e6);
    for (uint32_t Ktop_i = 0; Ktop_i < 2; Ktop_i++) {
        uint32_t Ktop = (Ktop_i == 0) ? 2u : 48u;
        for (uint32_t B = 1; B <= 3; B++) {
            q4_npu_cmd_t cmd = {0};
            cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
            cmd.gemv.in_dim     = 5120u;
            cmd.gemv.group_size = 64u | (Ktop << 8);
            cmd.gemv.batch      = B;
            cmd.gemv.n_mats     = 3u;
            cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
            for (int c = 0; c < 3; c++) {
                cmd.gemv.mats[c] = (q4_mat_desc_t){ lva[c], lm_base[c], 0u, lm_rows[c], Q4_NPU_IO_Y_OFF };
            }
            q4_npu_resp_t r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * 5120u * 4u);
            if (r.status != 0 || r.reserved != 1u) {
                printf("    [FAIL] Q6 lm_head K=%u B=%u status=%d res=%u\n", Ktop, B, r.status, r.reserved);
                continue;
            }
            const int iters = 8;
            double dsp_sum = 0.0, t0 = now_us();
            for (int it = 0; it < iters; it++) {
                r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, B * 5120u * 4u);
                dsp_sum += r.dsp_us;
            }
            double h_ms = (now_us() - t0) / (iters * 1000.0);
            double d_ms = dsp_sum / (iters * 1000.0);
            double gb   = (double)lm_tot_sz / 1e9;
            printf("    lm_head K=%2u B=%u: host=%5.2f ms (%5.2f GB/s)  dsp=%5.2f ms (%5.2f GB/s)\n",
                   Ktop, B, h_ms, gb / (h_ms * 1e-3), d_ms, gb / (d_ms * 1e-3));
        }
    }

    q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
    npu_call(q, &stop, io_fd, 0, 0);
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    dq_close(q);
    fastrpc_munmap(CDSP_DOMAIN_ID, dfd, dense_buf, dense_sz);
    for (int c = 0; c < 3; c++) {
        fastrpc_munmap(CDSP_DOMAIN_ID, lfd[c], lm_buf[c], lm_sz[c]);
        rpcmem_free(lm_buf[c]);
    }
    fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
    rpcmem_free(dense_buf);
    rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
    h_close(h);
}

/* ============================================================================
 * SUBTEST 5: Physical Hexagon v75 Native IQ1_M/IQ2_XXS/IQ2_XS VGATHER + VRMPY
 * ============================================================================ */
static void run_bench_npu_iq(ds41_gguf_index_t *idx) {
    printf("\n=== [EXP 5] Physical Hexagon v75 NPU: Native IQ1_M / IQ2_XXS / IQ2_XS (VTCM VGATHER + VRMPY) ===\n");
    void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("  [SKIP] libcdsprpc not found\n"); return; }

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
    g_dq_write   = dlsym(lib, "dspqueue_write");
    g_dq_read    = dlsym(lib, "dspqueue_read");
    g_dq_read_nb = dlsym(lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) { printf("  unsigned pd fail\n"); return; }
    remote_handle64 h = 0;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) { printf("  h_open fail\n"); return; }

    rpcmem_init();
    uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    int io_fd = rpcmem_to_fd(io_buf);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) { printf("  io mmap fail\n"); return; }

    dspqueue_t q = NULL; uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
    dq_export(q, &qid);
    uint32_t *in = rpcmem_alloc(25, 1, 64), *out = rpcmem_alloc(25, 1, 64);
    in[0] = (uint32_t)(qid & 0xffffffffu); in[1] = (uint32_t)(qid >> 32);
    in[2] = (uint32_t)io_fd; in[3] = Q4_NPU_IO_TOTAL;
    in[4] = Q4_HMX_FP16;
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);

    /* Allocate 16 MiB cached rpcmem + 16 MiB uncached rpcmem to compare both static-in-rpcmem and RAM->rpcmem staging! */
    const size_t exp_buf_sz = 16u * 1024u * 1024u;
    uint8_t *rpc_c = rpcmem_alloc(25, 1, (int)exp_buf_sz);
    uint8_t *rpc_u = rpcmem_alloc(25, 0, (int)exp_buf_sz); /* uncached -> 0 flush needed after CPU memcpy! */
    if (!rpc_c || !rpc_u) { printf("  rpcmem alloc fail\n"); return; }
    int cfd = rpcmem_to_fd(rpc_c), ufd = rpcmem_to_fd(rpc_u);
    fastrpc_mmap(CDSP_DOMAIN_ID, cfd, rpc_c, 0, exp_buf_sz, 3);
    fastrpc_mmap(CDSP_DOMAIN_ID, ufd, rpc_u, 0, exp_buf_sz, 3);
    in[0] = (uint32_t)cfd; in[1] = (uint32_t)exp_buf_sz; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa); uint32_t cva = out[1];
    in[0] = (uint32_t)ufd; in[1] = (uint32_t)exp_buf_sz; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa); uint32_t uva = out[1];

    const int qtypes[3] = { DS41_TYPE_IQ1_M, DS41_TYPE_IQ2_XXS, DS41_TYPE_IQ2_XS };
    const char *qnames[3] = { "IQ1_M (1.75bpw)", "IQ2_XXS (2.06bpw)", "IQ2_XS (2.31bpw)" };
    float *x_io = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    float *y_io = (float *)(io_buf + Q4_NPU_IO_Y_OFF);
    float *row_f32 = (float *)alloc_4k(DS41_H * sizeof(float));

    for (int qi = 0; qi < 3; qi++) {
        int qt = qtypes[qi];
        int found_l = -1, found_k = -1;
        for (int l = 0; l < DS41_N_LAYERS && found_l < 0; l++) {
            for (int k = 0; k < 3; k++) {
                if (idx->exp_banks[l][k].shard_idx >= 0 && (int)idx->exp_banks[l][k].qtype == qt) {
                    found_l = l; found_k = k; break;
                }
            }
        }
        size_t sz_gu = ds41_type_row_bytes(qt, DS41_H) * DS41_MOE_INTER;
        size_t sz_dn = ds41_type_row_bytes(qt, DS41_MOE_INTER) * DS41_H;
        size_t off_g = 0u;
        size_t off_u = (sz_gu + 4095u) & ~(size_t)4095u;
        size_t off_d = (off_u + sz_gu + 4095u) & ~(size_t)4095u;
        size_t tot_exp = sz_gu * 2u + sz_dn;
        uint8_t *host_ram = (uint8_t *)alloc_4k(off_d + sz_dn);

        if (found_l >= 0) {
            ds41_exp_bank_t *eb = &idx->exp_banks[found_l][found_k];
            int fd = idx->fds_buf[eb->shard_idx];
            if (found_k < 2) {
                read_exact_at(fd, host_ram + off_g, sz_gu, eb->base_offset);
                read_exact_at(fd, host_ram + off_u, sz_gu, eb->base_offset + eb->exp_stride);
                memcpy(host_ram + off_d, host_ram + off_g, sz_dn);
            } else {
                read_exact_at(fd, host_ram + off_d, sz_dn, eb->base_offset);
                memcpy(host_ram + off_g, host_ram + off_d, sz_gu);
                memcpy(host_ram + off_u, host_ram + off_d, sz_gu);
            }
            printf("  [%s] Real weights blk.%d.%s (1 expert = %.2f MB)\n",
                   qnames[qi], found_l, found_k == 0 ? "gate" : (found_k == 1 ? "up" : "down"),
                   (double)tot_exp / 1e6);
        } else {
            srand(77 + qi);
            for (size_t i = 0; i < sz_gu; i++) host_ram[off_g + i] = (uint8_t)(rand() & 0xff);
            memcpy(host_ram + off_u, host_ram + off_g, sz_gu);
            memcpy(host_ram + off_d, host_ram + off_g, sz_dn);
            printf("  [%s] Synthetic weights (1 expert = %.2f MB)\n", qnames[qi], (double)tot_exp / 1e6);
        }

        memcpy(rpc_c, host_ram, off_d + sz_dn);
        memcpy(rpc_u, host_ram, off_d + sz_dn);
        struct q4_dq_buffer fl = { (uint32_t)cfd, (uint32_t)(off_d + sz_dn), 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        q4_npu_cmd_t nop = {0}; nop.hdr.op = Q4_OP_NOP;
        npu_call_bufs(q, &nop, &fl, 1);

        /* 1. Exact 64-row FP32 parity check on NPU gate [2304 x 5120] */
        for (int b = 0; b < 3; b++)
            for (int i = 0; i < DS41_H; i++)
                x_io[b * DS41_H + i] = sinf((float)(i * 13 + b * 71) * 0.017f) * 0.6f;

        q4_npu_cmd_t cmd_gu = {0};
        cmd_gu.gemv.op         = Q4_OP_DS41_IQ_GEMV;
        cmd_gu.gemv.in_dim     = DS41_H;
        cmd_gu.gemv.group_size = (uint32_t)qt;
        cmd_gu.gemv.batch      = 1u;
        cmd_gu.gemv.n_mats     = 2u;
        cmd_gu.gemv.x_off      = Q4_NPU_IO_X_OFF;
        cmd_gu.gemv.mats[0]    = (q4_mat_desc_t){ cva + (uint32_t)off_g, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF };
        cmd_gu.gemv.mats[1]    = (q4_mat_desc_t){ cva + (uint32_t)off_u, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF + 4u * DS41_MOE_INTER * 4u };

        q4_npu_resp_t r = npu_call(q, &cmd_gu, io_fd, Q4_NPU_IO_X_OFF, DS41_H * 4u);
        if (r.status != 0 || r.reserved != 1u) {
            printf("    [FAIL] NPU IQ_GEMV status=%d res=%u\n", r.status, r.reserved);
            free(host_ram);
            continue;
        }
        size_t rb = ds41_type_row_bytes(qt, DS41_H);
        double dot_ab = 0, na = 0, nb = 0, max_e = 0, max_r = 0;
        for (int row = 0; row < 64; row++) {
            const uint8_t *rp = host_ram + off_g + (size_t)row * rb;
            if (qt == DS41_TYPE_IQ1_M) ds41_dequant_iq1_m(rp, row_f32, DS41_H);
            else if (qt == DS41_TYPE_IQ2_XXS) ds41_dequant_iq2_xxs(rp, row_f32, DS41_H);
            else ds41_dequant_iq2_xs(rp, row_f32, DS41_H);
            double ref = 0.0;
            for (int c = 0; c < DS41_H; c++) ref += (double)row_f32[c] * (double)x_io[c];
            double got = (double)y_io[row];
            double e = fabs(ref - got);
            if (e > max_e) max_e = e;
            if (fabs(ref) > max_r) max_r = fabs(ref);
            dot_ab += ref * got; na += ref * ref; nb += got * got;
        }
        double cos_s = dot_ab / (sqrt(na) * sqrt(nb) + 1e-12);
        double rel_pct = max_r > 1e-6 ? (100.0 * max_e / max_r) : 0.0;
        printf("    NPU Parity (64 rows vs FP32 dequant): cos=%.6f rel=%.3f%% [%s]\n",
               cos_s, rel_pct, cos_s > 0.999 ? "PASS" : "FAIL");
        if (cos_s <= 0.999) {
            for (int row = 0; row < 4; row++) {
                const uint8_t *rp = host_ram + off_g + (size_t)row * rb;
                if (qt == DS41_TYPE_IQ1_M) ds41_dequant_iq1_m(rp, row_f32, DS41_H);
                else if (qt == DS41_TYPE_IQ2_XXS) ds41_dequant_iq2_xxs(rp, row_f32, DS41_H);
                else ds41_dequant_iq2_xs(rp, row_f32, DS41_H);
                double ref = 0.0;
                for (int c = 0; c < DS41_H; c++) ref += (double)row_f32[c] * (double)x_io[c];
                printf("      row %d: npu=%.5f ref=%.5f\n", row, y_io[row], ref);
            }
        }

        /* 2. Full expert benchmark (gate+up fused + SwiGLU + down) for B=1,2,3 (pure NPU in-rpcmem) */
        q4_npu_cmd_t cmd_dn = {0};
        cmd_dn.gemv.op         = Q4_OP_DS41_IQ_GEMV;
        cmd_dn.gemv.in_dim     = DS41_MOE_INTER;
        cmd_dn.gemv.group_size = (uint32_t)qt;
        cmd_dn.gemv.n_mats     = 1u;
        cmd_dn.gemv.x_off      = Q4_NPU_IO_X_OFF;
        cmd_dn.gemv.mats[0]    = (q4_mat_desc_t){ cva + (uint32_t)off_d, 0u, 0u, DS41_H, Q4_NPU_IO_Y_OFF };

        for (uint32_t B = 1; B <= 3; B++) {
            cmd_gu.gemv.batch = B;
            cmd_dn.gemv.batch = B;
            /* Warmup */
            npu_call(q, &cmd_gu, io_fd, Q4_NPU_IO_X_OFF, B * DS41_H * 4u);
            npu_call(q, &cmd_dn, io_fd, Q4_NPU_IO_X_OFF, B * DS41_MOE_INTER * 4u);

            const int iters = 15;
            double dsp_sum = 0.0;
            double t0 = now_us();
            for (int it = 0; it < iters; it++) {
                q4_npu_resp_t r1 = npu_call(q, &cmd_gu, io_fd, Q4_NPU_IO_X_OFF, B * DS41_H * 4u);
                for (uint32_t b = 0; b < B; b++) {
                    const float *yg = y_io + (size_t)b * DS41_MOE_INTER;
                    const float *yu = y_io + 4u * DS41_MOE_INTER + (size_t)b * DS41_MOE_INTER;
                    float *hm = x_io + (size_t)b * DS41_MOE_INTER;
                    for (int i = 0; i < DS41_MOE_INTER; i++) hm[i] = silu_limit10(yg[i], yu[i]);
                }
                q4_npu_resp_t r2 = npu_call(q, &cmd_dn, io_fd, Q4_NPU_IO_X_OFF, B * DS41_MOE_INTER * 4u);
                dsp_sum += (double)r1.dsp_us + (double)r2.dsp_us;
            }
            double h_ms = (now_us() - t0) / (iters * 1000.0);
            double d_ms = dsp_sum / (iters * 1000.0);
            double gb   = (double)tot_exp / 1e9;
            printf("    NPU B=%u (in-rpcmem): host=%5.3f ms (%5.2f GB/s) dsp=%5.3f ms | 240-exp=%5.0f ms\n",
                   B, h_ms, gb / (h_ms * 1e-3), d_ms, h_ms * 240.0);
        }

        /* 3. Measure Linux-RAM -> uncached rpcmem memcpy + NPU compute (for RAM-hit / O_DIRECT staging!) */
        cmd_gu.gemv.batch = 1u;
        cmd_gu.gemv.mats[0].w_va = uva + (uint32_t)off_g;
        cmd_gu.gemv.mats[1].w_va = uva + (uint32_t)off_u;
        cmd_dn.gemv.batch = 1u;
        cmd_dn.gemv.mats[0].w_va = uva + (uint32_t)off_d;
        const int reps = 10;
        double t_cp0 = now_us();
        for (int it = 0; it < reps; it++) {
            memcpy(rpc_u + off_g, host_ram + off_g, sz_gu);
            memcpy(rpc_u + off_u, host_ram + off_u, sz_gu);
            memcpy(rpc_u + off_d, host_ram + off_d, sz_dn);
        }
        double cp_ms = (now_us() - t_cp0) / (reps * 1000.0);
        double t_e2e0 = now_us();
        for (int it = 0; it < reps; it++) {
            memcpy(rpc_u + off_g, host_ram + off_g, sz_gu);
            memcpy(rpc_u + off_u, host_ram + off_u, sz_gu);
            npu_call(q, &cmd_gu, io_fd, Q4_NPU_IO_X_OFF, DS41_H * 4u);
            for (int i = 0; i < DS41_MOE_INTER; i++) x_io[i] = silu_limit10(y_io[i], y_io[4 * DS41_MOE_INTER + i]);
            memcpy(rpc_u + off_d, host_ram + off_d, sz_dn);
            npu_call(q, &cmd_dn, io_fd, Q4_NPU_IO_X_OFF, DS41_MOE_INTER * 4u);
        }
        double e2e_ms = (now_us() - t_e2e0) / (reps * 1000.0);
        printf("    RAM->uncached-rpcmem+NPU B=1: memcpy=%5.3f ms (%.1f GB/s), total=%5.3f ms/expert\n",
               cp_ms, ((double)tot_exp / 1e9) / (cp_ms * 1e-3), e2e_ms);

        free(host_ram);
    }

    free(row_f32);
    q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
    npu_call(q, &stop, io_fd, 0, 0);
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    dq_close(q);
    fastrpc_munmap(CDSP_DOMAIN_ID, cfd, rpc_c, exp_buf_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, ufd, rpc_u, exp_buf_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
    rpcmem_free(rpc_c); rpcmem_free(rpc_u);
    rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
    h_close(h);
}

/* ============================================================================
 * SUBTEST 5 (V10-B): Real 40-Layer Quantization Mix & Stage Breakdown Microbench
 *   Measures gate, up, SiLU, Q8_K, down, sync separately + tests:
 *     (1) Separate raw 2-row vs (2) Fused GU separate (current engine) vs
 *     (3) Fused GU paired (gate[r], up[r]) vs (4) Interleaved GU layout (0 extra RAM) vs
 *     (5) LUT-Free T2_IQ1M_2r / T3_IQ2_2r (full & IQ1_M-only hybrid) + repack cost & parity!
 * ============================================================================ */
static void run_bench_mix(ds41_gguf_index_t *idx, int nthreads) {
    printf("\n=== [V10-B] Real 40-Layer Mix Expert Breakdown (%dT A78C) ===\n", nthreads);
    a78_pool_t pool;
    a78_pool_init(&pool, nthreads);

    float *x_in   = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_g    = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_u    = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *h_mid  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_d    = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_ref  = (float *)alloc_4k(DS41_H * sizeof(float));
    ds41_block_q8_k_t *xq_in  = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *xq_mid = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    for (int i = 0; i < DS41_H; i++) x_in[i] = sinf((float)(i * 17 + 3) * 0.013f) * 0.5f;
    ds41_quantize_q8_k(x_in, xq_in, DS41_H);

    /* Measure pure sync barrier overhead (0-work job) */
    mat_job_t jnop = { .qtype = DS41_TYPE_IQ1_M, .M = 0, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g}, .kind = 0 };
    double ts0 = now_us();
    for (int it = 0; it < 2000; it++) a78_pool_run(&pool, &jnop);
    double sync_us = (now_us() - ts0) / 2000.0;
    printf("  Pool barrier sync overhead (%dT): %.2f us/launch\n", nthreads, sync_us);

    /* Identify unique (qt_g, qt_u, qt_d) combinations across all 40 layers */
    typedef struct { int qg, qu, qd, count, sample_l; } combo_t;
    combo_t combos[16];
    int n_combos = 0;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        int qg = (int)idx->exp_banks[l][0].qtype;
        int qu = (int)idx->exp_banks[l][1].qtype;
        int qd = (int)idx->exp_banks[l][2].qtype;
        int f = -1;
        for (int c = 0; c < n_combos; c++)
            if (combos[c].qg == qg && combos[c].qu == qu && combos[c].qd == qd) { f = c; break; }
        if (f >= 0) combos[f].count++;
        else combos[n_combos++] = (combo_t){ qg, qu, qd, 1, l };
    }

    double w_sep_g = 0, w_sep_u = 0, w_sep_silu = 0, w_sep_q8k = 0, w_sep_d = 0;
    double w_fused_cur = 0, w_gu_pair = 0, w_gu_inter = 0, w_lut_all = 0, w_lut_iq1m = 0;
    double w_inter_repack = 0, w_lut_repack = 0, w_raw_mb = 0, w_lut_mb = 0, w_iq1m_mb = 0;

    for (int c = 0; c < n_combos; c++) {
        int l = combos[c].sample_l;
        int qg = combos[c].qg, qu = combos[c].qu, qd = combos[c].qd;
        size_t rb_g = ds41_type_row_bytes(qg, DS41_H), sz_g = rb_g * DS41_MOE_INTER;
        size_t rb_u = ds41_type_row_bytes(qu, DS41_H), sz_u = rb_u * DS41_MOE_INTER;
        size_t rb_d = ds41_type_row_bytes(qd, DS41_MOE_INTER), sz_d = rb_d * DS41_H;
        uint8_t *wg = (uint8_t *)alloc_4k(sz_g);
        uint8_t *wu = (uint8_t *)alloc_4k(sz_u);
        uint8_t *wd = (uint8_t *)alloc_4k(sz_d);
        read_exact_at(idx->fds_buf[idx->exp_banks[l][0].shard_idx], wg, sz_g, idx->exp_banks[l][0].base_offset);
        read_exact_at(idx->fds_buf[idx->exp_banks[l][1].shard_idx], wu, sz_u, idx->exp_banks[l][1].base_offset);
        read_exact_at(idx->fds_buf[idx->exp_banks[l][2].shard_idx], wd, sz_d, idx->exp_banks[l][2].base_offset);

        /* Interleaved GU raw layout (0 extra bytes!) */
        uint8_t *wgu_inter = (uint8_t *)alloc_4k(sz_g + sz_u);
        double tri0 = now_us();
        for (int r = 0; r < DS41_MOE_INTER; r++) {
            memcpy(wgu_inter + (size_t)r * (rb_g + rb_u),        wg + (size_t)r * rb_g, rb_g);
            memcpy(wgu_inter + (size_t)r * (rb_g + rb_u) + rb_g, wu + (size_t)r * rb_u, rb_u);
        }
        double inter_repack_ms = (now_us() - tri0) / 1000.0;

        /* Unpacked LUT-free T2_IQ1M / T3_IQ2 */
        int fqg = (qg == DS41_TYPE_IQ1_M) ? DS41_TYPE_T2_IQ1M : DS41_TYPE_T3_IQ2;
        int fqd = (qd == DS41_TYPE_IQ1_M) ? DS41_TYPE_T2_IQ1M : DS41_TYPE_T3_IQ2;
        size_t bsz_g = (qg == DS41_TYPE_IQ1_M) ? sizeof(ds41_block_t2_iq1m_t) : sizeof(ds41_block_t3_iq2_t);
        size_t bsz_d = (qd == DS41_TYPE_IQ1_M) ? sizeof(ds41_block_t2_iq1m_t) : sizeof(ds41_block_t3_iq2_t);
        int nblk_gu = (DS41_MOE_INTER * DS41_H) / DS41_QK_K;
        int nblk_dn = (DS41_H * DS41_MOE_INTER) / DS41_QK_K;
        uint8_t *fg = (uint8_t *)alloc_4k((size_t)nblk_gu * bsz_g);
        uint8_t *fu = (uint8_t *)alloc_4k((size_t)nblk_gu * bsz_g);
        uint8_t *fd = (uint8_t *)alloc_4k((size_t)nblk_dn * bsz_d);
        double tru0 = now_us();
        if (qg == DS41_TYPE_IQ1_M) {
            ds41_unpack_iq1m_to_t2(wg, (ds41_block_t2_iq1m_t *)fg, nblk_gu);
            ds41_unpack_iq1m_to_t2(wu, (ds41_block_t2_iq1m_t *)fu, nblk_gu);
        } else if (qg == DS41_TYPE_IQ2_XXS) {
            ds41_unpack_iq2xxs_to_t3(wg, (ds41_block_t3_iq2_t *)fg, nblk_gu);
            ds41_unpack_iq2xxs_to_t3(wu, (ds41_block_t3_iq2_t *)fu, nblk_gu);
        } else {
            ds41_unpack_iq2xs_to_t3(wg, (ds41_block_t3_iq2_t *)fg, nblk_gu);
            ds41_unpack_iq2xs_to_t3(wu, (ds41_block_t3_iq2_t *)fu, nblk_gu);
        }
        if (qd == DS41_TYPE_IQ1_M) ds41_unpack_iq1m_to_t2(wd, (ds41_block_t2_iq1m_t *)fd, nblk_dn);
        else if (qd == DS41_TYPE_IQ2_XXS) ds41_unpack_iq2xxs_to_t3(wd, (ds41_block_t3_iq2_t *)fd, nblk_dn);
        else ds41_unpack_iq2xs_to_t3(wd, (ds41_block_t3_iq2_t *)fd, nblk_dn);
        double lut_repack_ms = (now_us() - tru0) / 1000.0;

        const int iters = 20;
        mat_job_t jg  = { .qtype = qg,  .W = wg, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in},  .ys = {y_g}, .kind = 0 };
        mat_job_t ju  = { .qtype = qu,  .W = wu, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in},  .ys = {y_u}, .kind = 0 };
        mat_job_t jd  = { .qtype = qd,  .W = wd, .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
        mat_job_t jf1 = { .qtype = qg,  .W = wg, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in},  .ys = {y_g, y_u}, .kind = 1, .qtype2 = qu,  .W2 = wu, .xq_mid = xq_mid };
        mat_job_t jf2 = { .qtype = qg,  .W = wg, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in},  .ys = {y_g, y_u}, .kind = 2, .qtype2 = qu,  .W2 = wu, .xq_mid = xq_mid };
        mat_job_t jf3 = { .qtype = qg,  .W = wgu_inter, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 3, .qtype2 = qu, .xq_mid = xq_mid };
        mat_job_t jfl = { .qtype = fqg, .W = fg, .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in},  .ys = {y_g, y_u}, .kind = 1, .qtype2 = fqg, .W2 = fu, .xq_mid = xq_mid };
        mat_job_t jfd = { .qtype = fqd, .W = fd, .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };

        /* Warmup + reference output */
        a78_pool_run(&pool, &jf1); a78_pool_run(&pool, &jd);
        memcpy(y_ref, y_d, DS41_H * sizeof(float));

        /* Parity check for interleaved & LUT-free */
        a78_pool_run(&pool, &jf3); a78_pool_run(&pool, &jd);
        float max_e_int = 0.0f;
        for (int i = 0; i < DS41_H; i++) { float e = fabsf(y_d[i] - y_ref[i]); if (e > max_e_int) max_e_int = e; }
        a78_pool_run(&pool, &jfl); a78_pool_run(&pool, &jfd);
        float max_e_lut = 0.0f;
        for (int i = 0; i < DS41_H; i++) { float e = fabsf(y_d[i] - y_ref[i]); if (e > max_e_lut) max_e_lut = e; }

        /* 1. Separate stage timings */
        double tg = 0, tu = 0, ts = 0, tq = 0, td = 0;
        for (int it = 0; it < iters; it++) {
            double t0 = now_us(); a78_pool_run(&pool, &jg); double t1 = now_us();
            a78_pool_run(&pool, &ju); double t2 = now_us();
            for (int i = 0; i < DS41_MOE_INTER; i++) h_mid[i] = silu_limit10(y_g[i], y_u[i]);
            double t3 = now_us();
            ds41_quantize_q8_k(h_mid, xq_mid, DS41_MOE_INTER);
            double t4 = now_us();
            a78_pool_run(&pool, &jd); double t5 = now_us();
            tg += t1 - t0; tu += t2 - t1; ts += t3 - t2; tq += t4 - t3; td += t5 - t4;
        }
        tg /= iters * 1000.0; tu /= iters * 1000.0; ts /= iters * 1000.0; tq /= iters * 1000.0; td /= iters * 1000.0;

        /* 2. Fused current (CJOB_IQ_GU_SILU + down) */
        double t0 = now_us();
        for (int it = 0; it < iters; it++) { a78_pool_run(&pool, &jf1); a78_pool_run(&pool, &jd); }
        double ms_cur = (now_us() - t0) / (iters * 1000.0);

        /* 3. Fused GU paired (gate[r], up[r]) */
        t0 = now_us();
        for (int it = 0; it < iters; it++) { a78_pool_run(&pool, &jf2); a78_pool_run(&pool, &jd); }
        double ms_pair = (now_us() - t0) / (iters * 1000.0);

        /* 4. Fused GU interleaved RAM layout */
        t0 = now_us();
        for (int it = 0; it < iters; it++) { a78_pool_run(&pool, &jf3); a78_pool_run(&pool, &jd); }
        double ms_inter = (now_us() - t0) / (iters * 1000.0);

        /* 5. LUT-Free T2/T3 2-row */
        t0 = now_us();
        for (int it = 0; it < iters; it++) { a78_pool_run(&pool, &jfl); a78_pool_run(&pool, &jfd); }
        double ms_lut = (now_us() - t0) / (iters * 1000.0);

        /* 6. IQ1_M-only LUT-Free hybrid */
        mat_job_t jhy_gu = (qg == DS41_TYPE_IQ1_M) ? jfl : jf1;
        mat_job_t jhy_dn = (qd == DS41_TYPE_IQ1_M) ? jfd : jd;
        t0 = now_us();
        for (int it = 0; it < iters; it++) { a78_pool_run(&pool, &jhy_gu); a78_pool_run(&pool, &jhy_dn); }
        double ms_iq1m = (now_us() - t0) / (iters * 1000.0);

        double raw_mb = (double)(sz_g + sz_u + sz_d) / 1e6;
        double lut_mb = (double)((size_t)nblk_gu * 2 * bsz_g + (size_t)nblk_dn * bsz_d) / 1e6;
        double iq1m_mb = (double)(((qg == DS41_TYPE_IQ1_M) ? (size_t)nblk_gu * 2 * bsz_g : (sz_g + sz_u)) +
                                  ((qd == DS41_TYPE_IQ1_M) ? (size_t)nblk_dn * bsz_d : sz_d)) / 1e6;

        printf("  Combo %2dL (q=%2d/%2d/%2d, %4.1f->%4.1fMB): sep=%.3f(g=%.3f u=%.3f si=%.3f q8=%.3f d=%.3f) | cur=%.3f pair=%.3f inter=%.3f lut2r=%.3f hyb=%.3f ms | err(int=%.1e lut=%.1e) | repk(int=%.2f lut=%.2f ms)\n",
               combos[c].count, qg, qu, qd, raw_mb, lut_mb,
               tg + tu + ts + tq + td, tg, tu, ts, tq, td,
               ms_cur, ms_pair, ms_inter, ms_lut, ms_iq1m,
               max_e_int, max_e_lut, inter_repack_ms, lut_repack_ms);

        double wf = (double)combos[c].count / 40.0;
        w_sep_g += wf * tg; w_sep_u += wf * tu; w_sep_silu += wf * ts; w_sep_q8k += wf * tq; w_sep_d += wf * td;
        w_fused_cur += wf * ms_cur; w_gu_pair += wf * ms_pair; w_gu_inter += wf * ms_inter;
        w_lut_all += wf * ms_lut; w_lut_iq1m += wf * ms_iq1m;
        w_inter_repack += wf * inter_repack_ms; w_lut_repack += wf * lut_repack_ms;
        w_raw_mb += wf * raw_mb; w_lut_mb += wf * lut_mb; w_iq1m_mb += wf * iq1m_mb;

        free(wg); free(wu); free(wd); free(wgu_inter); free(fg); free(fu); free(fd);
    }

    printf("\n=== [V10-B WEIGHTED 40-LAYER SUMMARY (per expert / x240 k=6 / x160 k=4)] ===\n");
    printf("  Separate stage avg   : %.3f ms/exp (gate=%.3f up=%.3f SiLU=%.3f Q8K=%.3f down=%.3f)\n",
           w_sep_g + w_sep_u + w_sep_silu + w_sep_q8k + w_sep_d, w_sep_g, w_sep_u, w_sep_silu, w_sep_q8k, w_sep_d);
    printf("  Current fused GU     : %.3f ms/exp  (240=%.1f ms, 160=%.1f ms) | %.2f MB/exp\n",
           w_fused_cur, w_fused_cur * 240.0, w_fused_cur * 160.0, w_raw_mb);
    printf("  GU paired (0 repack) : %.3f ms/exp  (%+.1f%%) | %.2f MB/exp\n",
           w_gu_pair, 100.0 * (w_gu_pair - w_fused_cur) / w_fused_cur, w_raw_mb);
    printf("  GU interleaved raw   : %.3f ms/exp  (%+.1f%%) | %.2f MB/exp (1T repack=%.2f ms)\n",
           w_gu_inter, 100.0 * (w_gu_inter - w_fused_cur) / w_fused_cur, w_raw_mb, w_inter_repack);
    printf("  LUT-Free T2/T3 2-row : %.3f ms/exp  (%+.1f%%, 240=%.1f ms) | %.2f MB/exp (+%.2f MB, 1T repack=%.2f ms)\n",
           w_lut_all, 100.0 * (w_lut_all - w_fused_cur) / w_fused_cur, w_lut_all * 240.0, w_lut_mb, w_lut_mb - w_raw_mb, w_lut_repack);
    printf("  Hybrid T2_IQ1M only  : %.3f ms/exp  (%+.1f%%, 240=%.1f ms) | %.2f MB/exp (+%.2f MB)\n",
           w_lut_iq1m, 100.0 * (w_lut_iq1m - w_fused_cur) / w_fused_cur, w_lut_iq1m * 240.0, w_iq1m_mb, w_iq1m_mb - w_raw_mb);

    free(x_in); free(y_g); free(y_u); free(h_mid); free(y_d); free(y_ref); free(xq_in); free(xq_mid);
    a78_pool_destroy(&pool);
}

/* ============================================================================
 * SUBTEST 7 (V12 Sec 3): Pure LPDDR5 Streaming Read BW vs Cold IQ Expert Scaling (1T/2T/4T)
 * Directly tests whether 8.62 MB / 1.228 ms = 7.0 GB/s is LPDDR5-bound or IQ unpack/compute-bound!
 * ============================================================================ */
typedef struct {
    const uint8_t *buf;
    size_t len;
    uint64_t sink[8];
} bw_stream_ctx_t;

static void *bw_stream_worker(void *arg) {
    (void)arg;
    return NULL;
}

typedef struct {
    pthread_t th;
    int cpu_id;
    const uint8_t *src;
    size_t len;
    int iters;
    uint64_t sink;
    volatile int *go;
    volatile int *done;
} bw_thr_t;

static void *bw_read_thr_fn(void *arg) {
    bw_thr_t *t = (bw_thr_t *)arg;
    pin_cpu_mask(t->cpu_id, t->cpu_id);
    while (!__atomic_load_n(t->go, __ATOMIC_ACQUIRE)) __asm__ volatile("yield" ::: "memory");
#if defined(__ARM_NEON)
    uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0), a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
    for (int it = 0; it < t->iters; it++) {
        const uint8_t *p = t->src;
        const uint8_t *end = p + (t->len & ~(size_t)63u);
        for (; p < end; p += 64) {
            a0 = veorq_u8(a0, vld1q_u8(p));
            a1 = veorq_u8(a1, vld1q_u8(p + 16));
            a2 = veorq_u8(a2, vld1q_u8(p + 32));
            a3 = veorq_u8(a3, vld1q_u8(p + 48));
        }
    }
    uint8x16_t tot = veorq_u8(veorq_u8(a0, a1), veorq_u8(a2, a3));
    uint64_t tmp[2];
    vst1q_u8((uint8_t *)tmp, tot);
    t->sink = tmp[0] ^ tmp[1];
#else
    uint64_t s = 0;
    for (int it = 0; it < t->iters; it++) {
        const uint64_t *p = (const uint64_t *)t->src;
        size_t n64 = t->len / 8;
        for (size_t i = 0; i < n64; i++) s ^= p[i];
    }
    t->sink = s;
#endif
    __atomic_fetch_add(t->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static double measure_pure_dram_bw(const uint8_t *buf, size_t total_len, int cpu_base, int nt, int iters) {
    bw_thr_t ths[8];
    volatile int go = 0, done = 0;
    size_t chunk = (total_len / (size_t)nt) & ~(size_t)4095u;
    for (int i = 0; i < nt; i++) {
        memset(&ths[i], 0, sizeof(ths[i]));
        ths[i].cpu_id = cpu_base + i;
        ths[i].src    = buf + (size_t)i * chunk;
        ths[i].len    = chunk;
        ths[i].iters  = iters;
        ths[i].go     = &go;
        ths[i].done   = &done;
        pthread_create(&ths[i].th, NULL, bw_read_thr_fn, &ths[i]);
    }
    usleep(5000);
    double t0 = now_us();
    __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&done, __ATOMIC_ACQUIRE) < nt) __asm__ volatile("yield" ::: "memory");
    double dt_s = (now_us() - t0) / 1e6;
    volatile uint64_t sink = 0;
    for (int i = 0; i < nt; i++) { pthread_join(ths[i].th, NULL); sink ^= ths[i].sink; }
    (void)sink;
    return ((double)(chunk * (size_t)nt) * (double)iters / 1e9) / dt_s;
}

static void run_bench_bw(ds41_gguf_index_t *idx) {
    (void)bw_stream_worker;
    pin_cpu_mask(7, 7); /* keep main spin-waiter on A55 CPU 7 so 4T A78C workers on CPUs 0..3 have 0 contention! */
    printf("\n=== [EXP 7 - V12] Pure LPDDR5 Read BW vs Cold-Ring IQ Expert Scaling (1T / 2T / 4T) ===\n");
    const size_t buf_sz = 128u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)alloc_4k(buf_sz);
    memset(buf, 0x5A, buf_sz);

    /* Warmup */
    (void)measure_pure_dram_bw(buf, buf_sz, 0, 4, 2);
    const int nts[3] = { 1, 2, 4 };
    double bw_a78[3] = {0};
    for (int k = 0; k < 3; k++) {
        bw_a78[k] = measure_pure_dram_bw(buf, buf_sz, 0, nts[k], 8);
        printf("  Pure LPDDR5 streaming read (%dT A78C, 128 MB x 8): %6.2f GB/s  (8.62 MB floor = %.3f ms)\n",
               nts[k], bw_a78[k], 8.62 / bw_a78[k]);
    }
    double bw_a55 = measure_pure_dram_bw(buf, buf_sz, 4, 4, 4);
    printf("  Pure LPDDR5 streaming read (4T A55,  128 MB x 4): %6.2f GB/s  (8.62 MB floor = %.3f ms)\n",
           bw_a55, 8.62 / bw_a55);
    free(buf);

    /* Now benchmark a 16-expert (~138 MB, strictly > LLC/SLC!) cold ring of REAL IQ2_XXS & IQ1_M experts across 1T, 2T, 4T A78C! */
    const int qlist[2] = { DS41_TYPE_IQ2_XXS, DS41_TYPE_IQ1_M };
    const char *qnames[2] = { "IQ2_XXS (2.06bpw)", "IQ1_M (1.75bpw)" };
    float *x_in = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_g  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_u  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_d  = (float *)alloc_4k(DS41_H * sizeof(float));
    ds41_block_q8_k_t *xq_in  = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *xq_mid = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    for (int i = 0; i < DS41_H; i++) x_in[i] = sinf((float)(i * 19 + 7) * 0.013f) * 0.5f;
    ds41_quantize_q8_k(x_in, xq_in, DS41_H);

    for (int qi = 0; qi < 2; qi++) {
        int qt = qlist[qi];
        size_t sz_gu = ds41_type_row_bytes(qt, DS41_H) * DS41_MOE_INTER;
        size_t sz_dn = ds41_type_row_bytes(qt, DS41_MOE_INTER) * DS41_H;
        const double exp_mb = (double)(sz_gu * 2 + sz_dn) / 1e6;
        const int n_ring = 16; /* ~120-138 MB: guarantees true LPDDR5 cold access every step! */
        uint8_t *rg[16], *ru[16], *rd[16];
        int found_l = -1;
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            if (idx->exp_banks[l][0].shard_idx >= 0 && (int)idx->exp_banks[l][0].qtype == qt &&
                (int)idx->exp_banks[l][2].qtype == qt) { found_l = l; break; }
        }
        for (int r = 0; r < n_ring; r++) {
            rg[r] = (uint8_t *)alloc_4k(sz_gu);
            ru[r] = (uint8_t *)alloc_4k(sz_gu);
            rd[r] = (uint8_t *)alloc_4k(sz_dn);
            if (found_l >= 0) {
                ds41_exp_bank_t *eg = &idx->exp_banks[found_l][0];
                ds41_exp_bank_t *eu = &idx->exp_banks[found_l][1];
                ds41_exp_bank_t *ed = &idx->exp_banks[found_l][2];
                read_exact_at(idx->fds_buf[eg->shard_idx], rg[r], sz_gu, eg->base_offset + (uint64_t)r * eg->exp_stride);
                read_exact_at(idx->fds_buf[eu->shard_idx], ru[r], sz_gu, eu->base_offset + (uint64_t)r * eu->exp_stride);
                read_exact_at(idx->fds_buf[ed->shard_idx], rd[r], sz_dn, ed->base_offset + (uint64_t)r * ed->exp_stride);
            } else {
                memset(rg[r], 0x33 + r, sz_gu); memset(ru[r], 0x44 + r, sz_gu); memset(rd[r], 0x55 + r, sz_dn);
            }
        }
        printf("\n  [%s] Cold 16-expert ring (%.1f MB total, %.2f MB/exp, src=L%d):\n",
               qnames[qi], exp_mb * n_ring, exp_mb, found_l);
        double ms_1t = 0.0;
        for (int k = 0; k < 3; k++) {
            int nt = nts[k];
            a78_pool_t pool;
            a78_pool_init(&pool, nt);
            /* Warmup 1 pass */
            for (int r = 0; r < 2; r++) {
                mat_job_t jf = { .qtype = qt, .W = rg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = qt, .W2 = ru[r], .xq_mid = xq_mid };
                mat_job_t jd = { .qtype = qt, .W = rd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
                a78_pool_run(&pool, &jf); a78_pool_run(&pool, &jd);
            }
            const int passes = 3;
            double t0 = now_us();
            for (int p = 0; p < passes; p++) {
                for (int r = 0; r < n_ring; r++) {
                    mat_job_t jf = { .qtype = qt, .W = rg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = qt, .W2 = ru[r], .xq_mid = xq_mid };
                    mat_job_t jd = { .qtype = qt, .W = rd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
                    a78_pool_run(&pool, &jf); a78_pool_run(&pool, &jd);
                }
            }
            double ms = (now_us() - t0) / ((double)(passes * n_ring) * 1000.0);
            if (k == 0) ms_1t = ms;
            double eff_bw = exp_mb / ms;
            double dram_floor_ms = exp_mb / bw_a78[k];
            printf("    %dT A78C: %.3f ms/exp | scale=%.2fx | eff_BW=%5.2f / %5.2f GB/s (%.0f%% DRAM util, unpack+compute overhead=%.2fx)\n",
                   nt, ms, ms_1t / ms, eff_bw, bw_a78[k], 100.0 * eff_bw / bw_a78[k], ms / dram_floor_ms);
            a78_pool_destroy(&pool);
        }
        for (int r = 0; r < n_ring; r++) { free(rg[r]); free(ru[r]); free(rd[r]); }
    }
    free(x_in); free(y_g); free(y_u); free(y_d); free(xq_in); free(xq_mid);
}

/* ============================================================================
 * SUBTEST 8 (V13 Priority 1): Real-Model IQ1_M Folded 12-bit LUT & True QType Time Share
 * Tests real DeepSeek-V4.1-Flash weights across 1T/2T/4T A78C + 4T A55 (gate/up vs down),
 * real 12-bit index entropy, and true 40L Fast-weighted mixed-qtype wall-clock share.
 * ============================================================================ */
static void run_bench_iq1m_v13(ds41_gguf_index_t *idx) {
    pin_cpu_mask(7, 7);
    ds41_iq1m_folded_init();
    printf("\n=== [EXP 8 - V13 P1] Real-Model IQ1_M Folded LUT (1T/2T/4T A78C + 4T A55) & True QType Time Share ===\n");

    /* 1. Analyze real-model IQ1_M 12-bit index distribution on L0 gate (16 experts) */
    const int qt1 = DS41_TYPE_IQ1_M;
    const size_t sz_gu1 = ds41_type_row_bytes(qt1, DS41_H) * DS41_MOE_INTER;
    const size_t sz_dn1 = ds41_type_row_bytes(qt1, DS41_MOE_INTER) * DS41_H;
    const int n_ring = 16;
    uint8_t *rg[16], *ru[16], *rd[16];
    ds41_exp_bank_t *eg = &idx->exp_banks[0][0];
    ds41_exp_bank_t *eu = &idx->exp_banks[0][1];
    ds41_exp_bank_t *ed = &idx->exp_banks[0][2];
    uint64_t hist4096[4096] = {0};
    for (int r = 0; r < n_ring; r++) {
        rg[r] = (uint8_t *)alloc_4k(sz_gu1);
        ru[r] = (uint8_t *)alloc_4k(sz_gu1);
        rd[r] = (uint8_t *)alloc_4k(sz_dn1);
        read_exact_at(idx->fds_buf[eg->shard_idx], rg[r], sz_gu1, eg->base_offset + (uint64_t)r * eg->exp_stride);
        read_exact_at(idx->fds_buf[eu->shard_idx], ru[r], sz_gu1, eu->base_offset + (uint64_t)r * eu->exp_stride);
        read_exact_at(idx->fds_buf[ed->shard_idx], rd[r], sz_dn1, ed->base_offset + (uint64_t)r * ed->exp_stride);
        if (r == 0) {
            const ds41_block_iq1_m_t *blks = (const ds41_block_iq1_m_t *)rg[0];
            size_t nb = sz_gu1 / sizeof(ds41_block_iq1_m_t);
            for (size_t i = 0; i < nb; i++) {
                for (int ib = 0; ib < 4; ib++) {
                    uint32_t qh4; memcpy(&qh4, blks[i].qh + ib * 4, 4);
                    const uint8_t *qs = blks[i].qs + ib * 8;
                    for (int j = 0; j < 8; j++) {
                        int sh = 8 - 4 * j;
                        uint32_t hi = (sh >= 0) ? ((qh4 << sh) & 0xf00u) : ((qh4 >> (-sh)) & 0xf00u);
                        hist4096[qs[j] | hi]++;
                    }
                }
            }
        }
    }
    int used_ids = 0;
    uint64_t tot_ids = 0;
    for (int i = 0; i < 4096; i++) { if (hist4096[i]) used_ids++; tot_ids += hist4096[i]; }
    double H_bits = 0.0;
    for (int i = 0; i < 4096; i++) if (hist4096[i]) {
        double p = (double)hist4096[i] / (double)tot_ids;
        H_bits -= p * log2(p);
    }
    printf("  [L0 real IQ1_M gate index distribution] unique_12bit_IDs=%d/4096 | entropy=%.2f / 12.00 bits (eff_working_set=%.0f entries = %.1f KiB)\n",
           used_ids, H_bits, pow(2.0, H_bits), pow(2.0, H_bits) * 8.0 / 1024.0);

    float *x_in = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_g  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_u  = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_d  = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_ref_g = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_ref_d = (float *)alloc_4k(DS41_H * sizeof(float));
    ds41_block_q8_k_t *xq_in  = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *xq_mid = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    for (int i = 0; i < DS41_H; i++) x_in[i] = sinf((float)(i * 19 + 7) * 0.013f) * 0.5f;
    ds41_quantize_q8_k(x_in, xq_in, DS41_H);

    /* Bitwise parity verification on real L0 expert 0 */
    {
        a78_pool_t p4; a78_pool_init(&p4, 4);
        mat_job_t jg0 = { .qtype = qt1, .W = rg[0], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_ref_g, y_u}, .kind = 1, .qtype2 = qt1, .W2 = ru[0], .xq_mid = xq_mid };
        mat_job_t jd0 = { .qtype = qt1, .W = rd[0], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_ref_d}, .kind = 0 };
        a78_pool_run(&p4, &jg0); a78_pool_run(&p4, &jd0);
        mat_job_t jg1 = { .qtype = DS41_TYPE_IQ1_M_FOLDED, .W = rg[0], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = DS41_TYPE_IQ1_M_FOLDED, .W2 = ru[0], .xq_mid = xq_mid };
        mat_job_t jd1 = { .qtype = DS41_TYPE_IQ1_M_FOLDED, .W = rd[0], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
        a78_pool_run(&p4, &jg1); a78_pool_run(&p4, &jd1);
        float mg = 0.0f, md = 0.0f;
        int bit_g = memcmp(y_g, y_ref_g, DS41_MOE_INTER * sizeof(float));
        int bit_d = memcmp(y_d, y_ref_d, DS41_H * sizeof(float));
        for (int i = 0; i < DS41_MOE_INTER; i++) { float e = fabsf(y_g[i] - y_ref_g[i]); if (e > mg) mg = e; }
        for (int i = 0; i < DS41_H; i++) { float e = fabsf(y_d[i] - y_ref_d[i]); if (e > md) md = e; }
        printf("  [Real L0 Expert 0 Parity] gate bit_diff=%d max_err=%.2e | down bit_diff=%d max_err=%.2e\n", bit_g, mg, bit_d, md);
        a78_pool_destroy(&p4);
    }

    /* 2. Real L0 16-expert cold ring (123.9 MB) across 1T, 2T, 4T A78C (paired alternating passes!) */
    const int nts[3] = { 1, 2, 4 };
    for (int k = 0; k < 3; k++) {
        int nt = nts[k];
        a78_pool_t pool; a78_pool_init(&pool, nt);
        /* Warmup */
        for (int r = 0; r < 2; r++) {
            mat_job_t jf = { .qtype = qt1, .W = rg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = qt1, .W2 = ru[r], .xq_mid = xq_mid };
            mat_job_t jd = { .qtype = qt1, .W = rd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
            a78_pool_run(&pool, &jf); a78_pool_run(&pool, &jd);
        }
        double gu_ms[2] = {0}, dn_ms[2] = {0};
        const int reps = 4;
        for (int rep = 0; rep < reps; rep++) {
            for (int j = 0; j < 2; j++) {
                int alt = (rep + j) & 1;
                int q = alt ? DS41_TYPE_IQ1_M_FOLDED : qt1;
                double tgu = 0.0, tdn = 0.0;
                for (int r = 0; r < n_ring; r++) {
                    mat_job_t jf = { .qtype = q, .W = rg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = q, .W2 = ru[r], .xq_mid = xq_mid };
                    mat_job_t jd = { .qtype = q, .W = rd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
                    double t0 = now_us(); a78_pool_run(&pool, &jf); double t1 = now_us();
                    a78_pool_run(&pool, &jd); double t2 = now_us();
                    tgu += t1 - t0; tdn += t2 - t1;
                }
                gu_ms[alt] += tgu / (n_ring * 1000.0);
                dn_ms[alt] += tdn / (n_ring * 1000.0);
            }
        }
        for (int a = 0; a < 2; a++) { gu_ms[a] /= reps; dn_ms[a] /= reps; }
        double tot0 = gu_ms[0] + dn_ms[0], tot1 = gu_ms[1] + dn_ms[1], tothyb = gu_ms[1] + dn_ms[0];
        printf("  [L0 IQ1_M Cold 16-Exp %dT A78C] orig=%.3f (gu=%.3f dn=%.3f) | folded=%.3f (gu=%.3f dn=%.3f, %+.2f%%) | hyb_gu_only=%.3f (%+.2f%%)\n",
               nt, tot0, gu_ms[0], dn_ms[0], tot1, gu_ms[1], dn_ms[1], 100.0 * (1.0 - tot1 / tot0),
               tothyb, 100.0 * (1.0 - tothyb / tot0));
        a78_pool_destroy(&pool);
    }

    /* 3. True 40-Layer Fast-Weighted Mixed-QType Cold Ring on 4T A78C! */
    printf("\n  --- Real 40-Layer Fast-Weighted Mixed-QType Cold Ring (4T A78C, true time share & >=4%% gate) ---\n");
    const int ql[3] = { DS41_TYPE_IQ1_M, DS41_TYPE_IQ2_XXS, DS41_TYPE_IQ2_XS };
    const char *qn[3] = { "IQ1_M", "IQ2_XXS", "IQ2_XS" };
    /* Per-slice MAC counts across 40L under V12 Fast (k=3 on 0-4,15-19,25-34; k=4 on 35-39; avg 3.65 on 5-14,20-24) */
    double fast_k[DS41_N_LAYERS];
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        if ((l <= 4) || (l >= 15 && l <= 19) || (l >= 25 && l <= 34)) fast_k[l] = 3.0;
        else if (l >= 35) fast_k[l] = 4.0;
        else fast_k[l] = 3.65;
    }
    double slice_wt_gu[3] = {0}, slice_wt_dn[3] = {0};
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        for (int s = 0; s < 3; s++) {
            int q = (int)idx->exp_banks[l][s].qtype;
            int bi = (q == DS41_TYPE_IQ1_M) ? 0 : (q == DS41_TYPE_IQ2_XXS ? 1 : 2);
            if (s < 2) slice_wt_gu[bi] += fast_k[l];
            else       slice_wt_dn[bi] += fast_k[l];
        }
    }
    /* Measure real 16-expert cold ring for each of the 3 qtypes (gate/up & down) on 4T A78C */
    double q_gu_ms[3] = {0}, q_dn_ms[3] = {0};
    double q_gu_fold = 0.0, q_dn_fold = 0.0;
    a78_pool_t p4; a78_pool_init(&p4, 4);
    for (int qi = 0; qi < 3; qi++) {
        int qt = ql[qi];
        int fl = -1;
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            if ((int)idx->exp_banks[l][0].qtype == qt && (int)idx->exp_banks[l][2].qtype == qt) { fl = l; break; }
        }
        size_t sgu = ds41_type_row_bytes(qt, DS41_H) * DS41_MOE_INTER;
        size_t sdn = ds41_type_row_bytes(qt, DS41_MOE_INTER) * DS41_H;
        uint8_t *bg[16], *bu[16], *bd[16];
        for (int r = 0; r < n_ring; r++) {
            bg[r] = (uint8_t *)alloc_4k(sgu); bu[r] = (uint8_t *)alloc_4k(sgu); bd[r] = (uint8_t *)alloc_4k(sdn);
            ds41_exp_bank_t *e0 = &idx->exp_banks[fl][0], *e1 = &idx->exp_banks[fl][1], *e2 = &idx->exp_banks[fl][2];
            read_exact_at(idx->fds_buf[e0->shard_idx], bg[r], sgu, e0->base_offset + (uint64_t)r * e0->exp_stride);
            read_exact_at(idx->fds_buf[e1->shard_idx], bu[r], sgu, e1->base_offset + (uint64_t)r * e1->exp_stride);
            read_exact_at(idx->fds_buf[e2->shard_idx], bd[r], sdn, e2->base_offset + (uint64_t)r * e2->exp_stride);
        }
        /* Warmup + 3 timed passes */
        for (int pass = -1; pass < 3; pass++) {
            double tg = 0.0, td = 0.0;
            for (int r = 0; r < n_ring; r++) {
                mat_job_t jf = { .qtype = qt, .W = bg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = qt, .W2 = bu[r], .xq_mid = xq_mid };
                mat_job_t jd = { .qtype = qt, .W = bd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
                double t0 = now_us(); a78_pool_run(&p4, &jf); double t1 = now_us();
                a78_pool_run(&p4, &jd); double t2 = now_us();
                tg += t1 - t0; td += t2 - t1;
            }
            if (pass >= 0) { q_gu_ms[qi] += tg / (n_ring * 1000.0); q_dn_ms[qi] += td / (n_ring * 1000.0); }
            if (qt == DS41_TYPE_IQ1_M) {
                double tgf = 0.0, tdf = 0.0;
                for (int r = 0; r < n_ring; r++) {
                    mat_job_t jf = { .qtype = DS41_TYPE_IQ1_M_FOLDED, .W = bg[r], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {y_g, y_u}, .kind = 1, .qtype2 = DS41_TYPE_IQ1_M_FOLDED, .W2 = bu[r], .xq_mid = xq_mid };
                    mat_job_t jd = { .qtype = DS41_TYPE_IQ1_M_FOLDED, .W = bd[r], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {y_d}, .kind = 0 };
                    double t0 = now_us(); a78_pool_run(&p4, &jf); double t1 = now_us();
                    a78_pool_run(&p4, &jd); double t2 = now_us();
                    tgf += t1 - t0; tdf += t2 - t1;
                }
                if (pass >= 0) { q_gu_fold += tgf / (n_ring * 1000.0); q_dn_fold += tdf / (n_ring * 1000.0); }
            }
        }
        q_gu_ms[qi] /= 3.0; q_dn_ms[qi] /= 3.0;
        if (qt == DS41_TYPE_IQ1_M) { q_gu_fold /= 3.0; q_dn_fold /= 3.0; }
        printf("    %-7s (src=L%02d): gu=%.3f ms  dn=%.3f ms  full=%.3f ms | Fast slices: gu=%.1f dn=%.1f\n",
               qn[qi], fl, q_gu_ms[qi], q_dn_ms[qi], q_gu_ms[qi] + q_dn_ms[qi], slice_wt_gu[qi], slice_wt_dn[qi]);
        for (int r = 0; r < n_ring; r++) { free(bg[r]); free(bu[r]); free(bd[r]); }
    }
    double tot_base = 0.0, share[3] = {0};
    for (int qi = 0; qi < 3; qi++) {
        share[qi] = 0.5 * slice_wt_gu[qi] * q_gu_ms[qi] + slice_wt_dn[qi] * q_dn_ms[qi];
        tot_base += share[qi];
    }
    double tot_fold_all = tot_base - share[0] + (0.5 * slice_wt_gu[0] * q_gu_fold + slice_wt_dn[0] * q_dn_fold);
    double tot_fold_gu  = tot_base - 0.5 * slice_wt_gu[0] * (q_gu_ms[0] - q_gu_fold);
    printf("  => True 4T Cold-Ring Time Share (Fast 137 exp/tok): IQ1_M=%.1f%% (%.1fms) | IQ2_XXS=%.1f%% (%.1fms) | IQ2_XS=%.1f%% (%.1fms) | TOTAL=%.2f ms/tok\n",
           100.0 * share[0] / tot_base, share[0], 100.0 * share[1] / tot_base, share[1], 100.0 * share[2] / tot_base, share[2], tot_base);
    printf("  => V13 IQ1_M Folded (all): %.2f ms/tok (%+.2f ms, %+.2f%%) | Folded (GU-only): %.2f ms/tok (%+.2f ms, %+.2f%%) | Gate>=4%%: %s\n",
           tot_fold_all, tot_fold_all - tot_base, 100.0 * (1.0 - tot_fold_all / tot_base),
           tot_fold_gu, tot_fold_gu - tot_base, 100.0 * (1.0 - tot_fold_gu / tot_base),
           (100.0 * (1.0 - (tot_fold_all < tot_fold_gu ? tot_fold_all : tot_fold_gu) / tot_base) >= 4.0) ? "PASS" : "FAIL (<4%)");

    a78_pool_destroy(&p4);
    for (int r = 0; r < n_ring; r++) { free(rg[r]); free(ru[r]); free(rd[r]); }
    free(x_in); free(y_g); free(y_u); free(y_d); free(y_ref_g); free(y_ref_d); free(xq_in); free(xq_mid);
}

/* ============================================================================
 * SUBTEST 9 (V13 Priority 2A): Dense + Head Two-Tier (78.5 vs 85.8 ms) Root-Cause Probe
 * Separates DSP internal us, FastRPC round-trip, live Q6/HMX clocks (HAP_power_get),
 * and sweeps HAP_power_set DCVS_v3 / HMX_v2 / mips_bw votes!
 * ============================================================================ */
static void run_bench_dense_head(void) {
    pin_cpu_mask(3, 3); /* match ds41_ventuno main thread pinning on CPU 3! */
    printf("\n=== [EXP 9 - V13 P2A] Dense + Head Two-Tier Diagnostic (Live Q6/HMX Clocks + Power Votes) ===\n");
    void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("  [SKIP] libcdsprpc not found\n"); return; }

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
    g_dq_write   = dlsym(lib, "dspqueue_write");
    g_dq_read    = dlsym(lib, "dspqueue_read");
    g_dq_read_nb = dlsym(lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) { printf("  unsigned pd fail\n"); return; }
    remote_handle64 h = 0;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) { printf("  h_open fail\n"); return; }

    rpcmem_init();
    uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    int io_fd = rpcmem_to_fd(io_buf);
    fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3);

    dspqueue_t q = NULL; uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
    dq_export(q, &qid);
    uint32_t *in = rpcmem_alloc(25, 1, 64), *out = rpcmem_alloc(25, 1, 64);
    in[0] = (uint32_t)(qid & 0xffffffffu); in[1] = (uint32_t)(qid >> 32);
    in[2] = (uint32_t)io_fd; in[3] = Q4_NPU_IO_TOTAL; in[4] = Q4_HMX_FP16;
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
    printf("  [do_init] hvx=%u vtcm=%u MiB init_pwr_rc=%d dq_rc=%d hmx_mode=0x%x\n",
           out[0], out[1] / (1024u * 1024u), (int)out[2], (int)out[3], out[5]);

    /* Allocate 1 full DS4.1 dense layer (96 MiB) + 3-chunk lm_head (537.8 MB) */
    const size_t dense_sz = 96u * 1024u * 1024u;
    const uint32_t lm_rows[3] = { 57344u, 57344u, 14592u };
    const uint32_t lm_base[3] = { 0u, 57344u, 114688u };
    size_t lm_sz[3]; uint8_t *lm_buf[3]; int lfd[3]; uint32_t lva[3];
    uint8_t *dense_buf = rpcmem_alloc(25, 1, (int)dense_sz);
    memset(dense_buf, 0x22, dense_sz);
    int dfd = rpcmem_to_fd(dense_buf);
    fastrpc_mmap(CDSP_DOMAIN_ID, dfd, dense_buf, 0, dense_sz, 3);
    in[0] = (uint32_t)dfd; in[1] = (uint32_t)dense_sz; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa); uint32_t dva = out[1];
    for (int c = 0; c < 3; c++) {
        lm_sz[c] = q6_tile32_mat_bytes(lm_rows[c], 5120u);
        lm_buf[c] = rpcmem_alloc(25, 1, (int)lm_sz[c]);
        memset(lm_buf[c], 0x11, lm_sz[c]);
        lfd[c] = rpcmem_to_fd(lm_buf[c]);
        fastrpc_mmap(CDSP_DOMAIN_ID, lfd[c], lm_buf[c], 0, lm_sz[c], 3);
        in[0] = (uint32_t)lfd[c]; in[1] = (uint32_t)lm_sz[c]; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa); lva[c] = out[1];
    }
    float *x_io = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    for (int i = 0; i < 8192; i++) x_io[i] = sinf((float)i * 0.017f) * 0.3f;

    const struct { const char *label; uint32_t pmode; uint32_t corner; uint32_t flags; } votes[] = {
        { "0_init_default      ", 0u, 0u,   0u },
        { "1_v3_TURBO_PLUS_LPM1", 1u, 7u,   0x01u | 0x20u },
        { "2_v3_TURBO_PLUS_LPM3", 1u, 7u,   0x03u | 0x20u },
        { "3_v3_TURBO_L2_LPM3  ", 1u, 8u,   0x03u | 0x20u },
        { "4_v3_VCORNER_MAX    ", 1u, 255u, 0x03u | 0x20u },
        { "5_mips_bw_4000_100G ", 3u, 4000u, 0u },
        { "6_hmx_TUR_L2        ", 2u, 0x2B0u, 0u },
        { "7_hmx_MAX           ", 2u, 0xFFFFu, 0u },
    };
    const struct { uint32_t M; uint32_t K; int reps; } dprojs[] = {
        { 512u, 5120u, 1 }, { 1280u, 5120u, 1 }, { 32768u, 1280u, 1 },
        { 1024u, 4096u, 8 }, { 5120u, 8192u, 1 }, { 4608u, 5120u, 1 }, { 5120u, 2304u, 1 }
    };

    for (size_t vi = 0; vi < sizeof(votes) / sizeof(votes[0]); vi++) {
        q4_npu_cmd_t pcmd = {0};
        pcmd.gemv.op = Q4_OP_POWER_PROBE;
        pcmd.gemv.in_dim = votes[vi].pmode;
        pcmd.gemv.group_size = votes[vi].corner;
        pcmd.gemv.n_mats = votes[vi].flags;
        pcmd.gemv.x_off = Q4_NPU_IO_Y_OFF;
        npu_call(q, &pcmd, io_fd, 0, 0);
        const uint32_t *po = (const uint32_t *)(io_buf + Q4_NPU_IO_Y_OFF);
        uint32_t q6_mhz = po[0] / 1000000u, hmx_mhz = po[1] / 1000000u, dcvs_en = po[2];
        int vrc = (int)po[5];

        /* Measure 1x full dense layer (x37 NPU equiv) + lm_head (1x) over 6 timed iterations */
        double dense_h = 0.0, dense_d = 0.0, head_h = 0.0, head_d = 0.0;
        const int iters = 6;
        for (int it = -1; it < iters; it++) {
            uint32_t off = 0u;
            double dh = 0.0, dd = 0.0;
            for (size_t pi = 0; pi < sizeof(dprojs) / sizeof(dprojs[0]); pi++) {
                uint32_t sz = (uint32_t)q4_tile32_mat_bytes(dprojs[pi].M, dprojs[pi].K);
                q4_npu_cmd_t cmd = {0};
                cmd.gemv.op = Q4_OP_Q4_TILE32_DMA; cmd.gemv.in_dim = dprojs[pi].K;
                cmd.gemv.group_size = 64u; cmd.gemv.n_mats = 1u; cmd.gemv.batch = 1u; cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
                for (int rp = 0; rp < dprojs[pi].reps; rp++) {
                    cmd.gemv.mats[0] = (q4_mat_desc_t){ dva + off + (uint32_t)rp * sz, 0u, 0u, dprojs[pi].M, Q4_NPU_IO_Y_OFF };
                    double t0 = now_us();
                    q4_npu_resp_t r = npu_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, dprojs[pi].K * 4u);
                    dh += now_us() - t0; dd += r.dsp_us;
                }
                off += sz * (uint32_t)dprojs[pi].reps;
            }
            q4_npu_cmd_t hcmd = {0};
            hcmd.gemv.op = Q4_OP_Q6_TILE32_DMA; hcmd.gemv.in_dim = 5120u;
            hcmd.gemv.group_size = 64u | (48u << 8); hcmd.gemv.batch = 1u; hcmd.gemv.n_mats = 3u;
            hcmd.gemv.x_off = Q4_NPU_IO_X_OFF;
            for (int c = 0; c < 3; c++) hcmd.gemv.mats[c] = (q4_mat_desc_t){ lva[c], lm_base[c], 0u, lm_rows[c], Q4_NPU_IO_Y_OFF };
            double t0 = now_us();
            q4_npu_resp_t hr = npu_call(q, &hcmd, io_fd, Q4_NPU_IO_X_OFF, 5120u * 4u);
            double hh = now_us() - t0, hd = hr.dsp_us;
            if (it >= 0) { dense_h += dh; dense_d += dd; head_h += hh; head_d += hd; }
        }
        dense_h /= iters * 1000.0; dense_d /= iters * 1000.0;
        head_h  /= iters * 1000.0; head_d  /= iters * 1000.0;
        /* Read CPU3 MHz */
        long cpu3_khz = 0;
        FILE *cf = fopen("/sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq", "r");
        if (cf) { if (fscanf(cf, "%ld", &cpu3_khz) != 1) cpu3_khz = 0; fclose(cf); }
        printf("  [%s] vrc=%2d | Q6=%4uMHz HMX=%4uMHz dcvs=%u CPU3=%4ldMHz | 37L_dense: host=%5.2f dsp=%5.2f rpc=%4.2f ms | head: host=%5.2f dsp=%5.2f ms | 37L+head=%5.2f ms\n",
               votes[vi].label, vrc, q6_mhz, hmx_mhz, dcvs_en, cpu3_khz / 1000,
               dense_h * 37.0, dense_d * 37.0, (dense_h - dense_d) * 37.0,
               head_h, head_d, dense_h * 37.0 + head_h);
    }

    q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
    npu_call(q, &stop, io_fd, 0, 0);
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    dq_close(q);
    fastrpc_munmap(CDSP_DOMAIN_ID, dfd, dense_buf, dense_sz);
    for (int c = 0; c < 3; c++) { fastrpc_munmap(CDSP_DOMAIN_ID, lfd[c], lm_buf[c], lm_sz[c]); rpcmem_free(lm_buf[c]); }
    fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
    rpcmem_free(dense_buf); rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
    h_close(h);
}

/* ============================================================================
 * SUBTEST 10 (V13 Priority 2B + Sec 5): RAM-Resident Real 40L Fast Trajectory
 * Measures:
 *   (a) 4xA78C only (137 real experts/tok across 40L in RAM, 0 SSD I/O)
 *   (b) 4xA78C + 4xA55 Partial gate/up block work-stealing (cap = 2, 3, 4, 5 of 9 blocks)
 *   (c) 4xA78C + Hexagon v75 HVX (Q4_OP_DS41_IQ_GEMV per layer w/ real rpcmem staging + sync)
 * ============================================================================ */
typedef struct {
    int qt_g, qt_u;
    const uint8_t *wg, *wu;
    const ds41_block_q8_k_t *xq_h;
    float *g_buf, *u_buf;
    ds41_block_q8_k_t *xq_mid;
    int a55_cap;          /* max blocks (0..9) A55 will claim from 0..cap-1 */
    volatile int blk_st[9]; /* 0=unclaimed, 1=claimed, 2=done */
} part_gu_ctx_t;

typedef struct {
    pthread_t th[4];
    volatile int stop;
    volatile uint64_t gen;
    volatile int done_cnt;
    volatile int blk_go[9];      /* -1=pending, 1=A55 won block b, 0=stolen/stop */
    volatile int blk_done_thr[9];
    part_gu_ctx_t *ctx;
} a55_part_pool_t;

static void *a55_part_worker(void *arg) {
    a55_part_pool_t *p = (a55_part_pool_t *)arg;
    int tid = 0;
    pthread_t self = pthread_self();
    while (!__atomic_load_n(&p->th[3], __ATOMIC_ACQUIRE)) __asm__ volatile("yield");
    for (int i = 0; i < 4; i++) if (pthread_equal(p->th[i], self)) { tid = i; break; }
    pin_cpu_mask(4 + tid, 4 + tid);

    uint64_t my_gen = 0;
    float hbuf[DS41_QK_K];
    for (;;) {
        uint64_t g;
        while ((g = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE)) == my_gen) {
            if (__atomic_load_n(&p->stop, __ATOMIC_RELAXED)) return NULL;
            __asm__ volatile("yield" ::: "memory");
        }
        my_gen = g;
        part_gu_ctx_t *c = p->ctx;
        const size_t rbg = ds41_type_row_bytes(c->qt_g, DS41_H);
        const size_t rbu = ds41_type_row_bytes(c->qt_u, DS41_H);
        /* All 4 A55 cores cooperate on 1 block at a time (64 rows/core) -> zero cur_blk race! */
        for (int b = 0; b < c->a55_cap; b++) {
            if (tid == 0) {
                int expected = 0;
                int won = __atomic_compare_exchange_n(&c->blk_st[b], &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                __atomic_store_n(&p->blk_go[b], won ? 1 : 0, __ATOMIC_RELEASE);
            } else {
                while (__atomic_load_n(&p->blk_go[b], __ATOMIC_ACQUIRE) < 0) __asm__ volatile("yield" ::: "memory");
            }
            if (__atomic_load_n(&p->blk_go[b], __ATOMIC_ACQUIRE) == 0) break;
            int r0 = b * 256 + tid * 64;
            ds41_gemv_iq_rows(c->qt_g, c->wg + (size_t)r0 * rbg, 0, 64, DS41_H, c->xq_h, c->g_buf + r0);
            ds41_gemv_iq_rows(c->qt_u, c->wu + (size_t)r0 * rbu, 0, 64, DS41_H, c->xq_h, c->u_buf + r0);
            if (__atomic_fetch_add(&p->blk_done_thr[b], 1, __ATOMIC_ACQ_REL) == 3) {
                int br0 = b * 256;
                for (int i = 0; i < 256; i++) hbuf[i] = silu_limit10(c->g_buf[br0 + i], c->u_buf[br0 + i]);
                ds41_quantize_q8_k(hbuf, &c->xq_mid[b], 256);
                __atomic_store_n(&c->blk_st[b], 2, __ATOMIC_RELEASE);
            }
        }
        __atomic_fetch_add(&p->done_cnt, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

typedef struct {
    part_gu_ctx_t *pctx;
    int blk_list[9];
    int n_blks;
    int blk_done[9];
} a78_rem_gu_t;

/* Helper: run remaining blocks of part_gu_ctx_t on 4xA78C via a78_pool_t (reusing kind=0? We run per-block chunks!) */
static void run_a78_blocks_gu(a78_pool_t *pool, part_gu_ctx_t *c, int b0, int b1) {
    /* Run blocks [b0..b1) contiguously as a single kind=1 job on 4xA78C! */
    if (b1 <= b0) return;
    int r0 = b0 * 256;
    int nrows = (b1 - b0) * 256;
    const size_t rbg = ds41_type_row_bytes(c->qt_g, DS41_H);
    const size_t rbu = ds41_type_row_bytes(c->qt_u, DS41_H);
    mat_job_t jf = {
        .qtype = c->qt_g, .W = c->wg + (size_t)r0 * rbg,
        .M = nrows, .K = DS41_H, .B = 1,
        .xqs = {c->xq_h}, .ys = {c->g_buf + r0, c->u_buf + r0},
        .kind = 1, .qtype2 = c->qt_u, .W2 = c->wu + (size_t)r0 * rbu,
        .xq_mid = c->xq_mid + b0,
    };
    a78_pool_run(pool, &jf);
}

static void run_bench_ram_5tps(ds41_gguf_index_t *idx) {
    pin_cpu_mask(3, 3);
    printf("\n=== [EXP 10 - V13 P2B & Sec 5] RAM-Resident Real 40L Fast Trajectory (137 exp/tok, 0 SSD I/O) ===\n");
    /* Exact V12 Fast k per layer (total = 137 experts/tok across 40 layers!) */
    int lk[DS41_N_LAYERS];
    int tot_exp = 0;
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        if ((l <= 4) || (l >= 15 && l <= 19) || (l >= 25 && l <= 34)) lk[l] = 3;
        else if (l >= 35) lk[l] = 4;
        else lk[l] = (l % 3 == 0) ? 3 : 4; /* avg ~3.67 -> total 137 experts/tok! */
        tot_exp += lk[l];
    }
    printf("  Trajectory: 40 layers, %d experts/tok (avg k=%.2f), real per-layer qtypes, RAM-resident cold pool\n",
           tot_exp, (double)tot_exp / 40.0);

    /* Load 4 distinct real experts per layer (40 x 4 = 160 experts ~ 1.38 GB in RAM -> 100% cold LLC every token!) */
    uint8_t *Wg[DS41_N_LAYERS][4], *Wu[DS41_N_LAYERS][4], *Wd[DS41_N_LAYERS][4];
    int lqg[DS41_N_LAYERS], lqu[DS41_N_LAYERS], lqd[DS41_N_LAYERS];
    for (int l = 0; l < DS41_N_LAYERS; l++) {
        lqg[l] = (int)idx->exp_banks[l][0].qtype;
        lqu[l] = (int)idx->exp_banks[l][1].qtype;
        lqd[l] = (int)idx->exp_banks[l][2].qtype;
        size_t sg = ds41_type_row_bytes(lqg[l], DS41_H) * DS41_MOE_INTER;
        size_t su = ds41_type_row_bytes(lqu[l], DS41_H) * DS41_MOE_INTER;
        size_t sd = ds41_type_row_bytes(lqd[l], DS41_MOE_INTER) * DS41_H;
        for (int e = 0; e < lk[l]; e++) {
            Wg[l][e] = (uint8_t *)alloc_4k(sg);
            Wu[l][e] = (uint8_t *)alloc_4k(su);
            Wd[l][e] = (uint8_t *)alloc_4k(sd);
            read_exact_at(idx->fds_buf[idx->exp_banks[l][0].shard_idx], Wg[l][e], sg,
                          idx->exp_banks[l][0].base_offset + (uint64_t)e * idx->exp_banks[l][0].exp_stride);
            read_exact_at(idx->fds_buf[idx->exp_banks[l][1].shard_idx], Wu[l][e], su,
                          idx->exp_banks[l][1].base_offset + (uint64_t)e * idx->exp_banks[l][1].exp_stride);
            read_exact_at(idx->fds_buf[idx->exp_banks[l][2].shard_idx], Wd[l][e], sd,
                          idx->exp_banks[l][2].base_offset + (uint64_t)e * idx->exp_banks[l][2].exp_stride);
        }
    }

    float *x_in = (float *)alloc_4k(DS41_H * sizeof(float));
    float *yg = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *yu = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *yd = (float *)alloc_4k(DS41_H * sizeof(float));
    float *yg_a55 = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *yu_a55 = (float *)alloc_4k(DS41_MOE_INTER * sizeof(float));
    float *y_acc = (float *)alloc_4k(DS41_H * sizeof(float));
    float *y_ref = (float *)alloc_4k(DS41_H * sizeof(float));
    ds41_block_q8_k_t *xq_in = (ds41_block_q8_k_t *)alloc_4k((DS41_H / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *xq_mid = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    ds41_block_q8_k_t *xq_mid_p = (ds41_block_q8_k_t *)alloc_4k((DS41_MOE_INTER / DS41_QK_K) * sizeof(ds41_block_q8_k_t));
    for (int i = 0; i < DS41_H; i++) x_in[i] = sinf((float)(i * 11 + 3) * 0.019f) * 0.5f;
    ds41_quantize_q8_k(x_in, xq_in, DS41_H);

    a78_pool_t p4; a78_pool_init(&p4, 4);
    a55_part_pool_t a55p;
    memset(&a55p, 0, sizeof(a55p));
    for (int i = 0; i < 4; i++) pthread_create(&a55p.th[i], NULL, a55_part_worker, &a55p);
    usleep(5000);

    /* (a) Baseline 4xA78C only (warmup + 5 timed tokens) */
    double base_ms = 0.0;
    for (int tok = -1; tok < 5; tok++) {
        memset(y_acc, 0, DS41_H * sizeof(float));
        double t0 = now_us();
        for (int l = 0; l < DS41_N_LAYERS; l++) {
            for (int e = 0; e < lk[l]; e++) {
                mat_job_t jf = { .qtype = lqg[l], .W = Wg[l][e], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {yg, yu}, .kind = 1, .qtype2 = lqu[l], .W2 = Wu[l][e], .xq_mid = xq_mid };
                mat_job_t jd = { .qtype = lqd[l], .W = Wd[l][e], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {yd}, .kind = 0 };
                a78_pool_run(&p4, &jf); a78_pool_run(&p4, &jd);
                for (int i = 0; i < DS41_H; i++) y_acc[i] += yd[i];
            }
        }
        double dt = (now_us() - t0) / 1000.0;
        if (tok == 0) memcpy(y_ref, y_acc, DS41_H * sizeof(float));
        if (tok >= 0) base_ms += dt;
    }
    base_ms /= 5.0;
    printf("  [a] 4xA78C only (%d exp/tok)              : %6.2f ms/tok (%.3f ms/exp) | +128.6ms rest = %.1f ms (%.2f tok/s)\n",
           tot_exp, base_ms, base_ms / tot_exp, base_ms + 128.6, 1000.0 / (base_ms + 128.6));

    /* (b) 4xA78C + 4xA55 Partial gate/up block work-stealing (cap = 2..9 of 9 blocks on last expert!) */
    const int caps[8] = { 2, 3, 4, 5, 6, 7, 8, 9 };
    for (int ci = 0; ci < 8; ci++) {
        int cap = caps[ci];
        double tot_ms = 0.0, wait_ms = 0.0;
        int a55_done_blks = 0, a78_stolen_blks = 0;
        float max_err = 0.0f;
        for (int tok = -1; tok < 5; tok++) {
            memset(y_acc, 0, DS41_H * sizeof(float));
            double t0 = now_us();
            double tw = 0.0;
            for (int l = 0; l < DS41_N_LAYERS; l++) {
                int last = lk[l] - 1;
                part_gu_ctx_t pctx;
                memset(&pctx, 0, sizeof(pctx));
                pctx.qt_g = lqg[l]; pctx.qt_u = lqu[l];
                pctx.wg = Wg[l][last]; pctx.wu = Wu[l][last];
                pctx.xq_h = xq_in; pctx.g_buf = yg_a55; pctx.u_buf = yu_a55;
                pctx.xq_mid = xq_mid_p; pctx.a55_cap = cap;

                /* Launch A55 on blocks 0..cap-1 of last expert while A78C computes experts 0..last-1! */
                a55p.ctx = &pctx;
                for (int b = 0; b < 9; b++) { a55p.blk_go[b] = -1; a55p.blk_done_thr[b] = 0; }
                __atomic_store_n(&a55p.done_cnt, 0, __ATOMIC_RELAXED);
                __atomic_fetch_add(&a55p.gen, 1, __ATOMIC_RELEASE);

                for (int e = 0; e < last; e++) {
                    mat_job_t jf = { .qtype = lqg[l], .W = Wg[l][e], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {yg, yu}, .kind = 1, .qtype2 = lqu[l], .W2 = Wu[l][e], .xq_mid = xq_mid };
                    mat_job_t jd = { .qtype = lqd[l], .W = Wd[l][e], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {yd}, .kind = 0 };
                    a78_pool_run(&p4, &jf); a78_pool_run(&p4, &jd);
                    for (int i = 0; i < DS41_H; i++) y_acc[i] += yd[i];
                }

                /* Now A78C computes guaranteed blocks [cap..9) FIRST (giving A55 extra time to finish!), then steals any unclaimed in [0..cap)! */
                run_a78_blocks_gu(&p4, &pctx, cap, 9);
                int steal_from = cap;
                for (int b = cap - 1; b >= 0; b--) {
                    int exp0 = 0;
                    if (__atomic_compare_exchange_n(&pctx.blk_st[b], &exp0, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        steal_from = b;
                    } else {
                        break;
                    }
                }
                if (steal_from < cap) {
                    run_a78_blocks_gu(&p4, &pctx, steal_from, cap);
                    if (tok >= 0) a78_stolen_blks += (cap - steal_from);
                }
                if (tok >= 0) a55_done_blks += steal_from;
                double tw0 = now_us();
                while (__atomic_load_n(&a55p.done_cnt, __ATOMIC_ACQUIRE) < 4) __asm__ volatile("yield" ::: "memory");
                tw += (now_us() - tw0) / 1000.0;

                /* Complete down on A78C using the single ordered xq_mid_p[0..8]! */
                mat_job_t jd = { .qtype = lqd[l], .W = Wd[l][last], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid_p}, .ys = {yd}, .kind = 0 };
                a78_pool_run(&p4, &jd);
                for (int i = 0; i < DS41_H; i++) y_acc[i] += yd[i];
            }
            double dt = (now_us() - t0) / 1000.0;
            if (tok == 0) {
                for (int i = 0; i < DS41_H; i++) { float e = fabsf(y_acc[i] - y_ref[i]); if (e > max_err) max_err = e; }
            }
            if (tok >= 0) { tot_ms += dt; wait_ms += tw; }
        }
        tot_ms /= 5.0; wait_ms /= 5.0;
        printf("  [b] +A55 partial GU (%d/9 blks, work-steal): %6.2f ms/tok (%+6.2f ms, %+.1f%%) | wait=%4.2fms a55=%.0f/t stole=%.0f/t err=%.1e\n",
               cap, tot_ms, tot_ms - base_ms, 100.0 * (1.0 - tot_ms / base_ms),
               wait_ms, (double)a55_done_blks / 5.0, (double)a78_stolen_blks / 5.0, max_err);
    }

    /* (c) 4xA78C + Hexagon v75 HVX (Q4_OP_DS41_IQ_GEMV: 1 expert/layer on NPU with real uncached rpcmem copy + sync) */
    {
        void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
        if (!lib) lib = dlopen("libcdsprpc.so", RTLD_NOW);
        if (lib) {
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
            g_dq_write = dlsym(lib, "dspqueue_write"); g_dq_read = dlsym(lib, "dspqueue_read"); g_dq_read_nb = dlsym(lib, "dspqueue_read_noblock");

            struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
            remote_handle64 h = 0;
            if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) == 0 &&
                h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) == 0) {
                rpcmem_init();
                uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
                int io_fd = rpcmem_to_fd(io_buf);
                fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3);
                dspqueue_t q = NULL; uint64_t qid = 0;
                dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
                dq_export(q, &qid);
                uint32_t *in = rpcmem_alloc(25, 1, 64), *out = rpcmem_alloc(25, 1, 64);
                in[0] = (uint32_t)(qid & 0xffffffffu); in[1] = (uint32_t)(qid >> 32);
                in[2] = (uint32_t)io_fd; in[3] = Q4_NPU_IO_TOTAL; in[4] = Q4_HMX_FP16;
                remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
                h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);

                const size_t stg_sz = 16u * 1024u * 1024u;
                uint8_t *stg = rpcmem_alloc(25, 0, (int)stg_sz); /* uncached staging */
                int sfd = rpcmem_to_fd(stg);
                fastrpc_mmap(CDSP_DOMAIN_ID, sfd, stg, 0, stg_sz, 3);
                in[0] = (uint32_t)sfd; in[1] = (uint32_t)stg_sz; h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
                uint32_t sva = out[1];

                float *x_io = (float *)(io_buf + Q4_NPU_IO_X_OFF);
                float *y_io = (float *)(io_buf + Q4_NPU_IO_Y_OFF);
                memcpy(x_io, x_in, DS41_H * sizeof(float));

                /* Measure both: (c1) 1 expert/layer on HVX (with real memcpy staging + sync), and (c2) zero-copy static rpcmem ideal bound! */
                for (int zc = 0; zc < 2; zc++) {
                    double t_tot = 0.0, t_copy = 0.0, t_wait = 0.0, t_dsp = 0.0;
                    int bad_st = 0;
                    for (int tok = -1; tok < 3; tok++) {
                        double t0 = now_us(), cp = 0.0, wt = 0.0, ds = 0.0;
                        for (int l = 0; l < DS41_N_LAYERS; l++) {
                            int last = lk[l] - 1;
                            size_t sg = ds41_type_row_bytes(lqg[l], DS41_H) * DS41_MOE_INTER;
                            size_t su = ds41_type_row_bytes(lqu[l], DS41_H) * DS41_MOE_INTER;
                            size_t sd = ds41_type_row_bytes(lqd[l], DS41_MOE_INTER) * DS41_H;
                            uint32_t off_u = (uint32_t)((sg + 4095u) & ~(size_t)4095u);
                            uint32_t off_d = (uint32_t)((off_u + su + 4095u) & ~(size_t)4095u);
                            if (!zc) {
                                double tc0 = now_us();
                                memcpy(stg, Wg[l][last], sg);
                                memcpy(stg + off_u, Wu[l][last], su);
                                memcpy(stg + off_d, Wd[l][last], sd);
                                cp += (now_us() - tc0) / 1000.0;
                            }
                            /* Submit HVX gate+up async while 4xA78C runs experts 0..last-1! */
                            q4_npu_cmd_t cgu = {0};
                            cgu.gemv.op = Q4_OP_DS41_IQ_GEMV; cgu.gemv.in_dim = DS41_H;
                            cgu.gemv.group_size = (uint32_t)lqg[l];
                            cgu.gemv.n_mats = 2u; cgu.gemv.batch = 1u; cgu.gemv.x_off = Q4_NPU_IO_X_OFF;
                            cgu.gemv.mats[0] = (q4_mat_desc_t){ sva, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF };
                            cgu.gemv.mats[1] = (q4_mat_desc_t){ sva + off_u, 0u, 0u, DS41_MOE_INTER, Q4_NPU_IO_Y_OFF + 4u * DS41_MOE_INTER * 4u };
                            struct q4_dq_buffer bufs[1] = {{ (uint32_t)io_fd, DS41_H * 4u, Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }};
                            g_dq_write(q, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, bufs, sizeof(cgu), (const uint8_t *)&cgu, Q4_DQ_TIMEOUT_NONE);

                            /* A78C computes first (last-1) experts while HVX computes gate+up */
                            int mid_e = (last >= 2) ? (last - 1) : last;
                            for (int e = 0; e < mid_e; e++) {
                                mat_job_t jf = { .qtype = lqg[l], .W = Wg[l][e], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {yg, yu}, .kind = 1, .qtype2 = lqu[l], .W2 = Wu[l][e], .xq_mid = xq_mid };
                                mat_job_t jd = { .qtype = lqd[l], .W = Wd[l][e], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {yd}, .kind = 0 };
                                a78_pool_run(&p4, &jf); a78_pool_run(&p4, &jd);
                            }
                            /* Wait HVX gate+up -> SiLU -> submit HVX down async */
                            double tw0 = now_us();
                            q4_npu_resp_t r1 = {0}; uint32_t fl = 0, nb = 0, ml = sizeof(r1);
                            g_dq_read(q, &fl, 0, &nb, NULL, sizeof(r1), &ml, (uint8_t *)&r1, Q4_DQ_TIMEOUT_NONE);
                            if (r1.status != 0) bad_st++;
                            wt += (now_us() - tw0) / 1000.0; ds += r1.dsp_us / 1000.0;
                            float *x_mid_io = (float *)(io_buf + Q4_NPU_IO_X_OFF + 65536u);
                            for (int i = 0; i < DS41_MOE_INTER; i++) x_mid_io[i] = silu_limit10(y_io[i], y_io[4 * DS41_MOE_INTER + i]);
                            q4_npu_cmd_t cdn = {0};
                            cdn.gemv.op = Q4_OP_DS41_IQ_GEMV; cdn.gemv.in_dim = DS41_MOE_INTER;
                            cdn.gemv.group_size = (uint32_t)lqd[l];
                            cdn.gemv.n_mats = 1u; cdn.gemv.batch = 1u; cdn.gemv.x_off = Q4_NPU_IO_X_OFF + 65536u;
                            cdn.gemv.mats[0] = (q4_mat_desc_t){ sva + off_d, 0u, 0u, DS41_H, Q4_NPU_IO_Y_OFF };
                            struct q4_dq_buffer b2[1] = {{ (uint32_t)io_fd, DS41_MOE_INTER * 4u, Q4_NPU_IO_X_OFF + 65536u, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }};
                            g_dq_write(q, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, b2, sizeof(cdn), (const uint8_t *)&cdn, Q4_DQ_TIMEOUT_NONE);

                            for (int e = mid_e; e < last; e++) {
                                mat_job_t jf = { .qtype = lqg[l], .W = Wg[l][e], .M = DS41_MOE_INTER, .K = DS41_H, .B = 1, .xqs = {xq_in}, .ys = {yg, yu}, .kind = 1, .qtype2 = lqu[l], .W2 = Wu[l][e], .xq_mid = xq_mid };
                                mat_job_t jd = { .qtype = lqd[l], .W = Wd[l][e], .M = DS41_H, .K = DS41_MOE_INTER, .B = 1, .xqs = {xq_mid}, .ys = {yd}, .kind = 0 };
                                a78_pool_run(&p4, &jf); a78_pool_run(&p4, &jd);
                            }
                            tw0 = now_us();
                            q4_npu_resp_t r2 = {0}; ml = sizeof(r2); nb = 0;
                            g_dq_read(q, &fl, 0, &nb, NULL, sizeof(r2), &ml, (uint8_t *)&r2, Q4_DQ_TIMEOUT_NONE);
                            if (r2.status != 0) bad_st++;
                            wt += (now_us() - tw0) / 1000.0; ds += r2.dsp_us / 1000.0;
                        }
                        if (tok >= 0) { t_tot += (now_us() - t0) / 1000.0; t_copy += cp; t_wait += wt; t_dsp += ds; }
                    }
                    t_tot /= 3.0; t_copy /= 3.0; t_wait /= 3.0; t_dsp /= 3.0;
                    printf("  [c%d] +HVX 1 exp/L (%s): %6.2f ms/tok (%+6.2f ms) | copy=%5.1fms wait=%5.1fms dsp=%5.1fms bad=%d | +128.6ms=%.1fms (%.2f tok/s) | 5tps_gate: %s\n",
                           zc + 1, zc ? "zero-copy static rpcmem" : "real memcpy->rpcmem   ",
                           t_tot, t_tot - base_ms, t_copy, t_wait, t_dsp, bad_st,
                           t_tot + 128.6, 1000.0 / (t_tot + 128.6),
                           (t_tot + 128.6 <= 200.0) ? "PASS" : "NO-GO (>200ms)");
                }
                q4_npu_cmd_t stop = {0}; stop.hdr.op = Q4_OP_STOP;
                npu_call(q, &stop, io_fd, 0, 0);
                h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
                dq_close(q);
                fastrpc_munmap(CDSP_DOMAIN_ID, sfd, stg, stg_sz); rpcmem_free(stg);
                fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
                rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
                h_close(h);
            }
        }
    }

    __atomic_store_n(&a55p.stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 4; i++) pthread_join(a55p.th[i], NULL);
    a78_pool_destroy(&p4);
    for (int l = 0; l < DS41_N_LAYERS; l++)
        for (int e = 0; e < lk[l]; e++) { free(Wg[l][e]); free(Wu[l][e]); free(Wd[l][e]); }
    free(x_in); free(yg); free(yu); free(yd); free(yg_a55); free(yu_a55); free(y_acc); free(y_ref);
    free(xq_in); free(xq_mid); free(xq_mid_p);
}

int main(int argc, char **argv) {
    const char *dir = NULL;
    const char *only = "all";
    int nthreads = 4;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }

    printf("===========================================================================\n");
    printf(" VENTUNO Q Bare-Metal DeepSeek-V4.1-Flash-1214 2-bit Microbenchmark Suite\n");
    printf("===========================================================================\n");

    ds41_gguf_index_t idx;
    memset(&idx, 0, sizeof(idx));
    idx.engram_fd_direct = -1;
    for (int i = 0; i < DS41_MAX_SHARDS; i++) { idx.fds_direct[i] = -1; idx.fds_buf[i] = -1; }
    for (int l = 0; l < DS41_N_LAYERS; l++)
        for (int k = 0; k < 3; k++) idx.exp_banks[l][k].shard_idx = -1;

    if (dir) {
        double t0 = now_us();
        int ns = ds41_gguf_open_dir(&idx, dir);
        int n_exp_layers = 0;
        for (int l = 0; l < DS41_N_LAYERS; l++)
            if (idx.exp_banks[l][0].shard_idx >= 0 && idx.exp_banks[l][1].shard_idx >= 0 && idx.exp_banks[l][2].shard_idx >= 0)
                n_exp_layers++;
        printf("GGUF Index (%s): %d shards, %d tensors, %d/40 routed-expert layers, Engram=%s (%.1f ms)\n",
               dir, ns, idx.n_tensors, n_exp_layers,
               idx.engram_fd_direct >= 0 ? "OPEN" : "missing", (now_us() - t0) / 1000.0);
    }

    int do_all = (strcmp(only, "all") == 0);
    if (do_all || strcmp(only, "cpu") == 0)     run_bench_cpu(&idx, nthreads);
    if (do_all || strcmp(only, "io") == 0)      run_bench_io(&idx);
    if (do_all || strcmp(only, "overlap") == 0) run_bench_overlap(&idx, nthreads);
    if (do_all || strcmp(only, "npu") == 0)     run_bench_npu();
    if (do_all || strcmp(only, "npu_iq") == 0)  run_bench_npu_iq(&idx);
    if (strcmp(only, "mix") == 0)              run_bench_mix(&idx, nthreads);
    if (strcmp(only, "bw") == 0)               run_bench_bw(&idx);
    if (strcmp(only, "iq1m_v13") == 0)         run_bench_iq1m_v13(&idx);
    if (strcmp(only, "dense_head") == 0)       run_bench_dense_head();
    if (strcmp(only, "ram_5tps") == 0)         run_bench_ram_5tps(&idx);

    ds41_gguf_close(&idx);
    printf("\n[DONE] ds41_microbench complete.\n");
    return 0;
}
