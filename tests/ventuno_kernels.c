/* Run on an AArch64 target with the same GCC flags as build_ventuno_v75.sh. */
#define main engine_main
#include "../src/qwen4_engine.c"
#undef main

static uint32_t rng = 1234;
static uint32_t sample_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static uint16_t sample_bf16(void) {
    return (sample_u32() & 0x807f) | ((118 + sample_u32() % 10) << 7);
}

/* Nonuniform bytes catch misaligned pieces and swaps between experts. */
static int check_io(void) {
    enum { N = 4, S = Q4_EXPERT_STRIDE };
    static uint8_t original[N][S], dst[N][S], saved[N][S];
    int indices[N] = {0, 1, 2, 3};
    uniq_exp_t ue[N] = {0};
    FILE *file = tmpfile();
    if (!file) { perror("tmpfile"); return 1; }
    expert_cache_t ec = { .fd_normal = fileno(file), .fd_direct = -1 };
    ensure_batch_scratch();
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < S; j++) original[i][j] = (uint8_t)sample_u32();
        if (fwrite(original[i], 1, S, file) != S) return 1;
        g_spec_io.exp_ids[i] = ue[i].exp_id = N - 1 - i;
        g_batch_dcopy.dst[i] = dst[i];
        g_batch_dcopy.src[i] = g_tok1_scratch[i];
        g_batch_dcopy.demote_dst[i] = saved[i];
    }
    if (fflush(file)) return 1;
    g_spec_io.ec = &ec;
    g_f1a_io.ec = &ec;
    g_f1a_io.uexps = ue;
    g_f1a_io.indices = indices;
    g_f1a_io.miss_ptrs = g_tok1_scratch;
    for (int fast = 0; fast <= 1; fast++) {
        g_ventuno_fast = fast;
        for (int n = 1; n <= N; n++) {
            for (int i = 0; i < n; i++) {
                memset(g_spec_buf[i], 0, S);
                memset(g_tok1_scratch[i], 0, S);
                memset(saved[i], 0, S);
                memcpy(dst[i], original[i], S);
                atomic_init(&g_f1a_io.remaining[i], expert_read_parts(n));
            }
            g_spec_io.n_cand = g_f1a_io.n_indices = g_batch_dcopy.n_copies = n;
            atomic_init(&g_spec_io.next_io, 0);
            atomic_init(&g_f1a_io.next_io, 0);
            io_pool_start_raw(spec_pure_io_worker, &g_spec_io);
            io_pool_wait();
            io_pool_start_raw2(batch_miss_pure_io_worker, batch_miss_deferred_copy_worker, &g_f1a_io);
            for (int i = 0; i < n; i++) {
                while (atomic_load_explicit(&g_f1a_io.remaining[i], memory_order_acquire)) cpu_relax();
                if (memcmp(g_tok1_scratch[i], original[ue[i].exp_id], S)) return 1;
            }
            io_pool_wait_copy();
            for (int i = 0; i < n; i++) {
                if (memcmp(g_spec_buf[i], original[ue[i].exp_id], S) ||
                    memcmp(dst[i], original[ue[i].exp_id], S) ||
                    memcmp(saved[i], original[i], S)) return 1;
            }
            printf("I/O fast=%d experts=%d exact\n", fast, n);
        }
        io_pool_destroy();
    }
    fclose(file);
    return 0;
}

#if defined(Q4_LINUX_NPU) && defined(Q4_HAS_ARM_DOT) && !defined(__ARM_FEATURE_MATMUL_INT8)
static int check_prefill(void) {
    enum { M = 257, BMAX = 128 };
    static uint32_t w[M * Q4_CD / 8];
    static uint16_t s[M * Q4_CD / 64], z[M * Q4_CD / 64];
    static float x[BMAX * Q4_CD], y[2][BMAX * M];
    static xq_cpu_t q[BMAX];
    int batches[] = { 5, 6, 7, 8, 16, 31, 32, 57, 64, 100, 128 };
    for (int i = 0; i < M * Q4_CD / 8; ++i) w[i] = sample_u32();
    for (int i = 0; i < M * Q4_CD / 64; ++i) {
        s[i] = sample_bf16();
        z[i] = sample_bf16();
    }
    for (int i = 0; i < BMAX * Q4_CD; ++i) x[i] = (int32_t)sample_u32() * 0x1p-30f;
    g_ventuno_fast = 1;
    int failures = 0;
    for (int K = 256; K <= Q4_CD; K *= 2) {
        qmat_t m = { w, s, z, 0,0,0, M, K, 4, 64 };
        quantize_x_batch(x, BMAX, K, 64, q);
        for (size_t j = 0; j < sizeof(batches)/sizeof(*batches); ++j) {
            int B = batches[j];
            double us[2];
            for (int opt = 0; opt < 2; opt++) {
                g_v75_prefill_sdot = opt;
                gemm_ctx_t c = { &m, x, q, NULL, B, y[opt] };
                double t0 = now_s();
                for (int rep = 0; rep < 3; rep++)
                    for (int t = 0; t < 4; t++) gemm_q4_g64_slice(t, 4, &c);
                us[opt] = (now_s() - t0) * 1e6 / 3;
            }
            int bad = memcmp(y[0], y[1], B * M * sizeof(float)) != 0;
            failures += bad;
            printf("prefill K=%d B=%d %.1f -> %.1f us %s\n", K, B, us[0], us[1], bad ? "FAIL" : "exact");
        }
    }
    return failures;
}
#endif

int main(void) {
    enum { M = 513 };
    static uint32_t w[M * Q4_D / 8];
    static uint16_t s[M * Q4_D / 64], z[M * Q4_D / 64], gate[M * Q4_D];
    static float x[4 * Q4_D], y[2][4 * M];
    static xq_cpu_t q[4];
    for (size_t i = 0; i < sizeof(w)/sizeof(*w); i++) w[i] = sample_u32();
    for (size_t i = 0; i < sizeof(s)/sizeof(*s); i++) {
        s[i] = sample_bf16();
        z[i] = sample_bf16();
    }
    for (int i = 0; i < M * Q4_D; i++) gate[i] = sample_bf16();
    for (int i = 0; i < 4 * Q4_D; i++) x[i] = (int32_t)sample_u32() * 0x1p-30f;
    int failures = 0;
    for (int K = Q4_MOE_INTER; K <= Q4_D; K *= 2) {
        for (int B = 1; B <= 4; B++) {
            quantize_x_batch(x, B, K, 64, q);
            qmat_t mat = { w, s, z, 0,0,0, M, K, 4, 64 };
            for (int router = 0; router <= 1; router++) {
                double us[2];
                for (int fast = 0; fast <= 1; fast++) {
                    g_ventuno_fast = fast;
                    gemm_ctx_t ctx = { &mat, x, q, NULL, B, y[fast] };
                    bf16_gemm_ctx_t rt = { gate, M, K, B, x, NULL, y[fast] };
                    int nt = fast ? 4 : 1;
                    double t0 = now_s();
                    for (int rep = 0; rep < 25; rep++) {
                        for (int tid = 0; tid < nt; tid++) {
                            if (router) bf16_gemm_slice(tid, nt, &rt);
                            else gemm_q4_g64_slice(tid, nt, &ctx);
                        }
                    }
                    us[fast] = (now_s() - t0) * 1e6 / 25;
                }
                int bad = memcmp(y[0], y[1], B * M * sizeof(float)) != 0;
                failures += bad;
                printf("%s K=%d B=%d %.1f -> %.1f us %s\n", router ? "gate" : "Q4", K, B,
                       us[0], us[1], bad ? "FAIL" : "exact");
            }
        }
    }
#if defined(Q4_LINUX_NPU) && defined(Q4_HAS_ARM_DOT) && !defined(__ARM_FEATURE_MATMUL_INT8)
    failures += check_prefill();
#endif
    return failures != 0 || check_io();
}
