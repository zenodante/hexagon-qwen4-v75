#include "../src/qwen4_tarkh.h"

static uint32_t rng_s = 0x12345678u;
static uint32_t rng_u32(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 17;
    rng_s ^= rng_s << 5;
    return rng_s;
}

static int test_synthetic_code(uint8_t code, int N, int K, int B) {
    const int n_kb = K / 64;
    const int strip_step = (code == Q4_TVQ_2P5) ? 80 : 96;
    const int cb_bytes   = (code == Q4_TVQ_2P5) ? 64 : 128;

    uint8_t  *packed = (uint8_t  *)malloc((size_t)(N / 4) * n_kb * strip_step);
    int8_t   *cb     = (int8_t   *)malloc((size_t)cb_bytes);
    uint16_t *s_row  = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    uint32_t *signs  = (uint32_t *)malloc((size_t)(K / 32) * sizeof(uint32_t));
    uint16_t *perm   = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));

    for (size_t i = 0; i < (size_t)(N / 4) * n_kb * strip_step; i++) packed[i] = (uint8_t)(rng_u32() & 0xFFu);
    for (int i = 0; i < cb_bytes; i++) cb[i] = (int8_t)((int)(rng_u32() % 201u) - 100);
    for (int i = 0; i < N; i++) {
        /* Valid FP16 scale in ~[0.5, 2.0] */
        s_row[i] = (uint16_t)(0x3800u + (rng_u32() & 0x07FFu));
    }
    for (int i = 0; i < K / 32; i++) signs[i] = rng_u32();
    for (int i = 0; i < K; i++) perm[i] = (uint16_t)i;
    for (int i = K - 1; i > 0; i--) {
        int j = (int)(rng_u32() % (uint32_t)(i + 1));
        uint16_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }

    q4_tvq_mat_t W;
    memset(&W, 0, sizeof(W));
    W.code = code; W.N = N; W.K = K; W.rot_in = 256; W.unit = 0.025f;
    W.packed = packed; W.codebook = cb; W.s_row = s_row; W.sign_in = signs; W.perm_in = perm;

    float *x_all = (float *)malloc((size_t)B * K * sizeof(float));
    q4_tvq_x8_t xs[Q4_TVQ_MAX_BATCH];
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < K; i++) x_all[b * K + i] = sinf((float)(b * 131 + i + 1) * 0.037f) * 1.3f;
        q4_tvq_prepare_x(x_all + b * K, K, W.rot_in, W.sign_in, W.perm_in, &xs[b]);
    }

    float *y_fast = (float *)malloc((size_t)B * N * sizeof(float));
    q4_tvq_gemm_ctx_t ctx = { &W, xs, y_fast, B, 0, N };
    q4_tvq_gemm_worker(0, 1, &ctx);

    /* Compare against scalar oracle decode_row_i8 */
    int8_t *w_row = (int8_t *)malloc((size_t)K);
    int8_t *xq_lin = (int8_t *)malloc((size_t)K);
    float max_err = 0.0f;
    for (int b = 0; b < B; b++) {
        /* Undo 2D deinterleave to get exact rotated INT8 activation */
        for (int kb = 0; kb < n_kb; kb++) {
            for (int j = 0; j < 16; j++) {
                xq_lin[kb * 64 +  0 + 2 * j + 0] = xs[b].q2d[kb * 64 +  0 + j];
                xq_lin[kb * 64 +  0 + 2 * j + 1] = xs[b].q2d[kb * 64 + 16 + j];
                xq_lin[kb * 64 + 32 + 2 * j + 0] = xs[b].q2d[kb * 64 + 32 + j];
                xq_lin[kb * 64 + 32 + 2 * j + 1] = xs[b].q2d[kb * 64 + 48 + j];
            }
        }
        for (int r = 0; r < N; r++) {
            q4_tvq_decode_row_i8(&W, r, w_row);
            int32_t dot = 0;
            for (int c = 0; c < K; c++) dot += (int32_t)w_row[c] * (int32_t)xq_lin[c];
            float ref = (float)dot * (q4_tk_f16_to_f32(s_row[r]) * W.unit * xs[b].scale);
            float got = y_fast[b * N + r];
            float err = fabsf(got - ref);
            if (err > max_err) max_err = err;
        }
    }

    printf("SYNTHETIC %s (N=%d K=%d B=%d): max_abs_err=%.9f\n",
           code == Q4_TVQ_2P5 ? "TVQ2p5" : "TVQ3", N, K, B, max_err);

    free(packed); free(cb); free(s_row); free(signs); free(perm);
    free(x_all); free(y_fast); free(w_row); free(xq_lin);
    return (max_err <= 1e-5f) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (test_synthetic_code(Q4_TVQ_2P5, 128, 512, 4) != 0) return 1;
    if (test_synthetic_code(Q4_TVQ_3,   128, 2048, 4) != 0) return 1;

    if (argc > 1) {
        q4_tarkh_file_t tf;
        if (q4_tarkh_open(&tf, argv[1]) != 0) return 1;
        q4_tvq_mat_t lm, gu0, dn0;
        q4_tk_bf16_t hc_n;
        q4_tk_int8row_t emb;
        if (q4_tarkh_get_tvq(&tf, "lm_head.weight", &lm) != 0 ||
            q4_tarkh_get_tvq(&tf, "model.language_model.layers.0.mlp.experts.0.gate_up", &gu0) != 0 ||
            q4_tarkh_get_tvq(&tf, "model.language_model.layers.0.mlp.experts.0.down", &dn0) != 0 ||
            q4_tarkh_get_bf16(&tf, "model.language_model.hyper_connection_mixer.hc_norm.weight", &hc_n) != 0 ||
            q4_tarkh_get_int8row(&tf, "model.language_model.embed_tokens.weight", &emb) != 0) {
            fprintf(stderr, "FAIL: missing expected tensors in %s\n", argv[1]);
            return 1;
        }
        printf("REAL FILE CHECK: lm_head=[%d,%d] code=%d unit=%.6f | L0.e0.gu=[%d,%d] | emb=[%d,%d]\n",
               lm.N, lm.K, lm.code, lm.unit, gu0.N, gu0.K, emb.N, emb.K);

        /* Run L0.e0 FFN on B=2 synthetic input and check finite output */
        float x[2 * 2048], out[2 * 2048];
        q4_tvq_x8_t x8[2];
        for (int i = 0; i < 2 * 2048; i++) x[i] = sinf((float)(i + 1) * 0.013f) * 0.2f;
        for (int b = 0; b < 2; b++) q4_tvq_prepare_x(x + b * 2048, 2048, gu0.rot_in, gu0.sign_in, gu0.perm_in, &x8[b]);
        q4_tvq_expert_ffn_batch(&gu0, &dn0, x8, 2, out);
        double ss = 0.0;
        for (int i = 0; i < 2 * 2048; i++) {
            if (!isfinite(out[i])) { fprintf(stderr, "FAIL: non-finite expert out\n"); return 1; }
            ss += (double)out[i] * (double)out[i];
        }
        printf("REAL L0.e0 FFN PASS: rms=%.5f out[0..3]=%.5f %.5f %.5f %.5f\n",
               sqrt(ss / (2.0 * 2048.0)), out[0], out[1], out[2], out[3]);

        /* Verify bf16_gemm compiles & runs cleanly */
        float h_y[4];
        q4_tk_bf16_t inj;
        if (q4_tarkh_get_bf16(&tf, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", &inj) == 0) {
            float x8k[8192];
            for (int i = 0; i < 8192; i++) x8k[i] = 0.01f;
            q4_tk_bf16_gemm(&inj, x8k, 1, h_y);
            printf("REAL BF16 GEMM PASS: h_y[0..3]=%.5f %.5f %.5f %.5f\n", h_y[0], h_y[1], h_y[2], h_y[3]);
        }
        q4_tarkh_close(&tf);
    }
    printf("ALL TARKH TVQ UNIT TESTS PASS!\n");
    return 0;
}
