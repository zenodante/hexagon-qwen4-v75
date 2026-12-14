#define Q4_DF2_STANDALONE 1
#include "../src/qwen4_dflash2.h"

static int check_finite(const float *a, int n, float *rms_out) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
        ss += (double)a[i] * (double)a[i];
    }
    if (rms_out) *rms_out = (float)sqrt(ss / (double)n);
    return 1;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "/Volumes/ming/Ventuno-Q-Qwen4/qwen4_dflash2.pack";
    q4_df2_t df;
    if (q4_df2_load(&df, path) != 0) {
        fprintf(stderr, "FAIL: q4_df2_load\n");
        return 1;
    }

    /* 1. Verify TileQ4_0_4r GEMM vs direct FP32 dequant on fc.weight (first 4 rows) */
    const int K = df.fc.cols;
    float *x = (float *)malloc((size_t)K * sizeof(float));
    for (int i = 0; i < K; i++) x[i] = sinf((float)(i + 1) * 0.017f) * 0.3f;

    q4_df2_q8_blk_t *xq = (q4_df2_q8_blk_t *)malloc((size_t)(K / 32) * sizeof(q4_df2_q8_blk_t));
    q4_df2_quantize_q8(x, K, xq);
    float fast4[Q4_DF2_MAX_BLOCK][4];
    q4_df2_dot4r_batch(df.fc.tiles, df.fc.nb_k, xq, 1, fast4);

    float ref4[4] = {0, 0, 0, 0};
    for (int kb = 0; kb < df.fc.nb_k; kb++) {
        const q4_df2_tile_q4_t *t = df.fc.tiles + kb;
        for (int r = 0; r < 4; r++) {
            float dw = q4_df2_f16_to_f32(t->d[r]);
            const uint8_t *qr = t->qs + r * 16;
            for (int j = 0; j < 16; j++) {
                float wlo = dw * (float)((int)(qr[j] & 0x0F) - 8);
                float whi = dw * (float)((int)(qr[j] >> 4)   - 8);
                ref4[r] += wlo * x[kb * 32 + j] + whi * x[kb * 32 + j + 16];
            }
        }
    }
    float max_err = 0.0f;
    for (int r = 0; r < 4; r++) {
        float err = fabsf(fast4[0][r] - ref4[r]);
        if (err > max_err) max_err = err;
        printf("  fc row %d: fast=%.5f ref=%.5f err=%.5f\n", r, fast4[0][r], ref4[r], err);
    }
    if (max_err > 0.05f) {
        fprintf(stderr, "FAIL: GEMM err %.5f too large\n", max_err);
        return 1;
    }

    /* 2. Test update_context (8 tokens) + forward_block (B=4 -> 3 drafts) */
    const int n_ctx = 8;
    const int tap_dim = df.n_taps * df.hidden;
    float *taps = (float *)malloc((size_t)n_ctx * tap_dim * sizeof(float));
    for (int i = 0; i < n_ctx * tap_dim; i++) taps[i] = cosf((float)(i + 3) * 0.013f) * 0.5f;
    q4_df2_update_context(&df, NULL, taps, n_ctx, 0);
    if (df.ctx_len != n_ctx) {
        fprintf(stderr, "FAIL: ctx_len=%d != %d\n", df.ctx_len, n_ctx);
        return 1;
    }

    const int B = 4;
    float *emb = (float *)malloc((size_t)B * df.hidden * sizeof(float));
    float *out = (float *)malloc((size_t)(B - 1) * df.hidden * sizeof(float));
    for (int i = 0; i < B * df.hidden; i++) emb[i] = sinf((float)(i + 7) * 0.011f) * 0.05f;
    q4_df2_forward_block(&df, NULL, emb, B, n_ctx, out);

    for (int d = 0; d < B - 1; d++) {
        float rms = 0.0f;
        if (!check_finite(out + (size_t)d * df.hidden, df.hidden, &rms) || rms < 1e-4f || rms > 1e3f) {
            fprintf(stderr, "FAIL: draft %d bad output rms=%.6f\n", d, rms);
            return 1;
        }
        printf("  draft[%d] finite PASS: rms=%.4f out[0..3]=%.4f %.4f %.4f %.4f\n",
               d, rms, out[d * df.hidden + 0], out[d * df.hidden + 1],
               out[d * df.hidden + 2], out[d * df.hidden + 3]);
    }

    q4_df2_reset(&df);
    if (df.ctx_len != 0) { fprintf(stderr, "FAIL: reset ctx_len=%d\n", df.ctx_len); return 1; }
    free(x); free(xq); free(taps); free(emb); free(out);
    q4_df2_free(&df);
    printf("ALL DFLASH2 UNIT TESTS PASS!\n");
    return 0;
}
