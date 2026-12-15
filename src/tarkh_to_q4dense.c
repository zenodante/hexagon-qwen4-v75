/*
 * tarkh_to_q4dense.c — Convert non-expert dense weights + lm_head from
 * Qwen4-35B-A3B-Tarkh-v2-L.tarkh into hexagon-qwen4-v75's native Q4DENSE1
 * binary format (qwen4_dense_tarkh_q4.bin), preserving 100% compatibility with
 * Direct FP16 HMX Prefill, fused VTCM mHC, QSA+MFlashKV, NVMe BF16 Embed+Engram,
 * DFlash-2, SAM, and --serve.
 *
 * Clean-room MIT implementation.
 */
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "qwen4_tarkh.h"

typedef enum {
    OUT_RAW_BF16 = 0,
    OUT_RAW_CONST = 1,
    OUT_Q4_G64 = 2,
    OUT_Q8_G64 = 3,
    OUT_Q6_G64 = 4
} out_kind_t;

typedef struct {
    char       out_name[144]; /* sorted key in Q4DENSE1 JSON */
    char       src_name[144]; /* source tensor name in .tarkh (empty for constants) */
    out_kind_t kind;
    int        sub_part;      /* 0=weight/raw, 1=scales, 2=biases */
    int        src_is_bf16;   /* 1 if source in .tarkh is exact BF16 instead of TVQ */
    int        rows, cols;
    uint64_t   offset;
    uint64_t   size;
    const void *const_ptr;
} out_ent_t;

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static int pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t d = 0;
    while (d < n) {
        ssize_t r = pwrite(fd, p + d, n - d, off + (off_t)d);
        if (r <= 0) return -1;
        d += (size_t)r;
    }
    return 0;
}

static int cmp_out_ent(const void *a, const void *b) {
    return strcmp(((const out_ent_t *)a)->out_name, ((const out_ent_t *)b)->out_name);
}

/* Decode one row of TVQ matrix back to original (unrotated, unpermuted) float32[K] */
static void decode_tvq_row_orig_f32(const q4_tvq_mat_t *W, int row, float *orig_out) {
    int8_t w_i8[Q4_TVQ_MAX_K];
    float  rot[Q4_TVQ_MAX_K];
    q4_tvq_decode_row_i8(W, row, w_i8);
    float sc = q4_tk_f16_to_f32(W->s_row[row]) * W->unit;
    for (int i = 0; i < W->K; i++) rot[i] = (float)w_i8[i] * sc;
    if (W->rot_in == 256) {
        for (int base = 0; base < W->K; base += 256) {
            q4_tvq_fwht256_inplace(rot + base);
        }
        if (W->sign_in) {
            for (int i = 0; i < W->K; i++) {
                if ((W->sign_in[i >> 5] >> (i & 31)) & 1u) rot[i] = -rot[i];
            }
        }
    }
    if (W->perm_in) {
        for (int i = 0; i < W->K; i++) orig_out[W->perm_in[i]] = rot[i];
    } else {
        memcpy(orig_out, rot, (size_t)W->K * sizeof(float));
    }
}

static void quant_row_q4_g64(const float *x, int K, uint8_t *w_out, uint16_t *s_out, uint16_t *b_out) {
    int ng = K / 64;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float vmin = xg[0], vmax = xg[0];
        for (int i = 1; i < 64; i++) {
            if (xg[i] < vmin) vmin = xg[i];
            if (xg[i] > vmax) vmax = xg[i];
        }
        float range = vmax - vmin;
        float sc = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
        uint16_t s_bf = f32_to_bf16(sc);
        uint16_t b_bf = f32_to_bf16(vmin);
        s_out[g] = s_bf;
        b_out[g] = b_bf;
        float sc_q = q4_tk_bf16_to_f32(s_bf);
        float bi_q = q4_tk_bf16_to_f32(b_bf);
        float inv  = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        uint8_t *dst = w_out + g * 32;
        for (int i = 0; i < 32; i++) {
            int q0 = (int)lrintf((xg[2 * i]     - bi_q) * inv);
            int q1 = (int)lrintf((xg[2 * i + 1] - bi_q) * inv);
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
            dst[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static void quant_row_q8_g64(const float *x, int K, uint8_t *w_out, uint16_t *s_out, uint16_t *b_out) {
    int ng = K / 64;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float vmin = xg[0], vmax = xg[0];
        for (int i = 1; i < 64; i++) {
            if (xg[i] < vmin) vmin = xg[i];
            if (xg[i] > vmax) vmax = xg[i];
        }
        float range = vmax - vmin;
        float sc = (range > 1e-12f) ? (range / 255.0f) : 0.0f;
        uint16_t s_bf = f32_to_bf16(sc);
        uint16_t b_bf = f32_to_bf16(vmin);
        s_out[g] = s_bf;
        b_out[g] = b_bf;
        float sc_q = q4_tk_bf16_to_f32(s_bf);
        float bi_q = q4_tk_bf16_to_f32(b_bf);
        float inv  = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        uint8_t *dst = w_out + g * 64;
        for (int i = 0; i < 64; i++) {
            int q = (int)lrintf((xg[i] - bi_q) * inv);
            if (q < 0) q = 0; if (q > 255) q = 255;
            dst[i] = (uint8_t)q;
        }
    }
}

static void quant_row_q6_g64(const float *x, int K, uint32_t *w_out, uint16_t *s_out, uint16_t *b_out) {
    int ng = K / 64;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float vmin = xg[0], vmax = xg[0];
        for (int i = 1; i < 64; i++) {
            if (xg[i] < vmin) vmin = xg[i];
            if (xg[i] > vmax) vmax = xg[i];
        }
        float range = vmax - vmin;
        float sc = (range > 1e-12f) ? (range / 63.0f) : 0.0f;
        uint16_t s_bf = f32_to_bf16(sc);
        uint16_t b_bf = f32_to_bf16(vmin);
        s_out[g] = s_bf;
        b_out[g] = b_bf;
        float sc_q = q4_tk_bf16_to_f32(s_bf);
        float bi_q = q4_tk_bf16_to_f32(b_bf);
        float inv  = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        uint32_t u[64];
        for (int i = 0; i < 64; i++) {
            int q = (int)lrintf((xg[i] - bi_q) * inv);
            if (q < 0) q = 0; if (q > 63) q = 63;
            u[i] = (uint32_t)q;
        }
        uint32_t *dg = w_out + g * 12;
        for (int k = 0; k < 4; k++) {
            const uint32_t *uk = u + k * 16;
            dg[3 * k + 0] = (uk[0]) | (uk[1] << 6) | (uk[2] << 12) | (uk[3] << 18) | (uk[4] << 24) | ((uk[5] & 3u) << 30);
            dg[3 * k + 1] = (uk[5] >> 2) | (uk[6] << 4) | (uk[7] << 10) | (uk[8] << 16) | (uk[9] << 22) | ((uk[10] & 15u) << 28);
            dg[3 * k + 2] = (uk[10] >> 4) | (uk[11] << 2) | (uk[12] << 8) | (uk[13] << 14) | (uk[14] << 20) | (uk[15] << 26);
        }
    }
}

/* Exact Qwen4-35B-A3B Layer-1 PLE n-gram hash constants (matches NVMe qwen4_engram_bf16.bin) */
static const int64_t g_ple_mult[3] = {
    23703573157769LL, 20109073645365LL, 8052911324071LL
};
static const int64_t g_ple_vsz[16] = {
    10000019LL, 10000079LL, 10000103LL, 10000121LL,
    10000139LL, 10000141LL, 10000169LL, 10000189LL,
    10000223LL, 10000229LL, 10000247LL, 10000253LL,
    10000261LL, 10000271LL, 10000303LL, 10000339LL
};
static const int64_t g_ple_off[16] = {
    0LL, 10000019LL, 20000098LL, 30000201LL,
    40000322LL, 50000461LL, 60000602LL, 70000771LL,
    80000960LL, 90001183LL, 100001412LL, 110001659LL,
    120001912LL, 130002173LL, 140002444LL, 150002747LL
};
static const uint16_t g_ple_wscale_bf16 = 0x3f80u; /* 1.0f */

static out_ent_t g_ents[4096];
static int       g_n_ents = 0;

static void add_raw_bf16(const q4_tarkh_file_t *tf, const char *out_nm, const char *src_nm) {
    q4_tk_bf16_t b;
    if (q4_tarkh_get_bf16(tf, src_nm, &b) != 0) {
        fprintf(stderr, "FATAL: missing BF16 tensor %s\n", src_nm);
        exit(1);
    }
    out_ent_t *e = &g_ents[g_n_ents++];
    memset(e, 0, sizeof(*e));
    snprintf(e->out_name, sizeof(e->out_name), "%s", out_nm);
    snprintf(e->src_name, sizeof(e->src_name), "%s", src_nm);
    e->kind = OUT_RAW_BF16;
    e->size = (uint64_t)b.nbytes;
}

static void add_raw_const(const char *out_nm, const void *ptr, size_t sz) {
    out_ent_t *e = &g_ents[g_n_ents++];
    memset(e, 0, sizeof(*e));
    snprintf(e->out_name, sizeof(e->out_name), "%s", out_nm);
    e->kind = OUT_RAW_CONST;
    e->size = (uint64_t)sz;
    e->const_ptr = ptr;
}

static void add_quant_mat(const q4_tarkh_file_t *tf, const char *out_pref, const char *src_nm,
                          out_kind_t kind, int src_is_bf16) {
    int rows = 0, cols = 0;
    if (src_is_bf16) {
        q4_tk_bf16_t b;
        if (q4_tarkh_get_bf16(tf, src_nm, &b) != 0) { fprintf(stderr, "FATAL: missing BF16 %s\n", src_nm); exit(1); }
        rows = b.rows; cols = b.cols;
    } else {
        q4_tvq_mat_t w;
        if (q4_tarkh_get_tvq(tf, src_nm, &w) != 0) { fprintf(stderr, "FATAL: missing TVQ %s\n", src_nm); exit(1); }
        rows = w.N; cols = w.K;
    }
    uint64_t elems = (uint64_t)rows * (uint64_t)cols;
    uint64_t w_sz = (kind == OUT_Q4_G64) ? (elems / 2u) :
                    (kind == OUT_Q8_G64) ? elems : ((elems * 6u) / 8u);
    uint64_t sb_sz = (elems / 64u) * 2u;

    const char *sufs[3] = { ".weight", ".scales", ".biases" };
    uint64_t    szs[3]  = { w_sz, sb_sz, sb_sz };
    for (int p = 0; p < 3; p++) {
        out_ent_t *e = &g_ents[g_n_ents++];
        memset(e, 0, sizeof(*e));
        snprintf(e->out_name, sizeof(e->out_name), "%s%s", out_pref, sufs[p]);
        snprintf(e->src_name, sizeof(e->src_name), "%s", src_nm);
        e->kind        = kind;
        e->sub_part    = p;
        e->src_is_bf16 = src_is_bf16;
        e->rows        = rows;
        e->cols        = cols;
        e->size        = szs[p];
    }
}

/* Parallel multi-row quantizer for huge matrices (e.g. lm_head 248320x2048) */
typedef struct {
    const q4_tvq_mat_t *W;
    const q4_tk_bf16_t *B;
    out_kind_t kind;
    int rows, cols;
    uint8_t  *w_buf;
    uint16_t *s_buf;
    uint16_t *b_buf;
    int tid, nt;
} qworker_t;

static void *quant_worker_fn(void *arg) {
    qworker_t *c = (qworker_t *)arg;
    int r0 = (c->rows * c->tid) / c->nt;
    int r1 = (c->rows * (c->tid + 1)) / c->nt;
    float row_f[Q4_TVQ_MAX_K];
    int ng_row = c->cols / 64;
    size_t w_row_b = (c->kind == OUT_Q4_G64) ? (size_t)(c->cols / 2) :
                     (c->kind == OUT_Q8_G64) ? (size_t)c->cols : (size_t)((c->cols * 6) / 8);

    for (int r = r0; r < r1; r++) {
        if (c->B) {
            const uint16_t *src = c->B->w + (size_t)r * (size_t)c->cols;
            for (int k = 0; k < c->cols; k++) row_f[k] = q4_tk_bf16_to_f32(src[k]);
        } else {
            decode_tvq_row_orig_f32(c->W, r, row_f);
        }
        uint8_t  *dw = c->w_buf + (size_t)r * w_row_b;
        uint16_t *ds = c->s_buf + (size_t)r * (size_t)ng_row;
        uint16_t *db = c->b_buf + (size_t)r * (size_t)ng_row;
        if (c->kind == OUT_Q4_G64)      quant_row_q4_g64(row_f, c->cols, dw, ds, db);
        else if (c->kind == OUT_Q8_G64) quant_row_q8_g64(row_f, c->cols, dw, ds, db);
        else                            quant_row_q6_g64(row_f, c->cols, (uint32_t *)dw, ds, db);
    }
    return NULL;
}

static int find_ent_sorted(const char *name) {
    int lo = 0, hi = g_n_ents - 1;
    while (lo <= hi) {
        int m = (lo + hi) >> 1;
        int c = strcmp(g_ents[m].out_name, name);
        if (c == 0) return m;
        if (c < 0) lo = m + 1; else hi = m - 1;
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in_Tarkh-v2-L.tarkh> <out_qwen4_dense_tarkh_q4.bin> [threads]\n", argv[0]);
        return 1;
    }
    int nthreads = (argc >= 4) ? atoi(argv[3]) : 8;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    q4_tarkh_file_t tf;
    if (q4_tarkh_open(&tf, argv[1]) != 0) return 2;

    /* 1. Register all 2,104 Q4DENSE1 entries (100% matching qwen4_dense_q4.bin schema!) */
    add_quant_mat(&tf, "language_model.lm_head", "lm_head.weight", OUT_Q6_G64, 0);
    add_raw_bf16(&tf, "language_model.model.hyper_connection_mixer.hc_norm.weight",
                      "model.language_model.hyper_connection_mixer.hc_norm.weight");
    add_quant_mat(&tf, "language_model.model.hyper_connection_mixer.input_mix_weight_down",
                       "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", OUT_Q4_G64, 1);
    add_quant_mat(&tf, "language_model.model.hyper_connection_mixer.input_mix_weight_up",
                       "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", OUT_Q4_G64, 1);

    /* Layer-1 PLE */
    add_raw_bf16(&tf, "language_model.model.layers.1.ple.conv1d.weight",     "model.language_model.layers.1.ple.conv1d.weight");
    add_raw_bf16(&tf, "language_model.model.layers.1.ple.norm_conv.weight",  "model.language_model.layers.1.ple.norm_conv.weight");
    add_raw_bf16(&tf, "language_model.model.layers.1.ple.norm_key.weight",   "model.language_model.layers.1.ple.norm_key.weight");
    add_raw_bf16(&tf, "language_model.model.layers.1.ple.norm_query.weight", "model.language_model.layers.1.ple.norm_query.weight");
    add_quant_mat(&tf, "language_model.model.layers.1.ple.key_proj",   "model.language_model.layers.1.ple.key_proj.weight",   OUT_Q8_G64, 0);
    add_quant_mat(&tf, "language_model.model.layers.1.ple.value_proj", "model.language_model.layers.1.ple.value_proj.weight", OUT_Q8_G64, 0);
    add_raw_const("language_model.model.layers.1.ple.ple_embedding.layer_multipliers",          g_ple_mult, sizeof(g_ple_mult));
    add_raw_const("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",    g_ple_vsz,  sizeof(g_ple_vsz));
    add_raw_const("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets",        g_ple_off,  sizeof(g_ple_off));
    add_raw_const("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", &g_ple_wscale_bf16, sizeof(g_ple_wscale_bf16));

    /* All 40 layers */
    for (int l = 0; l < 40; l++) {
        char op[128], sp[128], oq[160], sq[160];
        snprintf(op, sizeof(op), "language_model.model.layers.%d", l);
        snprintf(sp, sizeof(sp), "model.language_model.layers.%d", l);

        /* Attention HC */
        snprintf(oq, sizeof(oq), "%s.attn_hyper_connection.hc_norm.weight", op);
        snprintf(sq, sizeof(sq), "%s.attn_hyper_connection.hc_norm.weight", sp);
        add_raw_bf16(&tf, oq, sq);
        snprintf(oq, sizeof(oq), "%s.attn_hyper_connection.input_mix_weight_down", op);
        snprintf(sq, sizeof(sq), "%s.attn_hyper_connection.input_mix_weight_down.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.attn_hyper_connection.input_mix_weight_up", op);
        snprintf(sq, sizeof(sq), "%s.attn_hyper_connection.input_mix_weight_up.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.attn_hyper_connection.block_inject_weight", op);
        snprintf(sq, sizeof(sq), "%s.attn_hyper_connection.block_inject_weight.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 1);

        /* MLP HC */
        snprintf(oq, sizeof(oq), "%s.mlp_hyper_connection.hc_norm.weight", op);
        snprintf(sq, sizeof(sq), "%s.mlp_hyper_connection.hc_norm.weight", sp);
        add_raw_bf16(&tf, oq, sq);
        snprintf(oq, sizeof(oq), "%s.mlp_hyper_connection.input_mix_weight_down", op);
        snprintf(sq, sizeof(sq), "%s.mlp_hyper_connection.input_mix_weight_down.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.mlp_hyper_connection.input_mix_weight_up", op);
        snprintf(sq, sizeof(sq), "%s.mlp_hyper_connection.input_mix_weight_up.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.mlp_hyper_connection.block_inject_weight", op);
        snprintf(sq, sizeof(sq), "%s.mlp_hyper_connection.block_inject_weight.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 1);

        if ((l % 4) != 3) {
            snprintf(oq, sizeof(oq), "%s.linear_attn.in_proj_qkv", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.in_proj_qkv.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
            snprintf(oq, sizeof(oq), "%s.linear_attn.in_proj_z", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.in_proj_z.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
            snprintf(oq, sizeof(oq), "%s.linear_attn.out_proj", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.out_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
            snprintf(oq, sizeof(oq), "%s.linear_attn.in_proj_a", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.in_proj_a.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 1);
            snprintf(oq, sizeof(oq), "%s.linear_attn.in_proj_b", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.in_proj_b.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 1);
            snprintf(oq, sizeof(oq), "%s.linear_attn.conv1d.weight", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.conv1d.weight", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.linear_attn.A_log", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.A_log", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.linear_attn.dt_bias", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.dt_bias", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.linear_attn.norm.weight", op);
            snprintf(sq, sizeof(sq), "%s.linear_attn.norm.weight", sp);
            add_raw_bf16(&tf, oq, sq);
        } else {
            snprintf(oq, sizeof(oq), "%s.self_attn.q_proj", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.q_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
            snprintf(oq, sizeof(oq), "%s.self_attn.k_proj", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.k_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 0);
            snprintf(oq, sizeof(oq), "%s.self_attn.v_proj", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.v_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 0);
            snprintf(oq, sizeof(oq), "%s.self_attn.o_proj", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.o_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
            snprintf(oq, sizeof(oq), "%s.self_attn.indexer.index_qk_proj", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.indexer.index_qk_proj.weight", sp);
            add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 0);
            snprintf(oq, sizeof(oq), "%s.self_attn.q_norm.weight", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.q_norm.weight", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.self_attn.k_norm.weight", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.k_norm.weight", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.self_attn.indexer.q_layernorm.weight", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.indexer.q_layernorm.weight", sp);
            add_raw_bf16(&tf, oq, sq);
            snprintf(oq, sizeof(oq), "%s.self_attn.indexer.k_layernorm.weight", op);
            snprintf(sq, sizeof(sq), "%s.self_attn.indexer.k_layernorm.weight", sp);
            add_raw_bf16(&tf, oq, sq);
        }

        /* Router + Shared Expert */
        snprintf(oq, sizeof(oq), "%s.mlp.gate.weight", op);
        snprintf(sq, sizeof(sq), "%s.mlp.gate.weight", sp);
        add_raw_bf16(&tf, oq, sq);
        snprintf(oq, sizeof(oq), "%s.mlp.shared_expert_gate", op);
        snprintf(sq, sizeof(sq), "%s.mlp.shared_expert_gate.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q8_G64, 1);
        snprintf(oq, sizeof(oq), "%s.mlp.shared_expert.gate_proj", op);
        snprintf(sq, sizeof(sq), "%s.mlp.shared_expert.gate_proj.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.mlp.shared_expert.up_proj", op);
        snprintf(sq, sizeof(sq), "%s.mlp.shared_expert.up_proj.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
        snprintf(oq, sizeof(oq), "%s.mlp.shared_expert.down_proj", op);
        snprintf(sq, sizeof(sq), "%s.mlp.shared_expert.down_proj.weight", sp);
        add_quant_mat(&tf, oq, sq, OUT_Q4_G64, 0);
    }

    /* Sort entries alphabetically (required by binary search in dense_find_idx_opt!) */
    qsort(g_ents, (size_t)g_n_ents, sizeof(out_ent_t), cmp_out_ent);

    /* Assign 128-byte aligned offsets past 512 KB header */
    uint64_t data_start = 512ULL * 1024ULL;
    uint64_t cur = data_start;
    for (int i = 0; i < g_n_ents; i++) {
        cur = (cur + 127ULL) & ~127ULL;
        g_ents[i].offset = cur;
        cur += g_ents[i].size;
    }

    size_t hdr_cap = (size_t)g_n_ents * 220u + 4096u;
    char *js = (char *)malloc(hdr_cap);
    size_t pos = 0;
    pos += (size_t)snprintf(js + pos, hdr_cap - pos, "[");
    for (int i = 0; i < g_n_ents; i++) {
        pos += (size_t)snprintf(js + pos, hdr_cap - pos, "%s{\"name\":\"%s\",\"offset\":%llu,\"size\":%llu}",
                                i ? "," : "", g_ents[i].out_name,
                                (unsigned long long)g_ents[i].offset,
                                (unsigned long long)g_ents[i].size);
    }
    pos += (size_t)snprintf(js + pos, hdr_cap - pos, "]");
    if (16 + pos > data_start) { fprintf(stderr, "FATAL: header overflow\n"); return 3; }

    int fout = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fout < 0) { perror("open out"); return 4; }
    uint8_t hdr[16];
    memcpy(hdr, "Q4DENSE1", 8);
    uint64_t hlen = (uint64_t)pos;
    memcpy(hdr + 8, &hlen, 8);
    pwrite_all(fout, hdr, 16, 0);
    pwrite_all(fout, js, pos, 16);
    free(js);

    /* Write all tensors (multi-threaded for quant mats) */
    int done_mats = 0;
    for (int i = 0; i < g_n_ents; i++) {
        out_ent_t *e = &g_ents[i];
        if (e->kind == OUT_RAW_CONST) {
            pwrite_all(fout, e->const_ptr, (size_t)e->size, (off_t)e->offset);
        } else if (e->kind == OUT_RAW_BF16) {
            q4_tk_bf16_t b;
            q4_tarkh_get_bf16(&tf, e->src_name, &b);
            pwrite_all(fout, b.w, (size_t)e->size, (off_t)e->offset);
        } else if (e->sub_part == 0) {
            size_t len = strlen(e->out_name);
            char pref[144], ns[160], nb[160];
            memcpy(pref, e->out_name, len - 7);
            pref[len - 7] = 0;
            snprintf(ns, sizeof(ns), "%s.scales", pref);
            snprintf(nb, sizeof(nb), "%s.biases", pref);
            int is = find_ent_sorted(ns);
            int ib = find_ent_sorted(nb);
            if (is < 0 || ib < 0) { fprintf(stderr, "FATAL: missing scales/biases for %s\n", pref); return 5; }

            q4_tvq_mat_t W;
            q4_tk_bf16_t B;
            if (e->src_is_bf16) q4_tarkh_get_bf16(&tf, e->src_name, &B);
            else                q4_tarkh_get_tvq(&tf, e->src_name, &W);

            uint8_t  *wb = (uint8_t  *)malloc((size_t)e->size);
            uint16_t *sb = (uint16_t *)malloc((size_t)g_ents[is].size);
            uint16_t *bb = (uint16_t *)malloc((size_t)g_ents[ib].size);

            int nt = (e->rows >= 256) ? nthreads : 1;
            pthread_t ths[16];
            qworker_t wargs[16];
            for (int t = 0; t < nt; t++) {
                wargs[t] = (qworker_t){
                    e->src_is_bf16 ? NULL : &W,
                    e->src_is_bf16 ? &B : NULL,
                    e->kind, e->rows, e->cols, wb, sb, bb, t, nt
                };
                if (nt > 1) pthread_create(&ths[t], NULL, quant_worker_fn, &wargs[t]);
                else        quant_worker_fn(&wargs[t]);
            }
            if (nt > 1) for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);

            pwrite_all(fout, wb, (size_t)e->size,         (off_t)e->offset);
            pwrite_all(fout, sb, (size_t)g_ents[is].size, (off_t)g_ents[is].offset);
            pwrite_all(fout, bb, (size_t)g_ents[ib].size, (off_t)g_ents[ib].offset);
            free(wb); free(sb); free(bb);
            done_mats++;
            if (done_mats % 100 == 0 || e->rows > 100000) {
                fprintf(stderr, "  [convert] %d mats done (last: %s [%d x %d])\n", done_mats, pref, e->rows, e->cols);
            }
        }
    }

    close(fout);
    q4_tarkh_close(&tf);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr, "[DONE] Wrote %s (%d entries, %.2f GiB) in %.2fs!\n",
            argv[2], g_n_ents, (double)cur / (1024.0 * 1024.0 * 1024.0), dt);
    return 0;
}
