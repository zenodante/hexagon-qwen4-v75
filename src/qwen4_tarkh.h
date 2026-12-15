/*
 * qwen4_tarkh.h — Clean-room MIT implementation of TARKH001 container parser
 * and TVQ2p5 / TVQ3 (2.5 / 3.0 bpw 2D vector-quantized) + Permuted-RHT kernels
 * for hexagon-qwen4-v75.
 *
 * Implements the open Apache-2.0 TARKH001 binary container specification:
 *   - 8B magic "TARKH001" + 8B u64 json_len + UTF-8 JSON manifest
 *   - 64-byte aligned tensor payloads (zero-copy mmap)
 *   - TVQ2p5: Kc=32 2D int8 codebook (64B planar lut0[32]|lut1[32]), 4-row strips, 80B/K64
 *   - TVQ3  : Kc=64 2D int8 codebook (128B planar lut0[64]|lut1[64]), 4-row strips, 96B/K64
 *   - Permuted block-256 Walsh-Hadamard Transform + INT8 activation quantization
 *   - ARM64 NEON vqtbl2q_s8 / vqtbl4q_s8 + vdotq_s32 single-read batched GEMM (B=1..8)
 */
#ifndef QWEN4_TARKH_H
#define QWEN4_TARKH_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_TVQ_NONE   0
#define Q4_TVQ_2      1
#define Q4_TVQ_2P5    2
#define Q4_TVQ_3      3
#define Q4_TVQ_4      4

#define Q4_TK_KIND_UNKNOWN 0
#define Q4_TK_KIND_TVQ     1
#define Q4_TK_KIND_EXACT   2
#define Q4_TK_KIND_INT8ROW 3
#define Q4_TK_KIND_PERM    4
#define Q4_TK_KIND_SIGNS   5

#define Q4_TVQ_MAX_BATCH 8
#define Q4_TVQ_MAX_K     8192

typedef struct {
    uint8_t  code;       /* Q4_TVQ_2P5 or Q4_TVQ_3 */
    int      N;          /* output rows */
    int      K;          /* input cols */
    int      rot_in;     /* 256 for permuted block-256 RHT, 1 if unrotated */
    float    unit;       /* codebook quantization unit */
    const uint8_t  *packed;   /* [N/4][K/64][strip_step] */
    const int8_t   *codebook; /* 64B (tvq2p5) or 128B (tvq3): lut0[Kc] | lut1[Kc] */
    const uint16_t *s_row;    /* [N] IEEE FP16 row scales */
    const uint32_t *sign_in;  /* [K/32] bit-packed input signs (optional) */
    const uint16_t *perm_in;  /* [K] u16 input permutation (optional) */
    uint64_t packed_nbytes;
    /* Optional Hexagon v75 FastRPC DSP VAs (0 when Host-RAM only) */
    uint32_t packed_va;
    uint32_t cb_va;
    uint32_t s_row_va;
} q4_tvq_mat_t;

typedef struct {
    const uint16_t *w; /* BF16 */
    int rows;
    int cols;
    size_t nbytes;
} q4_tk_bf16_t;

typedef struct {
    const uint8_t  *u8;    /* [N, K] int8/u8? Stored as int8_t [-127..127] */
    const uint16_t *scale; /* [N] FP16 per-row scale */
    int N, K;
} q4_tk_int8row_t;

typedef struct {
    char     name[112];
    uint8_t  kind;
    uint8_t  code;
    int      rows, cols, dim2;
    int      rot_in;
    float    unit;
    uint64_t off_a, nb_a; /* data / packed / u8 */
    uint64_t off_b, nb_b; /* codebook / scale */
    uint64_t off_c, nb_c; /* s_row */
    char     sign_name[64];
    char     perm_name[64];
} q4_tk_entry_t;

typedef struct {
    int            fd;
    void          *base;
    size_t         file_size;
    uint64_t       payload_base;
    q4_tk_entry_t *ents;
    int            n_ents;
    int            cap_ents;
    /* Open-addressed hash table on entry name -> index (-1 empty) */
    int32_t       *ht;
    int            ht_mask;
} q4_tarkh_file_t;

/* Pre-rotated, INT8-quantized, 2D-deinterleaved activation for TVQ2p5 / TVQ3 */
typedef struct {
    int    K;
    float  scale;
    int8_t q2d[Q4_TVQ_MAX_K] __attribute__((aligned(64)));
} q4_tvq_x8_t;

/* ---------------- Scalar FP16 / BF16 Helpers ---------------- */
static inline float q4_tk_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fh;
    memcpy(&fh, &h, sizeof(fh));
    return (float)fh;
#else
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
#endif
}

static inline float q4_tk_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t q4_tk_hash_str(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)*s++;
        h *= 16777619u;
    }
    return h;
}

/* ---------------- Fast Zero-Dependency TARKH001 Manifest Parser ---------------- */
static inline void q4_tk_skip_ws(const char **pp, const char *end) {
    const char *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    *pp = p;
}

static int q4_tk_parse_str(const char **pp, const char *end, char *dst, size_t cap) {
    q4_tk_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end || *p != '"') return -1;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p++;
        if (dst && n + 1 < cap) dst[n++] = *p;
        p++;
    }
    if (p >= end || *p != '"') return -1;
    if (dst && cap > 0) dst[n] = '\0';
    *pp = p + 1;
    return 0;
}

static int q4_tk_skip_val(const char **pp, const char *end);

static int q4_tk_skip_obj(const char **pp, const char *end) {
    q4_tk_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end || *p != '{') return -1;
    p++;
    *pp = p;
    q4_tk_skip_ws(pp, end);
    if (*pp < end && **pp == '}') { (*pp)++; return 0; }
    while (*pp < end) {
        if (q4_tk_parse_str(pp, end, NULL, 0) != 0) return -1;
        q4_tk_skip_ws(pp, end);
        if (*pp >= end || **pp != ':') return -1;
        (*pp)++;
        if (q4_tk_skip_val(pp, end) != 0) return -1;
        q4_tk_skip_ws(pp, end);
        if (*pp < end && **pp == ',') { (*pp)++; continue; }
        if (*pp < end && **pp == '}') { (*pp)++; return 0; }
        return -1;
    }
    return -1;
}

static int q4_tk_skip_arr(const char **pp, const char *end) {
    q4_tk_skip_ws(pp, end);
    if (*pp >= end || **pp != '[') return -1;
    (*pp)++;
    q4_tk_skip_ws(pp, end);
    if (*pp < end && **pp == ']') { (*pp)++; return 0; }
    while (*pp < end) {
        if (q4_tk_skip_val(pp, end) != 0) return -1;
        q4_tk_skip_ws(pp, end);
        if (*pp < end && **pp == ',') { (*pp)++; continue; }
        if (*pp < end && **pp == ']') { (*pp)++; return 0; }
        return -1;
    }
    return -1;
}

static int q4_tk_skip_val(const char **pp, const char *end) {
    q4_tk_skip_ws(pp, end);
    if (*pp >= end) return -1;
    char c = **pp;
    if (c == '"') return q4_tk_parse_str(pp, end, NULL, 0);
    if (c == '{') return q4_tk_skip_obj(pp, end);
    if (c == '[') return q4_tk_skip_arr(pp, end);
    const char *p = *pp;
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    *pp = p;
    return 0;
}

static int q4_tk_parse_u64(const char **pp, const char *end, uint64_t *out) {
    q4_tk_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end || (*p < '0' || *p > '9')) return -1;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10u + (uint64_t)(*p - '0'); p++; }
    *pp = p;
    *out = v;
    return 0;
}

static int q4_tk_parse_f64(const char **pp, const char *end, double *out) {
    q4_tk_skip_ws(pp, end);
    char *ep = NULL;
    double v = strtod(*pp, &ep);
    if (ep == *pp || ep > end) return -1;
    *pp = ep;
    *out = v;
    return 0;
}

static int q4_tk_parse_off_nb(const char **pp, const char *end, uint64_t *off_out, uint64_t *nb_out) {
    q4_tk_skip_ws(pp, end);
    if (*pp >= end || **pp != '{') return -1;
    (*pp)++;
    q4_tk_skip_ws(pp, end);
    if (*pp < end && **pp == '}') { (*pp)++; return 0; }
    while (*pp < end) {
        char key[32];
        if (q4_tk_parse_str(pp, end, key, sizeof(key)) != 0) return -1;
        q4_tk_skip_ws(pp, end);
        if (*pp >= end || **pp != ':') return -1;
        (*pp)++;
        if (strcmp(key, "offset") == 0) {
            if (q4_tk_parse_u64(pp, end, off_out) != 0) return -1;
        } else if (strcmp(key, "nbytes") == 0) {
            if (q4_tk_parse_u64(pp, end, nb_out) != 0) return -1;
        } else {
            if (q4_tk_skip_val(pp, end) != 0) return -1;
        }
        q4_tk_skip_ws(pp, end);
        if (*pp < end && **pp == ',') { (*pp)++; continue; }
        if (*pp < end && **pp == '}') { (*pp)++; return 0; }
        return -1;
    }
    return -1;
}

static int q4_tk_parse_shape(const char **pp, const char *end, int *d0, int *d1, int *d2) {
    *d0 = 1; *d1 = 1; *d2 = 1;
    q4_tk_skip_ws(pp, end);
    if (*pp >= end || **pp != '[') return -1;
    (*pp)++;
    int vals[4] = {1, 1, 1, 1}, n = 0;
    q4_tk_skip_ws(pp, end);
    if (*pp < end && **pp == ']') { (*pp)++; return 0; }
    while (*pp < end) {
        uint64_t v = 0;
        if (q4_tk_parse_u64(pp, end, &v) != 0) return -1;
        if (n < 4) vals[n++] = (int)v;
        q4_tk_skip_ws(pp, end);
        if (*pp < end && **pp == ',') { (*pp)++; continue; }
        if (*pp < end && **pp == ']') { (*pp)++; break; }
        return -1;
    }
    if (n == 1) { *d0 = vals[0]; *d1 = 1; }
    else if (n == 2) { *d0 = vals[0]; *d1 = vals[1]; }
    else if (n >= 3) { *d0 = vals[0]; *d1 = vals[1]; *d2 = vals[2]; }
    return 0;
}

static int q4_tk_parse_tensor_entry(const char **pp, const char *end, q4_tk_entry_t *e) {
    q4_tk_skip_ws(pp, end);
    if (*pp >= end || **pp != '{') return -1;
    (*pp)++;
    e->rot_in = 1;
    e->unit = 1.0f;
    q4_tk_skip_ws(pp, end);
    if (*pp < end && **pp == '}') { (*pp)++; return 0; }
    while (*pp < end) {
        char key[32];
        if (q4_tk_parse_str(pp, end, key, sizeof(key)) != 0) return -1;
        q4_tk_skip_ws(pp, end);
        if (*pp >= end || **pp != ':') return -1;
        (*pp)++;
        if (strcmp(key, "kind") == 0) {
            char val[24];
            if (q4_tk_parse_str(pp, end, val, sizeof(val)) != 0) return -1;
            if      (strcmp(val, "tvq") == 0)     e->kind = Q4_TK_KIND_TVQ;
            else if (strcmp(val, "exact") == 0)   e->kind = Q4_TK_KIND_EXACT;
            else if (strcmp(val, "int8row") == 0) e->kind = Q4_TK_KIND_INT8ROW;
            else if (strcmp(val, "perm") == 0)    e->kind = Q4_TK_KIND_PERM;
            else if (strcmp(val, "signs") == 0)   e->kind = Q4_TK_KIND_SIGNS;
        } else if (strcmp(key, "code") == 0) {
            char val[24];
            if (q4_tk_parse_str(pp, end, val, sizeof(val)) != 0) return -1;
            if      (strcmp(val, "tvq2") == 0)   e->code = Q4_TVQ_2;
            else if (strcmp(val, "tvq2p5") == 0) e->code = Q4_TVQ_2P5;
            else if (strcmp(val, "tvq3") == 0)   e->code = Q4_TVQ_3;
            else if (strcmp(val, "tvq4") == 0)   e->code = Q4_TVQ_4;
        } else if (strcmp(key, "shape") == 0) {
            if (q4_tk_parse_shape(pp, end, &e->rows, &e->cols, &e->dim2) != 0) return -1;
        } else if (strcmp(key, "rot_in") == 0) {
            uint64_t v = 1;
            if (q4_tk_parse_u64(pp, end, &v) != 0) return -1;
            e->rot_in = (int)v;
        } else if (strcmp(key, "unit") == 0) {
            double v = 1.0;
            if (q4_tk_parse_f64(pp, end, &v) != 0) return -1;
            e->unit = (float)v;
        } else if (strcmp(key, "packed") == 0 || strcmp(key, "data") == 0 || strcmp(key, "u8") == 0) {
            if (q4_tk_parse_off_nb(pp, end, &e->off_a, &e->nb_a) != 0) return -1;
        } else if (strcmp(key, "codebook") == 0 || strcmp(key, "scale") == 0) {
            if (q4_tk_parse_off_nb(pp, end, &e->off_b, &e->nb_b) != 0) return -1;
        } else if (strcmp(key, "s_row") == 0) {
            if (q4_tk_parse_off_nb(pp, end, &e->off_c, &e->nb_c) != 0) return -1;
        } else if (strcmp(key, "sign_in") == 0) {
            if (q4_tk_parse_str(pp, end, e->sign_name, sizeof(e->sign_name)) != 0) return -1;
        } else if (strcmp(key, "perm_in") == 0) {
            if (q4_tk_parse_str(pp, end, e->perm_name, sizeof(e->perm_name)) != 0) return -1;
        } else {
            if (q4_tk_skip_val(pp, end) != 0) return -1;
        }
        q4_tk_skip_ws(pp, end);
        if (*pp < end && **pp == ',') { (*pp)++; continue; }
        if (*pp < end && **pp == '}') { (*pp)++; return 0; }
        return -1;
    }
    return -1;
}

static void q4_tarkh_close(q4_tarkh_file_t *tf) {
    if (!tf) return;
    free(tf->ents);
    free(tf->ht);
    if (tf->base && tf->base != MAP_FAILED) munmap(tf->base, tf->file_size);
    if (tf->fd >= 0) close(tf->fd);
    memset(tf, 0, sizeof(*tf));
    tf->fd = -1;
}

static int q4_tarkh_find_idx(const q4_tarkh_file_t *tf, const char *name) {
    if (!tf || !tf->ht || !name || !name[0]) return -1;
    uint32_t slot = q4_tk_hash_str(name) & (uint32_t)tf->ht_mask;
    for (;;) {
        int32_t idx = tf->ht[slot];
        if (idx < 0) return -1;
        if (strcmp(tf->ents[idx].name, name) == 0) return idx;
        slot = (slot + 1u) & (uint32_t)tf->ht_mask;
    }
}

static int q4_tarkh_open(q4_tarkh_file_t *tf, const char *path) {
    memset(tf, 0, sizeof(*tf));
    tf->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open tarkh"); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return -1; }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap tarkh"); close(fd); return -1; }
    tf->fd = fd;
    tf->base = base;
    tf->file_size = (size_t)st.st_size;

    const uint8_t *raw = (const uint8_t *)base;
    if (memcmp(raw, "TARKH001", 8) != 0) {
        fprintf(stderr, "[TARKH] Bad magic in %s (expected TARKH001)\n", path);
        q4_tarkh_close(tf);
        return -1;
    }
    uint64_t jlen = 0;
    memcpy(&jlen, raw + 8, 8);
    uint64_t pbase = (16u + jlen + 63u) & ~63ULL;
    if (pbase > tf->file_size) {
        fprintf(stderr, "[TARKH] Corrupted header json_len=%llu\n", (unsigned long long)jlen);
        q4_tarkh_close(tf);
        return -1;
    }
    tf->payload_base = pbase;

    tf->cap_ents = 24576;
    tf->ents = (q4_tk_entry_t *)calloc((size_t)tf->cap_ents, sizeof(q4_tk_entry_t));
    if (!tf->ents) { q4_tarkh_close(tf); return -1; }

    const char *p = (const char *)(raw + 16);
    const char *end = p + jlen;
    q4_tk_skip_ws(&p, end);
    if (p >= end || *p != '{') { q4_tarkh_close(tf); return -1; }
    p++;
    while (p < end) {
        char top_key[32];
        if (q4_tk_parse_str(&p, end, top_key, sizeof(top_key)) != 0) { q4_tarkh_close(tf); return -1; }
        q4_tk_skip_ws(&p, end);
        if (p >= end || *p != ':') { q4_tarkh_close(tf); return -1; }
        p++;
        if (strcmp(top_key, "tensors") == 0) {
            q4_tk_skip_ws(&p, end);
            if (p >= end || *p != '{') { q4_tarkh_close(tf); return -1; }
            p++;
            q4_tk_skip_ws(&p, end);
            if (p < end && *p == '}') { p++; }
            else {
                while (p < end) {
                    if (tf->n_ents >= tf->cap_ents) {
                        int ncap = tf->cap_ents * 2;
                        q4_tk_entry_t *ne = (q4_tk_entry_t *)realloc(tf->ents, (size_t)ncap * sizeof(q4_tk_entry_t));
                        if (!ne) { q4_tarkh_close(tf); return -1; }
                        tf->ents = ne;
                        tf->cap_ents = ncap;
                    }
                    q4_tk_entry_t *e = &tf->ents[tf->n_ents];
                    memset(e, 0, sizeof(*e));
                    if (q4_tk_parse_str(&p, end, e->name, sizeof(e->name)) != 0) { q4_tarkh_close(tf); return -1; }
                    q4_tk_skip_ws(&p, end);
                    if (p >= end || *p != ':') { q4_tarkh_close(tf); return -1; }
                    p++;
                    if (q4_tk_parse_tensor_entry(&p, end, e) != 0) { q4_tarkh_close(tf); return -1; }
                    tf->n_ents++;
                    q4_tk_skip_ws(&p, end);
                    if (p < end && *p == ',') { p++; continue; }
                    if (p < end && *p == '}') { p++; break; }
                    q4_tarkh_close(tf);
                    return -1;
                }
            }
        } else {
            if (q4_tk_skip_val(&p, end) != 0) { q4_tarkh_close(tf); return -1; }
        }
        q4_tk_skip_ws(&p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') { p++; break; }
    }

    int ht_cap = 1;
    while (ht_cap < tf->n_ents * 2) ht_cap <<= 1;
    tf->ht = (int32_t *)malloc((size_t)ht_cap * sizeof(int32_t));
    if (!tf->ht) { q4_tarkh_close(tf); return -1; }
    for (int i = 0; i < ht_cap; i++) tf->ht[i] = -1;
    tf->ht_mask = ht_cap - 1;
    for (int i = 0; i < tf->n_ents; i++) {
        uint32_t slot = q4_tk_hash_str(tf->ents[i].name) & (uint32_t)tf->ht_mask;
        while (tf->ht[slot] >= 0) slot = (slot + 1u) & (uint32_t)tf->ht_mask;
        tf->ht[slot] = i;
    }

    fprintf(stderr, "[TARKH] Opened %s (%.2f GiB, %d tensors, payload_base=%llu)\n",
            path, (double)tf->file_size / (1024.0 * 1024.0 * 1024.0),
            tf->n_ents, (unsigned long long)tf->payload_base);
    return 0;
}

static inline const uint8_t *q4_tarkh_ptr(const q4_tarkh_file_t *tf, uint64_t off) {
    return (const uint8_t *)tf->base + tf->payload_base + off;
}

static int q4_tarkh_get_tvq(const q4_tarkh_file_t *tf, const char *name, q4_tvq_mat_t *out) {
    memset(out, 0, sizeof(*out));
    int idx = q4_tarkh_find_idx(tf, name);
    if (idx < 0) return -1;
    const q4_tk_entry_t *e = &tf->ents[idx];
    if (e->kind != Q4_TK_KIND_TVQ) return -1;
    out->code          = e->code;
    out->N             = e->rows;
    out->K             = e->cols;
    out->rot_in        = e->rot_in;
    out->unit          = e->unit;
    out->packed        = q4_tarkh_ptr(tf, e->off_a);
    out->packed_nbytes = e->nb_a;
    out->codebook      = (const int8_t *)q4_tarkh_ptr(tf, e->off_b);
    out->s_row         = (const uint16_t *)q4_tarkh_ptr(tf, e->off_c);
    if (e->sign_name[0]) {
        int si = q4_tarkh_find_idx(tf, e->sign_name);
        if (si >= 0) out->sign_in = (const uint32_t *)q4_tarkh_ptr(tf, tf->ents[si].off_a);
    }
    if (e->perm_name[0]) {
        int pi = q4_tarkh_find_idx(tf, e->perm_name);
        if (pi >= 0) out->perm_in = (const uint16_t *)q4_tarkh_ptr(tf, tf->ents[pi].off_a);
    }
    return 0;
}

static int q4_tarkh_get_bf16(const q4_tarkh_file_t *tf, const char *name, q4_tk_bf16_t *out) {
    memset(out, 0, sizeof(*out));
    int idx = q4_tarkh_find_idx(tf, name);
    if (idx < 0) return -1;
    const q4_tk_entry_t *e = &tf->ents[idx];
    if (e->kind != Q4_TK_KIND_EXACT) return -1;
    out->w      = (const uint16_t *)q4_tarkh_ptr(tf, e->off_a);
    out->rows   = e->rows;
    out->cols   = e->cols;
    out->nbytes = (size_t)e->nb_a;
    return 0;
}

static int q4_tarkh_get_int8row(const q4_tarkh_file_t *tf, const char *name, q4_tk_int8row_t *out) {
    memset(out, 0, sizeof(*out));
    int idx = q4_tarkh_find_idx(tf, name);
    if (idx < 0) return -1;
    const q4_tk_entry_t *e = &tf->ents[idx];
    if (e->kind != Q4_TK_KIND_INT8ROW) return -1;
    out->u8    = q4_tarkh_ptr(tf, e->off_a);
    out->scale = (const uint16_t *)q4_tarkh_ptr(tf, e->off_b);
    out->N     = e->rows;
    out->K     = e->cols;
    return 0;
}

/* ---------------- Activation Prep: Perm + Sign + Block-256 FWHT + INT8 + 2D Deinterleave ---------------- */
static void q4_tvq_fwht256_inplace(float *blk) {
    for (int h = 1; h < 256; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < h; j++) {
                float u = blk[i + j];
                float v = blk[i + j + h];
                blk[i + j]     = u + v;
                blk[i + j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; i++) blk[i] *= 0.0625f; /* 1 / sqrt(256) */
}

static void q4_tvq_prepare_x(const float *x, int K, int rot_in,
                             const uint32_t *sign_in, const uint16_t *perm_in,
                             q4_tvq_x8_t *out) {
    float buf[Q4_TVQ_MAX_K] __attribute__((aligned(64)));
    out->K = K;
    if (perm_in) {
        for (int i = 0; i < K; i++) buf[i] = x[perm_in[i]];
    } else {
        memcpy(buf, x, (size_t)K * sizeof(float));
    }
    if (rot_in > 1) {
        if (sign_in) {
            for (int i = 0; i < K; i++) {
                if ((sign_in[i >> 5] >> (i & 31)) & 1u) buf[i] = -buf[i];
            }
        }
        if (rot_in == 256) {
            for (int base = 0; base < K; base += 256) {
                q4_tvq_fwht256_inplace(buf + base);
            }
        } else {
            const float inv_s = 1.0f / sqrtf((float)rot_in);
            for (int base = 0; base < K; base += rot_in) {
                float *blk = buf + base;
                for (int h = 1; h < rot_in; h <<= 1) {
                    int step = h << 1;
                    for (int i = 0; i < rot_in; i += step) {
                        for (int j = 0; j < h; j++) {
                            float u = blk[i + j], v = blk[i + j + h];
                            blk[i + j] = u + v; blk[i + j + h] = u - v;
                        }
                    }
                }
                for (int i = 0; i < rot_in; i++) blk[i] *= inv_s;
            }
        }
    }

    float amax = 1e-8f;
    for (int i = 0; i < K; i++) {
        float a = fabsf(buf[i]);
        if (a > amax) amax = a;
    }
    const float inv_s = 127.0f / amax;
    out->scale = amax / 127.0f;

    int8_t q[Q4_TVQ_MAX_K];
    for (int i = 0; i < K; i++) {
        int v = (int)lrintf(buf[i] * inv_s);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t)v;
    }

    /* 2D deinterleave per 64-byte block:
     *   q2d[kb*64 +  0..15] = even(0..30), q2d[kb*64 + 16..31] = odd(1..31)
     *   q2d[kb*64 + 32..47] = even(32..62), q2d[kb*64 + 48..63] = odd(33..63) */
    for (int i = 0; i < K; i += 64) {
#if defined(__aarch64__)
        int8x16_t q0 = vld1q_s8(q + i +  0);
        int8x16_t q1 = vld1q_s8(q + i + 16);
        int8x16_t q2 = vld1q_s8(q + i + 32);
        int8x16_t q3 = vld1q_s8(q + i + 48);
        vst1q_s8(out->q2d + i +  0, vuzp1q_s8(q0, q1));
        vst1q_s8(out->q2d + i + 16, vuzp2q_s8(q0, q1));
        vst1q_s8(out->q2d + i + 32, vuzp1q_s8(q2, q3));
        vst1q_s8(out->q2d + i + 48, vuzp2q_s8(q2, q3));
#else
        for (int j = 0; j < 16; j++) {
            out->q2d[i +  0 + j] = q[i +  0 + 2 * j + 0];
            out->q2d[i + 16 + j] = q[i +  0 + 2 * j + 1];
            out->q2d[i + 32 + j] = q[i + 32 + 2 * j + 0];
            out->q2d[i + 48 + j] = q[i + 32 + 2 * j + 1];
        }
#endif
    }
}

/* ---------------- Scalar Reference Decoder & Dot Product (0-ULP Oracle) ---------------- */
static void q4_tvq_decode_row_i8(const q4_tvq_mat_t *W, int row, int8_t *out_K) {
    const int s  = row >> 2;
    const int lr = row & 3;
    const int n_kb = W->K / 64;
    if (W->code == Q4_TVQ_2P5) {
        const int8_t *lut0 = W->codebook;
        const int8_t *lut1 = W->codebook + 32;
        const uint8_t *strip = W->packed + (size_t)s * (size_t)n_kb * 80u;
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *p = strip + (size_t)kb * 80u + (size_t)lr * 20u;
            int8_t *dst = out_K + (size_t)kb * 64u;
            uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
            for (int j = 0; j < 8; j++) {
                uint8_t ilo0 = (uint8_t)((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                uint8_t ilo1 = (uint8_t)((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                uint8_t ihi0 = (uint8_t)((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                uint8_t ihi1 = (uint8_t)((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0]; dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1]; dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0]; dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1]; dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    } else if (W->code == Q4_TVQ_3) {
        const int8_t *lut0 = W->codebook;
        const int8_t *lut1 = W->codebook + 64;
        const uint8_t *strip = W->packed + (size_t)s * (size_t)n_kb * 96u;
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *p = strip + (size_t)kb * 96u + (size_t)lr * 24u;
            int8_t *dst = out_K + (size_t)kb * 64u;
            for (int j = 0; j < 8; j++) {
                uint8_t h = p[16 + j];
                uint8_t ilo0 = (uint8_t)((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                uint8_t ilo1 = (uint8_t)((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                uint8_t ihi0 = (uint8_t)((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                uint8_t ihi1 = (uint8_t)((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0]; dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1]; dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0]; dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1]; dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    }
}

/* ---------------- Single-Read 4-Row x B-Token TVQ2p5 / TVQ3 Kernel (ARM64 NEON + Scalar) ---------------- */
static inline void q4_tvq_dot4r_batch(const q4_tvq_mat_t *W, int strip_idx,
                                      const q4_tvq_x8_t *xs, int B,
                                      float out_4r[Q4_TVQ_MAX_BATCH][4]) {
    const int n_kb = W->K / 64;
    const int r0 = strip_idx << 2;
    float rsc[4];
    for (int r = 0; r < 4; r++) rsc[r] = q4_tk_f16_to_f32(W->s_row[r0 + r]) * W->unit;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t vmask0f = vdupq_n_u8(0x0Fu);
    static const uint8_t kBitPos[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x8_t vbit8 = vld1_u8(kBitPos);
    const uint8x8_t v16   = vdup_n_u8(16);
    const float32x4_t vrsc = vld1q_f32(rsc);

    if (B == 1) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        const int8_t *xq_base = xs[0].q2d;
        if (W->code == Q4_TVQ_2P5) {
            int8x16x2_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L1.val[0] = vld1q_s8(W->codebook + 32); L1.val[1] = vld1q_s8(W->codebook + 48);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 80u;
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 80u;
                __builtin_prefetch(pb + 160u, 0, 0);
                const int8_t *xq = xq_base + (size_t)kb * 64u;
                int8x16_t xle = vld1q_s8(xq +  0), xlo = vld1q_s8(xq + 16);
                int8x16_t xhe = vld1q_s8(xq + 32), xho = vld1q_s8(xq + 48);
#define TVQ25_ROW_B1(p_, a_) do { \
    uint8x16_t lh_ = vld1q_u8(p_); \
    uint8x8_t m0_ = vand_u8(vtst_u8(vdup_n_u8((p_)[16]), vbit8), v16); \
    uint8x8_t m1_ = vand_u8(vtst_u8(vdup_n_u8((p_)[17]), vbit8), v16); \
    uint8x8_t m2_ = vand_u8(vtst_u8(vdup_n_u8((p_)[18]), vbit8), v16); \
    uint8x8_t m3_ = vand_u8(vtst_u8(vdup_n_u8((p_)[19]), vbit8), v16); \
    uint8x16_t il_ = vorrq_u8(vandq_u8(lh_, vmask0f), vcombine_u8(m0_, m1_)); \
    uint8x16_t ih_ = vorrq_u8(vshrq_n_u8(lh_, 4),     vcombine_u8(m2_, m3_)); \
    a_ = vdotq_s32(a_, vqtbl2q_s8(L0, il_), xle); \
    a_ = vdotq_s32(a_, vqtbl2q_s8(L1, il_), xlo); \
    a_ = vdotq_s32(a_, vqtbl2q_s8(L0, ih_), xhe); \
    a_ = vdotq_s32(a_, vqtbl2q_s8(L1, ih_), xho); \
} while (0)
                TVQ25_ROW_B1(pb +  0, a0);
                TVQ25_ROW_B1(pb + 20, a1);
                TVQ25_ROW_B1(pb + 40, a2);
                TVQ25_ROW_B1(pb + 60, a3);
#undef TVQ25_ROW_B1
            }
        } else {
            int8x16x4_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L0.val[2] = vld1q_s8(W->codebook + 32); L0.val[3] = vld1q_s8(W->codebook + 48);
            L1.val[0] = vld1q_s8(W->codebook + 64); L1.val[1] = vld1q_s8(W->codebook + 80);
            L1.val[2] = vld1q_s8(W->codebook + 96); L1.val[3] = vld1q_s8(W->codebook + 112);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 96u;
            const uint8x8_t vmask30 = vdup_n_u8(0x30u);
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 96u;
                __builtin_prefetch(pb + 192u, 0, 0);
                const int8_t *xq = xq_base + (size_t)kb * 64u;
                int8x16_t xle = vld1q_s8(xq +  0), xlo = vld1q_s8(xq + 16);
                int8x16_t xhe = vld1q_s8(xq + 32), xho = vld1q_s8(xq + 48);
#define TVQ3_ROW_B1(p_, a_) do { \
    uint8x16_t lh_ = vld1q_u8(p_); \
    uint8x8_t hb_  = vld1_u8((p_) + 16); \
    uint8x8_t m0_  = vand_u8(vshl_n_u8(hb_, 4), vmask30); \
    uint8x8_t m1_  = vand_u8(vshl_n_u8(hb_, 2), vmask30); \
    uint8x8_t m2_  = vand_u8(hb_,               vmask30); \
    uint8x8_t m3_  = vand_u8(vshr_n_u8(hb_, 2), vmask30); \
    uint8x16_t il_ = vorrq_u8(vandq_u8(lh_, vmask0f), vcombine_u8(m0_, m1_)); \
    uint8x16_t ih_ = vorrq_u8(vshrq_n_u8(lh_, 4),     vcombine_u8(m2_, m3_)); \
    a_ = vdotq_s32(a_, vqtbl4q_s8(L0, il_), xle); \
    a_ = vdotq_s32(a_, vqtbl4q_s8(L1, il_), xlo); \
    a_ = vdotq_s32(a_, vqtbl4q_s8(L0, ih_), xhe); \
    a_ = vdotq_s32(a_, vqtbl4q_s8(L1, ih_), xho); \
} while (0)
                TVQ3_ROW_B1(pb +  0, a0);
                TVQ3_ROW_B1(pb + 24, a1);
                TVQ3_ROW_B1(pb + 48, a2);
                TVQ3_ROW_B1(pb + 72, a3);
#undef TVQ3_ROW_B1
            }
        }
        int32x4_t s01 = vpaddq_s32(a0, a1);
        int32x4_t s23 = vpaddq_s32(a2, a3);
        int32x4_t s4  = vpaddq_s32(s01, s23);
        vst1q_f32(out_4r[0], vmulq_f32(vcvtq_f32_s32(s4), vmulq_n_f32(vrsc, xs[0].scale)));
        return;
    }

    if (B == 2) {
        int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
        int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
        const int8_t *xq0_base = xs[0].q2d, *xq1_base = xs[1].q2d;
        if (W->code == Q4_TVQ_2P5) {
            int8x16x2_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L1.val[0] = vld1q_s8(W->codebook + 32); L1.val[1] = vld1q_s8(W->codebook + 48);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 80u;
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 80u;
                __builtin_prefetch(pb + 160u, 0, 0);
                const int8_t *q0 = xq0_base + (size_t)kb * 64u;
                const int8_t *q1 = xq1_base + (size_t)kb * 64u;
                int8x16_t x0le = vld1q_s8(q0 +  0), x0lo = vld1q_s8(q0 + 16), x0he = vld1q_s8(q0 + 32), x0ho = vld1q_s8(q0 + 48);
                int8x16_t x1le = vld1q_s8(q1 +  0), x1lo = vld1q_s8(q1 + 16), x1he = vld1q_s8(q1 + 32), x1ho = vld1q_s8(q1 + 48);
#define TVQ25_ROW_B2(p_, aa0_, aa1_) do { \
    uint8x16_t lh_ = vld1q_u8(p_); \
    uint8x8_t m0_ = vand_u8(vtst_u8(vdup_n_u8((p_)[16]), vbit8), v16); \
    uint8x8_t m1_ = vand_u8(vtst_u8(vdup_n_u8((p_)[17]), vbit8), v16); \
    uint8x8_t m2_ = vand_u8(vtst_u8(vdup_n_u8((p_)[18]), vbit8), v16); \
    uint8x8_t m3_ = vand_u8(vtst_u8(vdup_n_u8((p_)[19]), vbit8), v16); \
    uint8x16_t il_ = vorrq_u8(vandq_u8(lh_, vmask0f), vcombine_u8(m0_, m1_)); \
    uint8x16_t ih_ = vorrq_u8(vshrq_n_u8(lh_, 4),     vcombine_u8(m2_, m3_)); \
    int8x16_t wle_ = vqtbl2q_s8(L0, il_), wlo_ = vqtbl2q_s8(L1, il_); \
    int8x16_t whe_ = vqtbl2q_s8(L0, ih_), who_ = vqtbl2q_s8(L1, ih_); \
    aa0_ = vdotq_s32(aa0_, wle_, x0le); aa0_ = vdotq_s32(aa0_, wlo_, x0lo); \
    aa0_ = vdotq_s32(aa0_, whe_, x0he); aa0_ = vdotq_s32(aa0_, who_, x0ho); \
    aa1_ = vdotq_s32(aa1_, wle_, x1le); aa1_ = vdotq_s32(aa1_, wlo_, x1lo); \
    aa1_ = vdotq_s32(aa1_, whe_, x1he); aa1_ = vdotq_s32(aa1_, who_, x1ho); \
} while (0)
                TVQ25_ROW_B2(pb +  0, a00, a10);
                TVQ25_ROW_B2(pb + 20, a01, a11);
                TVQ25_ROW_B2(pb + 40, a02, a12);
                TVQ25_ROW_B2(pb + 60, a03, a13);
#undef TVQ25_ROW_B2
            }
        } else {
            int8x16x4_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L0.val[2] = vld1q_s8(W->codebook + 32); L0.val[3] = vld1q_s8(W->codebook + 48);
            L1.val[0] = vld1q_s8(W->codebook + 64); L1.val[1] = vld1q_s8(W->codebook + 80);
            L1.val[2] = vld1q_s8(W->codebook + 96); L1.val[3] = vld1q_s8(W->codebook + 112);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 96u;
            const uint8x8_t vmask30 = vdup_n_u8(0x30u);
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 96u;
                __builtin_prefetch(pb + 192u, 0, 0);
                const int8_t *q0 = xq0_base + (size_t)kb * 64u;
                const int8_t *q1 = xq1_base + (size_t)kb * 64u;
#define TVQ3_ROW_B2(p_, aa0_, aa1_) do { \
    uint8x16_t lh_ = vld1q_u8(p_); \
    uint8x8_t hb_  = vld1_u8((p_) + 16); \
    uint8x8_t m0_  = vand_u8(vshl_n_u8(hb_, 4), vmask30); \
    uint8x8_t m1_  = vand_u8(vshl_n_u8(hb_, 2), vmask30); \
    uint8x8_t m2_  = vand_u8(hb_,               vmask30); \
    uint8x8_t m3_  = vand_u8(vshr_n_u8(hb_, 2), vmask30); \
    uint8x16_t il_ = vorrq_u8(vandq_u8(lh_, vmask0f), vcombine_u8(m0_, m1_)); \
    uint8x16_t ih_ = vorrq_u8(vshrq_n_u8(lh_, 4),     vcombine_u8(m2_, m3_)); \
    int8x16_t wle_ = vqtbl4q_s8(L0, il_), wlo_ = vqtbl4q_s8(L1, il_); \
    int8x16_t whe_ = vqtbl4q_s8(L0, ih_), who_ = vqtbl4q_s8(L1, ih_); \
    aa0_ = vdotq_s32(aa0_, wle_, vld1q_s8(q0 +  0)); aa0_ = vdotq_s32(aa0_, wlo_, vld1q_s8(q0 + 16)); \
    aa0_ = vdotq_s32(aa0_, whe_, vld1q_s8(q0 + 32)); aa0_ = vdotq_s32(aa0_, who_, vld1q_s8(q0 + 48)); \
    aa1_ = vdotq_s32(aa1_, wle_, vld1q_s8(q1 +  0)); aa1_ = vdotq_s32(aa1_, wlo_, vld1q_s8(q1 + 16)); \
    aa1_ = vdotq_s32(aa1_, whe_, vld1q_s8(q1 + 32)); aa1_ = vdotq_s32(aa1_, who_, vld1q_s8(q1 + 48)); \
} while (0)
                TVQ3_ROW_B2(pb +  0, a00, a10);
                TVQ3_ROW_B2(pb + 24, a01, a11);
                TVQ3_ROW_B2(pb + 48, a02, a12);
                TVQ3_ROW_B2(pb + 72, a03, a13);
#undef TVQ3_ROW_B2
            }
        }
        vst1q_f32(out_4r[0], vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a00, a01), vpaddq_s32(a02, a03))), vmulq_n_f32(vrsc, xs[0].scale)));
        vst1q_f32(out_4r[1], vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a10, a11), vpaddq_s32(a12, a13))), vmulq_n_f32(vrsc, xs[1].scale)));
        return;
    }

    if (B == 3 || B == 4) {
        int32x4_t acc[4][4];
        for (int b = 0; b < B; b++) {
            acc[b][0] = vdupq_n_s32(0); acc[b][1] = vdupq_n_s32(0);
            acc[b][2] = vdupq_n_s32(0); acc[b][3] = vdupq_n_s32(0);
        }
        if (W->code == Q4_TVQ_2P5) {
            int8x16x2_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L1.val[0] = vld1q_s8(W->codebook + 32); L1.val[1] = vld1q_s8(W->codebook + 48);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 80u;
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 80u;
                __builtin_prefetch(pb + 160u, 0, 0);
                const size_t xoff = (size_t)kb * 64u;
                for (int lr = 0; lr < 4; lr++) {
                    const uint8_t *p = pb + (size_t)lr * 20u;
                    uint8x16_t lo4_hi4 = vld1q_u8(p);
                    uint8x8_t m0 = vand_u8(vtst_u8(vdup_n_u8(p[16]), vbit8), v16);
                    uint8x8_t m1 = vand_u8(vtst_u8(vdup_n_u8(p[17]), vbit8), v16);
                    uint8x8_t m2 = vand_u8(vtst_u8(vdup_n_u8(p[18]), vbit8), v16);
                    uint8x8_t m3 = vand_u8(vtst_u8(vdup_n_u8(p[19]), vbit8), v16);
                    uint8x16_t idx_lo = vorrq_u8(vandq_u8(lo4_hi4, vmask0f), vcombine_u8(m0, m1));
                    uint8x16_t idx_hi = vorrq_u8(vshrq_n_u8(lo4_hi4, 4),     vcombine_u8(m2, m3));
                    int8x16_t w_le = vqtbl2q_s8(L0, idx_lo), w_lo = vqtbl2q_s8(L1, idx_lo);
                    int8x16_t w_he = vqtbl2q_s8(L0, idx_hi), w_ho = vqtbl2q_s8(L1, idx_hi);
                    for (int b = 0; b < B; b++) {
                        const int8_t *xq = xs[b].q2d + xoff;
                        int32x4_t a = acc[b][lr];
                        a = vdotq_s32(a, w_le, vld1q_s8(xq +  0));
                        a = vdotq_s32(a, w_lo, vld1q_s8(xq + 16));
                        a = vdotq_s32(a, w_he, vld1q_s8(xq + 32));
                        a = vdotq_s32(a, w_ho, vld1q_s8(xq + 48));
                        acc[b][lr] = a;
                    }
                }
            }
        } else {
            int8x16x4_t L0, L1;
            L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
            L0.val[2] = vld1q_s8(W->codebook + 32); L0.val[3] = vld1q_s8(W->codebook + 48);
            L1.val[0] = vld1q_s8(W->codebook + 64); L1.val[1] = vld1q_s8(W->codebook + 80);
            L1.val[2] = vld1q_s8(W->codebook + 96); L1.val[3] = vld1q_s8(W->codebook + 112);
            const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 96u;
            const uint8x8_t vmask30 = vdup_n_u8(0x30u);
            for (int kb = 0; kb < n_kb; kb++) {
                const uint8_t *pb = strip + (size_t)kb * 96u;
                __builtin_prefetch(pb + 192u, 0, 0);
                const size_t xoff = (size_t)kb * 64u;
                for (int lr = 0; lr < 4; lr++) {
                    const uint8_t *p = pb + (size_t)lr * 24u;
                    uint8x16_t lo4_hi4 = vld1q_u8(p);
                    uint8x8_t hb = vld1_u8(p + 16);
                    uint8x8_t m0 = vand_u8(vshl_n_u8(hb, 4), vmask30);
                    uint8x8_t m1 = vand_u8(vshl_n_u8(hb, 2), vmask30);
                    uint8x8_t m2 = vand_u8(hb,               vmask30);
                    uint8x8_t m3 = vand_u8(vshr_n_u8(hb, 2), vmask30);
                    uint8x16_t idx_lo = vorrq_u8(vandq_u8(lo4_hi4, vmask0f), vcombine_u8(m0, m1));
                    uint8x16_t idx_hi = vorrq_u8(vshrq_n_u8(lo4_hi4, 4),     vcombine_u8(m2, m3));
                    int8x16_t w_le = vqtbl4q_s8(L0, idx_lo), w_lo = vqtbl4q_s8(L1, idx_lo);
                    int8x16_t w_he = vqtbl4q_s8(L0, idx_hi), w_ho = vqtbl4q_s8(L1, idx_hi);
                    for (int b = 0; b < B; b++) {
                        const int8_t *xq = xs[b].q2d + xoff;
                        int32x4_t a = acc[b][lr];
                        a = vdotq_s32(a, w_le, vld1q_s8(xq +  0));
                        a = vdotq_s32(a, w_lo, vld1q_s8(xq + 16));
                        a = vdotq_s32(a, w_he, vld1q_s8(xq + 32));
                        a = vdotq_s32(a, w_ho, vld1q_s8(xq + 48));
                        acc[b][lr] = a;
                    }
                }
            }
        }
        for (int b = 0; b < B; b++) {
            int32x4_t s01 = vpaddq_s32(acc[b][0], acc[b][1]);
            int32x4_t s23 = vpaddq_s32(acc[b][2], acc[b][3]);
            int32x4_t s4  = vpaddq_s32(s01, s23);
            vst1q_f32(out_4r[b], vmulq_f32(vcvtq_f32_s32(s4), vmulq_n_f32(vrsc, xs[b].scale)));
        }
        return;
    }

    int32x4_t acc[Q4_TVQ_MAX_BATCH][4];
    for (int b = 0; b < B; b++) {
        acc[b][0] = vdupq_n_s32(0); acc[b][1] = vdupq_n_s32(0);
        acc[b][2] = vdupq_n_s32(0); acc[b][3] = vdupq_n_s32(0);
    }

    if (W->code == Q4_TVQ_2P5) {
        int8x16x2_t L0, L1;
        L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
        L1.val[0] = vld1q_s8(W->codebook + 32); L1.val[1] = vld1q_s8(W->codebook + 48);
        const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 80u;
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *pb = strip + (size_t)kb * 80u;
            __builtin_prefetch(pb + 160u, 0, 0);
            int8x16_t x_lo_e[Q4_TVQ_MAX_BATCH], x_lo_o[Q4_TVQ_MAX_BATCH];
            int8x16_t x_hi_e[Q4_TVQ_MAX_BATCH], x_hi_o[Q4_TVQ_MAX_BATCH];
            for (int b = 0; b < B; b++) {
                const int8_t *xq = xs[b].q2d + (size_t)kb * 64u;
                x_lo_e[b] = vld1q_s8(xq +  0); x_lo_o[b] = vld1q_s8(xq + 16);
                x_hi_e[b] = vld1q_s8(xq + 32); x_hi_o[b] = vld1q_s8(xq + 48);
            }
            for (int lr = 0; lr < 4; lr++) {
                const uint8_t *p = pb + (size_t)lr * 20u;
                uint8x16_t lo4_hi4 = vld1q_u8(p);
                uint8x8_t m0 = vand_u8(vtst_u8(vdup_n_u8(p[16]), vbit8), v16);
                uint8x8_t m1 = vand_u8(vtst_u8(vdup_n_u8(p[17]), vbit8), v16);
                uint8x8_t m2 = vand_u8(vtst_u8(vdup_n_u8(p[18]), vbit8), v16);
                uint8x8_t m3 = vand_u8(vtst_u8(vdup_n_u8(p[19]), vbit8), v16);
                uint8x16_t idx_lo = vorrq_u8(vandq_u8(lo4_hi4, vmask0f), vcombine_u8(m0, m1));
                uint8x16_t idx_hi = vorrq_u8(vshrq_n_u8(lo4_hi4, 4),     vcombine_u8(m2, m3));
                int8x16_t w_le = vqtbl2q_s8(L0, idx_lo);
                int8x16_t w_lo = vqtbl2q_s8(L1, idx_lo);
                int8x16_t w_he = vqtbl2q_s8(L0, idx_hi);
                int8x16_t w_ho = vqtbl2q_s8(L1, idx_hi);
                for (int b = 0; b < B; b++) {
                    int32x4_t a = acc[b][lr];
                    a = vdotq_s32(a, w_le, x_lo_e[b]);
                    a = vdotq_s32(a, w_lo, x_lo_o[b]);
                    a = vdotq_s32(a, w_he, x_hi_e[b]);
                    a = vdotq_s32(a, w_ho, x_hi_o[b]);
                    acc[b][lr] = a;
                }
            }
        }
    } else if (W->code == Q4_TVQ_3) {
        int8x16x4_t L0, L1;
        L0.val[0] = vld1q_s8(W->codebook +  0); L0.val[1] = vld1q_s8(W->codebook + 16);
        L0.val[2] = vld1q_s8(W->codebook + 32); L0.val[3] = vld1q_s8(W->codebook + 48);
        L1.val[0] = vld1q_s8(W->codebook + 64); L1.val[1] = vld1q_s8(W->codebook + 80);
        L1.val[2] = vld1q_s8(W->codebook + 96); L1.val[3] = vld1q_s8(W->codebook + 112);
        const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 96u;
        const uint8x8_t vmask30 = vdup_n_u8(0x30u);
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *pb = strip + (size_t)kb * 96u;
            __builtin_prefetch(pb + 192u, 0, 0);
            int8x16_t x_lo_e[Q4_TVQ_MAX_BATCH], x_lo_o[Q4_TVQ_MAX_BATCH];
            int8x16_t x_hi_e[Q4_TVQ_MAX_BATCH], x_hi_o[Q4_TVQ_MAX_BATCH];
            for (int b = 0; b < B; b++) {
                const int8_t *xq = xs[b].q2d + (size_t)kb * 64u;
                x_lo_e[b] = vld1q_s8(xq +  0); x_lo_o[b] = vld1q_s8(xq + 16);
                x_hi_e[b] = vld1q_s8(xq + 32); x_hi_o[b] = vld1q_s8(xq + 48);
            }
            for (int lr = 0; lr < 4; lr++) {
                const uint8_t *p = pb + (size_t)lr * 24u;
                uint8x16_t lo4_hi4 = vld1q_u8(p);
                uint8x8_t hb = vld1_u8(p + 16);
                uint8x8_t m0 = vand_u8(vshl_n_u8(hb, 4), vmask30);
                uint8x8_t m1 = vand_u8(vshl_n_u8(hb, 2), vmask30);
                uint8x8_t m2 = vand_u8(hb,               vmask30);
                uint8x8_t m3 = vand_u8(vshr_n_u8(hb, 2), vmask30);
                uint8x16_t idx_lo = vorrq_u8(vandq_u8(lo4_hi4, vmask0f), vcombine_u8(m0, m1));
                uint8x16_t idx_hi = vorrq_u8(vshrq_n_u8(lo4_hi4, 4),     vcombine_u8(m2, m3));
                int8x16_t w_le = vqtbl4q_s8(L0, idx_lo);
                int8x16_t w_lo = vqtbl4q_s8(L1, idx_lo);
                int8x16_t w_he = vqtbl4q_s8(L0, idx_hi);
                int8x16_t w_ho = vqtbl4q_s8(L1, idx_hi);
                for (int b = 0; b < B; b++) {
                    int32x4_t a = acc[b][lr];
                    a = vdotq_s32(a, w_le, x_lo_e[b]);
                    a = vdotq_s32(a, w_lo, x_lo_o[b]);
                    a = vdotq_s32(a, w_he, x_hi_e[b]);
                    a = vdotq_s32(a, w_ho, x_hi_o[b]);
                    acc[b][lr] = a;
                }
            }
        }
    }
    for (int b = 0; b < B; b++) {
        int32x4_t s01 = vpaddq_s32(acc[b][0], acc[b][1]);
        int32x4_t s23 = vpaddq_s32(acc[b][2], acc[b][3]);
        int32x4_t s4  = vpaddq_s32(s01, s23);
        vst1q_f32(out_4r[b], vmulq_f32(vcvtq_f32_s32(s4), vmulq_n_f32(vrsc, xs[b].scale)));
    }
#else
    int32_t acc[Q4_TVQ_MAX_BATCH][4];
    memset(acc, 0, sizeof(acc));
    if (W->code == Q4_TVQ_2P5) {
        const int8_t *lut0 = W->codebook;
        const int8_t *lut1 = W->codebook + 32;
        const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 80u;
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *pb = strip + (size_t)kb * 80u;
            for (int lr = 0; lr < 4; lr++) {
                const uint8_t *p = pb + (size_t)lr * 20u;
                uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
                int8_t wle[16], wlo[16], whe[16], who[16];
                for (int j = 0; j < 8; j++) {
                    uint8_t ilo0 = (uint8_t)((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                    uint8_t ilo1 = (uint8_t)((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                    uint8_t ihi0 = (uint8_t)((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                    uint8_t ihi1 = (uint8_t)((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                    wle[j] = lut0[ilo0]; wle[8 + j] = lut0[ilo1];
                    wlo[j] = lut1[ilo0]; wlo[8 + j] = lut1[ilo1];
                    whe[j] = lut0[ihi0]; whe[8 + j] = lut0[ihi1];
                    who[j] = lut1[ihi0]; who[8 + j] = lut1[ihi1];
                }
                for (int b = 0; b < B; b++) {
                    const int8_t *xq = xs[b].q2d + (size_t)kb * 64u;
                    int32_t d = 0;
                    for (int j = 0; j < 16; j++) {
                        d += (int32_t)wle[j] * (int32_t)xq[0 + j]
                           + (int32_t)wlo[j] * (int32_t)xq[16 + j]
                           + (int32_t)whe[j] * (int32_t)xq[32 + j]
                           + (int32_t)who[j] * (int32_t)xq[48 + j];
                    }
                    acc[b][lr] += d;
                }
            }
        }
    } else if (W->code == Q4_TVQ_3) {
        const int8_t *lut0 = W->codebook;
        const int8_t *lut1 = W->codebook + 64;
        const uint8_t *strip = W->packed + (size_t)strip_idx * (size_t)n_kb * 96u;
        for (int kb = 0; kb < n_kb; kb++) {
            const uint8_t *pb = strip + (size_t)kb * 96u;
            for (int lr = 0; lr < 4; lr++) {
                const uint8_t *p = pb + (size_t)lr * 24u;
                int8_t wle[16], wlo[16], whe[16], who[16];
                for (int j = 0; j < 8; j++) {
                    uint8_t h = p[16 + j];
                    uint8_t ilo0 = (uint8_t)((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                    uint8_t ilo1 = (uint8_t)((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                    uint8_t ihi0 = (uint8_t)((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                    uint8_t ihi1 = (uint8_t)((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                    wle[j] = lut0[ilo0]; wle[8 + j] = lut0[ilo1];
                    wlo[j] = lut1[ilo0]; wlo[8 + j] = lut1[ilo1];
                    whe[j] = lut0[ihi0]; whe[8 + j] = lut0[ihi1];
                    who[j] = lut1[ihi0]; who[8 + j] = lut1[ihi1];
                }
                for (int b = 0; b < B; b++) {
                    const int8_t *xq = xs[b].q2d + (size_t)kb * 64u;
                    int32_t d = 0;
                    for (int j = 0; j < 16; j++) {
                        d += (int32_t)wle[j] * (int32_t)xq[0 + j]
                           + (int32_t)wlo[j] * (int32_t)xq[16 + j]
                           + (int32_t)whe[j] * (int32_t)xq[32 + j]
                           + (int32_t)who[j] * (int32_t)xq[48 + j];
                    }
                    acc[b][lr] += d;
                }
            }
        }
    }
    for (int b = 0; b < B; b++) {
        for (int r = 0; r < 4; r++) {
            out_4r[b][r] = (float)acc[b][r] * (rsc[r] * xs[b].scale);
        }
    }
#endif
}

/* BF16 exact matrix-vector / small-batch GEMM (row slice [r0, r1)) */
static void q4_tk_bf16_gemm_range(const q4_tk_bf16_t *M, const float *x_all, int B,
                                  float *y_all, int r0, int r1) {
    const int R = M->rows, C = M->cols;
    for (int b = 0; b < B; b++) {
        const float *xb = x_all + (size_t)b * C;
        float *yb = y_all + (size_t)b * R;
        for (int r = r0; r < r1; r++) {
            const uint16_t *wr = M->w + (size_t)r * C;
            float acc = 0.0f;
#if defined(__aarch64__)
            float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
            int c = 0;
            for (; c + 8 <= C; c += 8) {
                uint16x8_t b8 = vld1q_u16(wr + c);
                float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b8),  16));
                float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b8), 16));
                vs0 = vfmaq_f32(vs0, w0, vld1q_f32(xb + c));
                vs1 = vfmaq_f32(vs1, w1, vld1q_f32(xb + c + 4));
            }
            acc = vaddvq_f32(vaddq_f32(vs0, vs1));
            for (; c < C; c++) acc += q4_tk_bf16_to_f32(wr[c]) * xb[c];
#else
            for (int c = 0; c < C; c++) acc += q4_tk_bf16_to_f32(wr[c]) * xb[c];
#endif
            yb[r] = acc;
        }
    }
}

static void q4_tk_bf16_gemm(const q4_tk_bf16_t *M, const float *x_all, int B, float *y_all) {
    q4_tk_bf16_gemm_range(M, x_all, B, y_all, 0, M->rows);
}

static void q4_tvq_gemm_batch(const q4_tvq_mat_t *W, const q4_tvq_x8_t *xs, int B,
                              float *y_all, int row_start, int row_end) {
    const int s0 = row_start >> 2;
    const int s1 = row_end >> 2;
    const int N  = W->N;
    float tmp[Q4_TVQ_MAX_BATCH][4];
    for (int s = s0; s < s1; s++) {
        q4_tvq_dot4r_batch(W, s, xs, B, tmp);
        int r0 = s << 2;
        for (int b = 0; b < B; b++) {
            float *yb = y_all + (size_t)b * N + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
}

/* ---------------- Standalone / Engine-Integrated Threaded GEMM ---------------- */
typedef struct {
    const q4_tvq_mat_t *W;
    const q4_tvq_x8_t  *xs;
    float              *y_all;
    int                 B;
    int                 row_start;
    int                 row_end;
} q4_tvq_gemm_ctx_t;

static void q4_tvq_gemm_worker(int tid, int nt, void *vctx) {
    const q4_tvq_gemm_ctx_t *c = (const q4_tvq_gemm_ctx_t *)vctx;
    const int s0_all = c->row_start >> 2;
    const int s1_all = c->row_end >> 2;
    const int n_s = s1_all - s0_all;
    const int s0 = s0_all + (n_s * tid) / nt;
    const int s1 = s0_all + (n_s * (tid + 1)) / nt;
    const int N  = c->W->N;
    const int B  = c->B;
    float tmp[Q4_TVQ_MAX_BATCH][4];
    for (int s = s0; s < s1; s++) {
        q4_tvq_dot4r_batch(c->W, s, c->xs, B, tmp);
        int r0 = s << 2;
        for (int b = 0; b < B; b++) {
            float *yb = c->y_all + (size_t)b * N + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
}

/* Single expert FFN in TVQ (gate_up [1024, 2048] + SiLU + down [2048, 512]) for B=1..8 */
static void q4_tvq_expert_ffn_batch(const q4_tvq_mat_t *gu, const q4_tvq_mat_t *dn,
                                    const q4_tvq_x8_t *x_gu, int B, float *out_all) {
    float gu_out[Q4_TVQ_MAX_BATCH * 1024];
    const int n_s_gu = gu->N >> 2; /* 256 strips = 1024 rows */
    float tmp[Q4_TVQ_MAX_BATCH][4];
    for (int s = 0; s < n_s_gu; s++) {
        q4_tvq_dot4r_batch(gu, s, x_gu, B, tmp);
        int r0 = s << 2;
        for (int b = 0; b < B; b++) {
            float *yb = gu_out + (size_t)b * 1024 + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
    /* SwiGLU: h[i] = SiLU(gate[i]) * up[i] (rows 0..511 = gate, 512..1023 = up) */
    q4_tvq_x8_t x_dn[Q4_TVQ_MAX_BATCH];
    for (int b = 0; b < B; b++) {
        float mid[512];
        const float *g = gu_out + (size_t)b * 1024;
        const float *u = g + 512;
        for (int i = 0; i < 512; i++) {
            float gv = g[i];
            mid[i] = (gv / (1.0f + expf(-gv))) * u[i];
        }
        q4_tvq_prepare_x(mid, 512, dn->rot_in, dn->sign_in, dn->perm_in, &x_dn[b]);
    }
    const int n_s_dn = dn->N >> 2; /* 512 strips = 2048 rows */
    for (int s = 0; s < n_s_dn; s++) {
        q4_tvq_dot4r_batch(dn, s, x_dn, B, tmp);
        int r0 = s << 2;
        for (int b = 0; b < B; b++) {
            float *yb = out_all + (size_t)b * 2048 + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
}

#endif /* QWEN4_TARKH_H */
