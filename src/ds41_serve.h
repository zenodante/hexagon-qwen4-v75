#ifndef DS41_SERVE_H
#define DS41_SERVE_H

/*
 * Embedded HTTP/1.1 + OpenAI-Compatible SSE Server & Built-in Web Chat UI
 * for DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS) on Arduino VENTUNO Q.
 *
 * Modeled after hexagon-qwen4's qwen4_serve.h + qwen4_openai.h:
 *   - GET  /                    Built-in Web Chat UI with live Standard / Fast mode selector
 *   - GET  /health, /v1/status  Live telemetry, active mode, NPU/cache/SSD/RSS stats
 *   - GET  /v1/models           OpenAI model list (default + -standard + -fast aliases)
 *   - POST /v1/mode             Live zero-reload switch: standard | fast | fast-k4 | turbo-k3
 *   - POST /v1/chat/completions Full OpenAI Chat Completions (stream: true|false, SSE,
 *                               messages[], reasoning_content, automatic prefix KV reuse,
 *                               per-request mode override, top-48 temperature/top-p sampling)
 *   - POST /v1/stop             Instant concurrent abort via atomic flag
 *   - POST /v1/reset            Clean KV cache reset
 */

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/socket.h>
#include <sys/time.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---------------- Mode Definitions ---------------- */

typedef struct {
    char  name[24];          /* "standard", "fast", "fast-cold4", "fast-v11", "fast-k4", "turbo-k3", "v8d-baseline", "custom" */
    int   decode_top_k;      /* 6, 4, 3, ... */
    float decode_dyn_k;      /* 0.0f or 0.70f (V11 global dyn-k) */
    int   a55_min_k;         /* 5 for standard, 3 for fast */
    int   a55_smart;         /* 0=all misses, 2=A55 only when n_miss_new>=2 */
    int   a55_part_gu;       /* V13: 0=off, 2..9 = partial gate/up work-stealing cap */
    int   a55_part_gu_mode;  /* V13: 1=full-hit only, 2=full-hit+1-miss */
    int   v14_ob_mhc;        /* V14-B1: overlap attn mHC with NPU attn_o_b */
    int   v14_early_io;      /* V14-B2: early NVMe submit on L37-39 */
    int   v14_ffn_mhc;       /* V14-B3: post-steal/io_wait deferred FFN mHC + inplace hc_post_expand */
    int   v14_eng_overlap;   /* V14-B4: overlap L1/L14 engram_kv with L0/L13 MoE */
    int   v14_interleave;    /* V14-C: 0=off, 2=1-block cold-hot interleave */
    int   dyn_k_min;         /* 2 (V11) or 3 (V12 no-k2 floor) */
    char  layer_dyn_k[96];   /* "" or V12 layer-wise routing spec */
    float cold4_relax;       /* 0.0f (strictly deterministic) or 0.08f (cache-aware) */
    char  cold4_layers[48];  /* "" or "5-14,20-24" */
    int   cache_policy;      /* 0=alru, 1=lrfu */
    int   pipe_hmx_mqa;      /* 0 or 1 */
    int   lookahead;         /* 0 default */
} ds41_mode_cfg_t;

static int ds41_parse_mode_preset(const char *name, ds41_mode_cfg_t *out) {
    if (!name || !name[0]) return -1;
    memset(out, 0, sizeof(*out));
    out->dyn_k_min = 2;
    if (strcmp(name, "standard") == 0 || strcmp(name, "std") == 0 || strcmp(name, "k6") == 0) {
        snprintf(out->name, sizeof(out->name), "standard");
        out->decode_top_k = 6;
        out->decode_dyn_k = 0.0f;
        out->a55_min_k    = 5;
        out->a55_smart    = 0;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    /* V14 Strictly Deterministic Fast (V13 routing + A55 PartGU 9/9 m2 + V14 full bit-exact overlap stack D 1|1|1|1|2!) */
    if (strcmp(name, "fast") == 0 || strcmp(name, "v14") == 0 || strcmp(name, "v14-fast") == 0 || strcmp(name, "fast-v14") == 0) {
        snprintf(out->name, sizeof(out->name), "fast");
        out->decode_top_k     = 6;
        out->decode_dyn_k     = 0.0f;
        out->a55_min_k        = 3;
        out->a55_smart        = 2;
        out->a55_part_gu      = 9;
        out->a55_part_gu_mode = 2;
        out->v14_ob_mhc       = 1;
        out->v14_early_io     = 1;
        out->v14_ffn_mhc      = 1;
        out->v14_eng_overlap  = 1;
        out->v14_interleave   = 2;
        out->dyn_k_min        = 3;
        snprintf(out->layer_dyn_k, sizeof(out->layer_dyn_k),
                 "default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4");
        out->cold4_relax  = 0.0f;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    /* V13 Fast Rollback (v14_*=0, identical routing + A55 PartGU 9/9 m2) */
    if (strcmp(name, "fast-v13") == 0 || strcmp(name, "v13") == 0 || strcmp(name, "v13-fast") == 0) {
        snprintf(out->name, sizeof(out->name), "fast-v13");
        out->decode_top_k     = 6;
        out->decode_dyn_k     = 0.0f;
        out->a55_min_k        = 3;
        out->a55_smart        = 2;
        out->a55_part_gu      = 9;
        out->a55_part_gu_mode = 2;
        out->dyn_k_min        = 3;
        snprintf(out->layer_dyn_k, sizeof(out->layer_dyn_k),
                 "default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4");
        out->cold4_relax  = 0.0f;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    /* V12 Fast Rollback (a55_part_gu=0, identical routing to V13 Fast) */
    if (strcmp(name, "fast-v12") == 0 || strcmp(name, "v12") == 0 || strcmp(name, "v12-det") == 0) {
        snprintf(out->name, sizeof(out->name), "fast-v12");
        out->decode_top_k     = 6;
        out->decode_dyn_k     = 0.0f;
        out->a55_min_k        = 3;
        out->a55_smart        = 2;
        out->a55_part_gu      = 0;
        out->a55_part_gu_mode = 1;
        out->dyn_k_min        = 3;
        snprintf(out->layer_dyn_k, sizeof(out->layer_dyn_k),
                 "default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4");
        out->cold4_relax  = 0.0f;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    /* V12 Cache-Aware Fast (3.07 tok/s, +1.28% holdout NLL, NON-DETERMINISTIC across cache state!) */
    if (strcmp(name, "fast-cold4") == 0 || strcmp(name, "fast_cold4") == 0 || strcmp(name, "fast-3tps") == 0 || strcmp(name, "cold4") == 0) {
        snprintf(out->name, sizeof(out->name), "fast-cold4");
        out->decode_top_k = 6;
        out->decode_dyn_k = 0.0f;
        out->a55_min_k    = 3;
        out->a55_smart    = 2;
        out->dyn_k_min    = 3;
        snprintf(out->layer_dyn_k, sizeof(out->layer_dyn_k),
                 "default=0.68,0-4=k3,15-19=k3,25-34=k3,35-39=k4");
        out->cold4_relax  = 0.08f;
        snprintf(out->cold4_layers, sizeof(out->cold4_layers), "5-14,20-24");
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    /* V11 Global Dynamic k=0.70 Rollback Reference */
    if (strcmp(name, "fast-v11") == 0 || strcmp(name, "fast_v11") == 0 || strcmp(name, "dyn070") == 0 || strcmp(name, "v11") == 0) {
        snprintf(out->name, sizeof(out->name), "fast-v11");
        out->decode_top_k = 6;
        out->decode_dyn_k = 0.70f;
        out->a55_min_k    = 3;
        out->a55_smart    = 0;
        out->dyn_k_min    = 2;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    if (strcmp(name, "fast-k4") == 0 || strcmp(name, "fast_k4") == 0 || strcmp(name, "k4") == 0) {
        snprintf(out->name, sizeof(out->name), "fast-k4");
        out->decode_top_k = 4;
        out->decode_dyn_k = 0.0f;
        out->a55_min_k    = 3;
        out->a55_smart    = 2;
        out->cache_policy = 1;
        out->pipe_hmx_mqa = 1;
        out->lookahead    = 0;
        return 0;
    }
    if (strcmp(name, "turbo-k3") == 0 || strcmp(name, "turbo_k3") == 0 || strcmp(name, "k3") == 0) {
        snprintf(out->name, sizeof(out->name), "turbo-k3");
        out->decode_top_k     = 3;
        out->decode_dyn_k     = 0.0f;
        out->a55_min_k        = 3;
        out->a55_smart        = 2;
        out->a55_part_gu      = 9;
        out->a55_part_gu_mode = 2;
        out->v14_ob_mhc       = 1;
        out->v14_early_io     = 1;
        out->v14_ffn_mhc      = 1;
        out->v14_eng_overlap  = 1;
        out->v14_interleave   = 2;
        out->cache_policy     = 1;
        out->pipe_hmx_mqa     = 1;
        out->lookahead        = 0;
        return 0;
    }
    if (strcmp(name, "v8d") == 0 || strcmp(name, "v8d-baseline") == 0 || strcmp(name, "baseline") == 0) {
        snprintf(out->name, sizeof(out->name), "v8d-baseline");
        out->decode_top_k = 6;
        out->decode_dyn_k = 0.0f;
        out->a55_min_k    = 5;
        out->a55_smart    = 0;
        out->cache_policy = 0;
        out->pipe_hmx_mqa = 0;
        out->lookahead    = 0;
        return 0;
    }
    return -1;
}

static void ds41_kv_reset(ds41_kv_t *kv) {
    if (!kv || kv->max_ctx <= 0) return;
    memset(kv->win_kv, 0, (size_t)DS41_N_LAYERS * DS41_SWA_WIN * DS41_HEAD_DIM * sizeof(uint16_t));
    memset(kv->comp_kv, 0, (size_t)DS41_N_KV_BANKS * (size_t)kv->max_ctx * DS41_HEAD_DIM * sizeof(uint16_t));
    memset(kv->idx_k, 0, (size_t)DS41_N_KV_BANKS * (size_t)kv->max_ctx * DS41_IDX_DIM * sizeof(uint16_t));
    memset(kv->comp_st_kv, 0, (size_t)DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM * sizeof(float));
    memset(kv->comp_st_sc, 0, (size_t)DS41_N_KV_BANKS * 2u * DS41_HEAD_DIM * sizeof(float));
    memset(kv->cand_mask, 0, (size_t)kv->max_ctx);
}

static void ds41_set_pools_idle(ds41_engine_t *E, int idle) {
    __atomic_store_n(&E->pool.idle_sleep, idle, __ATOMIC_RELEASE);
    __atomic_store_n(&E->a55_moe.idle_sleep, idle, __ATOMIC_RELEASE);
}

/* ---------------- Server State ---------------- */

typedef struct {
    ds41_engine_t *E;
    char           bind_addr[64];
    int            port;
    int            prefill_macro;
    int            prefill_batch;
    int            sfd;

    pthread_mutex_t mu;
    int             busy;
    ds41_mode_cfg_t mode;

    /* Live KV history for automatic multi-turn prefix reuse (mode-aware!) */
    int32_t        *live_ids;
    int             live_n;
    int             live_strict_k6; /* 1 iff all live KV tokens used full k=6 routing */
    char            live_mode[24];
    int             incr_prefill_max; /* max delta tokens for B<=4 incremental prefill (default 64) */
    int             max_ctx;
    /* Exact token-ID memo for recent non-thinking assistant replies (prevents BPE re-encode mismatch across multi-turn!) */
    char           *memo_text[16];
    size_t          memo_tlen[16];
    int32_t        *memo_ids[16];
    int             memo_n[16];
    int             memo_cnt;

    /* Special token IDs cached once at startup */
    int32_t         id_sys;
    int32_t         id_user;
    int32_t         id_asst;
    int32_t         id_thk_on;
    int32_t         id_thk_of;

    /* Last request telemetry */
    double          last_tok_s;
    double          last_prefill_ms;
    double          last_ttft_ms;
    double          last_decode_ms;
    double          last_hit_rate;
    double          last_ssd_gb_tok;
    double          last_avg_k;
    int             last_cached_tokens;
    char            last_reuse_reason[32];
    char            last_mode[24];
    uint64_t        req_counter;

    _Atomic int     abort_gen;
    _Atomic int     stop_server;
} ds41_server_t;

static ds41_server_t g_ds41_srv;

static void ds41_srv_sig_handler(int sig) {
    (void)sig;
    atomic_store(&g_ds41_srv.abort_gen, 1);
    atomic_store(&g_ds41_srv.stop_server, 1);
    if (g_ds41_srv.sfd >= 0) shutdown(g_ds41_srv.sfd, SHUT_RDWR);
}

/* ---------------- String Builder & JSON Helpers ---------------- */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} ds41_sb_t;

static void ds41_sb_init(ds41_sb_t *sb, size_t init_cap) {
    sb->len = 0;
    sb->cap = (init_cap < 64) ? 64 : init_cap;
    sb->buf = (char *)malloc(sb->cap);
    if (sb->buf) sb->buf[0] = '\0';
    else sb->cap = 0;
}

static void ds41_sb_free(ds41_sb_t *sb) {
    free(sb->buf);
    sb->buf = NULL;
    sb->len = sb->cap = 0;
}

static void ds41_sb_reserve(ds41_sb_t *sb, size_t extra) {
    if (!sb->buf) return;
    if (sb->len + extra + 1 <= sb->cap) return;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + extra + 1) ncap *= 2;
    char *nb = (char *)realloc(sb->buf, ncap);
    if (!nb) return;
    sb->buf = nb;
    sb->cap = ncap;
}

static void ds41_sb_append(ds41_sb_t *sb, const char *s, size_t n) {
    if (!s || n == 0) return;
    ds41_sb_reserve(sb, n);
    if (!sb->buf || sb->len + n + 1 > sb->cap) return;
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void ds41_sb_appends(ds41_sb_t *sb, const char *s) {
    if (s) ds41_sb_append(sb, s, strlen(s));
}

static void ds41_sb_append_json_str(ds41_sb_t *sb, const uint8_t *s, size_t n) {
    ds41_sb_reserve(sb, n * 2 + 4);
    ds41_sb_append(sb, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (c == '"')       ds41_sb_append(sb, "\\\"", 2);
        else if (c == '\\') ds41_sb_append(sb, "\\\\", 2);
        else if (c == '\n') ds41_sb_append(sb, "\\n", 2);
        else if (c == '\r') ds41_sb_append(sb, "\\r", 2);
        else if (c == '\t') ds41_sb_append(sb, "\\t", 2);
        else if (c < 0x20) {
            char esc[8];
            int el = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            ds41_sb_append(sb, esc, (size_t)el);
        } else if (c < 0x80) {
            ds41_sb_append(sb, (const char *)&c, 1);
        } else {
            size_t need = 0;
            if ((c & 0xE0u) == 0xC0u && c >= 0xC2u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u) need = 4;
            int valid = (need > 0 && i + need <= n);
            for (size_t k = 1; valid && k < need; k++) {
                if ((s[i + k] & 0xC0u) != 0x80u) valid = 0;
            }
            if (valid) {
                uint8_t c1 = s[i + 1];
                if (need == 3 && ((c == 0xE0u && c1 < 0xA0u) || (c == 0xEDu && c1 >= 0xA0u))) valid = 0;
                if (need == 4 && ((c == 0xF0u && c1 < 0x90u) || (c == 0xF4u && c1 >= 0x90u))) valid = 0;
            }
            if (valid) {
                ds41_sb_append(sb, (const char *)(s + i), need);
                i += need - 1;
            } else {
                static const char rep[3] = { (char)0xEF, (char)0xBF, (char)0xBD };
                ds41_sb_append(sb, rep, 3);
            }
        }
    }
    ds41_sb_append(sb, "\"", 1);
}

static const char *ds41_json_skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *ds41_json_skip_string(const char *p) {
    if (!p || *p != '"') return p;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p += 2;
        else p++;
    }
    return (*p == '"') ? (p + 1) : p;
}

static const char *ds41_json_skip_value(const char *p) {
    p = ds41_json_skip_ws(p);
    if (!p || !*p) return p;
    if (*p == '"') return ds41_json_skip_string(p);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') p = ds41_json_skip_string(p);
            else {
                if (*p == open) depth++;
                else if (*p == close) depth--;
                p++;
            }
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *ds41_json_find_top_val(const char *obj, const char *key) {
    if (!obj) return NULL;
    const char *p = ds41_json_skip_ws(obj);
    if (*p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    while (*p) {
        p = ds41_json_skip_ws(p);
        if (*p == '}' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') break;
        const char *ks = p + 1;
        const char *ke = ds41_json_skip_string(p);
        size_t slen = (ke > ks) ? (size_t)(ke - ks - 1) : 0;
        p = ds41_json_skip_ws(ke);
        if (*p != ':') break;
        p = ds41_json_skip_ws(p + 1);
        if (slen == klen && memcmp(ks, key, klen) == 0) return p;
        p = ds41_json_skip_value(p);
    }
    return NULL;
}

static unsigned ds41_hex4(const char *p) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
    }
    return v;
}

static const char *ds41_json_decode_str(const char *p, ds41_sb_t *out) {
    if (!p || *p != '"') return p;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n')       ds41_sb_append(out, "\n", 1);
            else if (*p == 'r')  ds41_sb_append(out, "\r", 1);
            else if (*p == 't')  ds41_sb_append(out, "\t", 1);
            else if (*p == '\\') ds41_sb_append(out, "\\", 1);
            else if (*p == '"')  ds41_sb_append(out, "\"", 1);
            else if (*p == '/')  ds41_sb_append(out, "/", 1);
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                unsigned cp = ds41_hex4(p + 1);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p[1] == '\\' && p[2] == 'u' &&
                    p[3] && p[4] && p[5] && p[6]) {
                    unsigned lo = ds41_hex4(p + 3);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80u) {
                    char c1 = (char)cp;
                    ds41_sb_append(out, &c1, 1);
                } else if (cp < 0x800u) {
                    char u2[2] = { (char)(0xC0u | (cp >> 6)), (char)(0x80u | (cp & 0x3Fu)) };
                    ds41_sb_append(out, u2, 2);
                } else if (cp < 0x10000u) {
                    char u3[3] = {
                        (char)(0xE0u | (cp >> 12)),
                        (char)(0x80u | ((cp >> 6) & 0x3Fu)),
                        (char)(0x80u | (cp & 0x3Fu))
                    };
                    ds41_sb_append(out, u3, 3);
                } else {
                    char u4[4] = {
                        (char)(0xF0u | (cp >> 18)),
                        (char)(0x80u | ((cp >> 12) & 0x3Fu)),
                        (char)(0x80u | ((cp >> 6) & 0x3Fu)),
                        (char)(0x80u | (cp & 0x3Fu))
                    };
                    ds41_sb_append(out, u4, 4);
                }
            } else {
                ds41_sb_append(out, p, 1);
            }
            p++;
        } else {
            ds41_sb_append(out, p, 1);
            p++;
        }
    }
    return (*p == '"') ? (p + 1) : p;
}

static int ds41_json_get_str(const char *obj, const char *key, char *out, size_t cap) {
    const char *v = ds41_json_find_top_val(obj, key);
    if (!v || *v != '"') return 0;
    ds41_sb_t sb;
    ds41_sb_init(&sb, 64);
    ds41_json_decode_str(v, &sb);
    size_t n = (sb.len < cap - 1) ? sb.len : (cap - 1);
    if (sb.buf && n > 0) memcpy(out, sb.buf, n);
    out[n] = '\0';
    ds41_sb_free(&sb);
    return 1;
}

static int ds41_json_get_bool(const char *obj, const char *key, int def_val) {
    const char *v = ds41_json_find_top_val(obj, key);
    if (!v) return def_val;
    if (strncmp(v, "true", 4) == 0) return 1;
    if (strncmp(v, "false", 5) == 0) return 0;
    return def_val;
}

static int ds41_json_get_int(const char *obj, const char *key, int def_val) {
    const char *v = ds41_json_find_top_val(obj, key);
    if (!v) return def_val;
    if ((*v >= '0' && *v <= '9') || *v == '-') return atoi(v);
    return def_val;
}

static float ds41_json_get_float(const char *obj, const char *key, float def_val) {
    const char *v = ds41_json_find_top_val(obj, key);
    if (!v) return def_val;
    if ((*v >= '0' && *v <= '9') || *v == '-' || *v == '.') return (float)atof(v);
    return def_val;
}

static void ds41_json_extract_content(const char *val, ds41_sb_t *out) {
    if (!val) return;
    val = ds41_json_skip_ws(val);
    if (*val == '"') {
        ds41_json_decode_str(val, out);
    } else if (*val == '[') {
        const char *p = val + 1;
        while (*p) {
            p = ds41_json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                char tp[32] = {0};
                ds41_json_get_str(p, "type", tp, sizeof(tp));
                if (strcmp(tp, "text") == 0 || strcmp(tp, "input_text") == 0) {
                    const char *tx = ds41_json_find_top_val(p, "text");
                    if (tx && *tx == '"') ds41_json_decode_str(tx, out);
                }
                p = ds41_json_skip_value(p);
            } else {
                p = ds41_json_skip_value(p);
            }
        }
    }
}

/* ---------------- HTTP Socket I/O ---------------- */

static int ds41_send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = send(fd, p + done, n - done, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static void ds41_send_resp(int fd, int code, const char *status_text, const char *ctype,
                           const char *body, size_t body_len) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n",
        code, status_text, ctype, body_len);
    if (ds41_send_all(fd, hdr, (size_t)hl) == 0 && body && body_len > 0) {
        ds41_send_all(fd, body, body_len);
    }
}

static void ds41_send_json(int fd, int code, const char *json) {
    const char *st = (code == 200) ? "OK" : (code == 400) ? "Bad Request" :
                     (code == 404) ? "Not Found" : (code == 409) ? "Conflict" : "Error";
    ds41_send_resp(fd, code, st, "application/json; charset=utf-8", json, strlen(json));
}

static int ds41_send_sse_headers(int fd) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return ds41_send_all(fd, hdr, sizeof(hdr) - 1);
}

static char *ds41_read_http_req(int fd, char **body_out, size_t *body_len_out) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    struct timeval tv = { 10, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    char *hdr_end = NULL;
    size_t content_len = 0;
    while (len + 1 < 8u * 1024u * 1024u) {
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        len += (size_t)r;
        buf[len] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(buf, "\r\n\r\n");
            if (hdr_end) {
                for (char *p = buf; p < hdr_end; p++) {
                    if (strncasecmp(p, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(p + 15, NULL, 10);
                        break;
                    }
                    char *nl = strstr(p, "\r\n");
                    if (!nl || nl >= hdr_end) break;
                    p = nl + 1;
                }
            }
        }
        if (hdr_end) {
            size_t body_off = (size_t)((hdr_end + 4) - buf);
            if (len >= body_off + content_len) {
                *body_out = buf + body_off;
                *body_len_out = content_len;
                buf[body_off + content_len] = '\0';
                return buf;
            }
        }
    }
    if (hdr_end) {
        size_t body_off = (size_t)((hdr_end + 4) - buf);
        *body_out = buf + body_off;
        *body_len_out = (len > body_off) ? (len - body_off) : 0;
        return buf;
    }
    free(buf);
    return NULL;
}

/* ---------------- Top-48 Sampling & UTF-8 Safe Streaming ---------------- */

static int32_t ds41_sample_top48(const q4_top_ent_t *top, float temp, float top_p,
                                 const int32_t *recent, int n_recent) {
    if (temp <= 0.01f) return top[0].id;
    const float rep_pen = 1.05f;
    float logits[Q4_LM_TOPK];
    int32_t ids[Q4_LM_TOPK];
    float mx = -1e30f;
    for (int i = 0; i < Q4_LM_TOPK; i++) {
        ids[i] = top[i].id;
        float v = top[i].val;
        for (int r = 0; r < n_recent; r++) {
            if (recent[r] == ids[i]) {
                v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                break;
            }
        }
        v /= temp;
        logits[i] = v;
        if (v > mx) mx = v;
    }
    /* Softmax over top-48 */
    float probs[Q4_LM_TOPK];
    double sum = 0.0;
    for (int i = 0; i < Q4_LM_TOPK; i++) {
        probs[i] = expf(logits[i] - mx);
        sum += probs[i];
    }
    float inv = (sum > 0.0) ? (float)(1.0 / sum) : (1.0f / Q4_LM_TOPK);
    for (int i = 0; i < Q4_LM_TOPK; i++) probs[i] *= inv;

    /* Sort descending by probability (simple insertion sort on 48 elements) */
    for (int i = 1; i < Q4_LM_TOPK; i++) {
        float kp = probs[i];
        int32_t ki = ids[i];
        int j = i - 1;
        while (j >= 0 && probs[j] < kp) {
            probs[j + 1] = probs[j];
            ids[j + 1] = ids[j];
            j--;
        }
        probs[j + 1] = kp;
        ids[j + 1] = ki;
    }
    /* Nucleus top-p cutoff */
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 0.95f;
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < Q4_LM_TOPK; i++) {
        cum += probs[i];
        keep = i + 1;
        if (cum >= top_p) break;
    }
    float u = ((float)rand() / ((float)RAND_MAX + 1.0f)) * cum;
    float acc = 0.0f;
    for (int i = 0; i < keep; i++) {
        acc += probs[i];
        if (u <= acc) return ids[i];
    }
    return ids[0];
}

/* Return number of complete UTF-8 bytes at the front of buf[0..n-1] (leaves partial trailing char buffered). */
static size_t ds41_utf8_complete_prefix(const uint8_t *buf, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = buf[i];
        if (c < 0x80u) { i++; continue; }
        size_t need = 0;
        if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else { i++; continue; } /* invalid lead byte: let JSON emitter replace */
        if (i + need > n) break; /* incomplete trailing multi-byte sequence */
        i += need;
    }
    return i;
}

static int ds41_sse_send_delta(int fd, const char *cmpl_id, long created_ts, const char *model,
                               const char *field, const uint8_t *bytes, size_t n) {
    if (n == 0) return 0;
    ds41_sb_t sb;
    ds41_sb_init(&sb, n * 2 + 256);
    char head[256];
    int hl = snprintf(head, sizeof(head),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
        cmpl_id, created_ts);
    ds41_sb_append(&sb, head, (size_t)hl);
    ds41_sb_append_json_str(&sb, (const uint8_t *)model, strlen(model));
    ds41_sb_appends(&sb, ",\"choices\":[{\"index\":0,\"delta\":{\"");
    ds41_sb_appends(&sb, field);
    ds41_sb_appends(&sb, "\":");
    ds41_sb_append_json_str(&sb, bytes, n);
    ds41_sb_appends(&sb, "},\"finish_reason\":null}]}\n\n");
    int rc = ds41_send_all(fd, sb.buf, sb.len);
    ds41_sb_free(&sb);
    return rc;
}

static int ds41_sse_send_finish(int fd, const char *cmpl_id, long created_ts, const char *model,
                                const char *finish_reason, const char *usage_js, const char *timings_js) {
    ds41_sb_t sb;
    ds41_sb_init(&sb, 512);
    char head[256];
    int hl = snprintf(head, sizeof(head),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
        cmpl_id, created_ts);
    ds41_sb_append(&sb, head, (size_t)hl);
    ds41_sb_append_json_str(&sb, (const uint8_t *)model, strlen(model));
    ds41_sb_appends(&sb, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    ds41_sb_append_json_str(&sb, (const uint8_t *)finish_reason, strlen(finish_reason));
    ds41_sb_appends(&sb, "}],\"usage\":");
    ds41_sb_appends(&sb, usage_js);
    ds41_sb_appends(&sb, ",\"timings\":");
    ds41_sb_appends(&sb, timings_js);
    ds41_sb_appends(&sb, "}\n\ndata: [DONE]\n\n");
    int rc = ds41_send_all(fd, sb.buf, sb.len);
    ds41_sb_free(&sb);
    return rc;
}

/* ---------------- Chat Template Builder (Official DeepSeek-V4.1) ---------------- */

static int ds41_build_chat_prompt(const ds41_server_t *S, const char *body,
                                  int enable_thinking, int32_t *out_ids, int max_ids) {
    const ds41_meta_t *meta = &S->E->meta;
    int n = 0;
    if (n < max_ids) out_ids[n++] = (int32_t)meta->bos_id;

    const char *msgs = ds41_json_find_top_val(body, "messages");
    if (!msgs || *msgs != '[') {
        /* Fallback: accept simple {"prompt":"..."} body */
        const char *pv = ds41_json_find_top_val(body, "prompt");
        if (pv && *pv == '"') {
            ds41_sb_t psb; ds41_sb_init(&psb, 256);
            ds41_json_decode_str(pv, &psb);
            if (enable_thinking && S->id_sys >= 0 && n < max_ids - 32) {
                out_ids[n++] = S->id_sys;
                n += ds41_tok_encode(meta,
                    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                    out_ids + n, max_ids - n - 32);
            }
            if (S->id_user >= 0 && n < max_ids - 8) out_ids[n++] = S->id_user;
            if (psb.buf && psb.len > 0) n += ds41_tok_encode(meta, psb.buf, out_ids + n, max_ids - n - 8);
            ds41_sb_free(&psb);
        }
    } else {
        /* Pass 1: collect system prompt(s) */
        ds41_sb_t sys_sb; ds41_sb_init(&sys_sb, 256);
        const char *p = msgs + 1;
        while (*p) {
            p = ds41_json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                char role[32] = {0};
                ds41_json_get_str(p, "role", role, sizeof(role));
                if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
                    const char *cv = ds41_json_find_top_val(p, "content");
                    if (sys_sb.len > 0) ds41_sb_appends(&sys_sb, "\n\n");
                    ds41_json_extract_content(cv, &sys_sb);
                }
                p = ds41_json_skip_value(p);
            } else {
                p = ds41_json_skip_value(p);
            }
        }
        if (sys_sb.len > 0 || enable_thinking) {
            if (S->id_sys >= 0 && n < max_ids - 32) out_ids[n++] = S->id_sys;
            if (enable_thinking) {
                n += ds41_tok_encode(meta,
                    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                    out_ids + n, max_ids - n - 32);
            }
            if (sys_sb.buf && sys_sb.len > 0) {
                n += ds41_tok_encode(meta, sys_sb.buf, out_ids + n, max_ids - n - 16);
            }
        }
        ds41_sb_free(&sys_sb);

        /* Pass 2: emit user / assistant turns in order */
        p = msgs + 1;
        while (*p) {
            p = ds41_json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                char role[32] = {0};
                ds41_json_get_str(p, "role", role, sizeof(role));
                if (strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0) {
                    ds41_sb_t csb; ds41_sb_init(&csb, 256);
                    const char *cv = ds41_json_find_top_val(p, "content");
                    ds41_json_extract_content(cv, &csb);
                    if (strcmp(role, "user") == 0) {
                        if (S->id_user >= 0 && n < max_ids - 8) out_ids[n++] = S->id_user;
                        if (csb.buf && csb.len > 0)
                            n += ds41_tok_encode(meta, csb.buf, out_ids + n, max_ids - n - 8);
                    } else {
                        if (S->id_asst >= 0 && n < max_ids - 8) out_ids[n++] = S->id_asst;
                        if (S->id_thk_of >= 0 && n < max_ids - 8) out_ids[n++] = S->id_thk_of;
                        int matched_memo = -1;
                        if (csb.buf && csb.len > 0) {
                            for (int mi = S->memo_cnt - 1; mi >= 0; mi--) {
                                if (S->memo_text[mi] && S->memo_n[mi] > 0 &&
                                    S->memo_tlen[mi] == csb.len &&
                                    memcmp(S->memo_text[mi], csb.buf, csb.len) == 0) {
                                    matched_memo = mi;
                                    break;
                                }
                            }
                        }
                        if (matched_memo >= 0 && n + S->memo_n[matched_memo] < max_ids - 8) {
                            memcpy(out_ids + n, S->memo_ids[matched_memo], (size_t)S->memo_n[matched_memo] * sizeof(int32_t));
                            n += S->memo_n[matched_memo];
                        } else if (csb.buf && csb.len > 0) {
                            n += ds41_tok_encode(meta, csb.buf, out_ids + n, max_ids - n - 8);
                        }
                        if (n < max_ids - 4) out_ids[n++] = (int32_t)meta->eos_id;
                    }
                    ds41_sb_free(&csb);
                }
                p = ds41_json_skip_value(p);
            } else {
                p = ds41_json_skip_value(p);
            }
        }
    }

    if (S->id_asst >= 0 && n < max_ids - 4) out_ids[n++] = S->id_asst;
    if (enable_thinking) {
        if (S->id_thk_on >= 0 && n < max_ids - 2) out_ids[n++] = S->id_thk_on;
        else n += ds41_tok_encode(meta, "<think>", out_ids + n, max_ids - n - 2);
    } else {
        if (S->id_thk_of >= 0 && n < max_ids - 2) out_ids[n++] = S->id_thk_of;
        else n += ds41_tok_encode(meta, "</think>", out_ids + n, max_ids - n - 2);
    }
    return n;
}

/* ---------------- Built-in Web Chat UI (GET /) ---------------- */

static const char DS41_WEB_UI_HTML[] =
"<!DOCTYPE html>\n"
"<html lang=\"en\">\n"
"<head>\n"
"<meta charset=\"utf-8\">\n"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
"<title>VENTUNO Q · DeepSeek-V4.1-Flash</title>\n"
"<style>\n"
":root{--bg:#0b0f14;--panel:#131a23;--border:#233041;--text:#e6edf3;--muted:#8b9bb0;--acc:#38bdf8;--ok:#34d399;--warn:#fbbf24;--err:#f87171}\n"
"*{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column}\n"
"header{background:var(--panel);border-bottom:1px solid var(--border);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}\n"
".brand{display:flex;align-items:center;gap:10px}.brand h1{font-size:15px;margin:0;letter-spacing:.2px}\n"
".badge{font-size:11px;padding:2px 8px;border-radius:999px;background:#102a3c;color:var(--acc);border:1px solid #1d4e6e}\n"
".controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px}\n"
"select,input,button{background:#0f1620;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:12px;outline:none}\n"
"select:focus,input:focus,textarea:focus{border-color:var(--acc)}\n"
"button{cursor:pointer;transition:.15s}button:hover{border-color:var(--acc)}\n"
"button.primary{background:#0284c7;border-color:#0284c7;color:#fff;font-weight:600}button.primary:hover{background:#0369a1}\n"
"button.danger{background:#7f1d1d;border-color:#991b1b;color:#fecaca}\n"
"#stats{background:#0e141c;border-bottom:1px solid var(--border);padding:6px 16px;font-size:12px;color:var(--muted);display:flex;flex-wrap:wrap;gap:14px}\n"
"#stats b{color:var(--text)}#chat{flex:1;overflow-y:auto;padding:18px 16px;display:flex;flex-direction:column;gap:14px;max-width:940px;width:100%;margin:0 auto}\n"
".msg{padding:12px 15px;border-radius:12px;line-height:1.6;white-space:pre-wrap;word-break:break-word;font-size:14px;border:1px solid var(--border)}\n"
".msg.user{background:#122436;border-color:#1f3b57;align-self:flex-end;max-width:82%}\n"
".msg.assistant{background:var(--panel);align-self:stretch}\n"
".role{font-size:11px;color:var(--muted);margin-bottom:5px;display:flex;justify-content:space-between}\n"
".think{background:#0e1520;border-left:3px solid #475569;padding:8px 10px;margin-bottom:10px;color:#94a3b8;font-size:12.5px;border-radius:0 6px 6px 0}\n"
"footer{background:var(--panel);border-top:1px solid var(--border);padding:12px 16px}\n"
".composer{max-width:940px;margin:0 auto;display:flex;gap:10px;align-items:flex-end}\n"
"textarea{flex:1;resize:none;min-height:44px;max-height:160px;background:#0f1620;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font-size:14px;font-family:inherit;line-height:1.45}\n"
"</style>\n"
"</head>\n"
"<body>\n"
"<header>\n"
"  <div class=\"brand\"><h1>VENTUNO Q · DeepSeek-V4.1-Flash (2-bit)</h1><span id=\"modeBadge\" class=\"badge\">loading...</span></div>\n"
"  <div class=\"controls\">\n"
"    <label>Mode <select id=\"modeSel\">\n"
"      <option value=\"fast\">Fast V14 (Recommended, 3.1+ tok/s)</option>\n"
"      <option value=\"standard\">Standard (k=6 lossless)</option>\n"
"      <option value=\"turbo-k3\">Turbo V14 (Fixed k=3, Peak Speed)</option>\n"
"    </select></label>\n"
"    <label><input type=\"checkbox\" id=\"thinkChk\"> Think</label>\n"
"    <label>Max <input type=\"number\" id=\"maxTok\" value=\"512\" min=\"16\" max=\"3072\" style=\"width:68px\"></label>\n"
"    <label>Temp <input type=\"number\" id=\"tempInp\" value=\"0.0\" step=\"0.1\" min=\"0\" max=\"2\" style=\"width:56px\"></label>\n"
"    <button id=\"resetBtn\">Reset Chat</button>\n"
"  </div>\n"
"</header>\n"
"<div id=\"stats\"><span>Status: <b id=\"stState\">Connecting</b></span><span>Speed: <b id=\"stTps\">-</b></span><span>Cache Hit: <b id=\"stHit\">-</b></span><span>SSD: <b id=\"stSsd\">-</b></span><span>RSS: <b id=\"stRss\">-</b></span><span>NPU: <b id=\"stNpu\">-</b></span></div>\n"
"<main id=\"chat\"></main>\n"
"<footer><div class=\"composer\">\n"
"  <textarea id=\"inp\" placeholder=\"Type a message (Enter to send, Shift+Enter for newline)...\"></textarea>\n"
"  <button id=\"sendBtn\" class=\"primary\">Send</button>\n"
"  <button id=\"stopBtn\" class=\"danger\" style=\"display:none\">Stop</button>\n"
"</div></footer>\n"
"<script>\n"
"const chat=document.getElementById('chat'),inp=document.getElementById('inp'),modeSel=document.getElementById('modeSel'),\n"
"  sendBtn=document.getElementById('sendBtn'),stopBtn=document.getElementById('stopBtn'),resetBtn=document.getElementById('resetBtn'),\n"
"  thinkChk=document.getElementById('thinkChk'),maxTok=document.getElementById('maxTok'),tempInp=document.getElementById('tempInp');\n"
"let history=[],abortCtrl=null;\n"
"async function refreshStatus(){\n"
"  try{\n"
"    const r=await fetch('/v1/status'),d=await r.json();\n"
"    document.getElementById('modeBadge').textContent=d.mode+(d.layer_dyn_k?(d.v14_interleave>0?' (V14-det)':' (det)'):(' (k='+d.decode_top_k+')'));\n"
"    if([...modeSel.options].some(o=>o.value===d.mode))modeSel.value=d.mode;\n"
"    document.getElementById('stState').textContent=d.busy?'Generating...':'Ready (Engram '+(d.engram?'ON':'OFF')+')';\n"
"    document.getElementById('stTps').textContent=d.last_tok_s>0?(d.last_tok_s.toFixed(2)+' tok/s'):'-';\n"
"    document.getElementById('stHit').textContent=d.last_hit_rate>0?(d.last_hit_rate.toFixed(1)+'%'):'-';\n"
"    document.getElementById('stSsd').textContent=d.last_ssd_gb_tok>0?(d.last_ssd_gb_tok.toFixed(2)+' GB/tok'):'-';\n"
"    document.getElementById('stRss').textContent=d.peak_rss_mb.toFixed(0)+' MiB';\n"
"    document.getElementById('stNpu').textContent=d.npu_layers+'/40L HMX';\n"
"  }catch(e){document.getElementById('stState').textContent='Offline';}\n"
"}\n"
"modeSel.onchange=async()=>{\n"
"  const r=await fetch('/v1/mode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:modeSel.value})});\n"
"  if(!r.ok)alert('Engine is currently generating; please stop generation before switching modes.');\n"
"  refreshStatus();\n"
"};\n"
"resetBtn.onclick=async()=>{\n"
"  if(abortCtrl){await fetch('/v1/stop',{method:'POST'});abortCtrl.abort();}\n"
"  await fetch('/v1/reset',{method:'POST'});history=[];chat.innerHTML='';refreshStatus();\n"
"};\n"
"stopBtn.onclick=async()=>{await fetch('/v1/stop',{method:'POST'});if(abortCtrl)abortCtrl.abort();};\n"
"function addMsg(role){\n"
"  const el=document.createElement('div');el.className='msg '+role;\n"
"  const hd=document.createElement('div');hd.className='role';hd.innerHTML='<span>'+(role==='user'?'User':'DeepSeek-V4.1-Flash')+'</span><span class=\"meta\"></span>';\n"
"  const th=document.createElement('div');th.className='think';th.style.display='none';\n"
"  const bd=document.createElement('div');\n"
"  el.append(hd,th,bd);chat.appendChild(el);chat.scrollTop=chat.scrollHeight;\n"
"  return {el,th,bd,meta:hd.querySelector('.meta')};\n"
"}\n"
"async function send(){\n"
"  const text=inp.value.trim();if(!text||abortCtrl)return;\n"
"  inp.value='';history.push({role:'user',content:text});\n"
"  const u=addMsg('user');u.bd.textContent=text;\n"
"  const a=addMsg('assistant');a.meta.textContent='prefill...';\n"
"  sendBtn.style.display='none';stopBtn.style.display='inline-block';\n"
"  abortCtrl=new AbortController();let acc='',thAcc='';\n"
"  try{\n"
"    const resp=await fetch('/v1/chat/completions',{\n"
"      method:'POST',headers:{'Content-Type':'application/json'},signal:abortCtrl.signal,\n"
"      body:JSON.stringify({model:'deepseek-v4.1-flash',mode:modeSel.value,messages:history,stream:true,\n"
"        max_tokens:parseInt(maxTok.value||'512',10),temperature:parseFloat(tempInp.value||'0'),enable_thinking:thinkChk.checked})\n"
"    });\n"
"    if(!resp.ok){const t=await resp.text();a.bd.textContent='Error '+resp.status+': '+t;history.pop();return;}\n"
"    const reader=resp.body.getReader(),dec=new TextDecoder();let buf='';\n"
"    while(true){\n"
"      const {value,done}=await reader.read();if(done)break;\n"
"      buf+=dec.decode(value,{stream:true});\n"
"      let idx;while((idx=buf.indexOf('\\n\\n'))>=0){\n"
"        const frame=buf.slice(0,idx).trim();buf=buf.slice(idx+2);\n"
"        if(!frame.startsWith('data:'))continue;\n"
"        const payload=frame.slice(5).trim();if(payload==='[DONE]')continue;\n"
"        const j=JSON.parse(payload),d=j.choices&&j.choices[0]&&j.choices[0].delta;\n"
"        if(d&&d.reasoning_content){thAcc+=d.reasoning_content;a.th.style.display='block';a.th.textContent=thAcc;}\n"
"        if(d&&d.content){acc+=d.content;a.bd.textContent=acc;}\n"
"        if(j.timings){const t=j.timings;a.meta.textContent=t.mode+' · '+t.tok_s.toFixed(2)+' tok/s · TTFT '+(t.ttft_ms/1000).toFixed(1)+'s · KV '+t.cached_tokens+'('+t.reuse_reason+') · hit '+t.hit_rate.toFixed(1)+'% · '+t.ssd_gb_tok.toFixed(2)+' GB/t';}\n"
"        chat.scrollTop=chat.scrollHeight;\n"
"      }\n"
"    }\n"
"    history.push({role:'assistant',content:acc});\n"
"  }catch(e){if(e.name!=='AbortError'){a.bd.textContent+='\\n[Error: '+e.message+']';}}\n"
"  finally{abortCtrl=null;sendBtn.style.display='inline-block';stopBtn.style.display='none';refreshStatus();}\n"
"}\n"
"sendBtn.onclick=send;\n"
"inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});\n"
"refreshStatus();setInterval(refreshStatus,5000);\n"
"</script>\n"
"</body></html>\n";

/* ---------------- POST /v1/chat/completions Handler ---------------- */

static void ds41_handle_chat_completions(int cfd, const char *body, size_t body_len) {
    (void)body_len;
    ds41_server_t *S = &g_ds41_srv;

    char req_model[96] = "deepseek-v4.1-flash";
    ds41_json_get_str(body, "model", req_model, sizeof(req_model));
    int stream = ds41_json_get_bool(body, "stream", 0);
    int max_tokens = ds41_json_get_int(body, "max_tokens", 512);
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > S->max_ctx - 32) max_tokens = S->max_ctx - 32;
    float temperature = ds41_json_get_float(body, "temperature", 0.0f);
    float top_p = ds41_json_get_float(body, "top_p", 0.95f);

    int enable_thinking = ds41_json_get_bool(body, "enable_thinking", 0);
    const char *ctk = ds41_json_find_top_val(body, "chat_template_kwargs");
    if (ctk && *ctk == '{') {
        enable_thinking = ds41_json_get_bool(ctk, "enable_thinking", enable_thinking);
    }

    /* Resolve mode: explicit "mode" field > model name suffix (-standard / -fast) > server active mode */
    ds41_mode_cfg_t req_mode;
    char mode_str[32] = {0};
    int has_req_mode = ds41_json_get_str(body, "mode", mode_str, sizeof(mode_str));
    if (has_req_mode && ds41_parse_mode_preset(mode_str, &req_mode) == 0) {
        /* use explicit per-request mode */
    } else if (strstr(req_model, "-standard") != NULL) {
        ds41_parse_mode_preset("standard", &req_mode);
    } else if (strstr(req_model, "-fast-cold4") != NULL || strstr(req_model, "-fast-3tps") != NULL) {
        ds41_parse_mode_preset("fast-cold4", &req_mode);
    } else if (strstr(req_model, "-fast-v11") != NULL) {
        ds41_parse_mode_preset("fast-v11", &req_mode);
    } else if (strstr(req_model, "-fast-k4") != NULL) {
        ds41_parse_mode_preset("fast-k4", &req_mode);
    } else if (strstr(req_model, "-turbo-k3") != NULL) {
        ds41_parse_mode_preset("turbo-k3", &req_mode);
    } else if (strstr(req_model, "-fast") != NULL) {
        ds41_parse_mode_preset("fast", &req_mode);
    } else {
        pthread_mutex_lock(&S->mu);
        req_mode = S->mode;
        pthread_mutex_unlock(&S->mu);
    }

    /* Acquire exclusive engine lock (single-stream edge SoC) */
    pthread_mutex_lock(&S->mu);
    if (S->busy) {
        pthread_mutex_unlock(&S->mu);
        ds41_send_json(cfd, 409, "{\"error\":{\"message\":\"Engine busy with another request\",\"type\":\"server_busy\"}}");
        return;
    }
    S->busy = 1;
    uint64_t req_id = ++S->req_counter;
    atomic_store(&S->abort_gen, 0);
    pthread_mutex_unlock(&S->mu);

    /* Pin inference thread to CPU 3 (2.36 GHz big A78C core, matching CLI speed!) & wake worker pools */
    double t_req0 = now_us();
    pin_cpu(3);
    ds41_engine_t *E = S->E;
    ds41_set_pools_idle(E, 0);
    E->io_fatal_error = 0;

    int32_t *hist = (int32_t *)calloc((size_t)S->max_ctx, sizeof(int32_t));
    int n_prompt = ds41_build_chat_prompt(S, body, enable_thinking, hist, S->max_ctx - 8);
    if (n_prompt <= 0) {
        free(hist);
        ds41_set_pools_idle(E, 1);
        pthread_mutex_lock(&S->mu);
        S->busy = 0;
        pthread_mutex_unlock(&S->mu);
        ds41_send_json(cfd, 400, "{\"error\":{\"message\":\"Empty prompt or invalid messages\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    if (n_prompt + max_tokens >= S->max_ctx - 4) {
        max_tokens = S->max_ctx - 4 - n_prompt;
        if (max_tokens < 1) max_tokens = 1;
    }

    char cmpl_id[48];
    long created_ts = (long)time(NULL);
    snprintf(cmpl_id, sizeof(cmpl_id), "chatcmpl-ds41-%llu", (unsigned long long)req_id);

    int sse_ok = 1;
    if (stream) {
        if (ds41_send_sse_headers(cfd) != 0) sse_ok = 0;
    }

    /* Check mode-aware exact KV prefix reuse (Fast->Standard invalidates so Standard always gets strict k=6 KV!)
     * V13: When prefix matches and delta > req_incr_max, run Suffix Macro-Prefill (start_pos = cached_tokens)
     * instead of resetting KV and recomputing the entire prefix! Optional "prefill_path": "auto"|"incr"|"suffix_macro"|"full_macro". */
    int cached_tokens = 0;
    int reuse_prefix = 0;
    int use_suffix_macro = 0;
    const char *reuse_reason = "empty_kv";
    const int req_is_strict_k6 = (req_mode.decode_top_k == 6 && req_mode.decode_dyn_k == 0.0f &&
                                  req_mode.layer_dyn_k[0] == '\0' && req_mode.cold4_relax == 0.0f);
    const int req_incr_max = ds41_json_get_int(body, "incr_prefill_max", S->incr_prefill_max);
    const int req_slm      = ds41_json_get_int(body, "suffix_lrfu_mode", E->suffix_lrfu_mode);
    const int saved_slm    = E->suffix_lrfu_mode;
    E->suffix_lrfu_mode    = (req_slm >= 0 && req_slm <= 2) ? req_slm : saved_slm;
    char pf_path[24] = "auto";
    ds41_json_get_str(body, "prefill_path", pf_path, sizeof(pf_path));
    if (S->live_n <= 0) {
        reuse_reason = "empty_kv";
    } else if (req_is_strict_k6 && !S->live_strict_k6) {
        reuse_reason = "mode_mismatch";
    } else if (n_prompt <= S->live_n) {
        reuse_reason = "prompt_shorter";
    } else if (memcmp(hist, S->live_ids, (size_t)S->live_n * sizeof(int32_t)) != 0) {
        reuse_reason = "prefix_diverged";
    } else if (strcmp(pf_path, "full_macro") == 0) {
        reuse_reason = "forced_full_macro";
    } else {
        int delta = n_prompt - S->live_n;
        cached_tokens = S->live_n;
        reuse_prefix = 1;
        if (strcmp(pf_path, "suffix_macro") == 0 && S->prefill_macro > 0) {
            use_suffix_macro = 1;
            reuse_reason = "exact_prefix_suffix_macro";
        } else if (strcmp(pf_path, "incr") == 0) {
            use_suffix_macro = 0;
            reuse_reason = "exact_prefix_incr";
        } else if (delta > req_incr_max && S->prefill_macro > 0) {
            use_suffix_macro = 1;
            reuse_reason = "exact_prefix_suffix_macro";
        } else if (delta > req_incr_max) {
            cached_tokens = 0;
            reuse_prefix = 0;
            reuse_reason = "delta_too_large";
        } else {
            reuse_reason = "exact_prefix_incr";
        }
    }

    /* Always prefill with full k=6! */
    E->in_decode_phase  = 0;
    E->top_k            = 6;
    E->decode_dyn_k     = 0.0f;
    E->has_layer_dyn_k  = 0;
    E->cold4_relax      = 0.0f;
    E->cold4_layer_mask = 0ULL;
    E->cache.policy     = req_mode.cache_policy;
    E->pipe_hmx_mqa     = req_mode.pipe_hmx_mqa;
    E->lookahead        = req_mode.lookahead;
    E->want_full_logits = 0;

    double t_pf0 = now_us();
    int32_t next_tok = 0;
    const q4_top_ent_t *last_top = (const q4_top_ent_t *)(E->npu.io_buf + Q4_NPU_IO_Y_OFF);
    int last_top_stride_idx = 0;

    if (reuse_prefix && use_suffix_macro) {
        ds41_prefill_macro_ex(E, hist, n_prompt, cached_tokens, S->prefill_macro, &next_tok);
        next_tok = ds41_sample_top48(last_top, temperature, top_p, NULL, 0);
    } else if (reuse_prefix) {
        for (int p = cached_tokens; p < n_prompt; ) {
            int B = n_prompt - p;
            if (B > S->prefill_batch) B = S->prefill_batch;
            int is_last = (p + B == n_prompt);
            int32_t top1_b[4] = {0, 0, 0, 0};
            ds41_forward_batch(E, hist, p, B, 0, is_last, top1_b);
            if (is_last) {
                last_top_stride_idx = B - 1;
                next_tok = ds41_sample_top48(last_top + (size_t)last_top_stride_idx * Q4_LM_TOPK,
                                             temperature, top_p, NULL, 0);
            }
            p += B;
        }
    } else {
        ds41_kv_reset(&E->kv);
        S->live_n = 0;
        if (S->prefill_macro > 0 && n_prompt >= 8) {
            ds41_prefill_macro(E, hist, n_prompt, S->prefill_macro, &next_tok);
            next_tok = ds41_sample_top48(last_top, temperature, top_p, NULL, 0);
        } else {
            int ced_end = n_prompt - DS41_SWA_WIN;
            if (ced_end < 0) ced_end = 0;
            for (int p = 0; p < n_prompt; ) {
                int prune_dec = (p < ced_end);
                int seg_end   = prune_dec ? ced_end : n_prompt;
                int B = seg_end - p;
                if (B > S->prefill_batch) B = S->prefill_batch;
                int is_last = (p + B == n_prompt);
                int32_t top1_b[4] = {0, 0, 0, 0};
                ds41_forward_batch(E, hist, p, B, prune_dec, is_last, top1_b);
                if (is_last) {
                    next_tok = ds41_sample_top48(last_top + (size_t)(B - 1) * Q4_LM_TOPK,
                                                 temperature, top_p, NULL, 0);
                }
                p += B;
            }
        }
    }
    double prefill_ms = (now_us() - t_pf0) / 1000.0;
    double ttft_ms = (now_us() - t_req0) / 1000.0;

    if (E->io_fatal_error) {
        S->live_n = 0;
        S->live_strict_k6 = 0;
        if (!stream) ds41_send_json(cfd, 500, "{\"error\":{\"message\":\"Fatal SSD short read during prefill\",\"type\":\"io_error\"}}");
        free(hist);
        ds41_set_pools_idle(E, 1);
        pthread_mutex_lock(&S->mu);
        S->busy = 0;
        pthread_mutex_unlock(&S->mu);
        return;
    }

    /* Transition strictly from prefill (k=6) -> decode mode (standard / fast / fast-cold4 / fast-v11 / fast-k4 / turbo-k3)
     * V14-D Suffix LRFU Continuity:
     *   mode 0 (keep): V13 behavior (leave LRFU untouched on suffix macro reuse)
     *   mode 1 (rebuild): rebuild LRFU from current cache slot hits after suffix macro
     *   mode 2 (replay): already causally replayed token-by-token inside ds41_prefill_macro_ex! */
    if (E->cache.policy == 1) {
        if (!reuse_prefix || !E->cache.lrfu_ready) {
            exp_cache_lrfu_init_from_prefill(&E->cache);
        } else if (use_suffix_macro && E->suffix_lrfu_mode == 1) {
            exp_cache_lrfu_init_from_prefill(&E->cache);
        }
    }
    const int used_slm = E->suffix_lrfu_mode;
    E->suffix_lrfu_mode = saved_slm;
    E->in_decode_phase  = 1;
    E->top_k            = req_mode.decode_top_k;
    E->decode_dyn_k     = req_mode.decode_dyn_k;
    E->a55_min_k        = req_mode.a55_min_k;
    E->a55_smart        = req_mode.a55_smart;
    E->a55_part_gu      = req_mode.a55_part_gu;
    E->a55_part_gu_mode = req_mode.a55_part_gu_mode;
    E->v14_ob_mhc       = req_mode.v14_ob_mhc;
    E->v14_early_io     = req_mode.v14_early_io;
    E->v14_ffn_mhc      = req_mode.v14_ffn_mhc;
    E->v14_eng_overlap  = req_mode.v14_eng_overlap;
    E->v14_interleave   = req_mode.v14_interleave;
    E->dyn_k_min        = (req_mode.dyn_k_min >= 3) ? 3 : 2;
    E->cold4_relax      = req_mode.cold4_relax;
    E->cold4_layer_mask = req_mode.cold4_layers[0] ? parse_layer_mask_spec(req_mode.cold4_layers) : 0ULL;
    if (req_mode.layer_dyn_k[0]) {
        parse_layer_dyn_k_spec(req_mode.layer_dyn_k, E->layer_dyn_k, &E->has_layer_dyn_k);
    } else {
        E->has_layer_dyn_k = 0;
    }
    E->cold4_dropped_cold = 0;
    E->cold4_kept_hot     = 0;
    memset(E->dyn_k_hist, 0, sizeof(E->dyn_k_hist));
    E->cache.total_lookups = E->cache.total_hits = E->cache.total_ssd_bytes = 0;
    E->io_short_reads = 0;

    /* Decode loop with UTF-8 safe buffering & <think>...</think> separation */
    ds41_sb_t content_sb, think_sb;
    ds41_sb_init(&content_sb, 1024);
    ds41_sb_init(&think_sb, 512);
    uint8_t utf_buf[64];
    size_t  utf_len = 0;
    int     in_think = enable_thinking ? 1 : 0;

    int32_t recent[64];
    int     n_recent = 0;
    int     generated = 0;
    int     cur_pos = n_prompt;
    int     hit_eos = 0;
    int     hit_length = 0;
    double  hit32 = -1.0, ssd32 = -1.0, ms32 = -1.0;
    double  hit64 = -1.0, ssd64 = -1.0, ms64 = -1.0;

    double t_dec0 = now_us();

    #define DS41_FLUSH_UTF(is_thk, force_all) do { \
        if (utf_len > 0) { \
            size_t emit_n = (force_all) ? utf_len : ds41_utf8_complete_prefix(utf_buf, utf_len); \
            if (emit_n > 0) { \
                if (is_thk) ds41_sb_append(&think_sb, (const char *)utf_buf, emit_n); \
                else        ds41_sb_append(&content_sb, (const char *)utf_buf, emit_n); \
                if (stream && sse_ok) { \
                    if (ds41_sse_send_delta(cfd, cmpl_id, created_ts, req_model, \
                                            (is_thk) ? "reasoning_content" : "content", \
                                            utf_buf, emit_n) != 0) { \
                        sse_ok = 0; \
                        atomic_store(&S->abort_gen, 1); \
                    } \
                } \
                if (emit_n < utf_len) memmove(utf_buf, utf_buf + emit_n, utf_len - emit_n); \
                utf_len -= emit_n; \
            } \
        } \
    } while (0)

    while (generated < max_tokens && cur_pos < S->max_ctx - 2 && !atomic_load(&S->abort_gen) && !E->io_fatal_error) {
        int32_t tok = next_tok;
        if (tok == (int32_t)E->meta.eos_id) {
            hit_eos = 1;
            break;
        }
        hist[cur_pos] = tok;
        generated++;
        if (n_recent < 64) recent[n_recent++] = tok;
        else { memmove(recent, recent + 1, 63 * sizeof(int32_t)); recent[63] = tok; }

        if (tok == S->id_thk_on) {
            DS41_FLUSH_UTF(in_think, 1);
            in_think = 1;
        } else if (tok == S->id_thk_of) {
            DS41_FLUSH_UTF(in_think, 1);
            in_think = 0;
        } else if (tok >= 0 && (uint32_t)tok < E->meta.vocab_size) {
            const uint8_t *tb = E->meta.tok_bytes[tok];
            size_t tl = E->meta.tok_blen[tok];
            if (tl > 0) {
                if (utf_len + tl > sizeof(utf_buf)) DS41_FLUSH_UTF(in_think, 1);
                if (tl <= sizeof(utf_buf)) {
                    memcpy(utf_buf + utf_len, tb, tl);
                    utf_len += tl;
                    DS41_FLUSH_UTF(in_think, 0);
                } else {
                    if (in_think) ds41_sb_append(&think_sb, (const char *)tb, tl);
                    else          ds41_sb_append(&content_sb, (const char *)tb, tl);
                    if (stream && sse_ok) {
                        if (ds41_sse_send_delta(cfd, cmpl_id, created_ts, req_model,
                                                in_think ? "reasoning_content" : "content", tb, tl) != 0) {
                            sse_ok = 0;
                            atomic_store(&S->abort_gen, 1);
                        }
                    }
                }
            }
        }

        if (generated >= max_tokens || atomic_load(&S->abort_gen) || cur_pos + 1 >= S->max_ctx - 2) {
            if (generated >= max_tokens && !hit_eos) hit_length = 1;
            /* Advance KV only if we want prefix reuse on next turn? No: live_n = cur_pos (un-forwarded tok omitted) */
            break;
        }

        ds41_forward_token(E, hist, cur_pos, 0, 1);
        if (E->io_fatal_error) break;
        cur_pos++;
        int steps_now = cur_pos - n_prompt;
        if (steps_now == 32) {
            hit32 = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
            ssd32 = (double)E->cache.total_ssd_bytes / 1e9;
            ms32  = (now_us() - t_dec0) / 1000.0;
        } else if (steps_now == 64) {
            hit64 = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
            ssd64 = (double)E->cache.total_ssd_bytes / 1e9;
            ms64  = (now_us() - t_dec0) / 1000.0;
        }
        next_tok = ds41_sample_top48(last_top, temperature, top_p, recent, n_recent);
    }
    DS41_FLUSH_UTF(in_think, 1);
    #undef DS41_FLUSH_UTF

    double decode_ms = (now_us() - t_dec0) / 1000.0;
    int n_dec_steps = (cur_pos > n_prompt) ? (cur_pos - n_prompt) : 0;
    double tok_s = (n_dec_steps > 0 && decode_ms > 1e-3) ? (1000.0 * n_dec_steps / decode_ms) : 0.0;
    double hit_pct = E->cache.total_lookups ? (100.0 * E->cache.total_hits / E->cache.total_lookups) : 0.0;
    double ssd_gb_tok = (n_dec_steps > 0) ? ((double)E->cache.total_ssd_bytes / 1e9 / n_dec_steps) : 0.0;
    double avg_k = (double)req_mode.decode_top_k;
    if (req_mode.decode_dyn_k > 0.0f || req_mode.layer_dyn_k[0] != '\0' || req_mode.cold4_relax > 0.0f) {
        uint64_t dk[4] = {0, 0, 0, 0};
        for (int l = 0; l < DS41_N_LAYERS; l++) for (int j = 0; j < 4; j++) dk[j] += E->dyn_k_hist[l][j];
        uint64_t dtot = dk[0] + dk[1] + dk[2] + dk[3];
        if (dtot > 0) avg_k = (2.0 * dk[0] + 3.0 * dk[1] + 4.0 * dk[2] + 6.0 * dk[3]) / (double)dtot;
    }

    /* Record exact forwarded token prefix [0 .. cur_pos - 1] + routing strictness for future KV reuse */
    if (!atomic_load(&S->abort_gen) && !E->io_fatal_error && cur_pos > 0 && cur_pos <= S->max_ctx) {
        memcpy(S->live_ids, hist, (size_t)cur_pos * sizeof(int32_t));
        S->live_n = cur_pos;
        /* Only strict k=6 if both reused prefix (if any) and all new decode tokens used k=6 */
        S->live_strict_k6 = (reuse_prefix ? S->live_strict_k6 : 1) && (n_dec_steps == 0 || req_is_strict_k6);
        snprintf(S->live_mode, sizeof(S->live_mode), "%s", req_mode.name);
        if (think_sb.len == 0 && content_sb.buf && content_sb.len > 0 && generated > 0) {
            if (S->memo_cnt >= 16) {
                free(S->memo_text[0]); free(S->memo_ids[0]);
                for (int mi = 1; mi < 16; mi++) {
                    S->memo_text[mi - 1] = S->memo_text[mi];
                    S->memo_tlen[mi - 1] = S->memo_tlen[mi];
                    S->memo_ids[mi - 1]  = S->memo_ids[mi];
                    S->memo_n[mi - 1]    = S->memo_n[mi];
                }
                S->memo_cnt = 15;
            }
            int slot = S->memo_cnt;
            S->memo_text[slot] = (char *)malloc(content_sb.len + 1u);
            S->memo_ids[slot]  = (int32_t *)malloc((size_t)generated * sizeof(int32_t));
            if (S->memo_text[slot] && S->memo_ids[slot]) {
                memcpy(S->memo_text[slot], content_sb.buf, content_sb.len + 1u);
                S->memo_tlen[slot] = content_sb.len;
                memcpy(S->memo_ids[slot], hist + n_prompt, (size_t)generated * sizeof(int32_t));
                S->memo_n[slot] = generated;
                S->memo_cnt++;
            } else {
                free(S->memo_text[slot]); free(S->memo_ids[slot]);
                S->memo_text[slot] = NULL; S->memo_ids[slot] = NULL;
            }
        }
    } else {
        S->live_n = 0;
        S->live_strict_k6 = 0;
        S->live_mode[0] = '\0';
    }

    const char *finish_reason = E->io_fatal_error ? "io_error" : (hit_length ? "length" : "stop");
    char usage_js[192];
    snprintf(usage_js, sizeof(usage_js),
        "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
        n_prompt, generated, n_prompt + generated, cached_tokens);
    char timings_js[512];
    snprintf(timings_js, sizeof(timings_js),
        "{\"mode\":\"%s\",\"avg_k\":%.2f,\"tok_s\":%.2f,\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,"
        "\"decode_ms\":%.1f,\"hit_rate\":%.1f,\"ssd_gb_tok\":%.3f,\"cached_tokens\":%d,\"reuse_reason\":\"%s\","
        "\"suffix_lrfu_mode\":%d,\"hit32\":%.1f,\"ssd32_gb\":%.3f,\"ms32\":%.1f,"
        "\"hit64\":%.1f,\"ssd64_gb\":%.3f,\"ms64\":%.1f,\"startup_tier\":\"%s\"}",
        req_mode.name, avg_k, tok_s, ttft_ms, prefill_ms, decode_ms, hit_pct, ssd_gb_tok,
        cached_tokens, reuse_reason, used_slm, hit32, ssd32, ms32, hit64, ssd64, ms64,
        E->startup_tier_slow ? "SLOW" : "FAST");

    ds41_sb_t resp_out;
    memset(&resp_out, 0, sizeof(resp_out));
    if (!stream) {
        ds41_sb_init(&resp_out, content_sb.len + think_sb.len + 1024);
        char head[256];
        int hl = snprintf(head, sizeof(head),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
            cmpl_id, created_ts);
        ds41_sb_append(&resp_out, head, (size_t)hl);
        ds41_sb_append_json_str(&resp_out, (const uint8_t *)req_model, strlen(req_model));
        ds41_sb_appends(&resp_out, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        ds41_sb_append_json_str(&resp_out, (const uint8_t *)(content_sb.buf ? content_sb.buf : ""), content_sb.len);
        if (think_sb.len > 0) {
            ds41_sb_appends(&resp_out, ",\"reasoning_content\":");
            ds41_sb_append_json_str(&resp_out, (const uint8_t *)think_sb.buf, think_sb.len);
        }
        ds41_sb_appends(&resp_out, "},\"finish_reason\":");
        ds41_sb_append_json_str(&resp_out, (const uint8_t *)finish_reason, strlen(finish_reason));
        ds41_sb_appends(&resp_out, "}],\"usage\":");
        ds41_sb_appends(&resp_out, usage_js);
        ds41_sb_appends(&resp_out, ",\"timings\":");
        ds41_sb_appends(&resp_out, timings_js);
        ds41_sb_appends(&resp_out, "}");
    }

    printf("[DS41-SRV] req#%llu mode=%s tier=%s slm=%d prompt=%d(cached=%d,%s) gen=%d | TTFT=%.1fms PF=%.1fms | Dec=%.2f tok/s | hit=%.1f%% | SSD=%.2f GB/t | avg_k=%.2f",
           (unsigned long long)req_id, req_mode.name, E->startup_tier_slow ? "SLOW" : "FAST", used_slm,
           n_prompt, cached_tokens, reuse_reason, generated,
           ttft_ms, prefill_ms, tok_s, hit_pct, ssd_gb_tok, avg_k);
    if (hit32 >= 0.0) printf(" | s32(hit=%.1f%%,ssd=%.2fGB,%.1fs)", hit32, ssd32, ms32 / 1000.0);
    if (hit64 >= 0.0) printf(" | s64(hit=%.1f%%,ssd=%.2fGB,%.1fs)", hit64, ssd64, ms64 / 1000.0);
    printf("\n");
    fflush(stdout);

    ds41_sb_free(&content_sb);
    ds41_sb_free(&think_sb);
    free(hist);
    ds41_set_pools_idle(E, 1);

    pthread_mutex_lock(&S->mu);
    S->last_tok_s         = tok_s;
    S->last_prefill_ms    = prefill_ms;
    S->last_ttft_ms       = ttft_ms;
    S->last_decode_ms     = decode_ms;
    S->last_hit_rate      = hit_pct;
    S->last_ssd_gb_tok    = ssd_gb_tok;
    S->last_avg_k         = avg_k;
    S->last_cached_tokens = cached_tokens;
    snprintf(S->last_reuse_reason, sizeof(S->last_reuse_reason), "%s", reuse_reason);
    snprintf(S->last_mode, sizeof(S->last_mode), "%s", req_mode.name);
    S->busy = 0;
    pthread_mutex_unlock(&S->mu);

    if (stream) {
        if (sse_ok) ds41_sse_send_finish(cfd, cmpl_id, created_ts, req_model, finish_reason, usage_js, timings_js);
    } else if (resp_out.buf) {
        ds41_send_json(cfd, 200, resp_out.buf);
    }
    ds41_sb_free(&resp_out);
}

/* ---------------- HTTP Connection Router ---------------- */

static void *ds41_client_thread(void *arg) {
    int cfd = (int)(intptr_t)arg;
    char *body = NULL;
    size_t body_len = 0;
    char *req = ds41_read_http_req(cfd, &body, &body_len);
    if (!req) { close(cfd); return NULL; }

    ds41_server_t *S = &g_ds41_srv;

    if (strncmp(req, "OPTIONS ", 8) == 0) {
        ds41_send_resp(cfd, 204, "No Content", "text/plain", "", 0);
    } else if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0) {
        ds41_send_resp(cfd, 200, "OK", "text/html; charset=utf-8",
                       DS41_WEB_UI_HTML, sizeof(DS41_WEB_UI_HTML) - 1);
    } else if (strncmp(req, "GET /v1/models", 14) == 0) {
        pthread_mutex_lock(&S->mu);
        char cur_mode[24];
        memcpy(cur_mode, S->mode.name, sizeof(cur_mode));
        cur_mode[sizeof(cur_mode) - 1] = '\0';
        pthread_mutex_unlock(&S->mu);
        char js[1024];
        snprintf(js, sizeof(js),
            "{\"object\":\"list\",\"data\":["
            "{\"id\":\"deepseek-v4.1-flash\",\"object\":\"model\",\"owned_by\":\"ventuno-q\",\"active_mode\":\"%s\"},"
            "{\"id\":\"deepseek-v4.1-flash-fast\",\"object\":\"model\",\"owned_by\":\"ventuno-q\",\"mode\":\"fast\"},"
            "{\"id\":\"deepseek-v4.1-flash-standard\",\"object\":\"model\",\"owned_by\":\"ventuno-q\",\"mode\":\"standard\"},"
            "{\"id\":\"deepseek-v4.1-flash-turbo-k3\",\"object\":\"model\",\"owned_by\":\"ventuno-q\",\"mode\":\"turbo-k3\"}"
            "]}", cur_mode);
        ds41_send_json(cfd, 200, js);
    } else if (strncmp(req, "GET /v1/status", 14) == 0 || strncmp(req, "GET /health", 11) == 0) {
        pthread_mutex_lock(&S->mu);
        int busy = S->busy;
        ds41_mode_cfg_t md = S->mode;
        int pos = S->live_n;
        int lcached = S->last_cached_tokens;
        int lstrict = S->live_strict_k6;
        int incr_max = S->incr_prefill_max;
        char lrr[64];
        snprintf(lrr, sizeof(lrr), "%.31s", S->last_reuse_reason[0] ? S->last_reuse_reason : "none");
        double lts = S->last_tok_s, lpf = S->last_prefill_ms, lttft = S->last_ttft_ms;
        double lhit = S->last_hit_rate, lssd = S->last_ssd_gb_tok;
        pthread_mutex_unlock(&S->mu);
        int npu_l = 0;
        for (int l = 0; l < DS41_N_LAYERS; l++) if (S->E->W.L[l].on_npu) npu_l++;
        int routing_det = (md.cold4_relax <= 0.0f);
        int full_repro  = (routing_det && S->E->deterministic_merge && S->prefill_macro == 0);
        char js[6144];
        snprintf(js, sizeof(js),
            "{\"status\":\"ok\",\"loaded\":true,\"busy\":%s,\"model\":\"deepseek-v4.1-flash\","
            "\"mode\":\"%s\",\"deterministic\":%s,\"routing_deterministic\":%s,\"full_output_reproducible\":%s,"
            "\"tokenizer\":\"%s\",\"top_k\":6,\"decode_top_k\":%d,\"decode_dyn_k\":%.2f,"
            "\"dyn_k_min\":%d,\"layer_dyn_k\":\"%s\",\"cold4_relax\":%.2f,"
            "\"cache_policy\":\"%s\",\"pipe_hmx_mqa\":%s,\"a55_min_k\":%d,\"a55_smart\":%d,"
            "\"a55_part_gu\":%d,\"a55_part_gu_mode\":%d,\"v14_ob_mhc\":%d,\"v14_early_io\":%d,\"v14_ffn_mhc\":%d,\"v14_eng_overlap\":%d,\"v14_interleave\":%d,\"suffix_macro_prefill\":%s,\"suffix_lrfu_mode\":%d,"
            "\"startup_tier\":\"%s\",\"startup_head_dsp_med\":%.2f,\"skel_build_id\":\"0x%08x\","
            "\"engram\":%s,\"hmx_fp16\":%s,\"npu_layers\":%d,\"slots_per_layer\":%d,"
            "\"max_ctx\":%d,\"pos\":%d,\"live_strict_k6\":%s,\"incr_prefill_max\":%d,"
            "\"last_tok_s\":%.2f,\"last_prefill_ms\":%.1f,\"last_ttft_ms\":%.1f,"
            "\"last_cached_tokens\":%d,\"last_reuse_reason\":\"%s\","
            "\"last_hit_rate\":%.1f,\"last_ssd_gb_tok\":%.3f,\"peak_rss_mb\":%.1f,"
            "\"bind\":\"%s\",\"port\":%d}",
            busy ? "true" : "false", md.name,
            routing_det ? "true" : "false", routing_det ? "true" : "false", full_repro ? "true" : "false",
            S->E->meta.use_legacy_greedy ? "legacy_greedy" : "gguf_bpe",
            md.decode_top_k, md.decode_dyn_k, md.dyn_k_min, md.layer_dyn_k, md.cold4_relax,
            md.cache_policy ? "lrfu" : "alru", md.pipe_hmx_mqa ? "true" : "false", md.a55_min_k, md.a55_smart,
            md.a55_part_gu, md.a55_part_gu_mode, md.v14_ob_mhc, md.v14_early_io, md.v14_ffn_mhc, md.v14_eng_overlap, md.v14_interleave,
            (S->prefill_macro > 0) ? "true" : "false", S->E->suffix_lrfu_mode,
            S->E->startup_tier_slow ? "SLOW" : "FAST", S->E->startup_head_dsp_med, S->E->skel_build_id,
            S->E->use_engram ? "true" : "false", S->E->npu.hmx_fp16 ? "true" : "false",
            npu_l, S->E->cache.slots_per_layer, S->max_ctx, pos,
            lstrict ? "true" : "false", incr_max,
            lts, lpf, lttft, lcached, lrr, lhit, lssd, ds41_peak_rss_mb(), S->bind_addr, S->port);
        ds41_send_json(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/stop", 13) == 0) {
        atomic_store(&S->abort_gen, 1);
        ds41_send_json(cfd, 200, "{\"stopped\":true}");
    } else if (strncmp(req, "POST /v1/reset", 14) == 0) {
        atomic_store(&S->abort_gen, 1);
        pthread_mutex_lock(&S->mu);
        if (!S->busy) {
            ds41_kv_reset(&S->E->kv);
            S->live_n = 0;
            S->live_strict_k6 = 0;
            S->live_mode[0] = '\0';
            for (int mi = 0; mi < S->memo_cnt; mi++) {
                free(S->memo_text[mi]); S->memo_text[mi] = NULL;
                free(S->memo_ids[mi]);  S->memo_ids[mi]  = NULL;
                S->memo_tlen[mi] = 0; S->memo_n[mi] = 0;
            }
            S->memo_cnt = 0;
        }
        pthread_mutex_unlock(&S->mu);
        ds41_send_json(cfd, 200, "{\"reset\":true}");
    } else if (strncmp(req, "POST /v1/mode", 13) == 0) {
        char mname[32] = {0};
        ds41_mode_cfg_t nm;
        if (!ds41_json_get_str(body, "mode", mname, sizeof(mname)) ||
            ds41_parse_mode_preset(mname, &nm) != 0) {
            ds41_send_json(cfd, 400, "{\"error\":\"Invalid mode; expected fast, standard, or turbo-k3\"}");
        } else {
            pthread_mutex_lock(&S->mu);
            if (S->busy) {
                pthread_mutex_unlock(&S->mu);
                ds41_send_json(cfd, 409, "{\"error\":\"Engine busy; stop generation before switching mode\"}");
            } else {
                S->mode = nm;
                pthread_mutex_unlock(&S->mu);
                printf("[DS41-SRV] Switched active mode -> %s (dec_k=%d, dyn_k=%.2f, a55_smart=%d, cold4=%.2f, cache=%s, pipe_hmx=%d, a55_min_k=%d)\n",
                       nm.name, nm.decode_top_k, nm.decode_dyn_k, nm.a55_smart, nm.cold4_relax,
                       nm.cache_policy ? "lrfu" : "alru", nm.pipe_hmx_mqa, nm.a55_min_k);
                fflush(stdout);
                int rdet = (nm.cold4_relax <= 0.0f);
                int frep = (rdet && S->E->deterministic_merge && S->prefill_macro == 0);
                char js[512];
                snprintf(js, sizeof(js),
                    "{\"mode\":\"%s\",\"deterministic\":%s,\"routing_deterministic\":%s,\"full_output_reproducible\":%s,"
                    "\"decode_top_k\":%d,\"decode_dyn_k\":%.2f,"
                    "\"a55_smart\":%d,\"a55_part_gu\":%d,\"a55_part_gu_mode\":%d,\"cold4_relax\":%.2f,\"cache_policy\":\"%s\",\"a55_min_k\":%d}",
                    nm.name, rdet ? "true" : "false", rdet ? "true" : "false", frep ? "true" : "false",
                    nm.decode_top_k, nm.decode_dyn_k, nm.a55_smart, nm.a55_part_gu, nm.a55_part_gu_mode,
                    nm.cold4_relax, nm.cache_policy ? "lrfu" : "alru", nm.a55_min_k);
                ds41_send_json(cfd, 200, js);
            }
        }
    } else if (strncmp(req, "POST /v1/chat/completions", 25) == 0) {
        ds41_handle_chat_completions(cfd, body, body_len);
    } else {
        ds41_send_json(cfd, 404, "{\"error\":\"not_found\"}");
    }

    free(req);
    close(cfd);
    return NULL;
}

static int ds41_run_http_server(ds41_engine_t *E, int port, const char *bind_addr,
                                int max_ctx, int prefill_macro, int prefill_batch,
                                int incr_prefill_max, const ds41_mode_cfg_t *init_mode) {
    signal(SIGPIPE, SIG_IGN);
    srand((unsigned)time(NULL));
    memset(&g_ds41_srv, 0, sizeof(g_ds41_srv));
    g_ds41_srv.E             = E;
    g_ds41_srv.port          = port;
    g_ds41_srv.prefill_macro = prefill_macro;
    g_ds41_srv.prefill_batch = prefill_batch;
    g_ds41_srv.max_ctx          = max_ctx;
    g_ds41_srv.incr_prefill_max = (incr_prefill_max >= 0) ? incr_prefill_max : 16;
    g_ds41_srv.mode             = *init_mode;
    g_ds41_srv.sfd           = -1;
    snprintf(g_ds41_srv.bind_addr, sizeof(g_ds41_srv.bind_addr), "%s",
             (bind_addr && bind_addr[0]) ? bind_addr : "127.0.0.1");

    g_ds41_srv.live_ids = (int32_t *)calloc((size_t)max_ctx, sizeof(int32_t));
    g_ds41_srv.id_sys    = ds41_tok_find_special(&E->meta, "<｜System｜>");
    g_ds41_srv.id_user   = ds41_tok_find_special(&E->meta, "<｜User｜>");
    g_ds41_srv.id_asst   = ds41_tok_find_special(&E->meta, "<｜Assistant｜>");
    g_ds41_srv.id_thk_on = ds41_tok_find_special(&E->meta, "<think>");
    g_ds41_srv.id_thk_of = ds41_tok_find_special(&E->meta, "</think>");
    pthread_mutex_init(&g_ds41_srv.mu, NULL);

    signal(SIGINT, ds41_srv_sig_handler);
    signal(SIGTERM, ds41_srv_sig_handler);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); free(g_ds41_srv.live_ids); return 1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, g_ds41_srv.bind_addr, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        snprintf(g_ds41_srv.bind_addr, sizeof(g_ds41_srv.bind_addr), "127.0.0.1");
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind"); close(sfd); free(g_ds41_srv.live_ids); return 2;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen"); close(sfd); free(g_ds41_srv.live_ids); return 3;
    }
    g_ds41_srv.sfd = sfd;

    /* Put worker pools into 0%-CPU sleep mode until first chat arrives */
    ds41_set_pools_idle(E, 1);

    printf("[DS41-SRV] Listening on http://%s:%d (mode=%s, dec_k=%d, dyn_k=%.2f, cache=%s, pipe_hmx=%d, a55_min_k=%d, engram=%s, ctx=%d)\n",
           g_ds41_srv.bind_addr, port, g_ds41_srv.mode.name,
           g_ds41_srv.mode.decode_top_k, g_ds41_srv.mode.decode_dyn_k,
           g_ds41_srv.mode.cache_policy ? "lrfu" : "alru",
           g_ds41_srv.mode.pipe_hmx_mqa, g_ds41_srv.mode.a55_min_k,
           E->use_engram ? "ON" : "OFF", max_ctx);
    printf("[DS41-SRV] Web UI: http://%s:%d/  |  OpenAI API: http://%s:%d/v1\n",
           g_ds41_srv.bind_addr, port, g_ds41_srv.bind_addr, port);
    fflush(stdout);

    pthread_attr_t cattr;
    pthread_attr_init(&cattr);
    pthread_attr_setstacksize(&cattr, 4 * 1024 * 1024);
    pthread_attr_setdetachstate(&cattr, PTHREAD_CREATE_DETACHED);

    while (!atomic_load(&g_ds41_srv.stop_server)) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (atomic_load(&g_ds41_srv.stop_server)) break;
            continue;
        }
        pthread_t th;
        if (pthread_create(&th, &cattr, ds41_client_thread, (void *)(intptr_t)cfd) != 0) {
            close(cfd);
        }
    }

    pthread_attr_destroy(&cattr);
    if (g_ds41_srv.sfd >= 0) { close(g_ds41_srv.sfd); g_ds41_srv.sfd = -1; }
    /* Wait cleanly for any in-flight request to observe abort_gen and exit before freeing engine! */
    for (int w = 0; w < 1000; w++) {
        pthread_mutex_lock(&g_ds41_srv.mu);
        int still_busy = g_ds41_srv.busy;
        pthread_mutex_unlock(&g_ds41_srv.mu);
        if (!still_busy) break;
        usleep(5000);
    }
    ds41_set_pools_idle(E, 0);
    free(g_ds41_srv.live_ids);
    g_ds41_srv.live_ids = NULL;
    for (int mi = 0; mi < g_ds41_srv.memo_cnt; mi++) {
        free(g_ds41_srv.memo_text[mi]); free(g_ds41_srv.memo_ids[mi]);
    }
    g_ds41_srv.memo_cnt = 0;
    printf("[DS41-SRV] Server stopped cleanly.\n");
    return 0;
}

#endif /* DS41_SERVE_H */
