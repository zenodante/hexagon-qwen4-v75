#ifndef DS41_META_H
#define DS41_META_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Direct Shard-1 GGUF metadata & GPT-2 byte-level BPE tokenizer loader for DeepSeek-V4.1-Flash-1214.
 * Reads Engram hash constants (token_map[129280], multipliers[8], offsets[48], primes[48])
 * and full 129,280-token GPT-2 BPE vocabulary + merges directly from Shard 1 (5.78 MB, ~25 ms).
 */

#define DS41_VOCAB_SIZE 129280
#define DS41_ENGRAM_N_MODS 2
#define DS41_ENGRAM_N_GRAM 4
#define DS41_ENGRAM_HEADS_PER_NGRAM 8
#define DS41_ENGRAM_N_COLS 24 /* (4-1)*8 */

typedef struct {
    /* Engram hash parameters */
    int      has_engram;
    uint32_t engram_pad_id;
    uint64_t ple_multipliers[DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_GRAM];
    uint64_t ple_head_offsets[DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_COLS];
    uint64_t ple_head_primes[DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_COLS];
    int32_t *engram_token_map; /* [DS41_VOCAB_SIZE] */

    /* Tokenizer */
    uint32_t vocab_size;
    uint32_t bos_id;
    uint32_t eos_id;
    char   **tok_str;     /* [vocab_size] raw GPT-2 unicode string */
    uint8_t **tok_bytes;  /* [vocab_size] decoded UTF-8 byte sequence */
    uint16_t *tok_blen;   /* [vocab_size] decoded byte length */
    int32_t  *tok_type;   /* [vocab_size] 1=normal, 3=control */

    /* Open-addressed hash table: decoded bytes -> token_id (for greedy fallback) */
    uint32_t ht_mask;
    int32_t *ht_ids;

    /* V13 Exact GPT-2 Byte-Level BPE Merge Table: ((uint64_t)id_a << 32 | id_b) -> (rank, out_id) */
    uint32_t n_merges;
    uint32_t mht_mask;
    uint64_t *mht_key;   /* UINT64_MAX = empty */
    int32_t  *mht_rank;
    int32_t  *mht_out;
    int32_t   byte_tok_id[256];
    int       use_legacy_greedy; /* 0 = exact GGUF BPE (V13 default), 1 = V12 legacy greedy rollback */

    /* GPT-2 byte->unicode reverse table (codepoint 0..511 -> byte 0..255, -1 if non-byte) */
    int16_t  cp_to_byte[512];
} ds41_meta_t;

static inline uint64_t ds41_fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static void ds41_init_gpt2_byte_map(ds41_meta_t *m) {
    for (int i = 0; i < 512; i++) m->cp_to_byte[i] = -1;
    int used[256] = {0};
    for (int b = 33; b <= 126; b++) { m->cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { m->cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { m->cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!used[b]) {
            m->cp_to_byte[256 + n] = (int16_t)b;
            n++;
        }
    }
}

/* Decode GPT-2 byte-level unicode token string into raw UTF-8 bytes */
static size_t ds41_gpt2_decode_token(const ds41_meta_t *m, const char *s, uint8_t *out, size_t cap) {
    const uint8_t *p = (const uint8_t *)s;
    size_t n = 0;
    while (*p && n < cap) {
        uint32_t cp = 0;
        if (*p < 0x80u) {
            cp = *p++;
        } else if ((*p & 0xe0u) == 0xc0u && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1fu) << 6) | (uint32_t)(p[1] & 0x3fu);
            p += 2;
        } else if ((*p & 0xf0u) == 0xe0u && p[1] && p[2]) {
            cp = ((uint32_t)(p[0] & 0x0fu) << 12) | ((uint32_t)(p[1] & 0x3fu) << 6) | (uint32_t)(p[2] & 0x3fu);
            p += 3;
        } else if ((*p & 0xf8u) == 0xf0u && p[1] && p[2] && p[3]) {
            cp = ((uint32_t)(p[0] & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3fu) << 12) |
                 ((uint32_t)(p[2] & 0x3fu) << 6) | (uint32_t)(p[3] & 0x3fu);
            p += 4;
        } else {
            out[n++] = *p++;
            continue;
        }
        if (cp < 512u && m->cp_to_byte[cp] >= 0) {
            out[n++] = (uint8_t)m->cp_to_byte[cp];
        } else {
            /* Control tokens like <｜begin▁of▁sentence｜> keep UTF-8 literal */
            if (cp < 0x80u) { out[n++] = (uint8_t)cp; }
            else if (cp < 0x800u && n + 2 <= cap) {
                out[n++] = (uint8_t)(0xc0u | (cp >> 6));
                out[n++] = (uint8_t)(0x80u | (cp & 0x3fu));
            } else if (cp < 0x10000u && n + 3 <= cap) {
                out[n++] = (uint8_t)(0xe0u | (cp >> 12));
                out[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
                out[n++] = (uint8_t)(0x80u | (cp & 0x3fu));
            } else if (n + 4 <= cap) {
                out[n++] = (uint8_t)(0xf0u | (cp >> 18));
                out[n++] = (uint8_t)(0x80u | ((cp >> 12) & 0x3fu));
                out[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
                out[n++] = (uint8_t)(0x80u | (cp & 0x3fu));
            }
        }
    }
    return n;
}

static int ds41_meta_skip_val(FILE *f, uint32_t vt) {
    static const size_t sz_tbl[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vt <= 12 && sz_tbl[vt] > 0) return fseeko(f, (off_t)sz_tbl[vt], SEEK_CUR);
    if (vt == 8) {
        uint64_t n = 0;
        if (fread(&n, 8, 1, f) != 1) return -1;
        return fseeko(f, (off_t)n, SEEK_CUR);
    }
    if (vt == 9) {
        uint32_t at = 0; uint64_t alen = 0;
        if (fread(&at, 4, 1, f) != 1 || fread(&alen, 8, 1, f) != 1) return -1;
        if (at <= 12 && sz_tbl[at] > 0) return fseeko(f, (off_t)(sz_tbl[at] * alen), SEEK_CUR);
        for (uint64_t i = 0; i < alen; i++) {
            if (ds41_meta_skip_val(f, at) != 0) return -1;
        }
        return 0;
    }
    return -1;
}

static int ds41_meta_read_u64_arr(FILE *f, uint64_t *dst, size_t max_n, size_t *out_n) {
    uint32_t at = 0; uint64_t alen = 0;
    if (fread(&at, 4, 1, f) != 1 || fread(&alen, 8, 1, f) != 1) return -1;
    size_t keep = (alen < max_n) ? (size_t)alen : max_n;
    if (at == 10 || at == 11) {
        if (keep > 0 && fread(dst, 8, keep, f) != keep) return -1;
        if (alen > keep) fseeko(f, (off_t)((alen - keep) * 8u), SEEK_CUR);
    } else if (at == 4 || at == 5) {
        for (uint64_t i = 0; i < alen; i++) {
            uint32_t v = 0;
            if (fread(&v, 4, 1, f) != 1) return -1;
            if (i < keep) dst[i] = v;
        }
    } else {
        return -1;
    }
    if (out_n) *out_n = keep;
    return 0;
}

static int ds41_meta_load(ds41_meta_t *m, const char *shard1_path) {
    memset(m, 0, sizeof(*m));
    ds41_init_gpt2_byte_map(m);
    m->bos_id = 0;
    m->eos_id = 1;
    m->engram_pad_id = 2;

    FILE *f = fopen(shard1_path, "rb");
    if (!f) return -1;
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        fread(&ver, 4, 1, f) != 1 || fread(&nt, 8, 1, f) != 1 || fread(&nkv, 8, 1, f) != 1) {
        fclose(f); return -2;
    }

    int got_mult = 0, got_off = 0, got_prm = 0, got_map = 0;
    char **raw_merges = NULL;
    uint64_t raw_n_merges = 0;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t klen = 0;
        if (fread(&klen, 8, 1, f) != 1) { fclose(f); return -3; }
        char kbuf[128];
        size_t kk = (klen < sizeof(kbuf) - 1) ? (size_t)klen : (sizeof(kbuf) - 1);
        if (kk > 0 && fread(kbuf, 1, kk, f) != kk) { fclose(f); return -3; }
        kbuf[kk] = '\0';
        if (klen > kk) fseeko(f, (off_t)(klen - kk), SEEK_CUR);
        uint32_t vt = 0;
        if (fread(&vt, 4, 1, f) != 1) { fclose(f); return -3; }

        if (strcmp(kbuf, "deepseek41.ple.layer_multipliers") == 0 && vt == 9) {
            size_t got = 0;
            if (ds41_meta_read_u64_arr(f, m->ple_multipliers, DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_GRAM, &got) == 0 && got == 8)
                got_mult = 1;
        } else if (strcmp(kbuf, "deepseek41.ple.head_offsets") == 0 && vt == 9) {
            size_t got = 0;
            if (ds41_meta_read_u64_arr(f, m->ple_head_offsets, DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_COLS, &got) == 0 && got == 48)
                got_off = 1;
        } else if (strcmp(kbuf, "deepseek41.ple.head_vocab_sizes") == 0 && vt == 9) {
            size_t got = 0;
            if (ds41_meta_read_u64_arr(f, m->ple_head_primes, DS41_ENGRAM_N_MODS * DS41_ENGRAM_N_COLS, &got) == 0 && got == 48)
                got_prm = 1;
        } else if (strcmp(kbuf, "deepseek41.engram.pad_token_id") == 0 && vt == 4) {
            fread(&m->engram_pad_id, 4, 1, f);
        } else if (strcmp(kbuf, "deepseek41.engram.token_map") == 0 && vt == 9) {
            uint32_t at = 0; uint64_t alen = 0;
            fread(&at, 4, 1, f); fread(&alen, 8, 1, f);
            m->engram_token_map = (int32_t *)malloc((size_t)alen * sizeof(int32_t));
            fread(m->engram_token_map, 4, (size_t)alen, f);
            got_map = (alen == DS41_VOCAB_SIZE);
        } else if (strcmp(kbuf, "tokenizer.ggml.bos_token_id") == 0 && vt == 4) {
            fread(&m->bos_id, 4, 1, f);
        } else if (strcmp(kbuf, "tokenizer.ggml.eos_token_id") == 0 && vt == 4) {
            fread(&m->eos_id, 4, 1, f);
        } else if (strcmp(kbuf, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            uint32_t at = 0; uint64_t alen = 0;
            fread(&at, 4, 1, f); fread(&alen, 8, 1, f);
            m->vocab_size = (uint32_t)alen;
            m->tok_str   = (char **)calloc(alen, sizeof(char *));
            m->tok_bytes = (uint8_t **)calloc(alen, sizeof(uint8_t *));
            m->tok_blen  = (uint16_t *)calloc(alen, sizeof(uint16_t));
            uint8_t tmp[512];
            for (uint64_t t = 0; t < alen; t++) {
                uint64_t sl = 0; fread(&sl, 8, 1, f);
                char *s = (char *)malloc((size_t)sl + 1);
                if (sl > 0) fread(s, 1, (size_t)sl, f);
                s[sl] = '\0';
                m->tok_str[t] = s;
                size_t bl = ds41_gpt2_decode_token(m, s, tmp, sizeof(tmp));
                m->tok_bytes[t] = (uint8_t *)malloc(bl + 1);
                if (bl > 0) memcpy(m->tok_bytes[t], tmp, bl);
                m->tok_bytes[t][bl] = '\0';
                m->tok_blen[t] = (uint16_t)bl;
            }
        } else if (strcmp(kbuf, "tokenizer.ggml.token_type") == 0 && vt == 9) {
            uint32_t at = 0; uint64_t alen = 0;
            fread(&at, 4, 1, f); fread(&alen, 8, 1, f);
            m->tok_type = (int32_t *)malloc((size_t)alen * sizeof(int32_t));
            fread(m->tok_type, 4, (size_t)alen, f);
        } else if (strcmp(kbuf, "tokenizer.ggml.merges") == 0 && vt == 9) {
            uint32_t at = 0; uint64_t alen = 0;
            fread(&at, 4, 1, f); fread(&alen, 8, 1, f);
            raw_n_merges = alen;
            raw_merges = (char **)calloc((size_t)alen, sizeof(char *));
            for (uint64_t mi = 0; mi < alen; mi++) {
                uint64_t sl = 0; fread(&sl, 8, 1, f);
                char *s = (char *)malloc((size_t)sl + 1);
                if (sl > 0) fread(s, 1, (size_t)sl, f);
                s[sl] = '\0';
                raw_merges[mi] = s;
            }
        } else {
            if (ds41_meta_skip_val(f, vt) != 0) { fclose(f); return -4; }
        }
    }
    fclose(f);

    m->has_engram = (got_mult && got_off && got_prm && got_map);

    /* Build byte->token_id hash table for fast encoding (prefer normal tokens over control) */
    if (m->vocab_size > 0) {
        uint32_t cap = 1u;
        while (cap < m->vocab_size * 2u) cap <<= 1;
        m->ht_mask = cap - 1u;
        m->ht_ids  = (int32_t *)malloc(cap * sizeof(int32_t));
        for (uint32_t i = 0; i < cap; i++) m->ht_ids[i] = -1;
        for (uint32_t t = 0; t < m->vocab_size; t++) {
            if (m->tok_blen[t] == 0) continue;
            if (m->tok_type && m->tok_type[t] == 3) continue; /* keep special tokens separate */
            uint32_t slot = (uint32_t)(ds41_fnv1a(m->tok_bytes[t], m->tok_blen[t]) & m->ht_mask);
            while (m->ht_ids[slot] != -1) {
                int32_t ex = m->ht_ids[slot];
                if (m->tok_blen[ex] == m->tok_blen[t] &&
                    memcmp(m->tok_bytes[ex], m->tok_bytes[t], m->tok_blen[t]) == 0) {
                    goto skip_dup;
                }
                slot = (slot + 1u) & m->ht_mask;
            }
            m->ht_ids[slot] = (int32_t)t;
        skip_dup:;
        }
        for (int b = 0; b < 256; b++) {
            uint8_t bb = (uint8_t)b;
            uint32_t slot = (uint32_t)(ds41_fnv1a(&bb, 1) & m->ht_mask);
            m->byte_tok_id[b] = -1;
            while (m->ht_ids[slot] != -1) {
                int32_t id = m->ht_ids[slot];
                if (m->tok_blen[id] == 1 && m->tok_bytes[id][0] == bb) { m->byte_tok_id[b] = id; break; }
                slot = (slot + 1u) & m->ht_mask;
            }
        }
    }

    /* Build exact BPE merge hash table from tokenizer.ggml.merges (using raw GPT-2 tok_str lookup) */
    if (raw_merges && raw_n_merges > 0 && m->vocab_size > 0) {
        uint32_t scap = 1u;
        while (scap < m->vocab_size * 2u) scap <<= 1;
        uint32_t smask = scap - 1u;
        int32_t *sht = (int32_t *)malloc(scap * sizeof(int32_t));
        for (uint32_t i = 0; i < scap; i++) sht[i] = -1;
        for (uint32_t t = 0; t < m->vocab_size; t++) {
            if (!m->tok_str[t] || !m->tok_str[t][0]) continue;
            if (m->tok_type && m->tok_type[t] == 3) continue;
            size_t sl = strlen(m->tok_str[t]);
            uint32_t slot = (uint32_t)(ds41_fnv1a((const uint8_t *)m->tok_str[t], sl) & smask);
            while (sht[slot] != -1) {
                if (strcmp(m->tok_str[sht[slot]], m->tok_str[t]) == 0) goto skip_sdup;
                slot = (slot + 1u) & smask;
            }
            sht[slot] = (int32_t)t;
        skip_sdup:;
        }

        uint32_t mcap = 1u;
        while (mcap < (uint32_t)raw_n_merges * 2u) mcap <<= 1;
        m->mht_mask = mcap - 1u;
        m->mht_key  = (uint64_t *)malloc(mcap * sizeof(uint64_t));
        m->mht_rank = (int32_t *)malloc(mcap * sizeof(int32_t));
        m->mht_out  = (int32_t *)malloc(mcap * sizeof(int32_t));
        for (uint32_t i = 0; i < mcap; i++) m->mht_key[i] = UINT64_MAX;

        char comb[1024];
        uint32_t loaded = 0;
        for (uint64_t mi = 0; mi < raw_n_merges; mi++) {
            const char *ms = raw_merges[mi];
            const char *sp = strchr(ms, ' ');
            if (!sp || sp == ms || !sp[1]) continue;
            size_t la = (size_t)(sp - ms);
            size_t lb = strlen(sp + 1);
            if (la + lb >= sizeof(comb)) continue;

            /* Lookup left token id */
            int32_t id_a = -1;
            {
                uint32_t sl = (uint32_t)(ds41_fnv1a((const uint8_t *)ms, la) & smask);
                while (sht[sl] != -1) {
                    const char *cand = m->tok_str[sht[sl]];
                    if (strlen(cand) == la && memcmp(cand, ms, la) == 0) { id_a = sht[sl]; break; }
                    sl = (sl + 1u) & smask;
                }
            }
            /* Lookup right token id */
            int32_t id_b = -1;
            {
                uint32_t sl = (uint32_t)(ds41_fnv1a((const uint8_t *)(sp + 1), lb) & smask);
                while (sht[sl] != -1) {
                    const char *cand = m->tok_str[sht[sl]];
                    if (strlen(cand) == lb && memcmp(cand, sp + 1, lb) == 0) { id_b = sht[sl]; break; }
                    sl = (sl + 1u) & smask;
                }
            }
            /* Lookup merged output token id */
            memcpy(comb, ms, la);
            memcpy(comb + la, sp + 1, lb);
            comb[la + lb] = '\0';
            int32_t id_out = -1;
            {
                uint32_t sl = (uint32_t)(ds41_fnv1a((const uint8_t *)comb, la + lb) & smask);
                while (sht[sl] != -1) {
                    const char *cand = m->tok_str[sht[sl]];
                    if (strlen(cand) == la + lb && memcmp(cand, comb, la + lb) == 0) { id_out = sht[sl]; break; }
                    sl = (sl + 1u) & smask;
                }
            }
            if (id_a >= 0 && id_b >= 0 && id_out >= 0) {
                uint64_t key = ((uint64_t)(uint32_t)id_a << 32) | (uint32_t)id_b;
                uint64_t kh = key * 11400714819323198485ULL;
                uint32_t slot = (uint32_t)((kh >> 32) & m->mht_mask);
                while (m->mht_key[slot] != UINT64_MAX && m->mht_key[slot] != key)
                    slot = (slot + 1u) & m->mht_mask;
                if (m->mht_key[slot] == UINT64_MAX) {
                    m->mht_key[slot]  = key;
                    m->mht_rank[slot] = (int32_t)mi;
                    m->mht_out[slot]  = id_out;
                    loaded++;
                }
            }
        }
        m->n_merges = loaded;
        free(sht);
    }
    if (raw_merges) {
        for (uint64_t mi = 0; mi < raw_n_merges; mi++) free(raw_merges[mi]);
        free(raw_merges);
    }
    return 0;
}

static int32_t ds41_tok_lookup(const ds41_meta_t *m, const uint8_t *p, size_t n) {
    if (!m->ht_ids || n == 0) return -1;
    uint32_t slot = (uint32_t)(ds41_fnv1a(p, n) & m->ht_mask);
    while (m->ht_ids[slot] != -1) {
        int32_t id = m->ht_ids[slot];
        if (m->tok_blen[id] == n && memcmp(m->tok_bytes[id], p, n) == 0) return id;
        slot = (slot + 1u) & m->ht_mask;
    }
    return -1;
}

static int32_t ds41_tok_find_special(const ds41_meta_t *m, const char *s) {
    for (uint32_t t = 0; t < m->vocab_size; t++) {
        if (m->tok_str[t] && strcmp(m->tok_str[t], s) == 0) return (int32_t)t;
    }
    return -1;
}

/* Legacy V12 greedy longest-match encoder (kept for --tok-legacy A/B rollback) */
static int ds41_tok_encode_greedy(const ds41_meta_t *m, const char *text, int32_t *out, int max_out) {
    const uint8_t *s = (const uint8_t *)text;
    size_t len = strlen(text), pos = 0;
    int cnt = 0;
    while (pos < len && cnt < max_out) {
        size_t max_l = len - pos;
        if (max_l > 64) max_l = 64;
        int32_t best = -1;
        size_t best_l = 0;
        for (size_t l = max_l; l >= 1; l--) {
            int32_t id = ds41_tok_lookup(m, s + pos, l);
            if (id >= 0) { best = id; best_l = l; break; }
        }
        if (best >= 0) {
            out[cnt++] = best;
            pos += best_l;
        } else {
            pos++;
        }
    }
    return cnt;
}

static inline int32_t ds41_merge_lookup(const ds41_meta_t *m, int32_t a, int32_t b, int32_t *out_id) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t kh = key * 11400714819323198485ULL;
    uint32_t slot = (uint32_t)((kh >> 32) & m->mht_mask);
    while (m->mht_key[slot] != UINT64_MAX) {
        if (m->mht_key[slot] == key) { *out_id = m->mht_out[slot]; return m->mht_rank[slot]; }
        slot = (slot + 1u) & m->mht_mask;
    }
    return -1;
}

/* UTF-8 decoder helper for DeepSeek-V3/V4 (joyai-llm) pre-tokenization */
static inline size_t ds41_utf8_next(const uint8_t *s, size_t len, uint32_t *out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    uint8_t c0 = s[0];
    if (c0 < 0x80u) { *out_cp = c0; return 1; }
    if ((c0 & 0xe0u) == 0xc0u && len >= 2 && (s[1] & 0xc0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x1fu) << 6) | (uint32_t)(s[1] & 0x3fu);
        return 2;
    }
    if ((c0 & 0xf0u) == 0xe0u && len >= 3 && (s[1] & 0xc0u) == 0x80u && (s[2] & 0xc0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x0fu) << 12) | ((uint32_t)(s[1] & 0x3fu) << 6) | (uint32_t)(s[2] & 0x3fu);
        return 3;
    }
    if ((c0 & 0xf8u) == 0xf0u && len >= 4 && (s[1] & 0xc0u) == 0x80u && (s[2] & 0xc0u) == 0x80u && (s[3] & 0xc0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3fu) << 12) |
                  ((uint32_t)(s[2] & 0x3fu) << 6) | (uint32_t)(s[3] & 0x3fu);
        return 4;
    }
    *out_cp = c0;
    return 1;
}

static inline int ds41_cp_is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
static inline int ds41_cp_is_cjk(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) || (cp >= 0x30A0u && cp <= 0x30FFu);
}
static inline int ds41_cp_is_ascii_punct(uint32_t cp) {
    return (cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu);
}
static inline int ds41_cp_is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
static inline int ds41_cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' || cp == 0xA0u || cp == 0x3000u;
}
static inline int ds41_cp_is_punct_or_sym(uint32_t cp) {
    if (ds41_cp_is_ascii_punct(cp)) return 1;
    if ((cp >= 0x2000u && cp <= 0x2BFFu) || (cp >= 0x3001u && cp <= 0x303Fu) ||
        (cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF20u) ||
        (cp >= 0xFF3Bu && cp <= 0xFF40u) || (cp >= 0xFF5Bu && cp <= 0xFF65u) ||
        cp == 0x00B7u || cp == 0x00D7u || cp == 0x00F7u) return 1;
    return 0;
}
static inline int ds41_cp_is_letter(uint32_t cp) {
    if (ds41_cp_is_ascii_letter(cp)) return 1;
    if (cp >= 0xC0u && !ds41_cp_is_space(cp) && !ds41_cp_is_punct_or_sym(cp) && !ds41_cp_is_digit(cp)) return 1;
    return 0;
}

/* Exact BPE merge-rank encoding of a single pre-tokenized byte slice */
static int ds41_bpe_encode_piece(const ds41_meta_t *m, const uint8_t *p, size_t len, int32_t *out, int max_out) {
    if (len == 0 || max_out <= 0) return 0;
    /* Fast path: single byte */
    if (len == 1) {
        int32_t id = m->byte_tok_id[p[0]];
        if (id >= 0) { out[0] = id; return 1; }
        return 0;
    }
    int32_t stack_buf[512];
    int32_t *ids = (len <= 512) ? stack_buf : (int32_t *)malloc(len * sizeof(int32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t id = m->byte_tok_id[p[i]];
        if (id >= 0) ids[n++] = id;
    }
    while (n >= 2) {
        int32_t best_rank = 0x7fffffff;
        int32_t best_a = -1, best_b = -1, best_out = -1;
        for (size_t i = 0; i + 1 < n; i++) {
            int32_t oid = -1;
            int32_t rk = ds41_merge_lookup(m, ids[i], ids[i + 1], &oid);
            if (rk >= 0 && rk < best_rank) {
                best_rank = rk; best_a = ids[i]; best_b = ids[i + 1]; best_out = oid;
            }
        }
        if (best_out < 0) break;
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && ids[i] == best_a && ids[i + 1] == best_b) {
                ids[w++] = best_out;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        n = w;
    }
    int emit = ((int)n < max_out) ? (int)n : max_out;
    memcpy(out, ids, (size_t)emit * sizeof(int32_t));
    if (ids != stack_buf) free(ids);
    return emit;
}

/* Split non-digit, non-CJK segment using DeepSeek-V3/V4 (joyai-llm) Rule 3 and BPE-encode each piece */
static int ds41_bpe_encode_seg3(const ds41_meta_t *m, const uint8_t *s, size_t len, int32_t *out, int max_out) {
    size_t pos = 0;
    int cnt = 0;
    while (pos < len && cnt < max_out) {
        uint32_t cp0 = 0;
        size_t n0 = ds41_utf8_next(s + pos, len - pos, &cp0);
        size_t end = pos + n0;

        /* 3a. [ASCII punct][A-Za-z]+  (e.g. _evict, .py, 's) */
        if (ds41_cp_is_ascii_punct(cp0) && end < len) {
            uint32_t cp1 = 0;
            size_t n1 = ds41_utf8_next(s + end, len - end, &cp1);
            if (ds41_cp_is_ascii_letter(cp1)) {
                end += n1;
                while (end < len) {
                    uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + end, len - end, &cpx);
                    if (!ds41_cp_is_ascii_letter(cpx)) break;
                    end += nx;
                }
                cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
                pos = end;
                continue;
            }
        }

        /* 3b. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+  (optional leading non-newline space/ctrl + letters) */
        if (ds41_cp_is_letter(cp0)) {
            while (end < len) {
                uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + end, len - end, &cpx);
                if (!ds41_cp_is_letter(cpx)) break;
                end += nx;
            }
            cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
            pos = end;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !ds41_cp_is_punct_or_sym(cp0) && end < len) {
            uint32_t cp1 = 0; size_t n1 = ds41_utf8_next(s + end, len - end, &cp1);
            if (ds41_cp_is_letter(cp1)) {
                end += n1;
                while (end < len) {
                    uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + end, len - end, &cpx);
                    if (!ds41_cp_is_letter(cpx)) break;
                    end += nx;
                }
                cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
                pos = end;
                continue;
            }
        }

        /* 3c. ' '?[\p{P}\p{S}]+[\r\n]* */
        if (ds41_cp_is_punct_or_sym(cp0) || (cp0 == ' ' && end < len)) {
            size_t p_cur = pos;
            int has_p = 0;
            if (ds41_cp_is_punct_or_sym(cp0)) { p_cur = end; has_p = 1; }
            else {
                uint32_t cp1 = 0; size_t n1 = ds41_utf8_next(s + end, len - end, &cp1);
                if (ds41_cp_is_punct_or_sym(cp1)) { p_cur = end + n1; has_p = 1; }
            }
            if (has_p) {
                while (p_cur < len) {
                    uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + p_cur, len - p_cur, &cpx);
                    if (!ds41_cp_is_punct_or_sym(cpx)) break;
                    p_cur += nx;
                }
                while (p_cur < len && (s[p_cur] == '\r' || s[p_cur] == '\n')) p_cur++;
                cnt += ds41_bpe_encode_piece(m, s + pos, p_cur - pos, out + cnt, max_out - cnt);
                pos = p_cur;
                continue;
            }
        }

        /* 3d/e/f. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+ */
        if (ds41_cp_is_space(cp0)) {
            size_t w_end = end, last_nl = 0;
            if (cp0 == '\r' || cp0 == '\n') last_nl = end;
            while (w_end < len) {
                uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + w_end, len - w_end, &cpx);
                if (!ds41_cp_is_space(cpx)) break;
                w_end += nx;
                if (cpx == '\r' || cpx == '\n') last_nl = w_end;
            }
            if (last_nl > pos) {
                end = last_nl;
            } else if (w_end < len && w_end > end) {
                /* Leave the final single space attached to the following word/punct token! */
                size_t prev = pos, cur = pos;
                while (cur < w_end) {
                    uint32_t cpx = 0; size_t nx = ds41_utf8_next(s + cur, w_end - cur, &cpx);
                    prev = cur; cur += nx;
                }
                end = (prev > pos) ? prev : w_end;
            } else {
                end = w_end;
            }
            cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
            pos = end;
            continue;
        }

        /* Fallback single codepoint */
        cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
        pos = end;
    }
    return cnt;
}

/* Exact GGUF GPT-2 Byte-Level BPE + DeepSeek-V3/V4 pre-tokenizer (falls back to greedy if --tok-legacy or no merges) */
static int ds41_tok_encode(const ds41_meta_t *m, const char *text, int32_t *out, int max_out) {
    if (m->use_legacy_greedy || !m->mht_key || m->n_merges == 0) {
        return ds41_tok_encode_greedy(m, text, out, max_out);
    }
    const uint8_t *s = (const uint8_t *)text;
    size_t len = strlen(text), pos = 0;
    int cnt = 0;
    while (pos < len && cnt < max_out) {
        uint32_t cp = 0;
        size_t n = ds41_utf8_next(s + pos, len - pos, &cp);
        /* Rule 1: \p{N}{1,3} */
        if (ds41_cp_is_digit(cp)) {
            size_t end = pos + n;
            int dcnt = 1;
            while (end < len && dcnt < 3) {
                uint32_t cp2 = 0; size_t n2 = ds41_utf8_next(s + end, len - end, &cp2);
                if (!ds41_cp_is_digit(cp2)) break;
                end += n2; dcnt++;
            }
            cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
            pos = end;
            continue;
        }
        /* Rule 2: [一-龥぀-ゟ゠-ヿ]+ */
        if (ds41_cp_is_cjk(cp)) {
            size_t end = pos + n;
            while (end < len) {
                uint32_t cp2 = 0; size_t n2 = ds41_utf8_next(s + end, len - end, &cp2);
                if (!ds41_cp_is_cjk(cp2)) break;
                end += n2;
            }
            cnt += ds41_bpe_encode_piece(m, s + pos, end - pos, out + cnt, max_out - cnt);
            pos = end;
            continue;
        }
        /* Collect contiguous non-digit, non-CJK run and apply Rule 3 */
        size_t seg_end = pos + n;
        while (seg_end < len) {
            uint32_t cp2 = 0; size_t n2 = ds41_utf8_next(s + seg_end, len - seg_end, &cp2);
            if (ds41_cp_is_digit(cp2) || ds41_cp_is_cjk(cp2)) break;
            seg_end += n2;
        }
        cnt += ds41_bpe_encode_seg3(m, s + pos, seg_end - pos, out + cnt, max_out - cnt);
        pos = seg_end;
    }
    return cnt;
}

/* Compute exact 24 Engram row indices for module e (0=L1, 1=L14) at token history hist[0..pos] */
static void ds41_engram_hash_pos(const ds41_meta_t *m, int e,
                                 const int32_t *hist, int pos, uint64_t out_rows[24]) {
    const uint64_t *mult   = m->ple_multipliers  + e * DS41_ENGRAM_N_GRAM;
    const uint64_t *offs   = m->ple_head_offsets + e * DS41_ENGRAM_N_COLS;
    const uint64_t *primes = m->ple_head_primes  + e * DS41_ENGRAM_N_COLS;
    const uint64_t pad     = (uint64_t)m->engram_token_map[m->engram_pad_id];

    uint64_t toks[DS41_ENGRAM_N_GRAM];
    int blocked = 0;
    for (int s = 0; s < DS41_ENGRAM_N_GRAM; s++) {
        int p = pos - s;
        int64_t c = -1;
        if (p >= 0) {
            int32_t tid = hist[p];
            if (tid >= 0 && tid < DS41_VOCAB_SIZE) c = m->engram_token_map[tid];
        }
        if (c < 0) blocked = 1;
        toks[s] = blocked ? pad : (uint64_t)c;
    }
    uint64_t rolling = toks[0] * mult[0];
    for (int o = 1; o < DS41_ENGRAM_N_GRAM; o++) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < DS41_ENGRAM_HEADS_PER_NGRAM; h++) {
            int col = (o - 1) * DS41_ENGRAM_HEADS_PER_NGRAM + h;
            out_rows[col] = (rolling % primes[col]) + offs[col];
        }
    }
}

static void ds41_meta_free(ds41_meta_t *m) {
    free(m->engram_token_map);
    if (m->tok_str) {
        for (uint32_t i = 0; i < m->vocab_size; i++) {
            free(m->tok_str[i]);
            free(m->tok_bytes[i]);
        }
        free(m->tok_str);
        free(m->tok_bytes);
    }
    free(m->tok_blen);
    free(m->tok_type);
    free(m->ht_ids);
    free(m->mht_key);
    free(m->mht_rank);
    free(m->mht_out);
    memset(m, 0, sizeof(*m));
}

#endif /* DS41_META_H */
