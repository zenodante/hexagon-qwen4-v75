#ifndef QWEN4_SAM_H
#define QWEN4_SAM_H

/*
 * Lossless Zero-Weight Speculative Pre-Drafter:
 *   1. Online Suffix Automaton (SAM) with O(1) flat open-addressed transition table
 *      for arbitrary-length longest-suffix matching across prompt + generated history.
 *   2. 64 KiB 4-way set-associative 3-gram Prompt-Lookup table (recency-ordered)
 *      providing O(1) exact N-gram matching even beyond the SAM state budget (128K+).
 *   3. Adaptive precision-first gating (min match length, miss cooldown, hit streak)
 *      designed to sit in front of neural MTP (skipping ~11 ms draft scans on hits
 *      while falling back cleanly to MTP on non-repetitive prose).
 *
 * Pure C11, zero external dependencies, MIT License.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_SAM_MAX_HIST     131072  /* 128K token history cap (512 KiB max) */
#define Q4_SAM_MAX_NODES    65536   /* 32K+ tokens in SAM (~1.0 MiB max) */
#define Q4_SAM_MAX_EDGES    131072  /* ~2.0 MiB max edge pool */
#define Q4_SAM_PL_SETS      4096    /* 4096 x 4 ways x 4 B = 64 KiB L2-resident */
#define Q4_SAM_PL_WAYS      4
#define Q4_SAM_MAX_DRAFT    8       /* internal upper bound (clamped by caller max_k) */
#define Q4_SAM_ENDPOS_HOPS  6       /* bounded suffix-link hops to refresh recent endpos */

/* Stop / structural boundary tokens that must never be drafted past */
#ifndef Q4_TOK_EOS
#define Q4_TOK_EOS          248044
#endif
#ifndef Q4_TOK_IM_END
#define Q4_TOK_IM_END       248046
#endif
#ifndef Q4_TOK_THINK_E
#define Q4_TOK_THINK_E      248069
#endif
#ifndef Q4_TOK_TOOL_CALL_E
#define Q4_TOK_TOOL_CALL_E  248059
#endif

typedef struct {
    int32_t link;
    int32_t len;
    int32_t endpos;
    int32_t head_edge;
} q4_sam_node_t;

typedef struct {
    int32_t from;
    int32_t tok;
    int32_t to;
    int32_t next;
} q4_sam_edge_t;

typedef struct {
    int enabled;
    int max_k;           /* max draft tokens per hit (default 3 -> B=4 verify) */
    int min_match;       /* min exact suffix match length (default 3 with MTP, 2 standalone) */
    int miss_cooldown;   /* rounds to skip SAM after a 0-accepted SAM round (default 6) */

    /* Token history */
    int32_t *hist;
    int hist_len;
    int hist_cap;

    /* Suffix Automaton storage */
    q4_sam_node_t *nodes;
    int n_nodes;
    int cap_nodes;

    q4_sam_edge_t *edges;
    int n_edges;
    int cap_edges;

    /* Flat power-of-2 open-addressed hash table: (from, tok) -> edge index (-1 empty) */
    int32_t *ht;
    int ht_cap;
    int ht_mask;

    int32_t last_st;            /* SAM state of hist[0..hist_len-1] */
    int32_t match_st;           /* running longest-earlier-suffix state */
    int32_t match_len;          /* running longest-earlier-suffix length */
    int32_t last_match_len;     /* saved match length before last extend */
    int32_t last_match_endpos;  /* guaranteed < hist_len - 1 */
    int sam_frozen;             /* 1 once node/edge cap reached; PL table keeps running */

    /* 4-way set-associative 3-gram Prompt-Lookup table (newest first per set) */
    int32_t *pl_tbl;            /* [Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS], -1 = empty */

    /* Adaptive gating state */
    int cooldown;
    int streak;

    /* Telemetry */
    uint64_t sam_rounds;
    uint64_t sam_drafts;
    uint64_t sam_accepted;
    uint64_t sam_zero_acc;
    uint64_t pl_hits;
} q4_sam_t;

static inline uint32_t q4_sam_hash_edge(int32_t from, int32_t tok) {
    uint64_t x = ((uint64_t)(uint32_t)from << 32) ^ (uint64_t)(uint32_t)tok;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x;
}

static inline uint32_t q4_sam_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = (uint32_t)a * 2654435761u;
    h ^= (uint32_t)b * 2246822519u;
    h = (h << 13) | (h >> 19);
    h ^= (uint32_t)c * 3266489917u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return h;
}

static inline int q4_sam_is_stop_tok(int32_t t) {
    return (t == Q4_TOK_EOS || t == Q4_TOK_IM_END ||
            t == Q4_TOK_THINK_E || t == Q4_TOK_TOOL_CALL_E);
}

static inline void q4_sam_reset_state(q4_sam_t *s) {
    s->hist_len = 0;
    s->n_nodes = 1;
    s->n_edges = 0;
    s->last_st = 0;
    s->match_st = 0;
    s->match_len = 0;
    s->last_match_len = 0;
    s->last_match_endpos = -1;
    s->sam_frozen = 0;
    s->cooldown = 0;
    s->streak = 0;
    if (s->nodes && s->cap_nodes > 0) {
        s->nodes[0].link = -1;
        s->nodes[0].len = 0;
        s->nodes[0].endpos = -1;
        s->nodes[0].head_edge = -1;
    }
    if (s->ht && s->ht_cap > 0) {
        memset(s->ht, 0xFF, (size_t)s->ht_cap * sizeof(int32_t));
    }
    if (s->pl_tbl) {
        memset(s->pl_tbl, 0xFF, (size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
    }
}

static inline void q4_sam_reset_stats(q4_sam_t *s) {
    s->sam_rounds = 0;
    s->sam_drafts = 0;
    s->sam_accepted = 0;
    s->sam_zero_acc = 0;
    s->pl_hits = 0;
}

static inline int q4_sam_init(q4_sam_t *s, int max_k, int min_match, int miss_cooldown) {
    memset(s, 0, sizeof(*s));
    if (max_k < 1) max_k = 1;
    if (max_k > Q4_SAM_MAX_DRAFT) max_k = Q4_SAM_MAX_DRAFT;
    if (min_match < 2) min_match = 2;
    if (miss_cooldown < 0) miss_cooldown = 0;

    s->enabled       = 1;
    s->max_k         = max_k;
    s->min_match     = min_match;
    s->miss_cooldown = miss_cooldown;

    s->hist_cap  = 4096;
    s->cap_nodes = 2048;
    s->cap_edges = 4096;
    s->ht_cap    = 8192;
    s->ht_mask   = s->ht_cap - 1;

    s->hist   = (int32_t *)malloc((size_t)s->hist_cap * sizeof(int32_t));
    s->nodes  = (q4_sam_node_t *)malloc((size_t)s->cap_nodes * sizeof(q4_sam_node_t));
    s->edges  = (q4_sam_edge_t *)malloc((size_t)s->cap_edges * sizeof(q4_sam_edge_t));
    s->ht     = (int32_t *)malloc((size_t)s->ht_cap * sizeof(int32_t));
    s->pl_tbl = (int32_t *)malloc((size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));

    if (!s->hist || !s->nodes || !s->edges || !s->ht || !s->pl_tbl) {
        free(s->hist); free(s->nodes); free(s->edges); free(s->ht); free(s->pl_tbl);
        memset(s, 0, sizeof(*s));
        return -1;
    }
    q4_sam_reset_state(s);
    return 0;
}

static inline void q4_sam_free(q4_sam_t *s) {
    if (!s) return;
    free(s->hist);
    free(s->nodes);
    free(s->edges);
    free(s->ht);
    free(s->pl_tbl);
    memset(s, 0, sizeof(*s));
}

static inline int q4_sam_rehash(q4_sam_t *s, int new_cap) {
    int32_t *nht = (int32_t *)malloc((size_t)new_cap * sizeof(int32_t));
    if (!nht) return -1;
    memset(nht, 0xFF, (size_t)new_cap * sizeof(int32_t));
    int mask = new_cap - 1;
    for (int i = 0; i < s->n_edges; i++) {
        uint32_t slot = q4_sam_hash_edge(s->edges[i].from, s->edges[i].tok) & (uint32_t)mask;
        while (nht[slot] >= 0) slot = (slot + 1u) & (uint32_t)mask;
        nht[slot] = i;
    }
    free(s->ht);
    s->ht = nht;
    s->ht_cap = new_cap;
    s->ht_mask = mask;
    return 0;
}

static inline int32_t q4_sam_find_edge(const q4_sam_t *s, int32_t from, int32_t tok) {
    uint32_t slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
    for (;;) {
        int32_t ei = s->ht[slot];
        if (ei < 0) return -1;
        if (s->edges[ei].from == from && s->edges[ei].tok == tok) {
            return s->edges[ei].to;
        }
        slot = (slot + 1u) & (uint32_t)s->ht_mask;
    }
}

static inline int q4_sam_set_edge(q4_sam_t *s, int32_t from, int32_t tok, int32_t to) {
    uint32_t slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
    for (;;) {
        int32_t ei = s->ht[slot];
        if (ei < 0) {
            if (s->n_edges >= s->cap_edges) {
                int nc = s->cap_edges * 2;
                if (nc > Q4_SAM_MAX_EDGES) nc = Q4_SAM_MAX_EDGES;
                if (s->n_edges >= nc) return -1;
                q4_sam_edge_t *ne = (q4_sam_edge_t *)realloc(s->edges, (size_t)nc * sizeof(q4_sam_edge_t));
                if (!ne) return -1;
                s->edges = ne;
                s->cap_edges = nc;
            }
            if ((s->n_edges + 1) * 2 >= s->ht_cap) {
                if (q4_sam_rehash(s, s->ht_cap * 2) != 0) return -1;
                slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
                while (s->ht[slot] >= 0) slot = (slot + 1u) & (uint32_t)s->ht_mask;
            }
            int32_t idx = s->n_edges++;
            s->edges[idx].from = from;
            s->edges[idx].tok  = tok;
            s->edges[idx].to   = to;
            s->edges[idx].next = s->nodes[from].head_edge;
            s->nodes[from].head_edge = idx;
            s->ht[slot] = idx;
            return 0;
        }
        if (s->edges[ei].from == from && s->edges[ei].tok == tok) {
            s->edges[ei].to = to;
            return 0;
        }
        slot = (slot + 1u) & (uint32_t)s->ht_mask;
    }
}

static inline int q4_sam_ensure_nodes(q4_sam_t *s, int need) {
    if (s->n_nodes + need <= s->cap_nodes) return 0;
    int nc = s->cap_nodes * 2;
    while (nc < s->n_nodes + need && nc < Q4_SAM_MAX_NODES) nc *= 2;
    if (nc > Q4_SAM_MAX_NODES) nc = Q4_SAM_MAX_NODES;
    if (s->n_nodes + need > nc) return -1;
    q4_sam_node_t *nn = (q4_sam_node_t *)realloc(s->nodes, (size_t)nc * sizeof(q4_sam_node_t));
    if (!nn) return -1;
    s->nodes = nn;
    s->cap_nodes = nc;
    return 0;
}

static inline void q4_sam_push(q4_sam_t *s, int32_t tok) {
    if (!s || !s->enabled || !s->hist) return;

    /* Grow history buffer (if at cap, compact by keeping latest half so PL stays valid) */
    if (s->hist_len >= s->hist_cap) {
        if (s->hist_cap < Q4_SAM_MAX_HIST) {
            int nc = s->hist_cap * 2;
            if (nc > Q4_SAM_MAX_HIST) nc = Q4_SAM_MAX_HIST;
            int32_t *nh = (int32_t *)realloc(s->hist, (size_t)nc * sizeof(int32_t));
            if (nh) {
                s->hist = nh;
                s->hist_cap = nc;
            }
        }
        if (s->hist_len >= s->hist_cap) {
            /* Keep latest 64K tokens and rebuild lightweight PL table */
            int keep = s->hist_cap / 2;
            memmove(s->hist, s->hist + (s->hist_len - keep), (size_t)keep * sizeof(int32_t));
            s->hist_len = keep;
            s->sam_frozen = 1;
            s->last_match_len = 0;
            s->last_match_endpos = -1;
            memset(s->pl_tbl, 0xFF, (size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
            for (int p = 2; p < s->hist_len; p++) {
                uint32_t set = q4_sam_hash3(s->hist[p - 2], s->hist[p - 1], s->hist[p]) & (Q4_SAM_PL_SETS - 1u);
                int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
                w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = p;
            }
        }
    }

    int32_t pos = s->hist_len;

    /* 1. Walk running SAM match BEFORE extending with `tok` so endpos is guaranteed < pos */
    if (!s->sam_frozen) {
        int32_t ms = s->match_st;
        int32_t ml = s->match_len;
        int32_t nxt = -1;
        while (ms >= 0) {
            nxt = q4_sam_find_edge(s, ms, tok);
            if (nxt >= 0) break;
            ms = s->nodes[ms].link;
            if (ms >= 0) ml = s->nodes[ms].len;
        }
        if (nxt >= 0) {
            ms = nxt;
            ml += 1;
        } else {
            ms = 0;
            ml = 0;
        }
        s->match_st = ms;
        s->match_len = ml;
        s->last_match_len = ml;
        s->last_match_endpos = (ms > 0) ? s->nodes[ms].endpos : -1;
    } else {
        s->last_match_len = 0;
        s->last_match_endpos = -1;
    }

    /* 2. Append to history */
    s->hist[pos] = tok;
    s->hist_len = pos + 1;

    /* 3. Index previous 3-gram [pos-3, pos-2, pos-1] -> pos-1 into Prompt-Lookup BEFORE
     *    querying [pos-2, pos-1, pos], so table entries are strictly < pos! */
    if (pos >= 3) {
        int32_t prev_end = pos - 1;
        uint32_t set = q4_sam_hash3(s->hist[prev_end - 2], s->hist[prev_end - 1], s->hist[prev_end]) & (Q4_SAM_PL_SETS - 1u);
        int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
        w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = prev_end;
    }

    /* 4. Extend SAM with `tok` at position `pos` */
    if (!s->sam_frozen) {
        if (q4_sam_ensure_nodes(s, 2) != 0) {
            s->sam_frozen = 1;
            return;
        }
        int32_t cur = s->n_nodes++;
        s->nodes[cur].link = 0;
        s->nodes[cur].len = s->nodes[s->last_st].len + 1;
        s->nodes[cur].endpos = pos;
        s->nodes[cur].head_edge = -1;

        int32_t p = s->last_st;
        while (p >= 0 && q4_sam_find_edge(s, p, tok) < 0) {
            if (q4_sam_set_edge(s, p, tok, cur) != 0) {
                s->sam_frozen = 1;
                return;
            }
            p = s->nodes[p].link;
        }
        if (p < 0) {
            s->nodes[cur].link = 0;
        } else {
            int32_t q = q4_sam_find_edge(s, p, tok);
            if (s->nodes[p].len + 1 == s->nodes[q].len) {
                s->nodes[cur].link = q;
            } else {
                int32_t cl = s->n_nodes++;
                s->nodes[cl].len = s->nodes[p].len + 1;
                s->nodes[cl].link = s->nodes[q].link;
                s->nodes[cl].endpos = s->nodes[q].endpos;
                s->nodes[cl].head_edge = -1;
                /* Copy outgoing edges of q to cl */
                for (int32_t ei = s->nodes[q].head_edge; ei >= 0; ei = s->edges[ei].next) {
                    int32_t etok = s->edges[ei].tok;
                    int32_t eto  = s->edges[ei].to;
                    if (q4_sam_set_edge(s, cl, etok, eto) != 0) {
                        s->sam_frozen = 1;
                        return;
                    }
                }
                while (p >= 0 && q4_sam_find_edge(s, p, tok) == q) {
                    if (q4_sam_set_edge(s, p, tok, cl) != 0) {
                        s->sam_frozen = 1;
                        return;
                    }
                    p = s->nodes[p].link;
                }
                s->nodes[q].link = cl;
                s->nodes[cur].link = cl;
                /* Maintain exact running match_st invariant across state split */
                if (s->match_st == q && s->match_len <= s->nodes[cl].len) {
                    s->match_st = cl;
                }
            }
        }
        s->last_st = cur;

        /* Bounded O(1) recency refresh along suffix link ancestors */
        int32_t anc = s->nodes[cur].link;
        for (int hops = 0; hops < Q4_SAM_ENDPOS_HOPS && anc > 0; hops++) {
            s->nodes[anc].endpos = pos;
            anc = s->nodes[anc].link;
        }
    }
}

static inline void q4_sam_push_batch(q4_sam_t *s, const int32_t *toks, int n) {
    if (!s || !s->enabled || !toks || n <= 0) return;
    for (int i = 0; i < n; i++) q4_sam_push(s, toks[i]);
}

/* Synchronize with a full prompt prefix (incremental append on multi-turn prefix hit,
 * clean reset + rebuild on new session / diverged prefix). */
static inline void q4_sam_sync_prefix(q4_sam_t *s, const int32_t *ids, int n_ids) {
    if (!s || !s->enabled || !ids || n_ids <= 0) return;
    if (s->hist_len > 0 && s->hist_len <= n_ids &&
        memcmp(s->hist, ids, (size_t)s->hist_len * sizeof(int32_t)) == 0) {
        q4_sam_push_batch(s, ids + s->hist_len, n_ids - s->hist_len);
    } else {
        q4_sam_reset_state(s);
        q4_sam_push_batch(s, ids, n_ids);
    }
}

/* Query SAM + 4-way 3-gram Prompt-Lookup for up to `max_k` draft tokens.
 * `min_match_override` > 0 raises the cold-entry match threshold (used by neural preemption gating).
 * Returns number of proposed drafts (0 .. max_k).
 * Guaranteed zero-weight, O(1), and strictly bounded by stop tokens. */
static inline int q4_sam_draft_ex(q4_sam_t *s, int32_t *out_drafts, int max_k, int min_match_override) {
    if (!s || !s->enabled || !s->hist || s->hist_len < 4) return 0;
    if (s->cooldown > 0) {
        s->cooldown--;
        return 0;
    }

    int limit = s->max_k;
    if (max_k < limit) limit = max_k;
    if (limit > Q4_SAM_MAX_DRAFT) limit = Q4_SAM_MAX_DRAFT;
    if (limit <= 0) return 0;

    int32_t cur_pos = s->hist_len - 1;
    int32_t best_len = 0;
    int32_t best_end = -1;
    int from_pl = 0;

    /* Precision-first threshold: require full `min_match` (or neural preemption floor) on cold entry
     * so we never interrupt hot neural MTP on short coincidental phrases; relax by 1 (min 3) once in
     * a confirmed verbatim-copy streak! */
    int req_match = s->min_match;
    if (s->streak == 0 && min_match_override > req_match) req_match = min_match_override;
    if (s->streak >= 1 && req_match > 3) req_match -= 1;

    /* Candidate 1: Online Suffix Automaton (exact longest earlier suffix) */
    if (!s->sam_frozen && s->last_match_len >= req_match &&
        s->last_match_endpos >= 0 && s->last_match_endpos + 1 < cur_pos) {
        best_len = s->last_match_len;
        best_end = s->last_match_endpos;
    }

    /* Candidate 2: 4-way 3-gram Prompt-Lookup (handles >32K prompts + recency ties) */
    if (cur_pos >= 3) {
        int32_t t0 = s->hist[cur_pos - 2];
        int32_t t1 = s->hist[cur_pos - 1];
        int32_t t2 = s->hist[cur_pos];
        uint32_t set = q4_sam_hash3(t0, t1, t2) & (Q4_SAM_PL_SETS - 1u);
        const int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
        for (int i = 0; i < Q4_SAM_PL_WAYS; i++) {
            int32_t pos = w[i];
            if (pos < 2 || pos + 1 >= cur_pos) continue;
            if (s->hist[pos] == t2 && s->hist[pos - 1] == t1 && s->hist[pos - 2] == t0) {
                int32_t mlen = 3;
                while (mlen < 16 && pos - mlen >= 0 && cur_pos - mlen >= 0 &&
                       s->hist[pos - mlen] == s->hist[cur_pos - mlen]) {
                    mlen++;
                }
                if (mlen >= req_match &&
                    (mlen > best_len || (mlen == best_len && pos > best_end))) {
                    best_len = mlen;
                    best_end = pos;
                    from_pl = 1;
                }
            }
        }
    }

    if (best_len < req_match || best_end < 0) return 0;

    /* Adaptive draft horizon to protect MoE NVMe bandwidth:
     * - Cold entry (streak == 0): cap to K=2 (B=3) so there is zero extra B=4 cold-expert penalty
     * - Hot verbatim streak (streak >= 1): unleash full `limit` (K=3 -> B=4, 21+ tok/s!) */
    int eff_k = limit;
    if (s->streak == 0 && eff_k > 2) {
        eff_k = 2;
    }

    int n_out = 0;
    for (int k = 0; k < eff_k; k++) {
        int32_t src_idx = best_end + 1 + k;
        if (src_idx >= cur_pos) break;
        int32_t dt = s->hist[src_idx];
        out_drafts[n_out++] = dt;
        if (q4_sam_is_stop_tok(dt)) break;
    }
    if (n_out > 0 && from_pl) s->pl_hits++;
    return n_out;
}

static inline int q4_sam_draft(q4_sam_t *s, int32_t *out_drafts, int max_k) {
    return q4_sam_draft_ex(s, out_drafts, max_k, 0);
}

static inline void q4_sam_feedback(q4_sam_t *s, int n_drafted, int n_accepted) {
    if (!s || !s->enabled || n_drafted <= 0) return;
    s->sam_rounds++;
    s->sam_drafts += (uint64_t)n_drafted;
    s->sam_accepted += (uint64_t)n_accepted;
    if (n_accepted == 0) {
        s->sam_zero_acc++;
        s->streak = 0;
        s->cooldown = s->miss_cooldown;
    } else {
        s->streak++;
        s->cooldown = 0;
    }
}

#endif /* QWEN4_SAM_H */
