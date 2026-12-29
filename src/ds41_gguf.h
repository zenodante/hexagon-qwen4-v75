#ifndef DS41_GGUF_H
#define DS41_GGUF_H

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "ds41_quants.h"

/* Minimal zero-dependency GGUF v3 multi-shard index loader for DeepSeek-V4.1-Flash-1214.
 * Maps every routed expert slice (layer, expert_id, gate/up/down) directly to its
 * exact byte offset inside the unmodified GGUF shard file (0 extra disk space!). */

#define DS41_N_LAYERS  40
#define DS41_N_EXPERTS 384
#define DS41_H         5120
#define DS41_MOE_INTER 2304
#define DS41_MAX_SHARDS 8
#define DS41_MAX_TENSORS 2048

typedef struct {
    char     name[96];
    uint32_t ndim;
    uint64_t dims[4];
    uint32_t qtype;
    int      shard_idx;
    uint64_t abs_offset; /* byte offset from start of shard file */
    uint64_t nbytes;
} ds41_tensor_loc_t;

typedef struct {
    int      shard_idx;
    uint32_t qtype;
    uint64_t base_offset; /* byte offset of expert 0 in shard file */
    uint64_t exp_stride;  /* exact byte size of 1 expert matrix (2.58-3.41 MB) */
} ds41_exp_bank_t;

typedef struct {
    int n_shards;
    int fds_direct[DS41_MAX_SHARDS];
    int fds_buf[DS41_MAX_SHARDS];
    char shard_paths[DS41_MAX_SHARDS][512];
    int engram_fd_direct;
    uint64_t engram_data_off;
    uint64_t engram_nrows;

    int n_tensors;
    ds41_tensor_loc_t tensors[DS41_MAX_TENSORS];

    /* [layer][0=gate, 1=up, 2=down] */
    ds41_exp_bank_t exp_banks[DS41_N_LAYERS][3];
} ds41_gguf_index_t;

static int ds41_read_u32(FILE *f, uint32_t *out) { return fread(out, 4, 1, f) == 1 ? 0 : -1; }
static int ds41_read_u64(FILE *f, uint64_t *out) { return fread(out, 8, 1, f) == 1 ? 0 : -1; }

static int ds41_read_str(FILE *f, char *buf, size_t cap) {
    uint64_t n = 0;
    if (ds41_read_u64(f, &n) != 0) return -1;
    size_t keep = (n < cap - 1) ? (size_t)n : (cap - 1);
    if (keep > 0 && fread(buf, 1, keep, f) != keep) return -1;
    buf[keep] = '\0';
    if (n > keep) {
        if (fseeko(f, (off_t)(n - keep), SEEK_CUR) != 0) return -1;
    }
    return 0;
}

static int ds41_skip_kv_val(FILE *f, uint32_t vt) {
    static const size_t sz_tbl[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vt <= 12 && sz_tbl[vt] > 0) {
        return fseeko(f, (off_t)sz_tbl[vt], SEEK_CUR);
    }
    if (vt == 8) {
        uint64_t n = 0;
        if (ds41_read_u64(f, &n) != 0) return -1;
        return fseeko(f, (off_t)n, SEEK_CUR);
    }
    if (vt == 9) {
        uint32_t at = 0;
        uint64_t alen = 0;
        if (ds41_read_u32(f, &at) != 0 || ds41_read_u64(f, &alen) != 0) return -1;
        if (at <= 12 && sz_tbl[at] > 0) {
            return fseeko(f, (off_t)(sz_tbl[at] * alen), SEEK_CUR);
        }
        for (uint64_t i = 0; i < alen; i++) {
            if (ds41_skip_kv_val(f, at) != 0) return -1;
        }
        return 0;
    }
    return -1;
}

static int ds41_gguf_add_shard(ds41_gguf_index_t *idx, const char *path, int is_engram) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        ds41_read_u32(f, &ver) != 0 || ds41_read_u64(f, &n_tensors) != 0 ||
        ds41_read_u64(f, &n_kv) != 0) {
        fclose(f);
        return -1;
    }

    uint64_t alignment = 32;
    char kbuf[128];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (ds41_read_str(f, kbuf, sizeof(kbuf)) != 0 || ds41_read_u32(f, &vt) != 0) {
            fclose(f);
            return -1;
        }
        if (strcmp(kbuf, "general.alignment") == 0 && vt == 4) {
            uint32_t al = 32;
            if (ds41_read_u32(f, &al) != 0) { fclose(f); return -1; }
            alignment = al;
        } else {
            if (ds41_skip_kv_val(f, vt) != 0) { fclose(f); return -1; }
        }
    }

    int start_t = idx->n_tensors;
    int sidx = is_engram ? -1 : idx->n_shards;
    for (uint64_t i = 0; i < n_tensors; i++) {
        char tname[96];
        uint32_t nd = 0, qt = 0;
        uint64_t dims[4] = {1, 1, 1, 1}, off = 0;
        if (ds41_read_str(f, tname, sizeof(tname)) != 0 || ds41_read_u32(f, &nd) != 0) {
            fclose(f); return -1;
        }
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dv = 0;
            if (ds41_read_u64(f, &dv) != 0) { fclose(f); return -1; }
            if (d < 4) dims[d] = dv;
        }
        if (ds41_read_u32(f, &qt) != 0 || ds41_read_u64(f, &off) != 0) {
            fclose(f); return -1;
        }
        if (is_engram) {
            if (strstr(tname, "per_layer_token_embd") != NULL) {
                idx->engram_nrows = dims[1];
                idx->engram_data_off = off; /* adjusted below */
            }
            continue;
        }
        if (idx->n_tensors < DS41_MAX_TENSORS) {
            ds41_tensor_loc_t *t = &idx->tensors[idx->n_tensors++];
            snprintf(t->name, sizeof(t->name), "%s", tname);
            t->ndim = nd;
            memcpy(t->dims, dims, sizeof(dims));
            t->qtype = qt;
            t->shard_idx = sidx;
            t->abs_offset = off;
            uint64_t rows = (nd >= 2 ? dims[1] : 1) * (nd >= 3 ? dims[2] : 1);
            t->nbytes = ds41_type_row_bytes((int)qt, (int64_t)dims[0]) * rows;
        }
    }

    off_t hdr_end = ftello(f);
    uint64_t data_base = ((uint64_t)hdr_end + alignment - 1u) & ~(alignment - 1u);
    fclose(f);

    if (is_engram) {
        idx->engram_data_off += data_base;
        idx->engram_fd_direct = open(path, O_RDONLY | O_DIRECT);
        return 0;
    }

    snprintf(idx->shard_paths[sidx], sizeof(idx->shard_paths[sidx]), "%s", path);
    idx->fds_direct[sidx] = open(path, O_RDONLY | O_DIRECT);
    idx->fds_buf[sidx]    = open(path, O_RDONLY);
    idx->n_shards++;

    for (int i = start_t; i < idx->n_tensors; i++) {
        ds41_tensor_loc_t *t = &idx->tensors[i];
        t->abs_offset += data_base;
        int lid = -1;
        char suffix[64];
        if (sscanf(t->name, "blk.%d.%63s", &lid, suffix) == 2 && lid >= 0 && lid < DS41_N_LAYERS) {
            int kind = -1;
            if (strcmp(suffix, "ffn_gate_exps.weight") == 0) kind = 0;
            else if (strcmp(suffix, "ffn_up_exps.weight") == 0) kind = 1;
            else if (strcmp(suffix, "ffn_down_exps.weight") == 0) kind = 2;
            if (kind >= 0 && t->ndim == 3 && t->dims[2] == DS41_N_EXPERTS) {
                ds41_exp_bank_t *eb = &idx->exp_banks[lid][kind];
                eb->shard_idx   = sidx;
                eb->qtype       = t->qtype;
                eb->base_offset = t->abs_offset;
                eb->exp_stride  = ds41_type_row_bytes((int)t->qtype, (int64_t)t->dims[0]) * t->dims[1];
            }
        }
    }
    return 0;
}

static inline int ds41_gguf_open_dir(ds41_gguf_index_t *idx, const char *dir) {
    memset(idx, 0, sizeof(*idx));
    idx->engram_fd_direct = -1;
    for (int i = 0; i < DS41_MAX_SHARDS; i++) { idx->fds_direct[i] = -1; idx->fds_buf[i] = -1; }
    for (int l = 0; l < DS41_N_LAYERS; l++)
        for (int k = 0; k < 3; k++) idx->exp_banks[l][k].shard_idx = -1;

    char path[512];
    int loaded = 0;
    for (int s = 1; s <= 5; s++) {
        snprintf(path, sizeof(path),
                 "%s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-%05d-of-00005.gguf", dir, s);
        if (access(path, R_OK) == 0) {
            if (ds41_gguf_add_shard(idx, path, 0) == 0) loaded++;
        }
    }
    snprintf(path, sizeof(path), "%s/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", dir);
    if (access(path, R_OK) == 0) {
        ds41_gguf_add_shard(idx, path, 1);
    }
    return loaded;
}

static inline void ds41_gguf_close(ds41_gguf_index_t *idx) {
    for (int i = 0; i < idx->n_shards; i++) {
        if (idx->fds_direct[i] >= 0) close(idx->fds_direct[i]);
        if (idx->fds_buf[i] >= 0) close(idx->fds_buf[i]);
    }
    if (idx->engram_fd_direct >= 0) close(idx->engram_fd_direct);
}

#endif /* DS41_GGUF_H */
