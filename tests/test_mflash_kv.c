#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define Q4_FA_NUM         10
#define Q4_KV_PAGE_TOKENS 32
#define Q4_KV_MAX_PAGES   4096

typedef struct {
    uint8_t bytes[20480];
} kv_page_t;

#include "../src/qwen4_mflash_kv.h"

static uint32_t page_pattern(int fi, int pg, int idx) {
    return (uint32_t)(fi * 1000003u ^ pg * 9176u ^ idx * 2654435761u);
}

int main(void) {
    kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES];
    memset(fa_pages, 0, sizeof(fa_pages));

    /* Budget = 12 MiB -> ~614 slots (10 layers x 120 pages = 1,200 pages -> forces ~50% spill!) */
    q4_mflash_pool_t pool;
    if (q4_mflash_init(&pool, 12, "/tmp") != 0) {
        fprintf(stderr, "FAIL: q4_mflash_init\n");
        return 1;
    }

    const int n_pgs = 120;
    for (int pg = 0; pg < n_pgs; pg++) {
        int cur_pos = (pg + 1) * Q4_KV_PAGE_TOKENS;
        for (int fi = 0; fi < Q4_FA_NUM; fi++) {
            kv_page_t *p = q4_mflash_ensure_write(&pool, fa_pages, fi, pg, cur_pos, 42ULL);
            if (!p) { fprintf(stderr, "FAIL: ensure_write fi=%d pg=%d\n", fi, pg); return 1; }
            uint32_t *w = (uint32_t *)p->bytes;
            for (int i = 0; i < 64; i++) w[i] = page_pattern(fi, pg, i);
            w[5119] = page_pattern(fi, pg, 5119);
        }
    }

    if (pool.used_slots > pool.max_slots || pool.evicts_dirty == 0) {
        fprintf(stderr, "FAIL: used=%d max=%d evicts_dirty=%llu\n",
                pool.used_slots, pool.max_slots, (unsigned long long)pool.evicts_dirty);
        return 1;
    }

    /* Verify page 0 and recent 16 pages stayed pinned in RAM */
    for (int fi = 0; fi < Q4_FA_NUM; fi++) {
        if (!fa_pages[fi][0]) { fprintf(stderr, "FAIL: sink page 0 evicted fi=%d\n", fi); return 1; }
        for (int pg = n_pgs - 15; pg < n_pgs; pg++) {
            if (!fa_pages[fi][pg]) { fprintf(stderr, "FAIL: recent page %d evicted fi=%d\n", pg, fi); return 1; }
        }
    }

    /* Simulate QSA prefetching 32 cold pages across layers via q4_mflash_prefetch_qsa_blocks and verify 0-byte corruption */
    int32_t qsa_blks[64];
    for (int i = 0; i < 64; i++) qsa_blks[i] = (1 + (i % 32) * 3) * 8 + (i & 7);
    int cur_pos = n_pgs * Q4_KV_PAGE_TOKENS;
    for (int round = 0; round < 3; round++) {
        for (int fi = 0; fi < Q4_FA_NUM; fi++) {
            q4_mflash_prefetch_qsa_blocks(&pool, fa_pages, fi, qsa_blks, 64, cur_pos, 42ULL);
            for (int i = 0; i < 32; i++) {
                int pg = 1 + i * 3;
                const kv_page_t *p = fa_pages[fi][pg];
                if (!p) { fprintf(stderr, "FAIL: prefetched page NULL fi=%d pg=%d\n", fi, pg); return 1; }
                const uint32_t *w = (const uint32_t *)p->bytes;
                for (int k = 0; k < 64; k++) {
                    if (w[k] != page_pattern(fi, pg, k)) {
                        fprintf(stderr, "FAIL: data mismatch fi=%d pg=%d k=%d\n", fi, pg, k);
                        return 1;
                    }
                }
                if (w[5119] != page_pattern(fi, pg, 5119)) {
                    fprintf(stderr, "FAIL: tail mismatch fi=%d pg=%d\n", fi, pg);
                    return 1;
                }
            }
            q4_mflash_unpin_all(&pool);
        }
    }

    /* Force clean eviction by touching a second disjoint cold set */
    int32_t qsa_blks2[32];
    for (int i = 0; i < 32; i++) qsa_blks2[i] = (2 + i * 3) * 8;
    for (int fi = 0; fi < Q4_FA_NUM; fi++) {
        q4_mflash_prefetch_qsa_blocks(&pool, fa_pages, fi, qsa_blks2, 32, cur_pos, 42ULL);
        q4_mflash_unpin_all(&pool);
    }
    if (pool.evicts_clean == 0) {
        fprintf(stderr, "FAIL: expected clean evictions > 0\n");
        return 1;
    }

    printf("MFLASH_KV PASS: slots=%d/%d hits=%llu misses=%llu evict_dirty=%llu evict_clean=%llu\n",
           pool.used_slots, pool.max_slots,
           (unsigned long long)pool.hits, (unsigned long long)pool.misses,
           (unsigned long long)pool.evicts_dirty, (unsigned long long)pool.evicts_clean);
    q4_mflash_destroy(&pool, fa_pages);
    return 0;
}
