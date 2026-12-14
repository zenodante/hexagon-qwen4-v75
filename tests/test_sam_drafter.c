#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/qwen4_sam.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void test_basic_exact_match(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 3, 6) == 0);

    int32_t prompt[] = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    q4_sam_push_batch(&sam, prompt, (int)(sizeof(prompt) / sizeof(prompt[0])));

    int32_t drafts[4] = {0};
    /* Cold 3-gram hit -> adaptive K=2 */
    int n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2);
    assert(drafts[0] == 40 && drafts[1] == 50);

    /* Simulate acceptance + streak -> next hit allows K=3 */
    q4_sam_feedback(&sam, n, 2);
    q4_sam_push(&sam, 40);
    q4_sam_push(&sam, 50);
    n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 3);
    assert(drafts[0] == 60 && drafts[1] == 70 && drafts[2] == 80);

    q4_sam_free(&sam);
    printf("[PASS] test_basic_exact_match\n");
}

static void test_recency_preference(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 3, 6) == 0);

    /* First occurrence: [1,2,3] -> [100,101,102]
     * Second (more recent) occurrence: [1,2,3] -> [200,201,202] */
    int32_t seq[] = {
        1, 2, 3, 100, 101, 102, 999, 998,
        1, 2, 3, 200, 201, 202, 777, 776,
        1, 2, 3
    };
    q4_sam_push_batch(&sam, seq, (int)(sizeof(seq) / sizeof(seq[0])));

    int32_t drafts[4] = {0};
    int n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2);
    assert(drafts[0] == 200 && drafts[1] == 201);

    q4_sam_free(&sam);
    printf("[PASS] test_recency_preference\n");
}

static void test_cooldown_and_stop_tok(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 3, 4) == 0);

    int32_t seq[] = {5, 6, 7, 8, Q4_TOK_IM_END, 9, 5, 6, 7};
    q4_sam_push_batch(&sam, seq, (int)(sizeof(seq) / sizeof(seq[0])));

    int32_t drafts[4] = {0};
    /* Stop token truncates draft at IM_END (does not draft token 9 past IM_END) */
    sam.streak = 1;
    int n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2);
    assert(drafts[0] == 8 && drafts[1] == Q4_TOK_IM_END);

    /* Miss triggers cooldown for 4 calls */
    q4_sam_feedback(&sam, n, 0);
    assert(sam.streak == 0);
    for (int i = 0; i < 4; i++) {
        assert(q4_sam_draft(&sam, drafts, 3) == 0);
    }
    /* 5th call after cooldown expires should draft again */
    n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2);

    q4_sam_free(&sam);
    printf("[PASS] test_cooldown_and_stop_tok\n");
}

static void test_sync_prefix_multiturn(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 3, 6) == 0);

    int32_t turn1[] = {11, 12, 13, 14, 15, 16, 17, 18};
    q4_sam_sync_prefix(&sam, turn1, 8);
    assert(sam.hist_len == 8);

    /* Turn 2 extends Turn 1 -> incremental append */
    int32_t turn2[] = {11, 12, 13, 14, 15, 16, 17, 18, 90, 11, 12, 13};
    q4_sam_sync_prefix(&sam, turn2, 12);
    assert(sam.hist_len == 12);
    int32_t drafts[4] = {0};
    int n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2 && drafts[0] == 14 && drafts[1] == 15);

    /* Diverged prompt -> clean reset */
    int32_t turn3[] = {500, 501, 502, 503, 504, 500, 501, 502};
    q4_sam_sync_prefix(&sam, turn3, 8);
    assert(sam.hist_len == 8);
    n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 2 && drafts[0] == 503 && drafts[1] == 504);

    q4_sam_free(&sam);
    printf("[PASS] test_sync_prefix_multiturn\n");
}

/* Brute-force oracle check on random small-alphabet stream to verify SAM clone/link invariants */
static void test_random_sam_oracle(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 2, 0) == 0);
    uint32_t rng = 0x12345678u;
    int32_t buf[512];
    for (int i = 0; i < 512; i++) {
        rng = rng * 1664525u + 1013904223u;
        int32_t tok = (int32_t)((rng >> 24) % 7u) + 1;
        buf[i] = tok;
        q4_sam_push(&sam, tok);

        /* Compute exact longest earlier suffix by brute force */
        int oracle_len = 0;
        for (int p = 0; p < i; p++) {
            int l = 0;
            while (p - l >= 0 && buf[p - l] == buf[i - l]) l++;
            if (l > oracle_len) oracle_len = l;
        }
        assert(sam.last_match_len == oracle_len);
        if (oracle_len > 0) {
            int ep = sam.last_match_endpos;
            assert(ep >= oracle_len - 1 && ep < i);
            for (int l = 0; l < oracle_len; l++) {
                assert(buf[ep - l] == buf[i - l]);
            }
        }
    }
    q4_sam_free(&sam);
    printf("[PASS] test_random_sam_oracle (512 steps 100%% exact vs brute-force)\n");
}

/* Stress test > 90K tokens (exceeds SAM node cap -> verifies graceful Prompt-Lookup fallback) + timing */
static void test_long_context_and_speed(void) {
    q4_sam_t sam;
    assert(q4_sam_init(&sam, 3, 3, 6) == 0);

    const int N = 90000;
    int32_t *seq = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    assert(seq != NULL);
    uint32_t rng = 0xdeadbeefu;
    for (int i = 0; i < N; i++) {
        rng = rng * 1664525u + 1013904223u;
        seq[i] = (int32_t)((rng >> 16) % 50000u) + 10;
    }
    /* Inject a known repeating code-like block near the end (after SAM freeze) */
    int32_t block[] = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008};
    memcpy(seq + N - 200, block, sizeof(block));
    memcpy(seq + N - 5, block, 5 * sizeof(int32_t));

    double t0 = now_us();
    q4_sam_push_batch(&sam, seq, N);
    double dt_us = now_us() - t0;

    int32_t drafts[4] = {0};
    double q0 = now_us();
    int n = q4_sam_draft(&sam, drafts, 3);
    double q_us = now_us() - q0;

    assert(sam.sam_frozen == 1);
    assert(n == 2); /* Cold entry capped at K=2 to protect MoE NVMe fan-out */
    assert(drafts[0] == 1006 && drafts[1] == 1007);
    assert(sam.pl_hits == 1);

    /* After 1 confirmed hit (streak >= 1), full K=3 unlocks */
    q4_sam_feedback(&sam, n, 2);
    n = q4_sam_draft(&sam, drafts, 3);
    assert(n == 3 && drafts[0] == 1006 && drafts[1] == 1007 && drafts[2] == 1008);
    printf("[PASS] test_long_context_and_speed: %d toks pushed in %.2f ms (%.2f us/tok), frozen=%d, query=%.2f us, pl_hits=%llu\n",
           N, dt_us / 1000.0, dt_us / N, sam.sam_frozen, q_us, (unsigned long long)sam.pl_hits);

    free(seq);
    q4_sam_free(&sam);
}

int main(void) {
    test_basic_exact_match();
    test_recency_preference();
    test_cooldown_and_stop_tok();
    test_sync_prefix_multiturn();
    test_random_sam_oracle();
    test_long_context_and_speed();
    printf("ALL SAM DRAFTER TESTS PASSED!\n");
    return 0;
}
