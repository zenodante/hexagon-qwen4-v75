/* Standalone FastRPC experiment. No model inputs, no production DSP changes.
 * 32 tokens x 32 output rows, one g64 dot product each. */
#include <stdint.h>
#include <stddef.h>

typedef union {
    struct { void *ptr; size_t size; } buf;
    uint64_t handle;
} probe_arg;

enum { N = 32, K = 64, ELEMENTS = N*N, PLANES = 3, REPEAT = 4096 };
typedef struct {
    int stage, rc;
    unsigned vtcm_bytes, ticks, combined_ticks, turbo;
    int32_t restored[ELEMENTS];
    uint16_t results[PLANES+1][ELEMENTS];
} probe_out;

/* Asymmetric patterns catch transposition. Include worst-case dot products. */
static unsigned mix(unsigned v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
static int activation(int b, int k, unsigned seed) {
    if (b < 2) return b ? 127 : -128;
    return (int)(mix(b*K+k+seed*N*K) & 255) - 128;
}
static int weight(int n, int k, unsigned seed) {
    if (n == 0) return 15;
    return mix(0x80000000u+n*K+k+seed*N*K) & 15;
}

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <HAP_power.h>
#include <HAP_compute_res.h>

extern uint64_t qurt_sysclock_get_hw_ticks(void);
static int power_client;

/* Exact binary16 encoding of a small integer. */
static uint16_t half_int(int x) {
    if (!x) return 0;
    unsigned mag = x < 0 ? -x : x;
    int bit = 31 - __builtin_clz(mag);
    return (x < 0 ? 0x8000 : 0) | ((bit + 15) << 10) | ((mag << (10-bit)) & 1023);
}
static int tile_index(int row, int k) {
    return (k / 32) * 1024 + (row / 2) * 64 + (k % 32) * 2 + row % 2;
}
static inline void dot(const uint16_t *a, const uint16_t *w, uint16_t *y) {
    __asm__ volatile(
        "mxclracc.hf\n"
        "{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }\n"
        "mxmem(%3,%4):after.hf = acc\n"
        :: "r"(a), "r"(w), "r"(4095), "r"(y), "r"(0) : "memory");
}
static void evaluate(uint16_t *a, probe_out *out, unsigned seed) {
    uint16_t *w = a + (PLANES+1)*N*K;
    uint16_t *centered = w + N*K;
    uint16_t *y = centered + N*K;
    uint16_t *bias = y + (PLANES+1)*ELEMENTS;
    for (int i = 0; i < 128; i++) bias[i] = (i < 64 && !(i & 1)) ? 0x3c00 : 0;
    int correction[N] = {0};
    for (int r = 0; r < N; r++) {
        for (int k = 0; k < K; k++) {
            int x = activation(r,k,seed);
            int idx = tile_index(r,k);
            int wi = tile_index(k%32,r) + 1024*(k/32);
            w[wi] = half_int(weight(r,k,seed));
            centered[wi] = half_int(weight(r,k,seed)-8);
            correction[r] += 8*x;
            a[idx] = half_int(x);
            /* Balanced radix 7 with centered Q4 keeps each partial within 64*3*8 = 1536.
             * FP16 cannot represent every integer in the unsplit dot. */
            for (int p = 1; p <= PLANES; p++) {
                int d = x % 7;
                if (d > 3) d -= 7;
                if (d < -3) d += 7;
                a[p*N*K + idx] = half_int(d);
                x = (x-d)/7;
            }
        }
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias) : "memory");
    dot(a,w,y);
    uint64_t start = qurt_sysclock_get_hw_ticks();
    for (int j = 0; j < REPEAT; j++)
        for (int p = 1; p <= PLANES; p++)
            dot(a+p*N*K, centered, y+p*ELEMENTS);
    out->ticks = (uint32_t)(qurt_sysclock_get_hw_ticks()-start);
    /* Each crouton vector interleaves two rows. Widen even and odd halves
     * directly into two rows of int32, restoring the removed 8*sum(x). */
    HVX_Vector *dst = (HVX_Vector *)(a + 24576);
    start = qurt_sysclock_get_hw_ticks();
    for (int j = 0; j < REPEAT; j++) {
        for (int p = 1; p <= PLANES; p++)
            dot(a+p*N*K, centered, y+p*ELEMENTS);
        for (int r = 0; r < N; r += 2) {
            const HVX_Vector *src = (const HVX_Vector *)(y + r*N + ELEMENTS);
            /* The scalar operand supplies separate low/high halfword factors. */
            HVX_VectorPair v = Q6_Ww_vmpy_VhRh(Q6_Vh_vcvt_Vhf(src[0]), 0x00010001);
            v = Q6_Ww_vmpyacc_WwVhRh(v, Q6_Vh_vcvt_Vhf(src[16]), 0x00070007);
            v = Q6_Ww_vmpyacc_WwVhRh(v, Q6_Vh_vcvt_Vhf(src[32]), 0x00310031);
            dst[r] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(v), Q6_V_vsplat_R(correction[r]));
            dst[r+1] = Q6_Vw_vadd_VwVw(Q6_V_hi_W(v), Q6_V_vsplat_R(correction[r+1]));
        }
        __asm__ volatile("" ::: "memory");
    }
    out->combined_ticks = (uint32_t)(qurt_sysclock_get_hw_ticks()-start);
    for (int i = 0; i < ELEMENTS; i++) out->restored[i] = ((const int32_t *)dst)[i];
    for (int p = 0; p <= PLANES; p++)
        for (int r = 0; r < N; r++)
            for (int n = 0; n < N; n++)
                out->results[p][r*N+n] = y[p*ELEMENTS+tile_index(r,n)];
}

static void run_probe(probe_out *out, unsigned seed) {
    compute_res_attr_t attr;
    HAP_power_request_t power = {0};
    power.type = HAP_power_set_HMX_v2;
    power.hmx_v2.set_power = power.hmx_v2.power_up = power.hmx_v2.set_clock = 1;
    power.hmx_v2.min_corner = power.hmx_v2.target_corner = power.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_TUR;
    power.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    out->stage = 1;
    out->turbo = HAP_power_set(&power_client,&power) == 0;
    if (!out->turbo) {
        power.type = HAP_power_set_HMX;
        power.hmx.power_up = 1;
        if ((out->rc = HAP_power_set(&power_client,&power))) return;
    }
    unsigned ctx = 0;
    void *vtcm = NULL;
    out->stage = 2;
    if ((out->rc = HAP_compute_res_attr_init(&attr)) ||
        (out->rc = HAP_compute_res_attr_set_hmx_param(&attr,1)) ||
        (out->rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr,262144,262144,262144))) goto down;
    out->stage = 3;
    ctx = HAP_compute_res_acquire(&attr,500000);
    if (!ctx) { out->rc = -1; goto down; }
    out->stage = 4;
    if ((out->rc = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr,&vtcm,&out->vtcm_bytes))) goto release;
    if (!vtcm || ((uintptr_t)vtcm & 4095) || out->vtcm_bytes < 65536) { out->rc = -2; goto release; }
    out->stage = 5;
    /* QuRT on v75 manages 128-byte HVX contexts automatically. */
    if ((out->rc = HAP_compute_res_hmx_lock(ctx))) goto release;
    evaluate(vtcm,out,seed);
    out->stage = 6;
    out->rc = HAP_compute_res_hmx_unlock(ctx);
release:
    HAP_compute_res_release(ctx);
down:
    if (out->turbo) {
        power.hmx_v2.power_up = 0;
        power.hmx_v2.set_clock = 0;
    } else power.hmx.power_up = 0;
    HAP_power_set(&power_client,&power);
}

int q4_hmx_probe_handle_invoke(uint64_t h, uint32_t sc, probe_arg *args) {
    (void)h;
    unsigned method = (sc>>24)&31;
    if (method == 0 && (sc&15) == 1) {
        args[((sc>>16)&255)+((sc>>8)&255)+((sc>>4)&15)].handle = 1;
        return 0;
    }
    if (method == 1) return 0;
    if (sc != 0x02010100 || args[0].buf.size < 4 || args[1].buf.size < sizeof(probe_out)) return -1;
    run_probe(args[1].buf.ptr, *(unsigned *)args[0].buf.ptr);
    return 0;
}
#else
#include <stdio.h>
#include <dlfcn.h>
#include <string.h>
static float from_half(uint16_t bits) {
    __fp16 f;
    memcpy(&f,&bits,2);
    return f;
}
static int check(const probe_out *o, unsigned seed) {
    int raw_errors = 0, split_errors = 0, hvx_errors = 0;
    for (int i = 0; i < ELEMENTS; i++) {
        int ref = 0;
        for (int k = 0; k < K; k++) ref += activation(i/N,k,seed)*weight(i%N,k,seed);
        float split = 0;
        for (int p = PLANES; p > 0; p--) split = 7*split + from_half(o->results[p][i]);
        for (int k = 0; k < K; k++) split += 8*activation(i/N,k,seed);
        if (o->restored[i] != ref && ++hvx_errors <= 2)
            fprintf(stderr,"index=%d ref=%d hvx=%d\n", i, ref, o->restored[i]);
        raw_errors += from_half(o->results[0][i]) != ref;
        if (split != ref && ++split_errors <= 2)
            fprintf(stderr,"index=%d ref=%d split=%g raw=%g\n",i,ref,split,from_half(o->results[0][i]));
    }
    const double work = (double)ELEMENTS*K*REPEAT*0.0192; /* 19.2 MHz system timer */
    printf("seed=%u VTCM=%u turbo=%u raw_errors=%d split_errors=%d hvx_errors=%d n=%d "
           "ticks=%u combined_ticks=%u HMX=%.2f HMX+HVX=%.2f effective_GMAC/s\n",
           seed,o->vtcm_bytes,o->turbo,raw_errors,split_errors,hvx_errors,ELEMENTS,
           o->ticks,o->combined_ticks,work/o->ticks,work/o->combined_ticks);
    return split_errors || hvx_errors || !o->ticks || !o->combined_ticks;
}
int main(void) {
    void *lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    int (*ctrl)(uint32_t,void*,uint32_t) = dlsym(lib,"remote_session_control");
    int (*open_fn)(const char*,uint64_t*) = dlsym(lib,"remote_handle64_open");
    int (*invoke)(uint64_t,uint32_t,probe_arg*) = dlsym(lib,"remote_handle64_invoke");
    int (*close_fn)(uint64_t) = dlsym(lib,"remote_handle64_close");
    int unsigned_pd[] = {3,1};
    uint64_t h;
    if (!ctrl || !open_fn || !invoke || !close_fn || ctrl(2,unsigned_pd,sizeof(unsigned_pd))) return 2;
    int rc = open_fn("file:///libq4_hmx_probe.so?q4_hmx_probe_handle_invoke&_modver=1.0&_dom=cdsp",&h);
    if (rc) { fprintf(stderr,"probe open rc=%x\n",rc); return 3; }
    for (unsigned seed = 0; seed < 8; seed++) {
        probe_out o = {0};
        probe_arg args[] = { {.buf={&seed,sizeof(seed)}}, {.buf={&o,sizeof(o)}} };
        rc = invoke(h,0x02010100,args);
        if (rc || o.rc || o.stage != 6) {
            fprintf(stderr,"invoke=%x stage=%d rc=%x\n",rc,o.stage,o.rc);
            rc = 4;
            break;
        }
        if (check(&o,seed)) { rc = 5; break; }
    }
    close_fn(h);
    return rc;
}
#endif
