/* V13 candidate. Standalone single-thread probe, no model or disk I/O.
 * Compile with -O3 -march=armv8.2-a+dotprod -I<ds41/src> -ffp-contract=off.
 * Based on ds41_dot_iq1_m_b1_2r in ds41_quants.h at 9ae12c5.
 * Synthetic uncorrelated IDs, contiguous 16-expert ring. No cross-chip extrapolation.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "ds41_quants.h"
#if !defined(__ARM_FEATURE_DOTPROD) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Requires a little-endian ARM core with dot product
#endif
static _Alignas(64) uint64_t folded[4096];
static void build_grid(void) {
    for (int i=0;i<4096;i++) {
        int8_t row[8];
        memcpy(row, &iq1s_grid[i & 2047], 8);
        for (int j=0;j<8;j++) {
            if (row[j] < -1 || row[j] > 1) abort();
            row[j] = 8*row[j] + ((i & 2048) ? -1 : 1);
        }
        memcpy(&folded[i], row, 8);
    }
}
static inline void folded_2r(int n, const void *vx0, const void *vx1,
                                        const ds41_block_q8_k_t *y, float *out0, float *out1) {
    const ds41_block_iq1_m_t *x0 = (const ds41_block_iq1_m_t *)vx0;
    const ds41_block_iq1_m_t *x1 = (const ds41_block_iq1_m_t *)vx1;
    const int nb = n / DS41_QK_K;
    static const int32_t sh3_arr[4]   = { 0, -3, -6, -9 };
    const int32x4_t vsh3    = vld1q_s32(sh3_arr);
    const int32x4_t mask    = vdupq_n_s32(0x7);
    const int32x4_t mone    = vdupq_n_s32(1);
    const int32x4_t mzero   = vdupq_n_s32(0);

    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x0[i + 2], 0, 0);
            __builtin_prefetch(&x1[i + 2], 0, 0);
        }
        const int8_t  *q8  = y[i].qs;
        const uint8_t *qsa = x0[i].qs, *qha = x0[i].qh;
        const uint8_t *qsb = x1[i].qs, *qhb = x1[i].qh;
        uint16_t sca[4], scb[4];
        memcpy(sca, x0[i].scales, 8);
        memcpy(scb, x1[i].scales, 8);
        uint16_t da16 = (uint16_t)((sca[0] >> 12) | ((sca[1] >> 8) & 0x00f0u) |
                                   ((sca[2] >> 4) & 0x0f00u) | (sca[3] & 0xf000u));
        uint16_t db16 = (uint16_t)((scb[0] >> 12) | ((scb[1] >> 8) & 0x00f0u) |
                                   ((scb[2] >> 4) & 0x0f00u) | (scb[3] & 0xf000u));
        int32x4_t sa1 = mzero, sb1 = mzero;
        for (int ib = 0; ib < 4; ib++) {
            int8x16_t q8_0 = vld1q_s8(q8 +  0);
            int8x16_t q8_1 = vld1q_s8(q8 + 16);
            int8x16_t q8_2 = vld1q_s8(q8 + 32);
            int8x16_t q8_3 = vld1q_s8(q8 + 48);
            q8 += 64;

            uint32_t qha4, qhb4;
            memcpy(&qha4, qha, 4); qha += 4;
            memcpy(&qhb4, qhb, 4); qhb += 4;

            int8x16_t a0 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsa[0] | ((qha4 <<  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsa[1] | ((qha4 <<  4) & 0xf00u)))));
            int8x16_t a1 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsa[2] | ((qha4      ) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsa[3] | ((qha4 >>  4) & 0xf00u)))));
            int8x16_t a2 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsa[4] | ((qha4 >>  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsa[5] | ((qha4 >> 12) & 0xf00u)))));
            int8x16_t a3 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsa[6] | ((qha4 >> 16) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsa[7] | ((qha4 >> 20) & 0xf00u)))));
            qsa += 8;

            int32x4_t pa12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, a0, q8_0), vdotq_s32(mzero, a1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, a2, q8_2), vdotq_s32(mzero, a3, q8_3)));
            int32x4_t vsca = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(sca[ib]), vsh3), mask), 1), mone);
            sa1 = vmlaq_s32(sa1, vsca, pa12);

            int8x16_t b0 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsb[0] | ((qhb4 <<  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsb[1] | ((qhb4 <<  4) & 0xf00u)))));
            int8x16_t b1 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsb[2] | ((qhb4      ) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsb[3] | ((qhb4 >>  4) & 0xf00u)))));
            int8x16_t b2 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsb[4] | ((qhb4 >>  8) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsb[5] | ((qhb4 >> 12) & 0xf00u)))));
            int8x16_t b3 = vcombine_s8(
                vld1_s8((const int8_t *)(folded + (qsb[6] | ((qhb4 >> 16) & 0xf00u)))),
                vld1_s8((const int8_t *)(folded + (qsb[7] | ((qhb4 >> 20) & 0xf00u)))));
            qsb += 8;

            int32x4_t pb12 = vpaddq_s32(vpaddq_s32(vdotq_s32(mzero, b0, q8_0), vdotq_s32(mzero, b1, q8_1)),
                                        vpaddq_s32(vdotq_s32(mzero, b2, q8_2), vdotq_s32(mzero, b3, q8_3)));
            int32x4_t vscb = vorrq_s32(vshlq_n_s32(vandq_s32(vshlq_s32(vdupq_n_s32(scb[ib]), vsh3), mask), 1), mone);
            sb1 = vmlaq_s32(sb1, vscb, pb12);
        }
        const float yd = y[i].d;
        sumf0 += yd * ds41_fp16_to_f32(da16) * ((float)vaddvq_s32(sa1) * 0.125f);
        sumf1 += yd * ds41_fp16_to_f32(db16) * ((float)vaddvq_s32(sb1) * 0.125f);
    }
    *out0 = sumf0;
    *out1 = sumf1;
}
typedef ds41_block_iq1_m_t W;
typedef ds41_block_q8_k_t X;
static uint32_t seed = 0x412026u;
static uint32_t next_u32(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed;
}
static void weight(W *w, unsigned d, int max_scale) {
    for(int i=0;i<32;i++) w->qs[i] = (uint8_t)next_u32();
    for(int i=0;i<16;i++) w->qh[i] = (uint8_t)next_u32();
    for(int j=0;j<4;j++) {
        uint16_t v = (max_scale ? 4095u : (next_u32() & 4095u)) | (((d>>(4*j)) & 15u) << 12);
        memcpy(w->scales+2*j, &v, 2);
    }
}
static void input(X *x, int edge) {
    memset(x,0,sizeof(*x));
    x->d = edge ? 1.0f : (1+(next_u32()&65535u))*1e-7f;
    for(int j=0;j<256;j++) {
        int v = edge ? (edge==1 ? -128 : 127) : (int)(next_u32() & 255u)-128;
        x->qs[j]=v; x->bsums8[j/8]+=v; x->bsums[j/16]+=v;
    }
}
static void check(int n, W *w, X *x) {
    float a[2],b[2];
    ds41_dot_iq1_m_b1_2r(n,w,w+n/256,x,a,a+1);
    folded_2r(n,w,w+n/256,x,b,b+1);
    if (memcmp(a,b,sizeof(a))) {
        fprintf(stderr,"Mismatch K=%d: %a %a / %a %a\n",n,a[0],a[1],b[0],b[1]); exit(1);
    }
}
static void verify(void) {
    W w[40]; X x[20];
    for (int t=0;t<4096;t++) {
        for(int r=0;r<2;r++) {
            int id=t^(r<<11);
            weight(w+r,0x3c00,1);
            memset(w[r].qs,id&255,32);
            memset(w[r].qh,(id>>8)*17,16);
        }
        input(x,1); check(256,w,x);
        input(x,2); check(256,w,x);
        input(x,0); check(256,w,x);
    }
    for(int t=0;t<16384;t++) {
        int m=(int[]){1,9,20}[t%3];
        for(int i=0;i<2*m;i++) weight(w+i,0x1400+(next_u32()%0x2c00),0);
        for(int i=0;i<m;i++) input(x+i,0);
        check(m*256,w,x);
    }
    puts("PASS 4096 IDs x 3 inputs + 16384 random pairs (K=256/2304/5120), 57344 FP32 outputs bitwise equal.");
}
static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static __attribute__((noinline)) void sweep(int alt,int k,int pairs,const W *w,const X *x,float *out) {
    int m=k/256;
    for(int i=0;i<pairs;i++,w+=2*m,out+=2) {
        if(alt) folded_2r(k,w,w+m,x,out,out+1);
        else ds41_dot_iq1_m_b1_2r(k,w,w+m,x,out,out+1);
    }
}
static int cmp(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void bench(int k,int rows) {
    enum { E=16,N=10 };
    int pairs=E*rows/2, blocks=2*pairs*(k/256);
    W *w=malloc(blocks*sizeof(W));
    float *out[2]={malloc(2*pairs*sizeof(float)),malloc(2*pairs*sizeof(float))};
    if (!w || !out[0] || !out[1]) exit(2);
    X x[20];
    for(int i=0;i<blocks;i++) weight(w+i,0x2000+(next_u32()%0x1800),0);
    for(int i=0;i<k/256;i++) input(x+i,0);
    double ms[2][N],rel[N];
    for(int t=-2;t<N;t++) {
        for(int j=0;j<2;j++) {
            int alt=(t+2+j)&1;
            double start=now();
            sweep(alt,k,pairs,w,x,out[alt]);
            double elapsed=(now()-start)*1000/E;
            if(t>=0) ms[alt][t]=elapsed;
        }
        if(memcmp(out[0],out[1],2*pairs*sizeof(float))) {fputs("Ring mismatch\n",stderr);exit(1);}
        if(t>=0) rel[t]=100*(1-ms[1][t]/ms[0][t]);
    }
    qsort(rel,N,sizeof(double),cmp);
    for(int j=0;j<2;j++) qsort(ms[j],N,sizeof(double),cmp);
    printf("K=%d rows=%d ring=%.2f MB PASS | median ms/expert slice %.4f -> %.4f | paired time saving %.2f%% [min %.2f max %.2f]\n",
        k,rows,blocks*sizeof(W)*1e-6,(ms[0][4]+ms[0][5])/2,(ms[1][4]+ms[1][5])/2,(rel[4]+rel[5])/2,rel[0],rel[9]);
    free(w);free(out[0]);free(out[1]);
}
int main(void) {
    build_grid(); verify();
    bench(5120,2*2304);
    bench(2304,5120);
    return 0;
}

