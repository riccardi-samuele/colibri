// Experimental AVX2 single-row Q5_Kr16 kernels for two unequal projections.
#include "ggml_quants.h"

enum { DN_I = 2048, DN_Q = 8192, DN_Z = 4096, DN_B = 2880, DN_W = 4416 };

static inline __m256i dn_code(__m256i lo, __m256i hi, int ib) {
    if (ib & 1) lo = _mm256_srli_epi16(lo, 4);
    hi = ib < 4 ? _mm256_slli_epi16(hi, 4-ib) : _mm256_srli_epi16(hi, ib-4);
    return _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi8(15)),
                           _mm256_and_si256(hi, _mm256_set1_epi8(16)));
}

static void dn_expand(uint8_t *dst, const uint8_t *src, int count) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < count; b++) {
        const uint8_t *o = src + b*DN_B;
        uint8_t *p = dst + b*DN_W;
        memcpy(p, o, 320);
        for (int h = 0; h < 2; h++)
            for (int ib = 0; ib < 8; ib++)
                for (int j = 0; j < 8; j++) {
                    __m256i lo = GQ_R16H_LD(o + 832 + 512*(ib/2) + 64*j + 32*h);
                    __m256i hi = GQ_R16H_LD(o + 320 + 64*j + 32*h);
                    _mm256_storeu_si256((__m256i *)(p + 320 + 2048*h + 256*ib + 32*j),
                                        dn_code(lo, hi, ib));
                }
    }
}

static inline __m256 dn_acc(__m256 acc, __m256i dot, const uint8_t *o,
                            int ib, int h, __m256 d, __m256 m, float dx, float correction) {
    __m256 sv = _mm256_mul_ps(d, GQ_R16H_SCU8(o + 64 + 16*ib + 8*h));
    __m256 nv = _mm256_mul_ps(m, GQ_R16H_SCU8(o + 192 + 16*ib + 8*h));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_mul_ps(sv, _mm256_set1_ps(dx)), acc);
    return _mm256_fnmadd_ps(nv, _mm256_set1_ps(correction), acc);
}

// Pair adjacent 32-element groups to reuse both bit planes. Preserve FMA order.
static inline __attribute__((always_inline)) void dn_group(
        float *y, const uint8_t *w, const gq_act *a, const float *corr, int mode) {
    __m256 sum[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < DN_I/256; b++) {
        const uint8_t *o = w + b*(mode == 5 ? DN_W : DN_B);
        if (mode == 4 && b < DN_I/256-1)
            for (int off = 0; off < DN_B; off += 64)
                _mm_prefetch((const char *)o + DN_B + off, _MM_HINT_T0);
        for (int h = 0; h < 2; h++) {
            __m256 d = GQ_R16H_D(o + 16*h), m = GQ_R16H_D(o + 32 + 16*h);
            #pragma GCC unroll 4
            for (int pair = 0; pair < 4; pair++) {
                int ib = 2*pair, k = 8*b + ib;
                const int8_t *x = a->q + 32*k;
                __m256i u = _mm256_setzero_si256(), v = _mm256_setzero_si256();
                #pragma GCC unroll 8
                for (int j = 0; j < 8; j++) {
                    __m256i even, odd;
                    if (mode == 5) {
                        const uint8_t *p = o + 320 + 2048*h + 256*ib + 32*j;
                        even = GQ_R16H_LD(p);
                        odd = GQ_R16H_LD(p + 256);
                    } else {
                        __m256i lo = GQ_R16H_LD(o + 832 + 512*pair + 64*j + 32*h);
                        __m256i hi = GQ_R16H_LD(o + 320 + 64*j + 32*h);
                        even = dn_code(lo, hi, ib);
                        odd = dn_code(lo, hi, ib+1);
                    }
                    u = GQ_R16_DPU(u, even, GQ_R16H_X4(x, j));
                    v = GQ_R16_DPU(v, odd, GQ_R16H_X4(x+32, j));
                }
                sum[h] = dn_acc(sum[h], u, o, ib, h, d, m, a->d[k], corr[k]);
                sum[h] = dn_acc(sum[h], v, o, ib+1, h, d, m, a->d[k+1], corr[k+1]);
            }
        }
    }
    for (int h = 0; h < 2; h++) _mm256_storeu_ps(y + 8*h, sum[h]);
}

static void dn_pair(int mode, float *q, float *z, const float *x,
                    const uint8_t *wq, const uint8_t *wz) {
    gq_act a = {0};
    if (gq_act_set(&a, x, 1, DN_I)) abort();
    float corr[DN_I/32];
    if (mode >= 3)
        for (int k = 0; k < DN_I/32; k++)
            corr[k] = a.d[k]*(float)(a.s[2*k]+a.s[2*k+1]);
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < (DN_Q+DN_Z)/16; g++) {
        int first = g < DN_Q/16, i = first ? g : g-DN_Q/16;
        float *y = (first ? q : z) + 16*i;
        const uint8_t *w = (first ? wq : wz) + i*(DN_I/256)*(mode == 5 ? DN_W : DN_B);
        switch (mode) {
        case 1: gq_r16_rows(GQ_Q5_K_R16, y, first ? DN_Q : DN_Z, w, &a, DN_I); break;
        case 2: gq_r16h_q5_k(y, first ? DN_Q : DN_Z, w, a.q, a.d, a.s, DN_I, 1); break;
        case 3: dn_group(y, w, &a, corr, 3); break;
        case 4: dn_group(y, w, &a, corr, 4); break;
        case 5: dn_group(y, w, &a, corr, 5); break;
        default: abort();
        }
    }
    gq_act_free(&a);
}
