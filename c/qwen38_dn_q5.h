#ifndef QWEN38_DN_Q5_H
#define QWEN38_DN_Q5_H

/* Single-row CPU serve only. Reuse the native Q5_Kr16 layout and the
 * ggml_quants.h AVX2 helpers. Leave other builds on their own dispatch. */
#if defined(GQ_R16_AVX2) && !defined(COLI_CUDA) && !defined(COLI_VULKAN) && !defined(Q38_METAL)
#define Q38_DN_Q5_CPU 1
enum { Q38_Q5_I = 2048, Q38_Q5_QKV = 8192, Q38_Q5_Z = 4096, Q38_Q5_B = 2880 };

static int q38_q5_weight(const Q38Weight *w, int rows) {
    return w->kind == Q38_WEIGHT_GGML && w->gq_type == GQ_Q5_K_R16 &&
           w->data && w->rows == rows && w->cols == Q38_Q5_I &&
           !w->gpu && !w->q4 && !w->q8 && !w->act2;
}

static int q38_q5_eligible(const Q38Weight *q, const Q38Weight *z, int rows, int width, int cd, int v) {
    return rows == 1 && width == Q38_Q5_I && cd == Q38_Q5_QKV && v == Q38_Q5_Z &&
           q38_q5_weight(q, cd) && q38_q5_weight(z, v);
}

/* Each byte carries two low nibbles. The high plane supplies bit four.
 * The masks discard bits shifted across adjacent bytes. */
static inline __m256i q38_q5_code(__m256i lo, __m256i hi, int ib) {
    if (ib & 1) lo = _mm256_srli_epi16(lo, 4);
    hi = ib < 4 ? _mm256_slli_epi16(hi, 4-ib) : _mm256_srli_epi16(hi, ib-4);
    return _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi8(15)),
                           _mm256_and_si256(hi, _mm256_set1_epi8(16)));
}

static inline __m256 q38_q5_acc(__m256 acc, __m256i dot, const uint8_t *o,
                            int ib, int h, __m256 d, __m256 m, float dx, float correction) {
    __m256 sv = _mm256_mul_ps(d, GQ_R16H_SCU8(o + 64 + 16*ib + 8*h));
    __m256 nv = _mm256_mul_ps(m, GQ_R16H_SCU8(o + 192 + 16*ib + 8*h));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_mul_ps(sv, _mm256_set1_ps(dx)), acc);
    return _mm256_fnmadd_ps(nv, _mm256_set1_ps(correction), acc);
}

// Pair adjacent 32-element groups to reuse both bit planes. Preserve FMA order.
static inline __attribute__((always_inline)) void q38_q5_group(
        float *y, const uint8_t *w, const int8_t *codes, const float *scale, const float *corr) {
    __m256 sum[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < Q38_Q5_I/256; b++) {
        const uint8_t *o = w + b*Q38_Q5_B;
        if (b < Q38_Q5_I/256-1)
            for (int off = 0; off < Q38_Q5_B; off += 64)
                _mm_prefetch((const char *)o + Q38_Q5_B + off, _MM_HINT_T1);
        for (int h = 0; h < 2; h++) {
            __m256 d = GQ_R16H_D(o + 16*h), m = GQ_R16H_D(o + 32 + 16*h);
            #pragma GCC unroll 4
            for (int pair = 0; pair < 4; pair++) {
                int ib = 2*pair, k = 8*b + ib;
                const int8_t *x = codes + 32*k;
                __m256i u = _mm256_setzero_si256(), v = _mm256_setzero_si256();
                #pragma GCC unroll 8
                for (int j = 0; j < 8; j++) {
                    __m256i lo = GQ_R16H_LD(o + 832 + 512*pair + 64*j + 32*h);
                    __m256i hi = GQ_R16H_LD(o + 320 + 64*j + 32*h);
                    __m256i even = q38_q5_code(lo, hi, ib);
                    __m256i odd = q38_q5_code(lo, hi, ib+1);
                    u = GQ_R16_DPU(u, even, GQ_R16H_X4(x, j));
                    v = GQ_R16_DPU(v, odd, GQ_R16H_X4(x+32, j));
                }
                sum[h] = q38_q5_acc(sum[h], u, o, ib, h, d, m, scale[k], corr[k]);
                sum[h] = q38_q5_acc(sum[h], v, o, ib+1, h, d, m, scale[k+1], corr[k+1]);
            }
        }
    }
    for (int h = 0; h < 2; h++) _mm256_storeu_ps(y + 8*h, sum[h]);
}

/* Quantize once for both projections. The Q5 dot only needs sums of 16
 * activations, so the four-lane sums and heap-backed gq_act are unnecessary. */
static void q38_q5_pair(float *q, float *z, const float *x, const uint8_t *wq, const uint8_t *wz) {
    int8_t codes[Q38_Q5_I];
    float scale[Q38_Q5_I/32], corr[Q38_Q5_I/32];
    int32_t sums[Q38_Q5_I/16];
    gq_quant_act(x, Q38_Q5_I, codes, scale, sums);
    for (int k = 0; k < Q38_Q5_I/32; k++)
        corr[k] = scale[k]*(float)(sums[2*k]+sums[2*k+1]);
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < (Q38_Q5_QKV+Q38_Q5_Z)/16; g++) {
        const int first = g < Q38_Q5_QKV/16;
        const int i = first ? g : g-Q38_Q5_QKV/16;
        const uint8_t *w = (first ? wq : wz) + i*(Q38_Q5_I/256)*Q38_Q5_B;
        q38_q5_group((first ? q : z) + 16*i, w, codes, scale, corr);
    }
}
#endif
#endif
