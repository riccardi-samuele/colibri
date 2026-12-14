// Replay the Qwen4 vocabulary projection on captured single-token inputs.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml_quants.h"

enum { width = 2048, vocab = 248320, blocks = width / 256, groups = vocab / 16,
       packed = 3360, expanded = 4384 };

static inline __m256i unpack(const uint8_t *o, int ib, int h, int j) {
    const int k = ib % 4, cc = ib / 4;
    __m256i hi = GQ_R16H_LD(o + GQ_Q6R_HP(cc, k, j / 4) + 32 * h);
    __m256i lo = GQ_R16H_LD(o + GQ_Q6R_QL(2 * cc + k % 2, j) + 32 * h);
    if (k >= 2) lo = _mm256_srli_epi16(lo, 4);
    hi = _mm256_slli_epi16(_mm256_srli_epi16(hi, 2 * (j % 4)), 4);
    return _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi8(15)),
                           _mm256_and_si256(hi, _mm256_set1_epi8(48)));
}

static void expand(uint8_t *dst, const uint8_t *src) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < groups * blocks; b++) {
        const uint8_t *o = src + b * packed;
        uint8_t *p = dst + b * expanded;
        memcpy(p, o, 288);
        for (int h = 0; h < 2; h++)
            for (int ib = 0; ib < 8; ib++)
                for (int j = 0; j < 8; j++)
                    _mm256_storeu_si256((__m256i *)(p + 288 + 2048*h + 256*ib + 32*j),
                                        unpack(o, ib, h, j));
    }
}

static inline void project(float *y, const uint8_t *w, const gq_act *a, int wide) {
    __m256 sum[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < blocks; b++) {
        const uint8_t *o = w + b * (wide ? expanded : packed);
        for (int h = 0; h < 2; h++) {
            const __m256 d = GQ_R16H_D(o + 16*h);
            #pragma GCC unroll 8
            for (int ib = 0; ib < 8; ib++) {
                const int g = b*8 + ib;
                const int8_t *x = a->q + 32*g;
                __m256 v[2];
                #pragma GCC unroll 2
                for (int i = 0; i < 2; i++) {
                    __m256i dot = _mm256_set1_epi32(-32*a->s[2*g+i]);
                    #pragma GCC unroll 4
                    for (int j = 4*i; j < 4*i+4; j++) {
                        __m256i q = wide ? GQ_R16H_LD(o + 288 + 2048*h + 256*ib + 32*j)
                                         : unpack(o, ib, h, j);
                        dot = GQ_R16_DPU(dot, q, GQ_R16H_X4(x, j));
                    }
                    v[i] = _mm256_cvtepi32_ps(dot);
                }
                __m256 s0 = _mm256_mul_ps(d, GQ_R16H_SC8(o + 32 + 32*ib + 8*h));
                __m256 s1 = _mm256_mul_ps(d, GQ_R16H_SC8(o + 48 + 32*ib + 8*h));
                __m256 pair = _mm256_fmadd_ps(v[1], s1, _mm256_mul_ps(v[0], s0));
                sum[h] = _mm256_fmadd_ps(pair, _mm256_set1_ps(a->d[g]), sum[h]);
            }
        }
    }
    for (int h = 0; h < 2; h++) _mm256_storeu_ps(y + 8*h, sum[h]);
}

static void run(int mode, float *y, const float *x, const uint8_t *w) {
    if (!mode) {
        if (gq_matmul(y, x, w, GQ_Q6_K_R16, 1, width, vocab)) abort();
        return;
    }
    gq_act a = {0};
    if (gq_act_set(&a, x, 1, width)) abort();
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; g++) {
        float *out = y + 16*g;
        if (mode == 1)
            gq_r16h_q6_k(out, vocab, w + g*blocks*packed, a.q, a.d, a.s, width, 1);
        else if (mode == 2) project(out, w + g*blocks*packed, &a, 0);
        else project(out, w + g*blocks*expanded, &a, 1);
    }
    gq_act_free(&a);
}

static void *read_file(const char *path, size_t size) {
    FILE *f = fopen(path, "rb");
    void *p = aligned_alloc(64, size);
    if (!f || !p || fread(p, 1, size, f) != size || fgetc(f) != EOF || fclose(f)) abort();
    return p;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int n = atoi(argv[1]);
    if (n < 4 || n > 400 || n % 4) return 1;
    uint8_t *w = read_file("weight", groups*blocks*packed);
    float *inputs = read_file("input", 400*width*sizeof(float));
    uint8_t *wide = aligned_alloc(64, groups*blocks*expanded);
    float y[vocab], ref[vocab];
    FILE *f = fopen("logits", "rb");
    if (!wide || !f) abort();
    double start = omp_get_wtime();
    expand(wide, w);
    fprintf(stderr, "expand %.3f s\n", omp_get_wtime()-start);
    puts("sample,position,mode,ms");
    for (int i = -4; i < n; i++) {
        int row = i < 0 ? 0 : 400*i/n;
        if (fseek(f, (long)row*sizeof ref, SEEK_SET) || fread(ref, 1, sizeof ref, f) != sizeof ref) abort();
        for (int j = 0; j < 4; j++) {
            static const int order[] = {0, 1, 3, 2};
            int mode = (order[j] + i + 4) % 4;
            start = omp_get_wtime();
            run(mode, y, inputs + row*width, mode == 3 ? wide : w);
            double ms = 1000*(omp_get_wtime()-start);
            if (memcmp(y, ref, sizeof ref)) {
                fprintf(stderr, "Mismatch row %d mode %d\n", row, mode);
                return 2;
            }
            if (i >= 0) printf("%d,%d,%d,%.6f\n", row, j, mode, ms);
        }
    }
    fclose(f);
}
