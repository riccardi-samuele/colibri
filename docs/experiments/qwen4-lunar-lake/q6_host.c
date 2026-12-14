/* Compile twice against the original and patched headers, without LTO. */
#ifdef CANDIDATE
#include "ggml_quants.h"
__attribute__((noipa)) int candidate(float *y, const float *x, const uint8_t *w, int i, int o) {
    return gq_matmul(y, x, w, GQ_Q6_K_R16, 1, i, o);
}
#else
#define main upstream_tests
#include "tests/test_gq_r16.c"
#undef main
#ifndef GQ_R16_AVX2
#error Expected the AVX2 kernel
#endif
extern int candidate(float *, const float *, const uint8_t *, int, int);
enum { I = 2048, O = 248320, REPS = 4 };
__attribute__((noipa)) int stock(float *y, const float *x, const uint8_t *w,
                                          int i, int o) {
    return gq_matmul(y, x, w, GQ_Q6_K_R16, 1, i, o);
}

int main(void) {
    uint8_t *src = malloc(O * gq_row_bytes(GQ_Q6_K, I));
    uint8_t *w = malloc(O * gq_row_bytes(GQ_Q6_K_R16, I));
    float *expected = malloc(O * sizeof(float)), *out = malloc(O * sizeof(float));
    float x[I];
    if (!src || !w || !expected || !out) return 1;
    fill(GQ_Q6_K, src, O, I);
    gq_r16_pack(GQ_Q6_K_R16, w, src, O, I);
    free(src);
    for (int block = 0; block < 24; block++) {
        for (int i = 0; i < I; i++) x[i] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
        const char *seq = block % 2 ? "BAAB" : "ABBA";
        if (stock(expected, x, w, I, O) || candidate(out, x, w, I, O)
            || memcmp(expected, out, O * sizeof(float))) return 2;
        for (int j = 0; j < 4; j++) {
            int (*fn)(float *, const float *, const uint8_t *, int, int) =
                seq[j] == 'A' ? stock : candidate;
            double start = now();
            for (int r = 0; r < REPS; r++)
                if (fn(out, x, w, I, O)) return 3;
            double ms = (now() - start) * 1000 / REPS;
            if (memcmp(expected, out, O * sizeof(float))) return 4;
            printf("%d %c %.9f\n", block, seq[j], ms);
        }
    }
    free(expected);
    free(out);
    free(w);
    return 0;
}
#endif
