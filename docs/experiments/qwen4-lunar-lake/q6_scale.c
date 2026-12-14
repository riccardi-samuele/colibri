/* Compile one object per header. Keep the vocabulary stride for partial scans. */
#ifdef CANDIDATE
#include <omp.h>
#include "ggml_quants.h"
#define SCAN trial
#else
#define main upstream_tests
#include "tests/test_gq_r16.c"
#undef main
#define SCAN baseline
#endif
#ifndef GQ_R16_AVX2
#error Requires the AVX2 R16 path
#endif

enum { WIDTH = 2048, VOCAB = 248320, GROUPS = VOCAB / 16 };
__attribute__((noipa)) void SCAN(float *y, const uint8_t *w, const gq_act *a, int groups) {
    const int64_t step = 16 * gq_row_bytes(GQ_Q6_K_R16, WIDTH);
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; g++)
        gq_r16h_q6_k_rows(y + 16*g, VOCAB, w + g*step, a->q, a->d, a->s, WIDTH, 1);
}

#ifndef CANDIDATE
extern void trial(float *, const uint8_t *, const gq_act *, int);
int main(void) {
    uint8_t *src = malloc(VOCAB * gq_row_bytes(GQ_Q6_K, WIDTH));
    uint8_t *w = malloc(VOCAB * gq_row_bytes(GQ_Q6_K_R16, WIDTH));
    float *refout = malloc(VOCAB * sizeof(float)), *out = malloc(VOCAB * sizeof(float));
    if (!src || !w || !refout || !out) return 1;
    fill(GQ_Q6_K, src, VOCAB, WIDTH);
    gq_r16_pack(GQ_Q6_K_R16, w, src, VOCAB, WIDTH);
    free(src);
    const int sizes[] = {32, 256, 2048, GROUPS};
    gq_act a = {0};
    float x[WIDTH];
    #pragma omp parallel
    {
        #pragma omp single
        printf("threads %d\n", omp_get_num_threads());
    }
    for (int block = 0; block < 16; block++) {
        for (int i = 0; i < WIDTH; i++) x[i] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
        if (gq_act_set(&a, x, 1, WIDTH)) return 2;
        for (int k = 0; k < 4; k++) {
            int groups = sizes[(k + block) % 4];
            int reps = groups < 2048 ? 2048 / groups : 1;
            const char *seq = block % 2 ? "BAAB" : "ABBA";
            baseline(refout, w, &a, groups);
            trial(out, w, &a, groups);
            if (memcmp(out, refout, 16 * groups * sizeof(float))) return 3;
            for (int j = 0; j < 4; j++) {
                void (*fn)(float *, const uint8_t *, const gq_act *, int) =
                    seq[j] == 'A' ? baseline : trial;
                double start = now();
                for (int r = 0; r < reps; r++) fn(out, w, &a, groups);
                double ms = (now() - start) * 1000 / reps;
                if (memcmp(out, refout, 16 * groups * sizeof(float))) return 4;
                printf("%d %d %c %.9f\n", block, groups, seq[j], ms);
            }
        }
    }
    free(out);
    free(refout);
    free(w);
    gq_act_free(&a);
    return 0;
}
#endif
