/* Compile with -I pointing to the candidate c directory. Reuse its scalar oracle. */
#define main upstream_r16_test
#include "tests/test_gq_r16.c"
#undef main

#ifndef GQ_R16_AVX2
#error This shape check requires the AVX2 R16 path
#endif

static int check_group(int width, int stride, int rows) {
    const int type = GQ_Q6_K, packed = GQ_Q6_K_R16, count = 16;
    uint8_t *src = malloc(count * gq_row_bytes(type, width));
    uint8_t *grp = malloc(count * gq_row_bytes(packed, width));
    float *x = malloc(rows * width * sizeof(float));
    float *out = calloc(rows * stride, sizeof(float));
    float expected[4 * 16];
    gq_act a = {0};
    if (!src || !grp || !x || !out) abort();
    fill(type, src, count, width);
    for (int i = 0; i < rows * width; i++)
        x[i] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
    if (gq_act_set(&a, x, rows, width)) abort();
    gq_r16_pack(packed, grp, src, count, width);
    ref(type, expected, count, src, &a, count, width);
    gq_r16h_q6_k_rows(out, stride, grp, a.q, a.d, a.s, width, rows);
    int bad = 0;
    for (int r = 0; r < rows; r++)
        bad |= memcmp(out + r * stride, expected + r * count, count * sizeof(float)) != 0;
    free(src);
    free(grp);
    free(x);
    free(out);
    gq_act_free(&a);
    return bad;
}

int main(void) {
    int failures = 0;
    for (int i = 0; i < 32; i++) {
        failures += check_group(2048, 248320, 1);
        failures += check_group(1792, 248320, 1);
        failures += check_group(2048, 248304, 1);
        failures += check_group(2048, 248320, 2);
    }
    printf("Q6 shape checks failed: %d of 128\n", failures);
    return failures != 0;
}
