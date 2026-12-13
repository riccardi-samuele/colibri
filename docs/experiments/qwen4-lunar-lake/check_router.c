// Exercise full tiles, residual rows and cancellation on the study CPU.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "router.h"

static uint32_t state = 41;
static float value(void) {
    state = state*1664525u + 1013904223u;
    return ((int)(state >> 8) - 8388608) * 0x1p-22f;
}

__attribute__((optimize("fp-contract=off,no-tree-vectorize")))
static float dot(const float *x, const float *w) {
    float a = 0;
    for (int i = 0; i < 2048; ++i) a += x[i]*w[i];
    return a;
}

int main(void) {
    static float x[256][2048], w[256][2048], y[256][256];
    const int sizes[] = {8, 9, 15, 16, 31, 32, 63, 117, 149, 255, 256};
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 2048; ++j) {
            x[i][j] = value();
            w[i][j] = value();
        }
    for (int j = 0; j < 2048; ++j) {
        x[0][j] = 0;
        x[1][j] = 1;
        w[0][j] = j%2 ? -1 : 1;
    }
    for (size_t t = 0; t < sizeof sizes / sizeof *sizes; ++t) {
        int n = sizes[t];
        memset(y, 0, sizeof y);
        router_tile(&y[0][0], &x[0][0], &w[0][0], n);
        for (int s = 0; s < 256; ++s) {
            for (int o = 0; o < 256; ++o) {
                float expected = s < n ? dot(x[s], w[o]) : 0;
                if (memcmp(&expected, &y[s][o], sizeof(float))) {
                    fprintf(stderr, "Mismatch at S=%d row=%d output=%d\n", n, s, o);
                    return 1;
                }
            }
        }
    }
    puts("All router tiles match the ordered scalar reference.");
}
