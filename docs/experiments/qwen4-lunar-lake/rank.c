// Standalone CPU experiment for qwen38_core.h QSA block ordering.
// Finite scores only. Each block has a unique ID.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float score; int block; } Block;

static int order(const void *aa, const void *bb) {
    const Block *a = aa, *b = bb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return a->block - b->block;
}

// Keep the worst retained block at the root.
static void sink(Block *a, int i, int n) {
    Block item = a[i];
    while (2*i + 1 < n) {
        int j = 2*i + 1;
        if (j + 1 < n && order(a+j, a+j+1) < 0) ++j;
        if (order(&item, a+j) >= 0) break;
        a[i] = a[j];
        i = j;
    }
    a[i] = item;
}

static void select_blocks(Block *a, int n, int k) {
    if (n > k) {
        for (int i = k/2 - 1; i >= 0; --i) sink(a, i, k);
        for (int i = k; i < n; ++i) {
            if (order(a+i, a) < 0) {
                a[0] = a[i];
                sink(a, 0, k);
            }
        }
    }
    qsort(a, k, sizeof(*a), order);
}

static double us(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return 1e6 * t.tv_sec + 1e-3 * t.tv_nsec;
}

static int ascending(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    enum { trials = 51, limit = 32768 };
    static Block input[limit], full[limit], partial[limit];
    const int sizes[] = {1, 511, 512, 513, 1024, 2048, 4096, 8192, 16384, limit};
    uint32_t state = 41;
    puts("blocks,full_us,heap_us");
    for (size_t s = 0; s < sizeof(sizes)/sizeof(*sizes); ++s) {
        int n = sizes[s], k = n < 512 ? n : 512;
        double f[trials], h[trials];
        for (int t = -4; t < trials; ++t) {
            for (int i = 0; i < n; ++i) {
                state = 1664525u * state + 1013904223u;
                int score = t == -4 ? 0 : t == -3 ? i : t == -2 ? n-i :
                            t == -1 ? (int)(state >> 29) : (int)(state >> 16);
                input[i] = (Block){(float)score, i};
            }
            for (int pass = 0; pass < 2; ++pass) {
                int heap = (pass + t) % 2 != 0;
                Block *a = heap ? partial : full;
                memcpy(a, input, n * sizeof(*a));
                double start = us();
                if (heap) select_blocks(a, n, k);
                else qsort(a, n, sizeof(*a), order);
                double elapsed = us() - start;
                if (t >= 0) (heap ? h : f)[t] = elapsed;
            }
            for (int i = 0; i < k; ++i) {
                if (order(full+i, partial+i)) {
                    fprintf(stderr, "Mismatch at n=%d trial=%d rank=%d\n", n, t, i);
                    return 1;
                }
            }
        }
        qsort(f, trials, sizeof(double), ascending);
        qsort(h, trials, sizeof(double), ascending);
        printf("%d,%.2f,%.2f\n", n, f[trials/2], h[trials/2]);
    }
    return 0;
}
