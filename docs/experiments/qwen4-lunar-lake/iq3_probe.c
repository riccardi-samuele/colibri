/* Standalone AVX2 experiment for the eight-row IQ3_S decode path.
 * Arguments are the first GGUF shard and the gate and down tensor offsets. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "ggml_quants.h"

static inline __attribute__((always_inline))
void fused(float *y, const uint8_t *row, int rb, const int8_t *q,
           const float *dx, int width, int scalar, int avx2) {
    __m256 acc = _mm256_setzero_ps();
    for (int k = 0; k < width / 256; ++k) {
        const uint8_t *b[8];
        for (int r = 0; r < 8; ++r) b[r] = row + r * rb + k * 110;
        const __m256 d = gq_f8_h16(b, 0);
        __m256i scales = gq_f8_w32(b, 106);
        for (int i = 0; i < 8; ++i) {
            const int j = k * 8 + i;
            const __m256i x = _mm256_loadu_si256((const __m256i *)(q + j * 32));
            __m256i p[8], lo, hi;
            #pragma GCC unroll 8
            for (int r = 0; r < 8; ++r) {
                __m256i u, sign;
                if (scalar) {
                    int words[8];
                    for (int t = 0; t < 8; ++t) {
                        int idx = b[r][2 + i * 8 + t] + (((b[r][66 + i] >> t) & 1) << 8);
                        memcpy(words + t, GGML_IQ3S_GRID + 4 * idx, 4);
                    }
                    u = _mm256_loadu_si256((const __m256i *)words);
                    sign = gq_f8_pm(gq_rd32(b[r] + 74 + 4 * i));
                } else {
                    u = gq_ug_iq3_s(b[r], i, &sign);
                }
                const __m256i sx = _mm256_sign_epi8(x, sign);
                p[r] = avx2 ? _mm256_madd_epi16(_mm256_maddubs_epi16(u, sx), _mm256_set1_epi16(1))
                            : GQ_F8_DPR(u, sx);
            }
            gq_f8_hsum8x2(p, &lo, &hi);
            const __m256i v = _mm256_and_si256(scales, _mm256_set1_epi32(15));
            scales = _mm256_srli_epi32(scales, 4);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_set1_epi32(1), _mm256_slli_epi32(v, 1)));
            const __m256 s = _mm256_mul_ps(_mm256_mul_ps(d, f), _mm256_set1_ps(dx[j]));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi)), s, acc);
        }
    }
    _mm256_storeu_ps(y, acc);
}

enum { EXPERTS = 256, BYTES = 450560, ARMS = 6 };
static const char *names[] = {"base", "fused", "scalar", "avx2", "static", "tiles4"};
static int8_t q[8][2048];
static float dx[8][64];

/* Compare every prefix of eight blocks, including single blocks, across
 * unaligned starts, extreme activations, scale nibbles and sign patterns. */
static int check_prefixes(void) {
    uint8_t raw[8 * 880 + 64];
    int8_t x[2048];
    float ref[8], got[8];
    unsigned state = 17;
    for (int trial = 0; trial < 1024; ++trial) {
        uint8_t *w = raw + trial % 64;
        for (int i = 0; i < 8 * 880; ++i) {
            state = state * 1664525u + 1013904223u;
            w[i] = state >> 24;
        }
        for (int i = 0; i < 64; ++i) {
            uint8_t *b = w + i * 110;
            b[1] = 0x20 + (i % 32);
            if (trial % 4 == 0) memset(b + 66, (trial & 4) ? 255 : 0, 44);
        }
        for (int i = 0; i < 2048; ++i)
            x[i] = (trial & 1) ? q[trial % 8][i] : ((trial & 2) ? 127 : -127);
        for (int width = 256; width <= 2048; width += 256) {
            gq_f8_iq3_s(ref, 8, w, 880, x, dx[0], NULL, width, 1);
            fused(got, w, 880, x, dx[0], width, 0, 0);
            if (memcmp(ref, got, sizeof(ref))) {
                fprintf(stderr, "Mismatch at trial %d, width %d\n", trial, width);
                return 0;
            }
        }
    }
    return 1;
}

static void sweep(int arm, const uint8_t *weights, float *out, int width) {
    int rows = 1048576 / width, rb = width / 256 * 110;
    int tiles = arm == 5 ? 4 : 2;
    omp_set_schedule(arm == 4 ? omp_sched_static : omp_sched_dynamic, 1);
    #pragma omp parallel
    {
        for (int group = 0; group < EXPERTS; group += 8) {
            #pragma omp for schedule(runtime)
            for (int t = 0; t < 8 * tiles; ++t) {
                int a = t / tiles, e = ((group + a) * 73 + 17) % EXPERTS;
                int first = t % tiles * (rows / tiles);
                for (int o = first; o < first + rows / tiles; o += 8) {
                    const uint8_t *w = weights + e * BYTES + o * rb;
                    float *y = out + e * rows + o;
                    switch (arm) {
                    case 0: gq_f8_iq3_s(y, rows, w, rb, q[a], dx[a], NULL, width, 1); break;
                    case 2: fused(y, w, rb, q[a], dx[a], width, 1, 0); break;
                    case 3: fused(y, w, rb, q[a], dx[a], width, 0, 1); break;
                    default: fused(y, w, rb, q[a], dx[a], width, 0, 0);
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4 || !gq_f8_ok(GQ_IQ3_S, 2048)) return 2;
    FILE *file = fopen(argv[1], "rb");
    uint8_t *weights = malloc(EXPERTS * BYTES);
    float *ref = malloc(EXPERTS * 2048 * sizeof(float)), *out = malloc(EXPERTS * 2048 * sizeof(float));
    if (!file || !weights || !ref || !out) return 3;
    unsigned seed = 42;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 2048; ++i) {
            seed = 1664525u * seed + 1013904223u;
            q[a][i] = (int)((seed >> 8) % 255) - 127;
        }
        for (int i = 0; i < 64; ++i) dx[a][i] = (1 + (a + i) % 19) * 0.001f;
    }
    if (!check_prefixes()) return 6;
    puts("width,round,arm,ms_per_eight");
    for (int shape = 0; shape < 2; ++shape) {
        int width = shape ? 512 : 2048;
        size_t bytes = EXPERTS * (1048576 / width) * sizeof(float);
        if (fseek(file, strtol(argv[2 + shape], NULL, 10), SEEK_SET) ||
            fread(weights, BYTES, EXPERTS, file) != EXPERTS) return 4;
        sweep(0, weights, ref, width);
        for (int round = -1; round < 24; ++round) {
            for (int pos = 0; pos < ARMS; ++pos) {
                int arm = ((round + 2) / 2 + (round & 1 ? pos : ARMS - pos - 1)) % ARMS;
                memset(out, 0xff, bytes);
                double start = omp_get_wtime();
                sweep(arm, weights, out, width);
                double ms = (omp_get_wtime() - start) * 1000 / (EXPERTS / 8);
                if (memcmp(ref, out, bytes)) {
                    fprintf(stderr, "Mismatch at width %d, arm %s\n", width, names[arm]);
                    return 5;
                }
                if (round >= 0) printf("%d,%d,%s,%.8f\n", width, round, names[arm], ms);
            }
        }
    }
    fclose(file);
    free(weights);
    free(ref);
    free(out);
    return 0;
}
