/* Compare file rows, fused file rows, existing R16 codes and offset binary.
 * Reuse the exact same activations, permutation and row dimensions as iq3_probe. */
#define main original_probe_main
#include "iq3_probe.c"
#undef main

enum { PACKED = 4096 * 138, N = 5 };
static int32_t sums[8][128];
static const char *layout[N] = {"file", "fused", "codes", "offset", "dual"};

/* Each signed odd level w maps to a nibble n=(w+15)/2.
 * For a group of 32, sum(w*x) = 2*sum(n*x) - 15*sum(x). */
static void recode(uint8_t *data) {
    for (int k = 0; k < PACKED / 2208; ++k) {
        uint8_t *p = data + k * 2208 + 160;
        for (int j = 0; j < 2048; ++j) {
            unsigned lo = (15 + GQ_IQ3S_CODES[p[j] & 15]) / 2;
            unsigned hi = (15 + GQ_IQ3S_CODES[p[j] >> 4]) / 2;
            p[j] = lo | (hi << 4);
        }
    }
}

static inline __attribute__((always_inline))
void offset_dot(float *out, const uint8_t *grp, int a, int width, int dual) {
    __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256i mask = _mm256_set1_epi8(15);
    for (int k = 0; k < width / 256; ++k) {
        const uint8_t *o = grp + k * 2208;
        for (int h = 0; h < 2; ++h) {
            __m256 d = GQ_R16H_D(o + 16 * h);
            for (int i = 0; i < 8; ++i) {
                int j = k * 8 + i;
                const uint8_t *x = (const uint8_t *)q[a] + j * 32;
                __m256i p = _mm256_setzero_si256(), t = p;
                #pragma GCC unroll 4
                for (int u = 0; u < 4; ++u) {
                    const __m256i v = GQ_R16H_LD(o + 160 + (4 * i + u) * 64 + 32 * h);
                    const __m256i lo = _mm256_and_si256(v, mask);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
                    const __m256i xl = _mm256_set1_epi32(gq_rd32(x + u * 4));
                    const __m256i xh = _mm256_set1_epi32(gq_rd32(x + 16 + u * 4));
                    p = GQ_F8_DPU(p, lo, xl);
                    if (dual) t = GQ_F8_DPU(t, hi, xh);
                    else p = GQ_F8_DPU(p, hi, xh);
                }
                if (dual) p = _mm256_add_epi32(p, t);
                int bias = 15 * (sums[a][2*j] + sums[a][2*j+1]);
                p = _mm256_sub_epi32(_mm256_add_epi32(p, p), _mm256_set1_epi32(bias));
                __m256 scale = _mm256_mul_ps(d, GQ_R16H_SC8(o + 32 + 16 * i + 8 * h));
                scale = _mm256_mul_ps(scale, _mm256_set1_ps(dx[a][j]));
                acc[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), scale, acc[h]);
            }
        }
    }
    for (int h = 0; h < 2; ++h) _mm256_storeu_ps(out + 8*h, acc[h]);
}

static void trial(int arm, uint8_t **data, float *out, int width) {
    const int rows = 1048576 / width, rb = width / 256 * 110;
    #pragma omp parallel
    {
        for (int group = 0; group < EXPERTS; group += 8) {
            #pragma omp for schedule(dynamic,1)
            for (int t = 0; t < 16; ++t) {
                int a = t / 2, e = ((group + a) * 73 + 17) % EXPERTS;
                int first = t % 2 * (rows / 2);
                for (int o = first; o < first + rows / 2; o += 16) {
                    const uint8_t *w = data[arm] + e * (arm < 2 ? BYTES : PACKED)
                                     + o * (arm < 2 ? rb : width / 256 * 138);
                    float *y = out + e * rows + o;
                    if (arm == 0 || arm == 1) {
                        for (int h = 0; h < 16; h += 8) {
                            if (arm) fused(y+h, w+h*rb, rb, q[a], dx[a], width, 0, 0);
                            else gq_f8_iq3_s(y+h, rows, w+h*rb, rb, q[a], dx[a], NULL, width, 1);
                        }
                    } else if (arm == 2) {
                        gq_r16h_iq3_s(y, rows, w, q[a], dx[a], sums[a], width, 1);
                    } else if (arm == 3) offset_dot(y, w, a, width, 0);
                    else offset_dot(y, w, a, width, 1);
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    FILE *f = fopen(argv[1], "rb");
    uint8_t *file = malloc(EXPERTS * BYTES), *codes = malloc(EXPERTS * PACKED);
    uint8_t *offset = malloc(EXPERTS * PACKED);
    uint8_t *data[N] = {file, file, codes, offset, offset};
    float *ref = malloc(EXPERTS * 2048 * sizeof(float)), *out = malloc(EXPERTS * 2048 * sizeof(float));
    if (!f || !file || !codes || !offset || !out || !ref) return 3;
    unsigned seed = 42;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 2048; ++i) {
            seed = 1664525u * seed + 1013904223u;
            q[a][i] = (int)((seed >> 8) % 255) - 127;
            sums[a][i/16] += q[a][i];
        }
        for (int i = 0; i < 64; ++i) dx[a][i] = (1 + (a + i) % 19) * 0.001f;
    }
    puts("width,round,arm,ms_per_eight");
    for (int shape = 0; shape < 2; ++shape) {
        int width = shape ? 512 : 2048, rows = 1048576 / width;
        size_t bytes = EXPERTS * rows * sizeof(float);
        if (fseek(f, strtol(argv[shape+2], NULL, 10), SEEK_SET) ||
            fread(file, BYTES, EXPERTS, f) != EXPERTS) return 4;
        double start = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < EXPERTS; ++i)
            gq_r16_pack(GQ_IQ3_S_R16, codes + i * PACKED, file + i * BYTES, rows, width);
        fprintf(stderr, "%d packing ms %.3f\n", width, 1000 * (omp_get_wtime() - start));
        memcpy(offset, codes, EXPERTS * PACKED);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < EXPERTS; ++i) recode(offset + i * PACKED);
        trial(0, data, ref, width);
        for (int round = -1; round < 20; ++round) {
            for (int pos = 0; pos < N; ++pos) {
                int arm = ((round + 2) / 2 + (round & 1 ? pos : N - pos - 1)) % N;
                memset(out, 0xff, bytes);
                start = omp_get_wtime();
                trial(arm, data, out, width);
                double ms = 1000 * (omp_get_wtime() - start) / (EXPERTS / 8);
                if (memcmp(ref, out, bytes)) {
                    fprintf(stderr, "Mismatch at width %d, arm %s\n", width, layout[arm]);
                    return 5;
                }
                if (round >= 0) printf("%d,%d,%s,%.8f\n", width, round, layout[arm], ms);
            }
        }
    }
    fclose(f);
    free(file); free(codes); free(offset); free(out); free(ref);
}
