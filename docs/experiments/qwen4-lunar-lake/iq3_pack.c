/* Bit-exact IQ3_S_R16 packing experiment for little-endian x86. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "ggml_quants.h"

#ifdef IQ3_REFERENCE
void pack_before(uint8_t *dst, const uint8_t *src, int rows, int width) {
    gq_r16_pack(GQ_IQ3_S_R16, dst, src, rows, width);
}
#else
extern void pack_before(uint8_t *, const uint8_t *, int, int);
static __attribute__((noinline)) void pack_after(uint8_t *dst, const uint8_t *src, int rows, int width) {
    gq_r16_pack(GQ_IQ3_S_R16, dst, src, rows, width);
}

int main(int argc, char **argv) {
    enum { COUNT=256, RAW=450560, HELD=565248 };
    if (argc != 4) return 2;
    FILE *f = fopen(argv[1], "rb");
    uint8_t *raw = malloc(COUNT*RAW), *ref = malloc(COUNT*HELD), *out = malloc(COUNT*HELD);
    if (!raw || !ref || !out || !f) return 3;
    puts("width,round,arm,ms");
    for (int shape = 0; shape < 2; ++shape) {
        int width = shape ? 512 : 2048, rows = 1048576 / width;
        if (fseek(f, strtol(argv[shape+2], NULL, 10), SEEK_SET) ||
            fread(raw, RAW, COUNT, f) != COUNT) return 4;
        for (int n = -2; n < 24; ++n) {
            int fast = (n+4)%4 == 1 || (n+4)%4 == 2;
            uint8_t *dest = fast ? out : ref;
            double start = omp_get_wtime();
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < COUNT; ++e) {
                if (fast) pack_after(dest+e*HELD, raw+e*RAW, rows, width);
                else pack_before(dest+e*HELD, raw+e*RAW, rows, width);
            }
            double ms = 1000 * (omp_get_wtime()-start);
            if (n >= -1 && memcmp(ref, out, COUNT*HELD)) return 5;
            if (n >= 0) printf("%d,%d,%d,%.5f\n", width, n/2, fast, ms);
        }
    }
    fclose(f);
    free(raw); free(ref); free(out);
    return 0;
}
#endif
