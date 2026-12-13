// Experimental CPU router for S x 2048 by 256 x 2048, FP32.
// Vectorize eight independent outputs. Each lane keeps input order.
#if !defined(__AVX2__) || !defined(__GNUC__) || defined(__clang__)
#error This experiment targets GCC with AVX2.
#endif
#include <immintrin.h>

__attribute__((optimize("fp-contract=off")))
static void router_tile(float *y, const float *x, const float *w, int rows) {
    enum { width = 2048, outputs = 256 };
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < outputs; o += 8) {
        float packed[width][8];
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < 8; ++j)
                packed[i][j] = w[(o+j)*width+i];
        int s = 0;
        for (; s+8 <= rows; s += 8) {
            __m256 sums[8];
            for (int r = 0; r < 8; ++r) sums[r] = _mm256_setzero_ps();
            for (int i = 0; i < width; ++i) {
                __m256 weights = _mm256_loadu_ps(packed[i]);
                for (int r = 0; r < 8; ++r) {
                    __m256 input = _mm256_set1_ps(x[(s+r)*width+i]);
                    sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(input, weights));
                }
            }
            for (int r = 0; r < 8; ++r)
                _mm256_storeu_ps(y+(s+r)*outputs+o, sums[r]);
        }
        for (; s < rows; ++s) {
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < width; ++i) {
                __m256 input = _mm256_set1_ps(x[s*width+i]);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(input, _mm256_loadu_ps(packed[i])));
            }
            _mm256_storeu_ps(y+s*outputs+o, sum);
        }
    }
}
