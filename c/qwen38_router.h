#ifndef COLI_QWEN38_ROUTER_H
#define COLI_QWEN38_ROUTER_H

/* The FP32 router influences top-k ties. Vectorize independent outputs,
 * preserving the original input order and separate product rounding.
 * Use the build's ISA selection, as in ggml_quants.h. */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__) && !defined(__FAST_MATH__)
#include <immintrin.h>
#define Q38_ROUTER_TILE 1

/* 128 inputs per panel keep each worker's scratch at 4 KiB. Only the
 * first panel starts at zero. Later panels resume the same FP32 sum. */
__attribute__((noinline,optimize("fp-contract=off")))
static void q38_router_tile(float *y,const float *x,const float *w,int rows) {
    enum { I=2048, O=256, K=128 };
    #pragma omp parallel for schedule(static)
    for(int o=0;o<O;o+=8){
        float panel[K][8];
        for(int base=0;base<I;base+=K){
            for(int i=0;i<K;i++)for(int j=0;j<8;j++)
                panel[i][j]=w[(o+j)*I+base+i];
            int s=0;
            for(;s+8<=rows;s+=8){
                __m256 a[8];
                for(int r=0;r<8;r++)
                    a[r]=base?_mm256_loadu_ps(y+(s+r)*O+o):_mm256_setzero_ps();
                for(int i=0;i<K;i++){
                    __m256 weights=_mm256_loadu_ps(panel[i]);
                    for(int r=0;r<8;r++){
                        __m256 input=_mm256_set1_ps(x[(s+r)*I+base+i]);
                        a[r]=_mm256_add_ps(a[r],_mm256_mul_ps(input,weights));
                    }
                }
                for(int r=0;r<8;r++)_mm256_storeu_ps(y+(s+r)*O+o,a[r]);
            }
            for(;s<rows;s++){
                __m256 a=base?_mm256_loadu_ps(y+s*O+o):_mm256_setzero_ps();
                for(int i=0;i<K;i++){
                    __m256 input=_mm256_set1_ps(x[s*I+base+i]);
                    a=_mm256_add_ps(a,_mm256_mul_ps(input,_mm256_loadu_ps(panel[i])));
                }
                _mm256_storeu_ps(y+s*O+o,a);
            }
        }
    }
}

/* Probe the compiled reference once at model load. (-1) + (1+2^-23)
 * times (1-2^-23) is zero with separate rounding and nonzero with FMA.
 * Exercise both the main loop and the tail across a panel boundary. */
static int q38_router_compatible(void) {
    enum { S=17, I=2048, O=256 };
    float *buf=calloc(S*I+O*I+2*S*O,sizeof(float));
    if(!buf)return 0;
    float *w=buf+S*I,*ref=w+O*I,*trial=ref+S*O;
    for(int s=0;s<S;s++){buf[s*I+127]=-1.f;buf[s*I+128]=1.f+0x1p-23f;}
    for(int o=0;o<O;o++){w[o*I+127]=1.f;w[o*I+128]=1.f-0x1p-23f;}
    q38_matmul(ref,buf,w,S,I,O);
    q38_router_tile(trial,buf,w,S);
    int ok=!memcmp(ref,trial,S*O*sizeof(float));
    free(buf);
    return ok;
}
#else
static int q38_router_compatible(void) { return 0; }
#endif
#endif
