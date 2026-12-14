// Replay the 14 Q5_K DeltaNet layers in their original order.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dn_kernel.h"

enum { layers = 14, steps = 395, outputs = DN_Q+DN_Z,
       per_layer = outputs/16*(DN_I/256), stride = outputs+DN_I };

static void *load(const char *path, size_t size) {
    FILE *f = fopen(path, "rb");
    void *p = aligned_alloc(64, size);
    if (!p || !f || fread(p,1,size,f)!=size || fgetc(f)!=EOF || fclose(f)) abort();
    return p;
}

int main(int argc, char **argv) {
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n < 6 || n > steps) return 1;
    uint8_t *w = load("dn.w", layers*per_layer*DN_B);
    float *xy = load("dn.xy", (size_t)steps*layers*stride*sizeof(float));
    uint8_t *wide = aligned_alloc(64, layers*per_layer*DN_W);
    float *out = aligned_alloc(64, layers*outputs*sizeof(float));
    if (!wide || !out) abort();
    double start = omp_get_wtime();
    dn_expand(wide, w, layers*per_layer);
    fprintf(stderr,"expand %.6f s\n",omp_get_wtime()-start);
    puts("step,position,mode,q_ms,z_ms,total_ms");
    for (int i = -6; i < n; i++) {
        int step = i < 0 ? 0 : i*steps/n;
        for (int pos = 0; pos < 6; pos++) {
            static const int order[] = {0,1,5,2,4,3};
            int mode = (order[pos]+i+6)%6, bytes = mode==5 ? DN_W : DN_B;
            double qt = 0, zt = 0;
            start = omp_get_wtime();
            for (int l = 0; l < layers; l++) {
                float *x = xy + (step*layers+l)*stride;
                const uint8_t *wq = (mode==5 ? wide : w) + l*per_layer*bytes;
                const uint8_t *wz = wq + DN_Q/16*(DN_I/256)*bytes;
                float *q = out+l*outputs, *z = q+DN_Q;
                if (mode) dn_pair(mode,q,z,x,wq,wz);
                else {
                    double t = omp_get_wtime();
                    if (gq_matmul(q,x,wq,GQ_Q5_K_R16,1,DN_I,DN_Q)) abort();
                    double mid = omp_get_wtime();
                    if (gq_matmul(z,x,wz,GQ_Q5_K_R16,1,DN_I,DN_Z)) abort();
                    qt += mid-t;
                    zt += omp_get_wtime()-mid;
                }
            }
            double elapsed = omp_get_wtime()-start;
            for (int l = 0; l < layers; l++)
                if (memcmp(out+l*outputs,xy+(step*layers+l)*stride+DN_I,outputs*sizeof(float))) {
                    fprintf(stderr,"Mismatch step=%d layer=%d mode=%d\n",step,l,mode);
                    return 2;
                }
            if (i>=0) printf("%d,%d,%d,%.6f,%.6f,%.6f\n",step,pos,mode,qt*1e3,zt*1e3,elapsed*1e3);
        }
    }
    free(out); free(wide); free(xy); free(w);
}
