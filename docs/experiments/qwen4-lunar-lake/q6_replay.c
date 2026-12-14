#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "q6_pair.h"
#ifdef HQ_COMPARE
#include "q6_prefetch.h"
#define hq_run hq_compare
#endif

static void *load(const char *file,size_t size){
    FILE *f=fopen(file,"rb");
    void *p=aligned_alloc(64,size);
    if(!f || !p || fread(p,1,size,f)!=size || fgetc(f)!=EOF || fclose(f))abort();
    return p;
}

/* Same input size and static team. Checksum forces every vector to be read. */
static unsigned scan(const uint8_t *w){
    unsigned hash=0;
    #pragma omp parallel for schedule(static) reduction(+:hash)
    for(int g=0;g<HQ_N;g++){
        const uint8_t *base=w+g*HQ_G;
        __m256i a=_mm256_setzero_si256(),b=a;
        for(int j=0;j<HQ_G;j+=64){
            a=_mm256_add_epi32(a,GQ_R16H_LD(base+j));
            b=_mm256_add_epi32(b,GQ_R16H_LD(base+j+32));
        }
        unsigned tmp[8];
        _mm256_storeu_si256((__m256i *)tmp,_mm256_add_epi32(a,b));
        for(int k=0;k<8;k++)hash+=tmp[k];
    }
    return hash;
}

int main(int argc,char **argv){
    int n=argc==2?atoi(argv[1]):0;
    if(n<8 || n>400 || n%8)return 1;
    const uint8_t *w=load("weight",HQ_N*HQ_G);
    const float *x=load("input",400*HQ_I*sizeof(float));
    const float *ref=load("logits",400*HQ_O*sizeof(float));
    float *out=aligned_alloc(64,HQ_O*sizeof(float));
    if(!out)abort();
    unsigned hash=scan(w);
    fprintf(stderr,"checksum %u\n",hash);
    puts("row,position,mode,ms");
    for(int i=-8;i<n;i++){
        int r=i<0?0:400*i/n;
        for(int j=0;j<9;j++){
            const int order[]={0,1,7,2,6,3,5,4};
            int mode=j==8?8:(order[j]+8+i)%8;
            double start=omp_get_wtime();
            if(mode==8){
                if(scan(w)!=hash)abort();
            }else hq_run(mode,out,x+r*HQ_I,w);
            double ms=(omp_get_wtime()-start)*1000;
            if(mode!=8 && memcmp(out,ref+r*HQ_O,HQ_O*sizeof(float))){
                fprintf(stderr,"mismatch row %d mode %d\n",r,mode);
                return 2;
            }
            if(i>=0)printf("%d,%d,%d,%.6f\n",r,j,mode,ms);
        }
    }
    free(out);free((void *)ref);free((void *)x);free((void *)w);
}
