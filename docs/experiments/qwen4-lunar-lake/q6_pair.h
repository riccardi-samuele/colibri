/* Experimental single-token head. R16 stores two sub-blocks in each low plane. */
#include "ggml_quants.h"
enum { HQ_I=2048, HQ_O=248320, HQ_N=HQ_O/16, HQ_B=3360, HQ_G=8*HQ_B };

static inline __m256i hq_hi(__m256i h,int i) {
    h=i==0?_mm256_slli_epi16(h,4):i==1?_mm256_slli_epi16(h,2):i==2?h:_mm256_srli_epi16(h,2);
    return _mm256_and_si256(h,_mm256_set1_epi8(48));
}

static inline __attribute__((always_inline)) void hq_group(float *y,const uint8_t *w,
                                                           const gq_act *a,int hint) {
    __m256 sum[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
    for(int b=0;b<8;b++){
        const uint8_t *o=w+b*HQ_B;
        if(hint && b<7)
            for(int i=0;i<HQ_B;i+=64){
                if(hint==1)_mm_prefetch((const char *)o+HQ_B+i,_MM_HINT_T1);
                else _mm_prefetch((const char *)o+HQ_B+i,_MM_HINT_T0);
            }
        for(int h=0;h<2;h++){
            __m256 d=GQ_R16H_D(o+16*h);
            for(int c=0;c<2;c++){
                __m256 terms[4];
                #pragma GCC unroll 2
                for(int k=0;k<2;k++){
                    __m256i dot[2][2];
                    #pragma GCC unroll 2
                    for(int half=0;half<2;half++){
                        int ix=2*(8*b+4*c+k)+half;
                        __m256i u=_mm256_set1_epi32(-32*a->s[ix]);
                        __m256i v=_mm256_set1_epi32(-32*a->s[ix+4]);
                        __m256i hu=GQ_R16H_LD(o+GQ_Q6R_HP(c,k,half)+32*h);
                        __m256i hv=GQ_R16H_LD(o+GQ_Q6R_HP(c,k+2,half)+32*h);
                        const int8_t *x=a->q+16*ix;
                        #pragma GCC unroll 4
                        for(int i=0;i<4;i++){
                            __m256i q=GQ_R16H_LD(o+GQ_Q6R_QL(2*c+k,4*half+i)+32*h);
                            __m256i lo=_mm256_and_si256(q,_mm256_set1_epi8(15));
                            __m256i hi=_mm256_and_si256(_mm256_srli_epi16(q,4),_mm256_set1_epi8(15));
                            u=GQ_R16_DPU(u,_mm256_or_si256(lo,hq_hi(hu,i)),GQ_R16H_X4(x,i));
                            v=GQ_R16_DPU(v,_mm256_or_si256(hi,hq_hi(hv,i)),GQ_R16H_X4(x+64,i));
                        }
                        dot[0][half]=u;
                        dot[1][half]=v;
                    }
                    for(int t=0;t<2;t++){
                        int r=k+2*t;
                        const uint8_t *sc=o+32+32*(4*c+r)+8*h;
                        __m256 s0=_mm256_mul_ps(d,GQ_R16H_SC8(sc));
                        __m256 s1=_mm256_mul_ps(d,GQ_R16H_SC8(sc+16));
                        terms[r]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot[t][1]),s1,
                                      _mm256_mul_ps(_mm256_cvtepi32_ps(dot[t][0]),s0));
                    }
                }
                for(int r=0;r<4;r++)
                    sum[h]=_mm256_fmadd_ps(terms[r],_mm256_set1_ps(a->d[8*b+4*c+r]),sum[h]);
            }
        }
    }
    for(int h=0;h<2;h++)_mm256_storeu_ps(y+8*h,sum[h]);
}

static void hq_run(int mode,float *y,const float *x,const uint8_t *w) {
    if(mode==0 || mode==1){
        if(gq_matmul(y,x,w,GQ_Q6_K_R16,1,HQ_I,HQ_O))abort();
        return;
    }
    gq_act a={0};
    if(gq_act_set(&a,x,1,HQ_I))abort();
    if(mode==2 || mode==3){
        int chunk=mode==2?8:32;
        #pragma omp parallel for schedule(dynamic,chunk)
        for(int i=0;i<HQ_N;i++)gq_r16_rows(GQ_Q6_K_R16,y+16*i,HQ_O,w+i*HQ_G,&a,HQ_I);
    }else if(mode==7){
        #pragma omp parallel for schedule(dynamic,8)
        for(int i=0;i<HQ_N;i++)hq_group(y+16*i,w+i*HQ_G,&a,0);
    }else{
        #pragma omp parallel for schedule(static)
        for(int i=0;i<HQ_N;i++){
            if(mode==4)hq_group(y+16*i,w+i*HQ_G,&a,0);
            else if(mode==5)hq_group(y+16*i,w+i*HQ_G,&a,1);
            else if(mode==6)hq_group(y+16*i,w+i*HQ_G,&a,2);
            else abort();
        }
    }
    gq_act_free(&a);
}
