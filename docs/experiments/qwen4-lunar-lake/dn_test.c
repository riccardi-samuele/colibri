// Exhaust bit extraction and compare exact-sized, misaligned groups under sanitizers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dn_kernel.h"

static unsigned state = 258;
static unsigned next_value(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

int main(void) {
    for (int ib=0; ib<8; ib++) for (int lo=0; lo<256; lo++) for (int hi=0; hi<256; hi++) {
        __m256i l = _mm256_set1_epi16(lo | ((255-lo)<<8));
        __m256i h = _mm256_set1_epi16(hi | ((255-hi)<<8));
        unsigned actual = _mm256_extract_epi16(dn_code(l,h,ib),0);
        unsigned want = ((lo >> (4*(ib&1))) & 15) | (((hi >> ib)&1)<<4);
        if (actual != (want | ((31-want)<<8))) abort();
    }
    const size_t bytes = DN_B*(DN_I/256);
    for (int trial=0; trial<512; trial++) {
        int pad=trial%64;
        uint8_t *raw=malloc(bytes+pad);
        if (!raw) abort();
        uint8_t *w=raw+pad;
        for (size_t j=0; j<bytes; j++) w[j]=next_value();
        for (int b=0;b<DN_I/256;b++) {
            // Finite positive FP16 scales across the normal weight ranges.
            for (int j=1;j<64;j+=2) w[b*DN_B+j]=4+next_value()%56;
            if (trial<64) memset(w+b*DN_B+320,(trial&1)?255:0,DN_B-320);
        }
        float x[DN_I], corr[DN_I/32], gold[16], test[16];
        for (int i=0;i<DN_I;i++)
            x[i]=trial<8 ? (trial==0 ? 0.f : (i%2 ? 1.f : -1.f)) :
                 ((int)(next_value()%65536)-32768)/4096.f;
        gq_act a={0};
        if (gq_act_set(&a,x,1,DN_I)) abort();
        for (int k=0;k<DN_I/32;k++) corr[k]=a.d[k]*(float)(a.s[2*k]+a.s[2*k+1]);
        gq_r16_rows(GQ_Q5_K_R16,gold,16,w,&a,DN_I);
        dn_group(test,w,&a,corr,4);
        if (memcmp(gold,test,sizeof gold)) abort();
        gq_act_free(&a);
        free(raw);
    }
    puts("524288 extraction cases and 512 groups passed");
}
