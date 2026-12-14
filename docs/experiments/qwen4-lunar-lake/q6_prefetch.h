#include "q6_generated.h"

static void hq_compare(int mode,float *y,const float *x,const uint8_t *w){
    if(mode<2 || mode==5){
        hq_run(mode,y,x,w);
        return;
    }
    gq_act a={0};
    if(gq_act_set(&a,x,1,HQ_I))abort();
    #pragma omp parallel for schedule(static)
    for(int i=0;i<HQ_N;i++){
        float *out=y+16*i;
        const uint8_t *g=w+i*HQ_G;
        #define HQ_ORIG(D,S,T) hq_original(out,HQ_O,g,a.q,a.d,a.s,HQ_I,1,D,S,T)
        switch(mode){
            case 2: HQ_ORIG(1,64,0); break;
            case 3: HQ_ORIG(2,64,0); break;
            case 4: HQ_ORIG(1,128,0); break;
            case 6: HQ_ORIG(1,64,1); break;
            case 7: HQ_ORIG(1,256,0); break;
            default: abort();
        }
        #undef HQ_ORIG
    }
    gq_act_free(&a);
}
