// Synthetic single-query QSA study. Include the same engine math and heap
// used in the real-activation audit. No model or runtime cache is modified.
#define main engine_unused_main
#include "qwen38.c"
#undef main
#define main rank_unused_main
#include "rank.c"
#undef main

enum { WIDTH=128, GROUP=4, HEADS=4, KEEP=512, LAYERS=10 };
static unsigned state=41;
static float sample(void) {
    state=1664525u*state+1013904223u;
    return ((int)(state>>8)-8388608)*0x1p-22f;
}

static void prepare(float *out,const float *raw,const float *norm,int b) {
    memset(out,0,WIDTH*sizeof(float));
    for(int r=0;r<GROUP;r++)
        for(int d=0;d<WIDTH;d++)out[d]+=raw[r*WIDTH+d]/GROUP;
    q38_rms0(out,out,norm,WIDTH,1e-6f);
    q38_rope(out,WIDTH,64,b*GROUP,10000000.f);
}

// Only for finite, nonnegative binary32 scores. The input is in ascending
// block order. Preserve this order among ties at the threshold.
static uint32_t bits(float x) {
    uint32_t u;
    memcpy(&u,&x,sizeof(u));
    return x==0 ? 0 : u;
}

static void radix_top(Block *a,int n) {
    int need=KEEP;
    uint32_t prefix=0, mask=0;
    for(int shift=24;shift>=0;shift-=8){
        int bins[256]={0};
        for(int i=0;i<n;i++){
            uint32_t u=bits(a[i].score);
            if((u&mask)==prefix)bins[(u>>shift)&255]++;
        }
        int j=255;
        while(j>=0 && bins[j]<need)need-=bins[j--];
        if(j<0)abort();
        prefix|=(uint32_t)j<<shift;
        mask|=255u<<shift;
    }
    int out=0;
    for(int i=0;i<n;i++){
        uint32_t u=bits(a[i].score);
        if(u>prefix || (u==prefix && need>0)){
            if(u==prefix)need--;
            a[out++]=a[i];
        }
    }
    if(out!=KEEP)abort();
    qsort(a,KEEP,sizeof(Block),order);
}

static void run_depth(int depth) {
    int n=depth/GROUP;
    size_t count=(size_t)n*LAYERS*WIDTH;
    float *raw=falloc(count*GROUP),*keys=falloc(count),norm[WIDTH],q[HEADS*WIDTH];
    Block *work=malloc(n*sizeof(Block)),*expected=malloc(LAYERS*KEEP*sizeof(Block));
    if(!work||!expected)abort();
    for(size_t i=0;i<count*GROUP;i++)raw[i]=sample();
    for(int i=0;i<WIDTH;i++)norm[i]=sample();
    for(int i=0;i<n*LAYERS;i++)prepare(keys+i*WIDTH,raw+i*WIDTH*GROUP,norm,i%n);
    for(int rep=0;rep<=12;rep++){
        for(int i=0;i<HEADS*WIDTH;i++)q[i]=sample();
        // Alternate timing order. Save the reference separately before timing.
        for(int pass=-1;pass<6;pass++){
            int arm=pass<0?0:(pass+rep)%6;
            double scoring=0,ranking=0;
            for(int layer=0;layer<LAYERS;layer++){
                double start=us();
                #pragma omp parallel for schedule(dynamic,16)
                for(int b=0;b<n;b++){
                    int offset=(layer*n+b)*WIDTH;
                    float tmp[WIDTH];
                    const float *key=keys+offset;
                    if(!(arm&1)){
                        prepare(tmp,raw+offset*GROUP,norm,b);
                        key=tmp;
                    }
                    float score=0;
                    for(int h=0;h<HEADS;h++){
                        float a=q38_dot8(q+h*WIDTH,key,WIDTH);
                        if(a>0)score+=a;
                    }
                    work[b]=(Block){score/sqrtf(WIDTH),b};
                }
                double mid=us();
                if(arm>=4)radix_top(work,n);
                else if(arm&2)select_blocks(work,n,KEEP);
                else qsort(work,n,sizeof(Block),order);
                scoring+=mid-start;
                ranking+=us()-mid;
                Block *ref=expected+layer*KEEP;
                if(pass<0)memcpy(ref,work,KEEP*sizeof(Block));
                else if(memcmp(ref,work,KEEP*sizeof(Block)))abort();
            }
            if(rep&&pass>=0)printf("%d,%d,%d,%.3f,%.3f\n",depth,rep,arm,scoring,ranking);
        }
    }
    free(raw);free(keys);free(work);free(expected);
}

int main(void) {
    Block ties[4096];
    for(int i=0;i<4096;i++)ties[i]=(Block){0.f,i};
    radix_top(ties,4096);
    for(int i=0;i<KEEP;i++)if(ties[i].block!=i)abort();
    puts("depth,repeat,arm,score_us,rank_us");
    run_depth(4096);
    run_depth(8192);
    run_depth(32768);
    run_depth(131072);
    return 0;
}
