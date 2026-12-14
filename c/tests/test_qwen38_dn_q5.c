/* Q5_Kr16 DeltaNet decode. No checkpoint or external library required. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#define QWEN38_TEST_SERVE
#include "../qwen38.c"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
#ifndef Q38_DN_Q5_CPU
    puts("Q5_Kr16 T1 unavailable on this build");
#else
    enum { I=Q38_Q5_I, Q=Q38_Q5_QKV, Z=Q38_Q5_Z };
    const size_t rb=gq_row_bytes(GQ_Q5_K_R16,I);
    REQUIRE(rb*16 == (I/256)*Q38_Q5_B);
    uint8_t *raw=malloc((Q+Z)*rb+1);
    REQUIRE(raw);
    uint8_t *w=raw+1;
    Q38Weight q={.rows=Q,.cols=I,.kind=Q38_WEIGHT_GGML,.gq_type=GQ_Q5_K_R16,.data=w};
    Q38Weight z=q;
    z.rows=Z;
    z.data=w+Q*rb;
    REQUIRE(q38_q5_eligible(&q,&z,1,I,Q,Z));
    REQUIRE(!q38_q5_eligible(&q,&z,2,I,Q,Z));
    REQUIRE(!q38_q5_eligible(&q,&z,1,I-1,Q,Z));
    REQUIRE(!q38_q5_eligible(&z,&q,1,I,Q,Z));
    z.gq_type=GQ_Q4_K_R16;
    REQUIRE(!q38_q5_eligible(&q,&z,1,I,Q,Z));
    z.gq_type=GQ_Q5_K_R16;
    double stats=0;
    q.act2=&stats;
    REQUIRE(!q38_q5_eligible(&q,&z,1,I,Q,Z));
    q.act2=NULL;

    uint32_t seed=258;
    for (size_t j=0;j<(Q+Z)*rb;j++) {
        seed=1664525u*seed+1013904223u;
        w[j]=(uint8_t)(seed>>24);
    }
    /* Keep all FP16 scales finite. Exercise both planes and the last group. */
    for (size_t b=0;b<(Q+Z)*rb;b+=Q38_Q5_B)
        for (int j=1;j<64;j+=2) w[b+j]=4+w[b+j]%56;
    float x[I], ref[Q+Z], test[Q+Z];
    for (int trial=0;trial<3;trial++) {
        for (int j=0;j<I;j++)
            x[j]=trial==0 ? 0.f : trial==1 ? (j%2 ? 1.f : -1.f) : ((j*151)%257-128)/16.f;
        REQUIRE(!gq_matmul(ref,x,w,GQ_Q5_K_R16,1,I,Q));
        REQUIRE(!gq_matmul(ref+Q,x,w+Q*rb,GQ_Q5_K_R16,1,I,Z));
        memset(test,0xff,sizeof test);
        q38_q5_pair(test,test+Q,x,w,w+Q*rb);
        REQUIRE(!memcmp(ref,test,sizeof ref));
    }
    free(raw);
    puts("Q5_Kr16 T1 pair matches both reference projections");
#endif
    return 0;
}
