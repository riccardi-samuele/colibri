"""Warm-only IQ3_S comparison. Cache alternate data solely for observed decode slots."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import iq3_cross as cross

ARMS = ("base", "codes", "dual")
CACHE = r"""
/* At capacity 256 each slot keeps its identity. Only touched slots get shadows.
 * Never install alternate bytes into a slot or pass them to generic readers. */
typedef struct {
    Q38Weight *weight;
    void *data;
    uint8_t *codes, *dual;
} IQShadow;
static IQShadow shadows[40*256*3];
static int nshadow;
static IQShadow *index_by_weight[65536];
static IQShadow **find_slot(const Q38Weight *w) {
    unsigned i=(((uintptr_t)w>>3)*2654435761u)&65535;
    while(index_by_weight[i] && index_by_weight[i]->weight!=w) i=(i+1)&65535;
    return index_by_weight+i;
}
static void capture_slots(Model *m, uint64_t before) {
    if (m->c.layers!=40 || m->c.experts!=256 || m->c.hidden!=2048 || m->c.inter!=512) abort();
    for (int l=0; l<40; l++) {
        LCache *lc=&m->cache[l];
        if (lc->cap!=256 || lc->n>256) abort();
        for (int i=0; i<lc->n; i++) {
            Slot *s=&lc->slots[i];
            if (s->used<=before) continue;
            Q38Weight *ws[]={&s->gate,&s->up,&s->down};
            for (int j=0; j<3; j++) {
                Q38Weight *w=ws[j];
                if (w->kind!=Q38_WEIGHT_GGML || w->gq_type!=GQ_IQ3_S) continue;
                if (!w->owns_data || w->rows*w->cols!=1048576 || w->rows%16) abort();
                shadows[nshadow]=(IQShadow){w,w->data,NULL,NULL};
                *find_slot(w)=shadows+nshadow++;
            }
        }
    }
    fprintf(stderr,"[shadow] %d matrices, %lld bytes per copy\n",nshadow,(long long)nshadow*PACKED);
    if (!nshadow || nshadow>7400) abort();
    double start=omp_get_wtime();
    #pragma omp parallel for schedule(dynamic,1)
    for (int i=0; i<nshadow; i++) {
        IQShadow *s=shadows+i;
        s->codes=malloc(PACKED);
        s->dual=malloc(PACKED);
        if (!s->codes || !s->dual) abort();
        gq_r16_pack(GQ_IQ3_S_R16,s->codes,s->data,s->weight->rows,s->weight->cols);
        memcpy(s->dual,s->codes,PACKED);
        recode(s->dual,PACKED/2208);
    }
    fprintf(stderr,"[shadow] both layouts built in %.3f s\n",omp_get_wtime()-start);
}
static void release_slots(void) {
    for (int i=0; i<nshadow; i++) {
        free(shadows[i].codes);
        free(shadows[i].dual);
    }
    memset(index_by_weight,0,sizeof(index_by_weight));
    nshadow=0;
}
"""


def build(out):
    cross.build(out, compile_engine=False)
    engine = out / "c"
    # Restore the stock header and reuse only the request-order instrumentation.
    header = engine / "ggml_quants.h"
    header.write_bytes(subprocess.check_output(
        ["git", "show", cross.REV + ":c/ggml_quants.h"], cwd=cross.ROOT))
    kernel = Path(__file__).with_name("iq3_layout.c").read_text()
    kernel = kernel[kernel.index("/* Each signed"):kernel.index("static void trial")]
    kernel = kernel.replace("int a, int width, int dual", "const gq_act *ga, int width, int dual")
    for src, dst in (("q[a]", "ga->q"), ("dx[a]", "ga->d"), ("sums[a]", "ga->s")):
        kernel = kernel.replace(src, dst)
    core = engine / "qwen38_core.h"
    marker = "static void q38_rows(float *y,int ys,"
    cross.replace(core, marker, "enum { PACKED=4096*138 };\nstatic int iq_arm;\n" +
                  kernel + CACHE + marker)
    marker = "        const int64_t rb=gq_row_bytes(w->gq_type,I);"
    cross.replace(core, marker, """        if(iq_arm && w->gq_type==GQ_IQ3_S){
            if(n!=1 || ga->S!=1 || r0%16 || r1%16)abort();
            const IQShadow *s=*find_slot(w);
            if(!s || s->data!=w->data || I!=w->cols)abort();
            for(int o=r0;o<r1;o+=16) {
                size_t off=(size_t)o*(I/256)*138;
                if(iq_arm==1) gq_r16_rows(GQ_IQ3_S_R16,y+o,ys,s->codes+off,ga,I);
                else offset_dot(y+o,s->dual+off,ga,I,1);
            }
            return;
        }
""" + marker)
    source = engine / "qwen38.c"
    marker = "    unsigned idx = turn++;"
    cross.replace(source, marker, marker + """
    uint64_t before_clock=m->clock;
""")
    marker = "    q38_spec_end(m, &spec);"
    cross.replace(source, marker, marker + """
    if (!idx) capture_slots(m,before_clock);
    else if (idx+1==sizeof(order)) release_slots();""")
    subprocess.run(["make", "-B", "ARCH=native", "qwen38"], cwd=engine, check=True, stdout=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--size", type=int, choices=cross.DEPTH)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(cross.ROOT) or os.getenv("DUMP") or os.getenv("GQ_EXACT"):
        parser.error("Use a new external directory and unset DUMP and GQ_EXACT")
    cross.ARMS = ARMS
    if args.size:
        os.sched_setaffinity(0, range(4))
        cross.run(out, args.model.resolve(), args.size, 64)
    else:
        build(out)
