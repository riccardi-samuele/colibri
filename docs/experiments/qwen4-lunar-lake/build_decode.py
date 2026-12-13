"""Instrument a disposable CPU export for single-row decode attribution."""
from pathlib import Path
import sys

import build_trace

# The exact engine revision used in the paired context runs.
REV = "c682b91f20417f13d242c38edfb45ee0a4020f74"


def instrument(text):
    replace = build_trace.replace_once
    signature = "static float *q38_forward(Model *m,const int *ids,int S,int pos_base,int nlogits,float **streams) {"
    text = replace(text, signature, signature + r'''
    fprintf(stderr,"[step] %d %d\n",S,pos_base);''')
    marker = "q38_tm_add(m,Q38_TM_DENSE_MATMUL,started);"
    text = replace(text, marker, marker + r'''
    if(S==1)fprintf(stderr,"[matrix] %d %d %s %.3f\n",I,O,
        weight->q8?"int8":weight->kind==Q38_WEIGHT_GGML?
        gq_type_name(weight->gq_type):"other",1e6*(now_s()-started));''')
    # Only one row can execute the sort in a single-row attention call.
    text = replace(text, "double qsa_started=now_s();",
                   "double sort_s=0, qsa_started=now_s();")
    sort = "if(blocks)qsort(rk,(size_t)blocks,sizeof(Q38Block),q38_block_desc);"
    text = replace(text, sort, "double sort_start=S==1?now_s():0;\n            " +
                   sort + "\n            if(S==1)sort_s=now_s()-sort_start;")
    marker = "double index_dt=now_s()-qsa_started;"
    text = replace(text, marker, marker + r'''
    if(S==1)fprintf(stderr,"[index] %d %.3f %.3f\n",
                    maxblocks,1e6*index_dt,1e6*sort_s);
    ''')
    start = text.index("static int q38_moe_decode_grouped(")
    end = text.index("q38_tm_add(m,Q38_TM_ROUTED_EXPERT,started);", start)
    body = text[start:end]
    marker = "loaded=nw>=2?"
    body = replace(body, marker, "double wave=now_s();\n    " + marker)
    marker = "kin=kdn=Q38_ROWS_NONE;"
    body = replace(body, marker, "double ready=now_s();\n    " + marker)
    # Master records when it leaves each existing implicit barrier.
    # No extra barrier. Intervals include scheduling and synchronization.
    marker = "        #pragma omp parallel\n"
    body = replace(body, marker, "        double begin=now_s(),gate_end=0,act_end=0;\n" + marker)
    for loop, stamp in (("schedule(static)\n            for(int p=pa;", "gate_end"),
                        ("schedule(dynamic,1)\n            for(int it=0;it<nw*cH;", "act_end")):
        marker = "            #pragma omp for " + loop
        body = replace(body, marker, "            #pragma omp master\n"
                       "            { " + stamp + "=now_s(); }\n" + marker)
    marker = "        }\n    }\n    /* the tier promotes"
    body = replace(body, marker, r'''        }
        if(S==1 && kin==Q38_ROWS_GQ && kdn==Q38_ROWS_GQ){
            double done=now_s();
            fprintf(stderr,"[wave] %d %s %s %.3f %.3f %.3f %.3f %.3f\n",
                layer,gq_type_name(slot[j0]->gate.gq_type),gq_type_name(slot[j0]->down.gq_type),
                1e6*(ready-wave),1e6*(begin-ready),1e6*(gate_end-begin),
                1e6*(act_end-gate_end),1e6*(done-act_end));
        }
    }
    /* the tier promotes''')
    return text[:start] + body + text[end:]


if __name__ == "__main__":
    build_trace.REV = REV
    build_trace.main(Path(sys.argv[1]).resolve(), instrument)
