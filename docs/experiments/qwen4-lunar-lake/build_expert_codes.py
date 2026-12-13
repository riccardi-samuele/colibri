"""Experimental, CPU-only materialization of larger IQ expert codes.

This disposable build assumes the measured 2048 x 512 GGUF geometry,
an AVX2 host, 256 slots per layer and enough free RAM. Never use as an
automatic policy. Only change the format of weights read into expert slots.
"""
from pathlib import Path
import sys

import build_decode
import build_trace


def instrument(text):
    marker = "const int st=q38_gg_held_type(t[k]->type,os[k],is[k]);"
    return build_trace.replace_once(text, marker, r'''int st=q38_gg_held_type(t[k]->type,os[k],is[k]);
#ifdef GQ_R16_ON
    const int grown=gq_r16_of_grown(t[k]->type);
    if(H==2048 && I==512 && grown>=0 && !gq_exact_mode() &&
       (t[k]->type==GQ_IQ2_XXS || t[k]->type==GQ_IQ3_S || t[k]->type==GQ_IQ3_XXS)){
        if(gq_row_bytes(grown,is[k])<=0)abort();
        st=grown;
        static int logged;
        if(!__atomic_exchange_n(&logged,1,__ATOMIC_RELAXED))
            fprintf(stderr,"[codes] expanded IQ expert slots enabled\n");
    }
#endif''')


if __name__ == "__main__":
    build_trace.REV = build_decode.REV
    build_trace.main(Path(sys.argv[1]).resolve(), instrument)
