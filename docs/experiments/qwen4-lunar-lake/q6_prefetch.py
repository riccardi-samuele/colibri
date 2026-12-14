"""Generate a lab header from the pinned AVX2 kernel to isolate prefetch effects."""
from pathlib import Path
import sys

c = Path(sys.argv[1])
out = Path(sys.argv[2])
text = (c/'ggml_quants.h').read_text()
start = text.index('GQ_R16H_FN gq_r16h_q6_k(')
kernel = text[start:text.index('GQ_R16H_FN gq_r16h_q3_k(',start)]
needle = '        const uint8_t *o = grp + (int64_t)b * 3360;'
if kernel.count(needle)!=1:
    raise ValueError('Unexpected Q6 layout')
kernel = kernel.replace('gq_r16h_q6_k(GQ_R16H_ARGS)',
                        'hq_original(GQ_R16H_ARGS, int dist, int stride, int t0)')
kernel = kernel.replace(needle,needle+'''
        if(b+dist<I/256)
            for(int i=0;i<3360;i+=stride){
                const char *p=(const char *)o+3360*dist+i;
                if(t0)_mm_prefetch(p,_MM_HINT_T0);
                else _mm_prefetch(p,_MM_HINT_T1);
            }''')
out.write_text(kernel)
