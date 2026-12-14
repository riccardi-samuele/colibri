"""Build a lab-only single-row MoE schedule from the original three loop bodies."""
from pathlib import Path
import subprocess
import sys
from dn_local import export
from iq3_cross import replace

root = Path(sys.argv[1]).resolve()
export(root,Path(sys.argv[2]))
c = root/'c'
header,source = c/'qwen38_core.h',c/'qwen38.c'
text = header.read_text()
begin = text.index('        #pragma omp parallel\n',text.index('int cF=(4*T+nw-1)/nw;'))
end = text.index('\n    }\n    /* the tier promotes',begin)
original = text[begin:end]
# Keep original q38_rows calls and activation math. Each worker now owns a
# complete expert, including the corresponding intermediate and output rows.
gate,rest = original.split('            #pragma omp for schedule(static)\n')
act,down = rest.split('            #pragma omp for schedule(dynamic,1)\n')
gate = gate[gate.index('                const gq_act ga='):].rstrip().removesuffix('}')
act = act[act.index('                const float *g='):].rstrip().removesuffix('}')
down = down[down.index('                const gq_act ga='):].split('\n            }')[0]
candidate = '''
        const int eligible=(lab_decode && S==1 && loaded && !cuda && g_q38_gguf &&
           kin==Q38_ROWS_GQ && kdn==Q38_ROWS_GQ && H==2048 && I==512 && nw==K && nw>=T);
        if(eligible)lab_waves++;
        if(eligible && lab_owner){
                #pragma omp parallel for schedule(dynamic,1)
                for(int j=j0;j<j1;j++){
                    const int p=start[j], p0=p, n=cnt[j], r0=0;
                    if(n!=1)abort();
                    {
                        const int r1=I;
''' + gate + '''
                    }
''' + act + '''
                    {
                        const int r1=H;
''' + down + '''
                    }
                }
        } else {
''' + original + '''
        }'''
replace(header,original,candidate)
marker = 'static int q38_moe_decode_grouped(Model *m,Layer *l,int layer,const float *x,int S,float *out,'
replace(header,marker,'static int lab_decode, lab_owner, lab_waves;\n'+marker)
replace(header,'const char *enabled=getenv("COLI_TIMERS");','const char *enabled="1";')
marker = '    m->dn_q5_calls=0;'
replace(source,marker,marker+'''
    static size_t turn;
    const char *seq=getenv("DN_ORDER");
    if(!seq && getenv("DUMP"))seq="44444";
    if(!seq || turn>=strlen(seq) || strspn(seq,"04")!=strlen(seq) || spec.on)abort();
    lab_owner=seq[turn++]=='4';
    lab_waves=0;''')
line='        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
replace(source,line,'        lab_decode=1;\n'+line+'\n        lab_decode=0;')
replace(source,'    m->dn_q5_t1=0;',r'''    fprintf(stderr,"[owner] mode=%d waves=%d\n",4*lab_owner,lab_waves);
    m->dn_q5_t1=0;''')
subprocess.run(['make','ARCH=native','qwen38'],cwd=c,check=True)
