"""Instrument the production DeltaNet eligibility check and kernel for crossover tests."""
import argparse
from pathlib import Path
import subprocess
from dn_local import export
from iq3_cross import replace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path)
parser.add_argument('--patch', type=Path)
parser.add_argument('--t1', action='store_true', help='Use production T1 instead of the T0 control')
args = parser.parse_args()
export(args.out, args.patch)
c = args.out/'c'
header, source = c/'qwen38_core.h', c/'qwen38.c'
if not args.t1:
    replace(c/'qwen38_dn_q5.h', '_MM_HINT_T1', '_MM_HINT_T0')
marker = '#include "qwen38_dn_q5.h"'
replace(header,marker,marker + '''
#ifndef Q38_DN_Q5_CPU
#error This crossover requires the CPU AVX2 R16 path
#endif
static int lab_mode, lab_calls;
static double lab_seconds;
''')
marker = '        if(m->dn_q5_t1 && S==1 && q38_q5_eligible(&l->dn_qkv,&l->dn_z,rows,H,CD,V)){'
replace(header,marker,'''        int eligible=m->dn_q5_t1 && S==1 && q38_q5_eligible(&l->dn_qkv,&l->dn_z,rows,H,CD,V);
        double pair_t0=eligible ? now_s() : 0;
        if(eligible && lab_mode==4){''')
marker = '        q38_dense_matmul(m,bb,chunk,&l->dn_b,rows,H,VH);'
replace(header,marker,'''        if(eligible){
            lab_calls++;
            lab_seconds+=now_s()-pair_t0;
        }
''' + marker)
replace(source,'    m->dn_q5_t1=!spec.on && q38_env_bool("Q38_DN_Q5_T1",0);',r'''
    static int lab_request;
    const char *seq=getenv("DN_ORDER");
    if(spec.on || !seq || (size_t)lab_request>=strlen(seq) || strspn(seq,"04")!=strlen(seq)) abort();
    lab_mode=seq[lab_request++]-'0';
    m->dn_q5_t1=1;
    lab_seconds=0;
    lab_calls=0;
''')
marker = '    m->dn_q5_t1=0;'
replace(source, marker, r'''    fprintf(stderr,"[dn] mode=%d calls=%d seconds=%.9f\n",lab_mode,lab_calls,lab_seconds);
''' + marker)
subprocess.run(['make','ARCH=native','qwen38'],cwd=c,check=True)
