"""Install one selected Q6 variant in an isolated upstream CPU export."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from iq3_calls import REVS
from iq3_cross import replace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out',type=Path)
parser.add_argument('mode',type=int,choices=(2,3,4,5,6,7))
args = parser.parse_args()
root = args.out.resolve()
root.mkdir(mode=0o700)
with subprocess.Popen(['git','archive',REVS['base'],'c'],stdout=subprocess.PIPE) as git:
    subprocess.run(['tar','-xf','-'],cwd=root,stdin=git.stdout,check=True)
    if git.wait():
        raise RuntimeError('Export failed')
c = root/'c'
here = Path(__file__).resolve().parent
for name in ['q6_pair.h','q6_prefetch.h']:
    shutil.copyfile(here/name,c/name)
subprocess.run([sys.executable,'-B',here/'q6_prefetch.py',c,c/'q6_generated.h'],check=True)
header,source = c/'qwen38_core.h',c/'qwen38.c'
marker = 'static void q38_weight_matmul(float *y,const float *x,const Q38Weight *weight,'
replace(header,marker,'''#include "q6_pair.h"
#include "q6_prefetch.h"
static int hq_decode, hq_trial, hq_count;
static double hq_elapsed;
''' + marker)
marker = '        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){'
replace(header,marker,'''
        if(hq_decode && O==HQ_O && I==HQ_I && S==1 && weight->gq_type==GQ_Q6_K_R16){
            double t=now_s();
            if(hq_trial)hq_compare(SELECTED,y,x,weight->data);
            else if(gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();
            hq_elapsed+=now_s()-t;
            hq_count++;
            return;
        }
'''.replace('SELECTED',str(args.mode))+marker)
marker='    Q38Spec spec=q38_spec_begin(m,ids,np);'
replace(source,marker,marker+'''
    static size_t turn;
    const char *seq=getenv("DUMP") ? "44444" : getenv("DN_ORDER");
    if(!seq || turn>=strlen(seq) || strspn(seq,"04")!=strlen(seq) || spec.on)abort();
    hq_trial=seq[turn++]=='4';
    hq_count=0;
    hq_elapsed=0;
''')
line='        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
replace(source,line,'        hq_decode=1;\n'+line+'\n        hq_decode=0;')
marker='    q38_spec_end(m, &spec);'
replace(source,marker,r'''    fprintf(stderr,"[hq] mode=%d calls=%d seconds=%.9f\n",4*hq_trial,hq_count,hq_elapsed);
''' +marker)
subprocess.run(['make','ARCH=native','qwen38'],cwd=c,check=True)
