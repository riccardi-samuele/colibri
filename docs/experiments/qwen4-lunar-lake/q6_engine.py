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
parser.add_argument('mode',type=int,choices=(0,2,3,4,5,6,7),help='0 selects the three-way context experiment')
parser.add_argument('--arch',choices=('native','x86-64-v3','x86-64'),default='native')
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
replace(header,marker,'''#ifdef GQ_R16_AVX2
#include "q6_pair.h"
#include "q6_prefetch.h"
static int hq_decode, hq_trial, hq_count;
static double hq_elapsed;
#endif
''' + marker)
trial = f'if(hq_trial)hq_compare({args.mode},y,x,weight->data);'
if not args.mode:
    trial = '''
            if(hq_trial==9){
                float *other=malloc(HQ_O*sizeof(float));
                if(!other || gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();
                for(int k=2;k<=5;k+=3){
                    hq_compare(k,other,x,weight->data);
                    if(memcmp(y,other,HQ_O*sizeof(float)))abort();
                }
                free(other);
            }else if(hq_trial)hq_compare(hq_trial,y,x,weight->data);'''
marker = '        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){'
replace(header,marker,'''
#ifdef GQ_R16_AVX2
        if(hq_decode && O==HQ_O && I==HQ_I && S==1 && weight->gq_type==GQ_Q6_K_R16){
            double t=now_s();
            TRIAL
            else if(gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();
            hq_elapsed+=now_s()-t;
            hq_count++;
            return;
        }
#endif
'''.replace('TRIAL',trial)+marker)
marker='    Q38Spec spec=q38_spec_begin(m,ids,np);'
sequence = 'getenv("DN_ORDER")'
allowed,selection,report = '0259',"seq[turn++]-'0'",'hq_trial'
if args.mode:
    sequence = 'getenv("DUMP") ? "44444" : getenv("DN_ORDER")'
    allowed,selection,report = '04',"seq[turn++]=='4'",'4*hq_trial'
replace(source,marker,marker+f'''
#ifdef GQ_R16_AVX2
    static size_t turn;
    const char *seq={sequence};
    if(!seq || turn>=strlen(seq) || strspn(seq,"{allowed}")!=strlen(seq) || spec.on)abort();
    hq_trial={selection};
    hq_count=0;
    hq_elapsed=0;
#endif
''')
line='        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
replace(source,line,'#ifdef GQ_R16_AVX2\n        hq_decode=1;\n#endif\n'+line+
        '\n#ifdef GQ_R16_AVX2\n        hq_decode=0;\n#endif')
marker='    q38_spec_end(m, &spec);'
replace(source,marker,rf'''#ifdef GQ_R16_AVX2
    fprintf(stderr,"[hq] mode=%d calls=%d seconds=%.9f\n",{report},hq_count,hq_elapsed);
#endif
''' +marker)
subprocess.run(['make','ARCH='+args.arch,'qwen38'],cwd=c,check=True)
