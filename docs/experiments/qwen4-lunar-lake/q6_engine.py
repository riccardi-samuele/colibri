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
parser.add_argument('--inline-t1',action='store_true',help='toggle T1 within upstream Q6 dispatch')
parser.add_argument('--compare-patch',action='store_true',help='compare both compiled Q6 kernels')
args = parser.parse_args()
if args.compare_patch:
    args.inline_t1 = True
if args.inline_t1 and args.mode:
    parser.error('--inline-t1 requires mode 0')
root = args.out.resolve()
root.mkdir(mode=0o700)
with subprocess.Popen(['git','archive',REVS['base'],'c'],stdout=subprocess.PIPE) as git:
    subprocess.run(['tar','-xf','-'],cwd=root,stdin=git.stdout,check=True)
    if git.wait():
        raise RuntimeError('Export failed')
c = root/'c'
here = Path(__file__).resolve().parent
if args.inline_t1:
    quant = c/'ggml_quants.h'
    signature = 'GQ_R16H_FN gq_r16h_q6_k(GQ_R16H_ARGS) {'
    block = '        const uint8_t *o = grp + (int64_t)b * 3360;'
    text = quant.read_text()
    kernel = text[text.index(signature):text.index('GQ_R16H_FN gq_r16h_q3_k(')]
    if kernel.count(block)!=1:
        raise ValueError('Unexpected block layout')
    if args.compare_patch:
        subprocess.run(['git','apply',here/'q6-t1.patch'],cwd=root,check=True)
        changed = quant.read_text()
        candidate = changed[changed.index(signature):changed.index('GQ_R16H_FN gq_r16h_q3_k(')]
        if candidate==kernel or changed.replace(candidate,kernel)!=text:
            raise ValueError('Patch must change only the Q6 kernel')
        name = 'gq_r16h_q6_k'
        replace(quant,candidate,'static int hq_prefetch;\n'+kernel+candidate.replace(name,name+'_t1'))
        rows = 'GQ_R16H_ROWS_FN('+name+')'
        replace(quant,rows,rows+'\nGQ_R16H_ROWS_FN('+name+'_t1)')
        call = name+'_rows(ys, ystride, grp, xq, dx, xs, I, n);'
        replace(quant,call,'if (hq_prefetch) '+call.replace(name,name+'_t1')+' else '+call)
    else:
        replace(quant,kernel,'static int hq_prefetch;\n'+kernel.replace(block,block+'''
        if(hq_prefetch && b+1<I/256)
            for(int i=0;i<3360;i+=64)
                _mm_prefetch((const char *)o+3360+i,_MM_HINT_T1);'''))
else:
    for name in ['q6_pair.h','q6_prefetch.h']:
        shutil.copyfile(here/name,c/name)
    subprocess.run([sys.executable,'-B',here/'q6_prefetch.py',c,c/'q6_generated.h'],check=True)
header,source = c/'qwen38_core.h',c/'qwen38.c'
marker = 'static void q38_weight_matmul(float *y,const float *x,const Q38Weight *weight,'
includes = '' if args.inline_t1 else '#include "q6_pair.h"\n#include "q6_prefetch.h"'
replace(header,marker,f'''#ifdef GQ_R16_AVX2
{includes}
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
trial += '\n            else if(gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();'
if args.inline_t1:
    trial = '''
            if(hq_trial==9){
                float *other=malloc(O*sizeof(float));
                if(!other || gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();
                hq_prefetch=1;
                if(gq_matmul(other,x,weight->data,weight->gq_type,S,I,O)
                   || memcmp(y,other,O*sizeof(float)))abort();
                free(other);
            }else{
                hq_prefetch=hq_trial==2;
                if(gq_matmul(y,x,weight->data,weight->gq_type,S,I,O))abort();
            }
            hq_prefetch=0;'''
marker = '        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){'
replace(header,marker,'''
#ifdef GQ_R16_AVX2
        if(hq_decode && O==248320 && I==2048 && S==1 && weight->gq_type==GQ_Q6_K_R16){
            double t=now_s();
            TRIAL
            hq_elapsed+=now_s()-t;
            hq_count++;
            return;
        }
#endif
'''.replace('TRIAL',trial)+marker)
marker='    Q38Spec spec=q38_spec_begin(m,ids,np);'
sequence = 'getenv("DN_ORDER")'
allowed,selection,report = '0259',"seq[turn++]-'0'",'hq_trial'
if args.inline_t1:
    allowed = '029'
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
