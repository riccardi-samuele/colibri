"""Generate a second six-way replay to isolate software prefetch choices."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
src = root/'capture/c'
out = root/'tune'
out.mkdir()
base = (src/'ggml_quants.h').read_text()
start = base.index('GQ_R16H_FN gq_r16h_q45_k(')
stop = base.index('GQ_R16H_FN gq_r16h_q4_k(',start)
stock = base[start:stop].replace('gq_r16h_q45_k(', 'lab_prefetched(')
marker = 'const uint8_t *o = grp + (int64_t)b * gb;'
if stock.count(marker)!=1:
    raise ValueError('Unexpected upstream Q5_K kernel')
stock = stock.replace(marker, marker + '''
        if (b+1<I/256) for(int off=0;off<gb;off+=64)
            _mm_prefetch((const char *)o+gb+off,_MM_HINT_T0);''')
kernel = (here/'dn_kernel.h').read_text()
a = kernel.index('static inline __attribute__((always_inline)) void dn_group(')
b = kernel.index('static void dn_pair(')
variants = [stock]
for i in (2,3,4,5):
    code = kernel[a:b].replace('dn_group(',f'group_{i}(')
    if i == 3:
        code = code.replace('DN_I/256-1','DN_I/256-2').replace('o + DN_B + off','o + 2*DN_B + off')
    if i == 4:
        code = code.replace('_MM_HINT_T0','_MM_HINT_T1')
    if i == 5:
        code = code.replace('off += 64','off += 128')
    variants.append(code)
kernel = kernel[:a] + '\n'.join(variants) + kernel[b:]
kernel = kernel.replace('if (mode >= 3)','if (mode >= 2)').replace('(mode == 5 ? DN_W : DN_B)','DN_B')
a, b = kernel.index('case 1:'), kernel.index('default: abort();')
cases = ['case 1: lab_prefetched(y,first ? DN_Q : DN_Z,w,a.q,a.d,a.s,DN_I,1,1); break;']
cases += [f'case {i}: group_{i}(y,w,&a,corr,4); break;' for i in (2,3,4,5)]
(out/'dn_kernel.h').write_text(kernel[:a]+'\n'.join(cases)+'\n'+kernel[b:])
replay = (here/'dn_replay.c').read_text().replace('mode==5 ? DN_W : DN_B','DN_B')
replay = replay.replace('(mode==5 ? wide : w)','w')
(out/'dn_replay.c').write_text(replay)
subprocess.run(['gcc','-O3','-march=native','-fopenmp','-I',src,'dn_replay.c','-lm','-o','replay'],
               cwd=out, check=True)
