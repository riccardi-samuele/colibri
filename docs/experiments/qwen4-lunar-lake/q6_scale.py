"""Measure Q6 scans and evaluate a conservative selector on later blocks."""
import json
import math
import os
from pathlib import Path
from statistics import median, mean
import subprocess as sp
import tempfile
from q6_host import BASE, HERE

SIZES = (32,256,2048,15520)
MASKS = ('0-3','4-7','0','4','0-1','4-5','0-1,4-5','0-7')


def decide(pairs):
    if len(pairs)<16 or any(not math.isfinite(x) or x<=0 for pair in pairs for x in pair):
        raise ValueError('Insufficient or invalid timings')
    pct = [100*(b/a-1) for a,b in pairs]
    enabled = max(pct[:4])<0 and median(pct[:4])<=-8
    saved = median(a-b for a,b in pairs[4:])
    # Two timed passes per arm per block, plus one warm-up per arm.
    cost = sum(3*(a+b) for a,b in pairs[:4])
    return dict(stock_ms=median(a for a,b in pairs[4:]),t1_ms=median(b for a,b in pairs[4:]),
                change_pct=median(pct[4:]),wins=sum(x<0 for x in pct[4:]),
                use_t1=enabled,calibration_ms=cost,
                break_even=math.ceil(cost/saved) if enabled and saved>0 else None)


def parse(text,threads):
    lines = text.splitlines()
    if len(lines)!=257 or lines[0]!=f'threads {threads}':
        raise ValueError('Wrong team or incomplete trace')
    pairs = {n:[] for n in SIZES}
    for i in range(16):
        for j in range(4):
            n = SIZES[(i+j)%4]
            group = {'A':[],'B':[]}
            for k,arm in enumerate('BAAB' if i%2 else 'ABBA'):
                b,g,a,v = lines[1+16*i+4*j+k].split()
                if (int(b),int(g),a)!=(i,n,arm) or not math.isfinite(float(v)) or float(v)<=0:
                    raise ValueError('Bad sequence or timing')
                group[arm].append(float(v))
            pairs[n].append([mean(group[a]) for a in 'AB'])
    return dict(change_pct_by_size=[decide(pairs[n])['change_pct'] for n in SIZES],
                full=decide(pairs[15520]),full_pairs_ms=pairs[15520])


def measure(root,reverse=False):
    archive = sp.check_output(['git','archive',BASE,'c'])
    for arm in ('stock','candidate'):
        (root/arm).mkdir()
        sp.run(['tar','-xf','-'],cwd=root/arm,input=archive,check=True)
    sp.run(['git','apply',HERE/'q6-t1.patch'],cwd=root/'candidate',check=True)
    result = {}
    for arch in (('v3','vnni') if reverse else ('vnni','v3')):
        gcc = ['gcc','-O3','-march=x86-64-v3','-fopenmp']
        if arch=='vnni':
            gcc.append('-mavxvnni')
        src = HERE/'q6_scale.c'
        obj = root/'trial.o'
        sp.run([*gcc,'-DCANDIDATE','-I',root/'candidate/c','-c',src,'-o',obj],check=True)
        sp.run([*gcc,'-I',root/'stock/c',src,obj,'-lm','-o',root/arch],check=True)
        for mask in (reversed(MASKS) if reverse else MASKS):
            cmd = ['taskset','-c',mask]
            n = int(sp.check_output([*cmd,'nproc']))
            env = dict(os.environ,OMP_NUM_THREADS=str(n),OMP_DYNAMIC='FALSE',
                       OMP_PROC_BIND='TRUE',OMP_PLACES='threads',GOMP_SPINCOUNT='200000')
            result[arch+'.'+mask] = parse(sp.check_output([*cmd,root/arch],text=True,env=env),n)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reverse',action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(measure(Path(tmp),args.reverse),indent=2,allow_nan=False))
