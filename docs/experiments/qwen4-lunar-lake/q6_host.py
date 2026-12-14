"""Benchmark only the synthetic Q6 projection on a Linux AVX2 host."""
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess as sp
import tempfile

BASE = 'ee60884ecadbae477f9b3fc0a7b9e61bd78441f7'
HERE = Path(__file__).resolve().parent


def summarize(output):
    lines = output.splitlines()
    if len(lines)!=96:
        raise ValueError('Incomplete run')
    pairs = []
    for i in range(24):
        group = {'A': [], 'B': []}
        for j,label in enumerate('BAAB' if i%2 else 'ABBA'):
            index,arm,value = lines[4*i+j].split()
            ms = float(value)
            if int(index)!=i or arm!=label or not math.isfinite(ms) or ms<=0:
                raise ValueError('Invalid sample')
            group[arm].append(ms)
        pairs.append([mean(group[k]) for k in 'AB'])
    changes = [100*(b/a-1) for a,b in pairs]
    return dict(stock_ms=median(a for a,b in pairs),t1_ms=median(b for a,b in pairs),
                median_change_pct=median(changes),wins=sum(x<0 for x in changes),pairs_ms=pairs)


def run(root,flags,threads):
    binary = root/'bench'
    common = ['gcc','-O3','-fopenmp',*flags]
    src = HERE/'q6_host.c'
    for arm in ('stock','candidate'):
        args = ['-DCANDIDATE'] if arm=='candidate' else []
        sp.run([*common,*args,'-I',root/arm/'c','-c',src,'-o',root/(arm+'.o')],check=True)
    sp.run([*common,root/'stock.o',root/'candidate.o','-lm','-o',binary],check=True)
    env = dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',
               GOMP_SPINCOUNT='200000')
    return summarize(sp.check_output([binary],text=True,env=env))


if __name__ == '__main__':
    cpu = Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    features = next(x for x in cpu.splitlines() if x.startswith('flags')).split()
    model = next(x for x in cpu.splitlines() if x.startswith('model name')).split(':',1)[1].strip()
    if 'avx2' not in features:
        raise SystemExit('AVX2 unavailable')
    threads = min(4,len(os.sched_getaffinity(0)))
    results = dict(model=model,threads=threads,gcc=sp.check_output(['gcc','-dumpfullversion'],text=True).strip())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for arm in ('stock','candidate'):
            (root/arm).mkdir()
            archive = sp.check_output(['git','archive',BASE,'c'])
            sp.run(['tar','-xf','-'],cwd=root/arm,input=archive,check=True)
        sp.run(['git','apply',HERE/'q6-t1.patch'],cwd=root/'candidate',check=True)
        flags = ['-march=x86-64-v3']
        results['v3'] = run(root,flags,threads)
        if 'avx_vnni' in features:
            results['vnni'] = run(root,flags+['-mavxvnni'],threads)
    print(json.dumps(results,allow_nan=False))
