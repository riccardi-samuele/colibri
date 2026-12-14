"""Measure AA noise and matched AB changes on four additional coding tasks."""
import json
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
import tempfile
from decode_probe import TASKS


def schedule():
    rng = random.Random(606)
    plan, pairs = [], []
    for task in range(1,5):
        plan.append('0'*79)
        for mode in ([0,4,4,0] if task%2 else [4,0,0,4]):
            seq = ''.join(rng.choice(('0440','4004')) for _ in range(20))[:79]
            pairs.append((len(plan),task,mode,seq))
            plan.extend([seq,seq.translate(str.maketrans('04','40'))] if mode else ['0'*79]*2)
    return plan,pairs


def analyze(rows,log):
    plan,pairs = schedule()
    trace = re.findall(r'^\[step\] (\d+) (\d+) (\d) ([\d.]+) ([\d.]+)$',log,re.M)
    if len(rows)!=36 or ''.join(r[2] for r in trace)!=''.join(plan):
        raise ValueError('Incomplete control run')
    for i,step in enumerate(trace):
        if (int(step[0])-1,int(step[1]))!=divmod(i,79):
            raise ValueError('Unexpected step order')
    for task in range(4):
        group = rows[task*9:task*9+9]
        if len({r['sha'] for r in group})!=1 or any(
                r['completion_tokens']!=80 or r['task']!=TASKS[task+1] for r in group):
            raise ValueError('Mismatched completions')
    for arm in (0,4):
        changes = []
        for start,task,mode,seq in pairs:
            if mode != arm:
                continue
            groups = [[],[]]
            for j,row in enumerate(trace[start*79:(start+2)*79]):
                groups[(seq[j%79]=='4') ^ (j>=79)].append((float(row[3]),float(row[4])))
            a,b = [[sum(col) for col in zip(*group)] for group in groups]
            changes.append([100*(y/x-1) for x,y in zip(a,b)])
        print('AB' if arm else 'AA','forward and projection time changes in percent')
        for col in zip(*changes):
            print(round(median(col),3),[round(x,3) for x in col])


def run(root,model):
    plan,_ = schedule()
    env = dict(os.environ,DN_ORDER='0'*len(plan),DN_STEPS=''.join(plan),
               OMP_PROC_BIND='close',OMP_PLACES='cores')
    env.pop('DUMP',None)
    code = ('import decode_probe as p; '
            'p.TASKS=tuple(t for t in p.TASKS[1:] for _ in range(9)); p.main()')
    with tempfile.TemporaryDirectory(dir=root) as tmp, (root/'control.jsonl').open('x') as out, \
            (root/'control.err').open('x') as err:
        subprocess.run([sys.executable,'-B','-c',code,root/'steps/c',model,'ref',Path(tmp)/'usage'],
                       cwd=Path(__file__).resolve().parent,env=env,stdout=out,stderr=err,check=True)
    analyze([json.loads(s) for s in (root/'control.jsonl').read_text().splitlines()],
            (root/'control.err').read_text())


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
