"""Analyze the whole-request Q6 crossover including placebo comparisons."""
import json
from pathlib import Path
import math
import re
import sys
from statistics import median, mean
from dn_session import schedule
from dn_session_stats import records, compare
from omp_stats import check_env, summary

REFERENCE='123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81'


def analyze(root):
    check = [json.loads(line) for line in (root/'check.jsonl').read_text().splitlines()]
    if len(check)!=6 or check[-1]['logits']!=REFERENCE:
        raise ValueError('Parent parity failed')
    plan = schedule()
    order = ''.join('0000' if kind=='AA' else seq for kind,seq in plan)
    rows = records(root,'run',order,False)
    for name,want in [('check','44444'),('run',order)]:
        log = (root/f'{name}.err').read_text()
        check_env(log,'200000')
        trace = re.findall(r'^\[hq\] mode=(\d+) calls=(\d+) seconds=([\d.]+)$',log,re.M)
        if ''.join(m for m,n,t in trace)!=want or any(n!='79' or not math.isfinite(float(t))
                                                   or float(t)<=0 for m,n,t in trace):
            raise ValueError('Missing or invalid head measurements')
    for row,(_,_,sec) in zip(rows,trace):
        row['pair'] = float(sec)
        if row['pair']>=row['decode']:
            raise ValueError('Invalid head time')
    for kind in ('AA','AB'):
        changes,combined = [],[]
        for i,(label,seq) in enumerate(plan[1:]):
            if label==kind:
                group = rows[2+i*4:6+i*4]
                changes.append(compare(group,seq))
                combined.extend(group)
        for key in ('tps','wall_rate','pair_time'):
            values = [change[key] for change in changes]
            print(kind,'head_time' if key=='pair_time' else key,round(median(values),3),
                  [round(x,3) for x in values])
    for mode in '04':
        arm = [r for r in combined if r['mode']==mode]
        print(mode,summary(arm),'mean ms/token head and remainder',
              mean(r['pair'] for r in arm)*1000/79,
              mean(r['decode']-r['pair'] for r in arm)*1000/79)
    result = compare(combined,''.join(r['mode'] for r in combined))
    result['head_time'] = result.pop('pair_time')
    print('pooled',result)
    return combined


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
