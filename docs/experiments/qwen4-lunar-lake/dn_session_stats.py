"""Validate session records and report equal-token throughput by block."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median, mean
from dn_session import schedule

TEXT = '1523a76c7d174e31976af993f754703940a43be8c4409fd90bbdef932403a414'


def records(root, name, order, diagnostic):
    rows = [json.loads(line) for line in (root/f'{name}.jsonl').read_text().splitlines()]
    log = (root/f'{name}.err').read_text()
    samples = [json.loads(line) for line in log.splitlines() if line.startswith('{"at":')]
    trace = re.findall(r'^\[dn\] mode=(\d+) calls=(\d+) seconds=([\d.]+)$',log,re.M)
    if len(rows)!=len(order) or len(trace)!=(len(rows) if diagnostic else 0):
        raise ValueError('Incomplete series or wrong engine')
    for i,(r,mode) in enumerate(zip(rows,order)):
        rate = r['tokens_per_second']
        if (r['i']!=i or r['mode']!=mode or r['completion_tokens']!=80 or r['sha']!=TEXT
                or r['prompt_tokens']!=35 or not math.isfinite(rate) or rate<=0
                or (i and r['start']<rows[i-1]['end'])):
            raise ValueError(f'Invalid response {i}')
        if diagnostic:
            actual,count,seconds = trace[i]
            if actual!=mode or count!='1106' or not 0<float(seconds)<79/rate:
                raise ValueError(f'Unexpected dispatch at {i}')
            r['pair'] = float(seconds)
        group = [s for s in samples if r['start']<=s['at']<=r['end']]
        times = [r['start'],*[s['at'] for s in group],r['end']]
        if not group or any(not 0<=b-a<=2 for a,b in zip(times,times[1:])):
            raise ValueError(f'Missing telemetry at {i}')
        r['sources'] = sorted({s['ac'] for s in group})
        for key in ('mhz','watts','temp','load'):
            r[key] = mean(s[key] for s in group)
        r['decode'] = 79/rate
        r['wall'] = r['end']-r['start']
        r['cores'] = r['cpu']/r['wall']
        r['queue'] = r['wait']/r['wall']
    return rows


def compare(rows,labels):
    if len(labels)!=len(rows) or labels.count('0')!=labels.count('4'):
        raise ValueError('Unbalanced comparison')
    a,b = [[r for r,l in zip(rows,labels) if l==k] for k in '04']
    def ratio(key):
        return sum(r[key] for r in a)/sum(r[key] for r in b)
    result = dict(tps=100*(ratio('decode')-1),wall_rate=100*(ratio('wall')-1))
    if 'pair' in rows[0]:
        result['pair_time'] = 100*(1/ratio('pair')-1)
    return result


def summarize(rows):
    print('AC states',sorted({x for r in rows for x in r['sources']}),'major faults',sum(r['major'] for r in rows))
    for k in ('tokens_per_second','mhz','temp','watts','load','cores','queue'):
        values = [r[k] for r in rows]
        print(k,'min/median/max',*[round(f(values),3) for f in (min,median,max)])
    for mode in '04':
        arm = [r for r in rows if r['mode']==mode]
        print('mode',mode,'median TPS',median(r['tokens_per_second'] for r in arm))
    print('pooled',compare(rows,''.join(r['mode'] for r in rows)))


def analyze(root,reverse=False):
    if reverse:
        rows = []
        for i,k in enumerate('40040440'):
            rows.extend(records(root,i,k*4,False)[1:])
        for i in (0,12):
            group = rows[i:i+12]
            print('production',compare(group,''.join(r['mode'] for r in group)))
        summarize(rows)
    else:
        plan = schedule()
        order = ''.join('0000' if kind=='AA' else seq for kind,seq in plan)
        rows = records(root,'run',order,True)[2:]
        grouped = {'AA':[],'AB':[]}
        for i,(kind,labels) in enumerate(plan[1:]):
            block = rows[4*i:4*i+4]
            grouped[kind].append(compare(block,labels))
        for kind,results in grouped.items():
            for key in results[0]:
                values = [r[key] for r in results]
                print(kind,key,round(median(values),3),[round(x,3) for x in values])
        summarize([r for i,r in enumerate(rows) if plan[i//4+1][0]=='AB'])
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--reverse',action='store_true')
    args = parser.parse_args()
    analyze(args.root,args.reverse)
