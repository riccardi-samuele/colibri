"""Check the actual runtime settings, output and phase totals for GNU OpenMP."""
import argparse
import math
from pathlib import Path
import re
from statistics import median, mean
import subprocess
from dn_session_stats import records

ORDER = ['default','0','20000','200000','200000','20000','0','default']
CONFIRM = ['1','200000','200000','1','200000','1','1','200000']
PHASES = ['routed-expert','resident-mm','lm-head','shared-expert','deltanet',
          'dn-recur','qsa-index','qsa-attn','ple','expert-read']


def check_env(log,spin):
    for key,value in [('OMP_NUM_THREADS','4'),('OMP_PROC_BIND','FALSE'),
                      ('OMP_DYNAMIC','FALSE'),('OMP_WAIT_POLICY','PASSIVE'),
                      ('GOMP_SPINCOUNT',spin if spin!='default' else '1')]:
        found = re.findall(r"\[host\] "+key+r" = '([^']*)'",log)
        if found!=[value]:
            raise ValueError(f'Unexpected {key}: {found}, expected {value}')


def rate(rows):
    return 79/mean(r['decode'] for r in rows)


def summary(rows):
    sources = {x for r in rows for x in r['sources']}
    return [round(x,3) for x in (rate(rows), median(r['tokens_per_second'] for r in rows),
            *[mean(r[k] for r in rows) for k in ('mhz','cores','queue','temp','watts')],
            sum(r['major'] for r in rows))]+[sorted(sources)]


def sweep(root, order=ORDER):
    if (root/'order').read_text().splitlines()!=[f'{i} {s}' for i,s in enumerate(order)]:
        raise ValueError('Unexpected process order')
    result = []
    print('spin, pooled TPS, median TPS, MHz, cores, queue/wall, C, W, major faults, AC')
    for i,spin in enumerate(order):
        check_env((root/f'{i}.err').read_text(),spin)
        rows = records(root,i,'0000',False)[1:]
        print(i,spin,summary(rows))
        result.append(rows)
    for label in dict.fromkeys(order):
        print('pooled',label,summary([r for k,group in zip(order,result) if k==label for r in group]))
    if order==CONFIRM:
        for i in (0,4):
            a,b = [rate([r for k,g in zip(order[i:i+4],result[i:i+4]) if k==v for r in g])
                   for v in ('1','200000')]
            print('change %',100*(b/a-1))
    return result


def trace(log):
    requests,block = [],{}
    for line in log.splitlines():
        if line.startswith('[team]'):
            _,addr,n,calls,bars,*raw = line.split()
            vals = list(map(float,raw))
            key = (addr,int(n))
            if (key in block or int(n) not in range(1,5) or int(calls)<1 or int(bars)<0
                    or len(vals)!=5 or any(not math.isfinite(x) or x<0 for x in vals)
                    or sum(vals[1:4])>vals[0]+1e-7):
                raise ValueError(line)
            block[key] = [int(calls),int(bars),*vals]
        elif line.startswith('[steps]'):
            if not block or line!='[steps] 79':
                raise ValueError(line)
            requests.append(block)
            block = {}
    if block or len(requests)!=4:
        raise ValueError('Incomplete trace')
    return requests


def phases(log, expected=4):
    banks = log.split('[qwen38 timers] request decode: 79 forwards')[1:]
    if len(banks)!=expected:
        raise ValueError('Missing decode banks')
    result = []
    for b in banks:
        lines = b.split('[qwen38 timers] architecture phases')[0]
        pairs = re.findall(r'^\[qwen38 timers\]\s+([\w-]+)\s+[\d.]+ s\s+([\d.]+) ms/forward',lines,re.M)
        values = {k:float(v) for k,v in pairs}
        if len(values)!=len(pairs) or not set(PHASES)<=values.keys():
            raise ValueError('Incomplete phases')
        result.append(values)
    return result


def profile(root,spin):
    log = (root/f'{spin}.err').read_text()
    check_env(log,spin)
    rows = records(root,spin,'0000',False)
    requests = trace(log)
    banks = phases(log)
    for r,block in zip(rows,requests):
        if sum(v[2] for v in block.values())>r['decode']+0.01:
            raise ValueError('Region time exceeds decode time')
    print(spin,summary(rows[1:]))
    print('ms/token',round(mean(r['decode'] for r in rows[1:])*1000/79,3))
    print({k:round(mean(b[k] for b in banks[1:]),3) for k in PHASES})
    totals = {}
    for block in requests[1:]:
        for key,v in block.items():
            dest = totals.setdefault(key,[0]*7)
            for i,x in enumerate(v):
                dest[i]+=x
    def display(v):
        return [round(x*(1 if i<2 else 1000)/(3*79),4) for i,x in enumerate(v)]
    print('team size, regions, internal barriers, region ms, start, release, join, slack per token')
    for n in (1,4):
        group = [v for k,v in totals.items() if k[1]==n]
        if group:
            print(n,display(map(sum,zip(*group))))
    names = {cols[0].lstrip('0'):cols[2] for line in subprocess.check_output(
        ['nm','-n',root/'engine/c/qwen38'],text=True).splitlines()
        if len(cols:=line.split())==3 and cols[1] in ('t','T')}
    for (addr,n),v in sorted(totals.items(),key=lambda x:-x[1][2]):
        print(names.get(addr[2:],addr),n,display(v))
    return rows,requests,banks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--profile',action='store_true')
    modes.add_argument('--confirm',action='store_true')
    args = parser.parse_args()
    if args.profile:
        for spin in ['default','0','200000']:
            profile(args.root,spin)
    else:
        sweep(args.root,CONFIRM if args.confirm else ORDER)
