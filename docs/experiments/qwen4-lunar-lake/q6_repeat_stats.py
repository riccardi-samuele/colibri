"""Summarize repeated Q6 sessions without retaining request traces."""
import json
from pathlib import Path
from statistics import mean, median
import sys
from q6_context_stats import parse
from q6_repeat import PLANS, order


def arm(rows):
    return dict(tps=1000/mean(r['decode'] for r in rows),
                median=median(r['tokens_per_second'] for r in rows),
                head=mean(r['head'] for r in rows),
                mhz=mean(r['mhz'] for r in rows),
                queue=mean(r['wait']/r['wall'] for r in rows))


def compare(a, b):
    left, right = arm(a), arm(b)
    return dict(stock=left, trial=right,
                tps_pct=100*(right['tps']/left['tps']-1),
                head_pct=100*(right['head']/left['head']-1),
                matched=abs(right['mhz']/left['mhz']-1)<=0.05
                        and abs(right['queue']-left['queue'])<=0.05
                        and all(r['ac']==[1] and r['major']==0 for r in a+b))


def split(rows, seq):
    # For stock-only blocks, compare the inner two requests to the outer two.
    labels = '0220' if seq=='AAAA' else seq
    return tuple([r for r,k in zip(rows,labels,strict=True) if k==mode] for mode in '02')


def analyze(root):
    blocks, stock, trial = [], [], []
    for i,plan in enumerate(PLANS):
        rows = [json.loads(s) for s in (root/f'{i}.jsonl').read_text().splitlines()]
        parse(rows,(root/f'{i}.err').read_text(),0,order(plan))
        for j,seq in enumerate(plan):
            a,b = split(rows[1+4*j:5+4*j],seq)
            blocks.append(dict(session=i,sequence=seq,**compare(a,b)))
            if seq!='AAAA':
                stock.extend(a)
                trial.extend(b)
    return dict(blocks=blocks,pooled=compare(stock,trial))


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))
