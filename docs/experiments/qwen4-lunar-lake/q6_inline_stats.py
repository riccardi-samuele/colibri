"""Validate the full timed sequence and keep compact block statistics."""
import json
from pathlib import Path
from statistics import median
import sys
from q6_context_stats import parse
from q6_inline import Budget, CYCLES, SEQUENCE
from q6_repeat_stats import compare, split


def summarize(rows):
    if len(rows)<13 or (len(rows)-1)%12 or len(rows)>len(SEQUENCE):
        raise ValueError('Incomplete cycles')
    budget = Budget()
    if [i for i,r in enumerate(rows) if budget(i,r)] != [len(rows)-1]:
        raise ValueError('Unexpected duration')
    blocks, stock, trial = [], [], []
    matched_a, matched_b = [], []
    for i,plan in enumerate(CYCLES[:(len(rows)-1)//12]):
        for j,seq in enumerate(plan):
            start = 1+12*i+4*j
            a,b = split(rows[start:start+4],seq)
            result = compare(a,b)
            blocks.append(dict(cycle=i+1,sequence=seq,matched=result['matched'],
                               tps_pct=result['tps_pct'],head_pct=result['head_pct'],
                               mhz_pct=100*(result['trial']['mhz']/result['stock']['mhz']-1)))
            if seq!='AAAA':
                stock.extend(a)
                trial.extend(b)
                if result['matched']:
                    matched_a.extend(a)
                    matched_b.extend(b)
    def describe(control):
        group = [r for r in blocks if (r['sequence']=='AAAA')==control]
        return dict(count=len(group),matched=sum(r['matched'] for r in group),
                    faster=sum(r['tps_pct']>0 for r in group),
                    head_faster=sum(r['head_pct']<0 for r in group),
                    median_tps_pct=median(r['tps_pct'] for r in group),
                    median_head_pct=median(r['head_pct'] for r in group))
    return dict(seconds=budget.seconds,requests=len(rows)-1,
                peak_rss_gb=max(r['rss_gb'] for r in rows),
                ac=sorted({x for r in rows for x in r['ac']}),
                faults=sum(r['major'] for r in rows[1:]),
                pooled=compare(stock,trial),
                similar=compare(matched_a,matched_b) if matched_a else None,
                crossovers=describe(False),controls=describe(True),blocks=blocks)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    rows = [json.loads(s) for s in (root/'run.jsonl').read_text().splitlines()]
    parse(rows,(root/'run.err').read_text(),0,SEQUENCE[:len(rows)])
    print(json.dumps(summarize(rows),indent=2,allow_nan=False))
