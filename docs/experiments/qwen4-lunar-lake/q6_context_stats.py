"""Validate per-turn dispatch, logit checks and timing before discarding traces."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median
from q6_context import ORDER, TRIPLES
from dn_session_stats import TEXT
from omp_stats import check_env


def parse(rows,log,size,order=ORDER):
    check_env(log,'200000')
    traces = re.findall(r'^\[hq\] mode=(\d+) calls=(\d+) seconds=([\d.]+)$',log,re.M)
    samples = [json.loads(line) for line in log.splitlines() if line.startswith('{"at":')]
    if len(rows)!=len(order) or ''.join(t[0] for t in traces)!=order:
        raise ValueError('Missing responses or unexpected dispatch')
    expected = rows[0]['sha'] if size else TEXT
    prompt = rows[0]['prompt_tokens']
    if (size and abs(prompt-size*1024)>10) or (not size and prompt!=35):
        raise ValueError('Incorrect context depth')
    for i,(r,(mode,calls,seconds)) in enumerate(zip(rows,traces)):
        rate = r['tokens_per_second']
        if (r['i']!=i or r['mode']!=mode or r['size']!=size or r['prompt_tokens']!=prompt
                or r['completion_tokens']!=80 or r['sha']!=expected or calls!='79'
                or not math.isfinite(rate) or rate<=0 or not 0<float(seconds)<79/rate
                or (i and r['start']<rows[i-1]['end'])):
            raise ValueError(f'Bad turn {i}')
        group = [s for s in samples if r['start']<=s['at']<=r['end']]
        if not group:
            raise ValueError(f'Missing telemetry for {i}')
        r.update(head=float(seconds)*1000/79,decode=1000/rate,
                 ac=sorted({s['ac'] for s in group}),mhz=mean(s['mhz'] for s in group),
                 wall=r['end']-r['start'])
    return rows


def summarize(rows):
    timed = rows[1:]
    result = dict(prompt=rows[0]['prompt_tokens'],sha=rows[0]['sha'],
                  ac=sorted({x for r in rows for x in r['ac']}),
                  peak_rss_gb=max(r['rss_gb'] for r in rows),
                  major_faults=sum(r['major'] for r in timed),arms={},contrasts={})
    for mode in '025':
        arm = [r for r in timed if r['mode']==mode]
        result['arms'][mode] = dict(tps=1000/mean(r['decode'] for r in arm),
                                   median_tps=median(r['tokens_per_second'] for r in arm),
                                   head_ms=mean(r['head'] for r in arm),
                                   mhz=mean(r['mhz'] for r in arm),
                                   queue=mean(r['wait']/r['wall'] for r in arm))
    for a,b in ('02','05','25'):
        blocks = [dict(zip(seq,timed[i*3:i*3+3])) for i,seq in enumerate(TRIPLES)]
        h = [100*(r[b]['head']/r[a]['head']-1) for r in blocks]
        t = [100*(r[a]['decode']/r[b]['decode']-1) for r in blocks]
        base,trial = (result['arms'][key] for key in (a,b))
        result['contrasts'][a+b] = dict(head_pct=100*(trial['head_ms']/base['head_ms']-1),
            tps_pct=100*(trial['tps']/base['tps']-1),head_wins=sum(x<0 for x in h),
            tps_wins=sum(x>0 for x in t),block_head_pct=h,block_tps_pct=t)
    return result


def read(root,size):
    rows = [json.loads(s) for s in (root/f'{size}.jsonl').read_text().splitlines()]
    return summarize(parse(rows,(root/f'{size}.err').read_text(),size))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('sizes',nargs='+',type=int,choices=(0,4,8,32))
    args = parser.parse_args()
    print(json.dumps({s:read(args.root,s) for s in args.sizes},indent=2,allow_nan=False))
