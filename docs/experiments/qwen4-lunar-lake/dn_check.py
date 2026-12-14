"""Audit per-request dispatch and compare equal-token ABBA and BAAB blocks."""
import json
from pathlib import Path
import re
from statistics import median
import sys
from dn_cross import ORDER


def check(root, size):
    rows = [json.loads(line) for line in (root/f'{size}.jsonl').read_text().splitlines()]
    log = (root/f'{size}.err').read_text()
    trace = re.findall(r'^\[dn\] mode=(\d+) calls=(\d+) seconds=([\d.]+)$', log, re.M)
    if len(rows)>len(ORDER):
        from dn_steps import analyze
        if len(trace)!=len(rows) or len({r['sha'] for r in rows})!=1:
            raise ValueError('Inconsistent extended crossover')
        plan = re.findall(r'^\[step\] \d+ \d+ (\d) ',log,re.M)
        if ''.join(plan[:79*len(ORDER)])!=''.join(k*79 for k in ORDER):
            raise ValueError('Unexpected pure schedule')
        analyze(rows[len(ORDER):],log,len(ORDER))
        rows,trace = rows[:len(ORDER)],trace[:len(ORDER)]
        log = log.split(f'[step] {len(ORDER)+1} 0 ')[0]
    if len(rows) != len(ORDER) or len(trace) != len(rows):
        raise ValueError((len(rows), len(trace)))
    if len({(r['prompt_tokens'],r['sha'],r['completion_tokens']) for r in rows}) != 1:
        raise ValueError('Different prompts or completions')
    for i, (row, (mode, calls, secs)) in enumerate(zip(rows, trace)):
        steps = row['completion_tokens']-1
        if mode != ORDER[i] or row['mode'] != int(mode) or int(calls) != 14*steps:
            raise ValueError((row,mode,calls))
        row['pair_ms'] = 1000*float(secs)/steps
    print(rows[0]['prompt_tokens'], 'tokens', rows[0]['sha'])
    segments = log.split('[qwen38 timers] request decode: ')[1:]
    if len(segments) != len(rows):
        raise ValueError('Missing decode counters')
    for row, segment in zip(rows,segments):
        phase = {k:float(v) for k,v in re.findall(
            r'\[qwen38 timers\]\s+([a-z-]+)\s+[\d.]+ s\s+([\d.]+) ms/forward',
            segment.split('architecture phases')[0])}
        row['other_mm'] = phase['resident-mm'] - row['pair_ms']
        for k in ('routed-expert','lm-head','dn-recur'):
            row[k] = phase[k]
    for metric in ('pair_ms','tokens_per_second','other_mm','routed-expert','lm-head','dn-recur'):
        changes = []
        values = [r[metric] for r in rows[2:]]
        med = [median(v for v,k in zip(values,ORDER[2:]) if k==arm) for arm in '04']
        for j in range(0,len(values),4):
            a,b = ([v for v,k in zip(values[j:j+4],ORDER[j+2:j+6]) if k==arm] for arm in '04')
            ratio = sum(b)/sum(a) if metric!='tokens_per_second' else sum(1/v for v in a)/sum(1/v for v in b)
            changes.append(100*(ratio-1))
        print(metric, *(round(x,3) for x in med), 'median %',round(median(changes),2),
              'blocks',*(round(x,2) for x in changes))


if __name__ == '__main__':
    for size in sys.argv[2:]:
        check(Path(sys.argv[1]), int(size))
