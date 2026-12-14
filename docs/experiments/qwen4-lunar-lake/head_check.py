"""Validate the fixed-shape decode crossover and print paired throughput."""
import json
from pathlib import Path
import re
from statistics import median
import sys

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / 'cross.jsonl').read_text().splitlines()]
trace = (root / 'cross.err').read_text()
calls = re.findall(r'\[head\] mode=(\d+) calls=(\d+)', trace)
heads = [float(t) for t in re.findall(
    r'request decode: 79 forwards(?:(?!request ).)*?lm-head\s+[\d.]+ s\s+([\d.]+) ms/forward',
    trace, re.S)]
order = 'AABBABAAB'
if len(rows) != len(order) or len(heads) != len(order):
    raise ValueError((len(rows), heads))
if calls != [('0', '0') if arm == 'A' else ('1', '79') for arm in order]:
    raise ValueError(calls)
if len({(r['sha'], r['prompt_tokens'], r['task']) for r in rows}) != 1 or any(
        r['completion_tokens'] != 80 for r in rows):
    raise ValueError('Different inputs or completions')
for metric, values in [('TPS', [r['tokens_per_second'] for r in rows]), ('head ms', heads)]:
    print(metric, values)
    for arm in 'AB':
        print(arm, median(v for a, v in zip(order[1:], values[1:]) if a == arm))
    for start in (1, 5):
        a, b = ([v for k, v in zip(order[start:start+4], values[start:start+4]) if k == arm]
                for arm in 'AB')
        ratio = (sum(1/v for v in a)/sum(1/v for v in b) if metric == 'TPS'
                 else sum(b)/sum(a))
        print(f'Block {start//4+1} change {100*(ratio-1):+.2f}%')
