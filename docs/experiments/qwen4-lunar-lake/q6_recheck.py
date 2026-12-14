"""Decompose 32K token time and compare against the earlier patch run."""
import json
from pathlib import Path
import sys
from q6_context_stats import parse
from q6_inline import SEQUENCE
from q6_inline_stats import summarize
from q6_repeat_stats import compare, split


def decompose(result):
    def times(arm):
        total = 1000/arm['tps']
        return dict(total_ms=total,head_ms=arm['head'],other_ms=total-arm['head'])
    a,b = (times(result[k]) for k in ('stock','trial'))
    return dict(stock=a,trial=b,change={k:b[k]-a[k] for k in a})


def analyze(root):
    ref = json.loads(Path(__file__).with_name('q6-long.json').read_text())['32']
    rows = [json.loads(s) for s in (root/'run.jsonl').read_text().splitlines()]
    parse(rows,(root/'run.err').read_text(),32,SEQUENCE[:len(rows)])
    if rows[0]['sha']!=ref['sha'] or rows[0]['prompt_tokens']!=ref['prompt']:
        raise ValueError('Different prompt length or completion hash')
    result = summarize(rows)
    result.update(prompt=ref['prompt'],sha=ref['sha'],previous=decompose(ref['pooled']),
                  current=decompose(result['pooled']))
    for i,block in enumerate(result['blocks']):
        a,b = split(rows[1+4*i:5+4*i],block['sequence'])
        pair = compare(a,b)
        block.update(decompose(pair)['change'])
        block['queue_delta'] = pair['trial']['queue']-pair['stock']['queue']
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))
