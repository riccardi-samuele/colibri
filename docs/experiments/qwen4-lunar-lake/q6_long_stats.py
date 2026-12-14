"""Check long Q6 runs against the prior reference and summarize matched blocks."""
import json
from pathlib import Path
import sys
from q6_context_stats import parse
from q6_long import ORDER, PLAN
from q6_repeat_stats import compare, split


def summarize(rows,ref):
    if rows[0]['sha']!=ref['sha'] or rows[0]['prompt_tokens']!=ref['prompt']:
        raise ValueError('Historical reference mismatch')
    stock,trial,blocks = [],[],[]
    for i,seq in enumerate(PLAN):
        a,b = split(rows[1+4*i:5+4*i],seq)
        result = compare(a,b)
        blocks.append(dict(sequence=seq,**result))
        if seq!='AAAA':
            stock.extend(a)
            trial.extend(b)
    return dict(prompt=ref['prompt'],sha=ref['sha'],peak_rss_gb=max(r['rss_gb'] for r in rows),
                ac=sorted({x for r in rows for x in r['ac']}),
                faults=sum(r['major'] for r in rows[1:]),pooled=compare(stock,trial),blocks=blocks)


def read(root,size):
    ref = json.loads(Path(__file__).with_name('q6-context.json').read_text())[str(size)]
    records = [json.loads(s) for s in (root/f'{size}.jsonl').read_text().splitlines()]
    return summarize(parse(records,(root/f'{size}.err').read_text(),size,ORDER),ref)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    print(json.dumps({s:read(root,s) for s in (4,8,32)},indent=2,allow_nan=False))
