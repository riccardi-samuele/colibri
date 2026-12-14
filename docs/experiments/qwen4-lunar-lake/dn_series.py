"""Measure eight fresh CPU server processes and validate all timed completions."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

ORDER = '01101001'
HERE = Path(__file__).resolve().parent


def read_series(root):
    samples = {'0': [], '1': []}
    rates = []
    hashes = set()
    for i, flag in enumerate(ORDER):
        path = root/f'speed-{i}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 4:
            raise ValueError(f'Expected four completions in {path}')
        timed = []
        for j, r in enumerate(rows):
            rate = r['tokens_per_second']
            if (r['switch'] != flag or r['combined'] or r['run'] != j or
                    r['prompt_tokens'] != 35 or r['completion_tokens'] != 80 or
                    not math.isfinite(rate) or rate <= 0):
                raise ValueError(f'Invalid trial {path} at {j}')
            hashes.add((r['prompt_hash'],r['text_hash']))
            if j:
                timed.append(rate)
        samples[flag].extend(timed)
        rates.append(len(timed) / sum(1/x for x in timed))
    if len(hashes)!=1:
        raise ValueError('Prompt or text hash mismatch')
    return samples,rates,hashes.pop()


def summarize(root):
    samples,rates,hashes = read_series(root)
    print('Prompt and completion SHA-256', *hashes)
    for flag in samples:
        print('Switch', flag, 'median TPS', median(samples[flag]), 'samples', samples[flag])
    for start in (0,4):
        times = [sum(1/rates[j] for j in range(start,start+4) if ORDER[j]==flag) for flag in '01']
        print('Block', start//4+1, 'TPS change %', round(100*(times[0]/times[1]-1),3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--run',nargs=2,metavar=('ENGINE','MODEL'))
    args = parser.parse_args()
    if args.run:
        args.out.mkdir(mode=0o700)
        for i, flag in enumerate(ORDER):
            with (args.out/f'speed-{i}.jsonl').open('x') as out, (args.out/f'speed-{i}.err').open('x') as err:
                subprocess.run([sys.executable,'-B',HERE/'dn_verify.py',*args.run,flag],
                               stdout=out,stderr=err,check=True)
    summarize(args.out)
