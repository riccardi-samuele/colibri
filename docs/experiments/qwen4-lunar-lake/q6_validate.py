"""Run disposable Q6 experiments or summarize finished logs before cleanup."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from q6_context_stats import read

HERE = Path(__file__).resolve().parent
SIZES = (0,4,8,32)
PORTABLE = ('x86-64-v3','x86-64')


def smoke(root,arch):
    rows = (root/f'{arch}.jsonl').read_text().splitlines()
    if len(rows)!=1:
        raise ValueError(f'Incomplete {arch} smoke test')
    row = json.loads(rows[0])
    log = (root/f'{arch}.err').read_text()
    calls = re.findall(r'^\[hq\] mode=(\d+) calls=(\d+)',log,re.M)
    expected = [('9','79')] if arch=='x86-64-v3' else []
    if (row['completion_tokens']!=80 or row['prompt_tokens']!=35 or calls!=expected
            or not re.fullmatch('[a-f0-9]{64}',row['sha'])):
        raise ValueError(f'Invalid {arch} smoke test')
    return dict(compared=bool(calls),sha=row['sha'])


def report(root):
    results = {str(size):read(root,size) for size in SIZES}
    for arch in PORTABLE:
        results[arch] = smoke(root,arch)
    print(json.dumps(results,indent=2,allow_nan=False))


def run(root,model):
    for arch in ('native',*PORTABLE):
        engine = root/arch
        subprocess.run([sys.executable,'-B',HERE/'q6_engine.py',engine,'0','--arch',arch],
                       check=True,stdout=sys.stderr)
        for size in SIZES if arch=='native' else (0,):
            name = str(size) if arch=='native' else arch
            command = [sys.executable,'-B',HERE/'q6_context.py',engine/'c',model,str(size)]
            if arch!='native':
                command.append('--smoke')
            with (root/f'{name}.jsonl').open('x') as out,(root/f'{name}.err').open('x') as err:
                proc = subprocess.run(command,stdout=out,stderr=err)
            if proc.returncode:
                raise RuntimeError(f'{name} failed: '+(root/f'{name}.err').read_text()[-1500:])
            if arch=='native':
                read(root,size)
            else:
                smoke(root,arch)
            print(f'Validated {name}',file=sys.stderr)
    report(root)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model',type=Path)
    source.add_argument('--summarize',type=Path)
    args = parser.parse_args()
    if args.summarize:
        report(args.summarize)
    else:
        with tempfile.TemporaryDirectory(prefix='q6-context-') as tmp:
            run(Path(tmp),args.model.resolve(strict=True))
