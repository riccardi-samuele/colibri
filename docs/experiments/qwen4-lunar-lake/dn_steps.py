"""Measure single-token forwards under complementary within-request schedules."""
import json
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
from iq3_cross import replace

HERE = Path(__file__).resolve().parent
REQUESTS = 16


def build(root):
    out = root/'steps'
    out.mkdir()
    with subprocess.Popen(['tar','-cf','-','c'], cwd=root/'engine',stdout=subprocess.PIPE) as tar:
        subprocess.run(['tar','-xf','-'], cwd=out, stdin=tar.stdout,check=True)
        if tar.wait():
            raise RuntimeError('Copy failed')
    source = out/'c/qwen38.c'
    marker = '        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
    replace(source, marker, r'''
        const char *plan=getenv("DN_STEPS");
        const size_t idx=(size_t)(lab_request-1)*79+s;
        if(!plan || idx>=strlen(plan) || (plan[idx]!='0' && plan[idx]!='4')) abort();
        lab_mode=plan[idx]-'0';
        double pair_start=lab_seconds;
        int calls_start=lab_calls;
        double step_start=now_s();
''' + marker + r'''
        double elapsed=now_s()-step_start;
        if(lab_calls-calls_start!=14) abort();
        fprintf(stderr,"[step] %d %d %d %.9f %.9f\n",lab_request,s,lab_mode,elapsed,lab_seconds-pair_start);
''')
    marker = '    lab_mode=seq[lab_request++]-\'0\';'
    replace(source, marker, r'''
    const char *steps=getenv("DN_STEPS");
    if(q->max_tok!=80 || !steps || strlen(steps)!=79*strlen(seq) ||
       strspn(steps,"04")!=strlen(steps)) abort();
''' + marker)
    subprocess.run(['make','ARCH=native','qwen38'],cwd=out/'c',check=True)


def schedule():
    rng = random.Random(258)
    plan = '0'*79
    for _ in range(REQUESTS//2):
        seq = ''.join(rng.choice(('0440','4004')) for _ in range(20))[:79]
        plan += seq + seq.translate(str.maketrans('04','40'))
    return plan


def run(root, model):
    code = f'import decode_probe as p; p.TASKS=p.TASKS[:1]*{REQUESTS+1}; p.main()'
    env = dict(os.environ, DN_ORDER='0'*(REQUESTS+1), DN_STEPS=schedule(),
               OMP_PROC_BIND='close', OMP_PLACES='cores')
    env.pop('DUMP',None)
    with (root/'steps.jsonl').open('x') as out, (root/'steps.err').open('x') as err:
        subprocess.run([sys.executable,'-B','-c',code,root/'steps/c',model,'ref',root/'steps.usage'],
                       cwd=HERE, env=env, stdout=out, stderr=err, check=True)


def check(root):
    rows = [json.loads(x) for x in (root/'steps.jsonl').read_text().splitlines()]
    log = (root/'steps.err').read_text()
    analyze(rows,log)


def analyze(rows,log,offset=0):
    if (len(rows)!=REQUESTS+1 or len({r['sha'] for r in rows})!=1 or
            any(r['completion_tokens']!=80 for r in rows)):
        raise ValueError('Incomplete or inconsistent completions')
    steps = re.findall(r'^\[step\] (\d+) (\d+) (\d) ([\d.]+) ([\d.]+)$',
                       log,re.M)[offset*79:]
    if ''.join(s[2] for s in steps)!=schedule():
        raise ValueError('Unexpected schedule')
    for i, step in enumerate(steps):
        if (int(step[0])-1-offset,int(step[1]))!=divmod(i,79):
            raise ValueError(step)
    for name, pos in [('forward',3),('pair',4)]:
        changes = []
        totals = [0.,0.]
        for i in range(79,len(steps),158):
            a,b = [sum(float(s[pos]) for s in steps[i:i+158] if s[2]==arm) for arm in '04']
            totals[0]+=a
            totals[1]+=b
            changes.append(100*(b/a-1))
        print(name,'ms',*(round(1000*t/(79*REQUESTS//2),3) for t in totals),
              'median %',round(median(changes),2),'blocks',*(round(x,2) for x in changes))


if __name__ == '__main__':
    root = Path(sys.argv[2]).resolve()
    if sys.argv[1]=='build':
        build(root)
    elif sys.argv[1]=='run':
        run(root, Path(sys.argv[3]).resolve())
        check(root)
    else:
        check(root)
