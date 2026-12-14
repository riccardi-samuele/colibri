"""Measure an uninstrumented server with the same model and one dispatch switch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from decode_probe import TASKS


def measure(c, model, flag, verify, combined, depth):
    os.sched_setaffinity(0, range(4))
    sys.path.insert(0, str(c))
    from openai_server import Engine, render_chat_qwen4
    env = dict(os.environ, OMP_NUM_THREADS='4', COLI_LOOKUP='0', Q38_MTP='0',
               COLI_ENV_STRICT='1', COLI_NO_OMP_TUNE='1', Q38_ILV16='1', Q38_KV='f16',
               COLI_VULKAN='0', COLI_PREFIX_STORE='0', Q38_PREFIX_DISK='0',
               COLI_PARK_MIN='1048576', COLI_TIMERS='1' if verify else '0',
               Q38_MAXT=str(depth*1024+512 if depth else 2048))
    for key in ('DUMP','OMP_PLACES','OMP_PROC_BIND','Q38_ROUTER_AVX2','Q38_QSA_CACHE','Q38_DN_Q5_T1'):
        env.pop(key, None)
    if combined:
        env.update(Q38_ROUTER_AVX2='1', Q38_QSA_CACHE='1')
    if flag != 'unset':
        env['Q38_DN_Q5_T1'] = flag
    if depth:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'c/tools'))
        from benchmark_qwen4_context import make_prompt, ordered_codes
        words = depth*1024-116
        prompt, codes = make_prompt(words, words*1000000+41)
        prompts = [prompt]*3
    else:
        prompts = [render_chat_qwen4([{'role':'user','content':t}], enable_thinking=False)
                   for t in (TASKS if verify else TASKS[:1]*4)]
    if not verify and depth:
        raise ValueError('Long prompts are for retrieval and parity only')
    with tempfile.TemporaryDirectory(dir=c.parent) as tmp:
        path = Path(tmp)/'logits'
        env['COLI_USAGE'] = str(Path(tmp)/'usage')
        if verify:
            if shutil.disk_usage(tmp).free < (len(prompts)*80*248320*4 + 128*1024**2):
                raise OSError('Insufficient space for the temporary logit file')
            env['DUMP'] = str(path)
        os.chdir(c)
        server = Engine(c/'qwen38', model, cap=256, max_tokens=80, env=env)
        try:
            for i, prompt in enumerate(prompts):
                parts = []
                stats = server.generate(prompt,80,0.,1.,parts.append)
                text = ''.join(parts)
                if stats['completion_tokens'] != 80 or (depth and (
                        abs(stats['prompt_tokens']-depth*1024)>10 or not ordered_codes(text,codes))):
                    raise ValueError(stats)
                print(json.dumps(dict(stats, run=i, switch=flag, combined=combined,
                      prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                      text_hash=hashlib.sha256(text.encode()).hexdigest())), flush=True)
        finally:
            server.close()
        if verify:
            if path.stat().st_size != len(prompts)*80*248320*4:
                raise ValueError('Incomplete logit capture')
            with path.open('rb') as f:
                print(json.dumps({'logits':hashlib.file_digest(f,'sha256').hexdigest()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('flag',choices=('unset','0','1'))
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--combined',action='store_true')
    parser.add_argument('--depth',type=int,choices=(4,8,32),default=0)
    args = parser.parse_args()
    measure(args.engine.resolve(),args.model.resolve(),args.flag,args.verify,args.combined,args.depth)
