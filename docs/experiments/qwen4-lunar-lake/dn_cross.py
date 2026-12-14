"""Balanced CPU decode crossover with a single warm prefix per depth."""
import hashlib
import json
import os
from pathlib import Path
import sys
from decode_probe import TASKS
from iq3_cross import DEPTH, ROOT

ORDER = '04' + '04404004'*2


def run(root, model, size, mixed=False):
    os.sched_setaffinity(0, range(4))
    c = root/('steps/c' if mixed else 'engine/c')
    sys.path.insert(0, str(c))
    from openai_server import Engine, render_chat_qwen4
    sys.path.insert(0, str(ROOT/'c/tools'))
    from benchmark_qwen4_context import make_prompt, ordered_codes
    folder = root/f'cross-{size}'
    folder.mkdir()
    os.chdir(folder)
    tokens = 64 if size and not mixed else 80
    if size:
        depth = DEPTH[size]
        prompt, codes = make_prompt(depth, depth*1000000+41)
    else:
        prompt = render_chat_qwen4([{'role':'user','content':TASKS[0]}], enable_thinking=False)
    env = dict(os.environ, DN_ORDER=ORDER, OMP_NUM_THREADS='4', OMP_PROC_BIND='close',
               OMP_PLACES='cores', COLI_VULKAN='0', Q38_KV='f16', Q38_ILV16='1',
               Q38_MAXT=str(size*1024+512 if size else 2048), Q38_ROUTER_AVX2='1',
               Q38_MTP='0', COLI_LOOKUP='0', COLI_PREFIX_STORE='0', Q38_PREFIX_DISK='0',
               COLI_TIMERS='1', COLI_PARK_MIN='1048576', COLI_USAGE=str(folder/'usage'))
    order = ORDER
    if mixed:
        from dn_steps import REQUESTS, schedule
        env['DN_STEPS'] = ''.join(k*79 for k in ORDER) + schedule()
        order += '0'*(REQUESTS+1)
        env['DN_ORDER'] = order
    server = Engine(c/'qwen38', model, cap=256, max_tokens=tokens, env=env)
    try:
        for i, mode in enumerate(order):
            parts = []
            stats = server.generate(prompt, tokens, 0., 1., parts.append)
            text = ''.join(parts)
            sha = hashlib.sha256(text.encode()).hexdigest()
            if i == 0:
                reference = sha
            if (sha != reference or stats['completion_tokens'] != tokens or
                    (size and (abs(stats['prompt_tokens']-size*1024)>10 or not ordered_codes(text,codes)))):
                raise ValueError((i, stats, sha))
            print(json.dumps(dict(stats, size=size, mode=int(mode) if i<len(ORDER) else -1, turn=i, sha=sha)), flush=True)
    finally:
        server.close()


if __name__ == '__main__':
    if os.getenv('DUMP'):
        raise ValueError('Unset DUMP before timing')
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]), sys.argv[4:]==['--mixed'])
