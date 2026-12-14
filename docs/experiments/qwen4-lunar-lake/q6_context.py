"""One equivalence turn and all six orders of three Q6 heads per prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from decode_probe import TASKS
from dn_session import counters, monitor
from iq3_cross import DEPTH, ROOT

TRIPLES = ('025','250','502','520','205','052')
ORDER = '9'+''.join(TRIPLES)


def run(c, model, size, smoke=False, order=ORDER, stop_after=None):
    os.sched_setaffinity(0,range(4))
    sys.path.insert(0,str(c))
    from openai_server import Engine, render_chat_qwen4
    sys.path.insert(0,str(ROOT/'c/tools'))
    from benchmark_qwen4_context import make_prompt, ordered_codes
    if size:
        depth = DEPTH[size]
        prompt,codes = make_prompt(depth,depth*1000000+41)
    else:
        prompt = render_chat_qwen4([{'role':'user','content':TASKS[0]}],enable_thinking=False)
    env = dict(os.environ,OMP_NUM_THREADS='4',GOMP_SPINCOUNT='200000',OMP_DISPLAY_ENV='VERBOSE',
               COLI_LOOKUP='0',Q38_MTP='0',COLI_NO_OMP_TUNE='1',Q38_ILV16='1',Q38_KV='f16',
               COLI_VULKAN='0',COLI_PREFIX_STORE='0',Q38_PREFIX_DISK='0',COLI_PARK_MIN='1048576',
               COLI_TIMERS='0',Q38_MAXT=str(size*1024+512 if size else 2048),DN_ORDER=order)
    for k in ('DUMP','OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','OMP_DYNAMIC','OMP_THREAD_LIMIT',
              'Q38_ROUTER_AVX2','Q38_QSA_CACHE','Q38_DN_Q5_T1','COLI_ENV_STRICT'):
        env.pop(k,None)
    with tempfile.TemporaryDirectory(dir=c.parent) as tmp:
        env['COLI_USAGE'] = str(Path(tmp)/'usage')
        os.chdir(c)
        server = Engine(c/'qwen38',model,cap=256,max_tokens=80,env=env)
        stop = threading.Event()
        sampler = threading.Thread(target=monitor,args=(stop,))
        sampler.start()
        try:
            for i,mode in enumerate(order[:1] if smoke else order):
                parts = []
                before = counters(server.process.pid)
                start = time.monotonic()
                stats = server.generate(prompt,80,0.,1.,parts.append)
                end = time.monotonic()
                cpu,wait,major = [x-y for x,y in zip(counters(server.process.pid),before)]
                text = ''.join(parts)
                sha = hashlib.sha256(text.encode()).hexdigest()
                if not i:
                    reference = sha
                if (sha!=reference or not sampler.is_alive() or stats['completion_tokens']!=80
                        or (size and (abs(stats['prompt_tokens']-size*1024)>10 or not ordered_codes(text,codes)))):
                    raise ValueError((i,stats,sha))
                print(json.dumps(dict(stats,i=i,mode=mode,start=start,end=end,cpu=cpu,wait=wait,
                                      major=major,sha=sha,size=size)),flush=True)
                if stop_after and stop_after(i,stats):
                    break
        finally:
            stop.set()
            sampler.join()
            server.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('size',type=int,choices=(0,4,8,32))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.engine.resolve(),args.model.resolve(),args.size,args.smoke)
