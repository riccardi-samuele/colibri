"""Measure whole requests and placebo blocks in one diagnostic CPU server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from decode_probe import TASKS


def schedule():
    rng = random.Random(258)
    plan = []
    for _ in range(4):
        blocks = [('AB','0440'), ('AB','4004'), ('AA',rng.choice(('0440','4004')))]
        rng.shuffle(blocks)
        plan.extend(blocks)
    return [('warm','04')] + plan


def read(path):
    return int(Path(path).read_text())


def observe():
    power = '/sys/class/power_supply/'
    battery = power+'BAT1/'
    zone = next(p for p in Path('/sys/class/thermal').glob('thermal_zone*')
                if (p/'type').read_text().strip()=='x86_pkg_temp')
    return dict(at=time.monotonic(), ac=read(power+'ACAD/online'),
                temp=read(zone/'temp')/1000,
                watts=read(battery+'current_now')*read(battery+'voltage_now')/1e12,
                mhz=sum(read(f'/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq')
                        for i in range(4))/4000, load=os.getloadavg()[0])


def monitor(stop):
    os.sched_setaffinity(0,{4})
    while not stop.is_set():
        print(json.dumps(observe()), file=sys.stderr, flush=True)
        stop.wait(0.5)


def counters(pid):
    proc = Path(f'/proc/{pid}')
    fields = (proc/'stat').read_text().rsplit(')',1)[1].split()
    wait = sum(int(p.read_text().split()[1]) for p in (proc/'task').glob('*/schedstat'))
    return (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'), wait/1e9, int(fields[9])


def run(c, model, flag=None, bind=False):
    os.sched_setaffinity(0,range(4))
    sys.path.insert(0,str(c))
    from openai_server import Engine, render_chat_qwen4
    prompt = render_chat_qwen4([{'role':'user','content':TASKS[0]}], enable_thinking=False)
    order = ''.join('0000' if kind=='AA' else seq for kind,seq in schedule())
    env = dict(os.environ, DN_ORDER=order, OMP_NUM_THREADS='4', COLI_LOOKUP='0',
               Q38_MTP='0', COLI_NO_OMP_TUNE='1', Q38_ILV16='1', Q38_KV='f16',
               COLI_VULKAN='0', COLI_PREFIX_STORE='0', Q38_PREFIX_DISK='0',
               COLI_PARK_MIN='1048576', COLI_TIMERS='0', Q38_MAXT='2048')
    for key in ('DUMP','OMP_PLACES','OMP_PROC_BIND','Q38_ROUTER_AVX2','Q38_QSA_CACHE',
                'Q38_DN_Q5_T1','DN_STEPS','COLI_ENV_STRICT'):
        env.pop(key,None)
    if bind:
        env.update(OMP_PLACES='cores', OMP_PROC_BIND='close')
    if flag is not None:
        del env['DN_ORDER']
        env.update(COLI_ENV_STRICT='1', Q38_DN_Q5_T1=flag)
        order = ('4' if flag=='1' else '0')*4
    with tempfile.TemporaryDirectory(dir=c.parent) as tmp:
        env['COLI_USAGE'] = str(Path(tmp)/'usage')
        os.chdir(c)
        server = Engine(c/'qwen38',model,cap=256,max_tokens=80,env=env)
        stop = threading.Event()
        sampler = threading.Thread(target=monitor,args=(stop,))
        sampler.start()
        try:
            for i,mode in enumerate(order):
                parts = []
                before = counters(server.process.pid)
                start = time.monotonic()
                stats = server.generate(prompt,80,0.,1.,parts.append)
                end = time.monotonic()
                cpu,wait,faults = [x-y for x,y in zip(counters(server.process.pid),before)]
                sha = hashlib.sha256(''.join(parts).encode()).hexdigest()
                if not sampler.is_alive() or stats['completion_tokens']!=80:
                    raise RuntimeError('Incomplete telemetry or response')
                print(json.dumps(dict(stats,i=i,mode=mode,start=start,end=end,cpu=cpu,
                                      wait=wait,major=faults,sha=sha)),flush=True)
        finally:
            stop.set()
            sampler.join()
            server.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('model',type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--production',choices=('0','1'))
    options.add_argument('--bind',action='store_true',help='Bind diagnostic workers to cores')
    args = parser.parse_args()
    run(args.engine.resolve(), args.model.resolve(), args.production, args.bind)
