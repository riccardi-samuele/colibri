"""Five deterministic short requests for a local qwen38 build.

Run each arm in a fresh process. Capture stdout (JSONL) and stderr (timers)
separately. The first request warms the process. Hash generated text only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

TASKS = (
    'Write a Python function to merge sorted lists. Include tests.',
    'Implement a bounded LRU cache in Python. Include type annotations, docstrings, and tests.',
    'Explain why binary search needs sorted input and prove its time complexity in detail.',
    'Write six Python dataclasses called Red, Blue, Gold, White, Black, Green. Each has x, y, z integer fields and a squared_distance method.',
    'Implement a Rust iterator for the Fibonacci sequence with checked arithmetic and unit tests.',
)
ARMS = {
    "ref": (4, 0, 0, 1),
    "eight": (8, 0, 0, 1),
    "lookup": (4, 1, 0, 1),
    "row": (4, 0, 0, 0),
    "mtp": (4, 0, 1, 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_dir", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("usage", type=Path, help="New file for expert usage counts")
    args = parser.parse_args()
    root, model, usage = (p.resolve() for p in (args.engine_dir, args.model, args.usage))
    if usage.exists():
        parser.error("Choose an unused path for the usage file")
    threads, lookup, mtp, interleave = ARMS[args.arm]
    os.sched_setaffinity(0, range(threads))
    os.chdir(root)
    sys.path.insert(0, str(root))
    from openai_server import Engine, render_chat_qwen4

    env = dict(os.environ, OMP_NUM_THREADS=str(threads), COLI_LOOKUP=str(lookup),
               Q38_MTP=str(mtp), Q38_ILV16=str(interleave), COLI_TIMERS="1",
               COLI_VULKAN="0", COLI_PREFIX_STORE="0", Q38_PREFIX_DISK="0",
               Q38_MAXT="2048", Q38_KV="f16", Q38_ROUTER_AVX2="1",
               COLI_PARK_MIN="1048576", COLI_USAGE=str(usage))
    engine = Engine(root / "qwen38", model, cap=256, max_tokens=80, env=env)
    try:
        for i, task in enumerate(TASKS):
            text, times = [], []
            start = time.monotonic()

            def receive(s):
                text.append(s)
                times.append(time.monotonic() - start)

            prompt = render_chat_qwen4([{"role": "user", "content": task}], enable_thinking=False)
            stats = engine.generate(prompt, 80, 0., 1., receive)
            digest = hashlib.sha256("".join(text).encode()).hexdigest()
            print(json.dumps(dict(stats, i=i, task=task, ttft=times[0] if times else None,
                                  elapsed=time.monotonic() - start, sha=digest)), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
