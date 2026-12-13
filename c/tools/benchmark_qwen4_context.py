#!/usr/bin/env python3
"""Measure a local Qwen4 engine at increasing occupied prompt depths.

Run from c/ with the same model, seed and depths for each backend. Write stdout
to a JSONL file and keep stderr for actual device placement and fallback checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openai_server import Engine, render_chat_qwen4


def make_prompt(depth, seed):
    """Use a different first line on every turn to avoid replaying a warm prompt."""
    rng = random.Random(seed)
    codes = [str(n) for n in rng.sample(range(100000, 1000000), 3)]
    words = "blue red green gold city river road tree sky cloud light table book paper".split()
    parts = [f"Record {seed}. Find the three named codes in the notes below."]
    for name, code, size in zip(("ALPHA", "BETA", "GAMMA"), codes,
                                (depth // 2, depth - depth // 2, 0)):
        parts.append(f"{name} code = {code}")
        if size:
            parts.append(" ".join(rng.choices(words, k=size)))
    parts.append("First print the six-digit codes for ALPHA, BETA and GAMMA in order. "
                 "Then write the integers from 1 to 200 in ascending order.")
    prompt = render_chat_qwen4([{"role": "user", "content": "\n".join(parts)}],
                               enable_thinking=False)
    return prompt, codes


def ordered_codes(text, codes):
    pos = 0
    for code in codes:
        start = text.find(code, pos)
        if start < 0:
            return False
        pos = start + len(code)
    return True


def measure(engine, depth, seed, tokens):
    prompt, codes = make_prompt(depth, seed)
    output = []
    first = None

    def receive(text):
        nonlocal first
        if text and first is None:
            first = time.monotonic()
        output.append(text)

    start = time.monotonic()
    stats = engine.generate(prompt, tokens, 0.0, 1.0, receive)
    elapsed = time.monotonic() - start
    text = "".join(output)
    count = stats["prompt_tokens"]
    return dict(stats, filler_words=depth, seed=seed, elapsed_s=elapsed,
                first_text_s=first - start if first is not None else None,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                preview=text[:100], codes=codes, retrieved=ordered_codes(text, codes),
                room_for_256=count + 256 <= engine.context_limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--depths", nargs="+", type=int, required=True)
    parser.add_argument("--ctx", type=int, required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if min(args.depths) < 0 or min(args.tokens, args.repeat, args.ctx, args.cap) < 1:
        parser.error("depths must be nonnegative and other sizes must be positive")
    env = dict(os.environ, Q38_MAXT=str(args.ctx), Q38_MTP="0", Q38_KV="f16",
               COLI_LOOKUP="0", COLI_PREFIX_STORE="0", Q38_PREFIX_DISK="0")
    model = args.model.resolve()
    os.chdir(ROOT)
    start = time.monotonic()
    engine = Engine(ROOT / "qwen38", model, cap=args.cap, max_tokens=args.tokens, env=env)
    try:
        keys = ("OMP_NUM_THREADS", "COLI_VULKAN", "COLI_VK_CHAIN", "COLI_VK_TIER_GB",
                "COLI_VK_CHAIN_ROWS_MAX", "COLI_LOOKUP", "Q38_KV", "Q38_MTP")
        print(json.dumps(dict(load_s=time.monotonic() - start, ctx=engine.context_limit,
                              cap=args.cap, requested={k: env.get(k) for k in keys})), flush=True)
        for depth in args.depths:
            for index in range(args.repeat):
                seed = args.seed + depth * 1000000 + index
                row = measure(engine, depth, seed, args.tokens)
                print(json.dumps(row), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
