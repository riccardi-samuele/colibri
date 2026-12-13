"""Measure both QSA paths in one engine using a disposable benchmark build.

The sole engine edit alternates the per-request flag in AB/BA order. Neither
arm retains derived keys between requests. The first pair warms both paths.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def alternate(text):
    flag = 'q38_env_bool("Q38_QSA_CACHE",0)'
    if text.count(flag) != 1:
        raise ValueError("Unexpected QSA dispatch")
    marker = '    Q38Spec spec=q38_spec_begin(m,ids,np);'
    if text.count(marker) != 1:
        raise ValueError("Unexpected serve loop")
    text = text.replace(marker, marker + '''
    static unsigned turn;
    unsigned step=turn++%4;''')
    return text.replace(flag, "(step==1 || step==2)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--size", type=int, choices=[4, 8, 32], required=True)
    parser.add_argument("--revision", default="185291da81609f79c4c46b5d7143d46569173255")
    args = parser.parse_args()
    out, model = args.out.resolve(), args.model.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Choose a new directory outside the checkout")
    rev = subprocess.check_output(["git", "rev-parse", "--verify", args.revision+"^{commit}"],
                                  cwd=ROOT, text=True).strip()
    out.mkdir()
    with subprocess.Popen(["git", "archive", rev, "c"], stdout=subprocess.PIPE, cwd=ROOT) as p:
        subprocess.run(["tar", "-xf", "-"], stdin=p.stdout, cwd=out, check=True)
        if p.wait():
            raise RuntimeError("Export failed")
    engine = out / "c"
    source = engine / "qwen38.c"
    text = source.read_text()
    source.write_text(alternate(source.read_text()))
    os.chdir(engine)
    os.sched_setaffinity(0, range(4))
    subprocess.run(["make", "qwen38"], check=True, stdout=sys.stderr)
    sys.path.insert(0, str(engine / "tools"))
    from benchmark_qwen4_context import Engine, measure

    depth, ctx, tokens = {4:(3980,4608,64), 8:(8076,8704,64), 32:(32652,33280,256)}[args.size]
    env = dict(os.environ, OMP_NUM_THREADS="4", COLI_VULKAN="0", Q38_KV="f16",
               Q38_MAXT=str(ctx), Q38_ROUTER_AVX2="1", Q38_MTP="0", COLI_LOOKUP="0",
               COLI_PREFIX_STORE="0", Q38_PREFIX_DISK="0", COLI_PREFIX_LOG="1",
               COLI_TIMERS="1", COLI_PARK_MIN="1048576", COLI_USAGE=str(out/"usage"))
    if env.get("DUMP"):
        raise ValueError("Disable DUMP for timed trials")
    server = Engine(engine/"qwen38", model, cap=256, max_tokens=tokens, env=env)
    try:
        for i in range(14):
            row = measure(server, depth, depth*1000000+41, tokens)
            signature = tuple(row[k] for k in ("prompt_tokens", "prompt_sha256", "output_sha256"))
            if i == 0:
                reference = signature
            if signature != reference or not row["retrieved"] or row["completion_tokens"] != tokens:
                raise RuntimeError(f"Parity failure at turn {i+1}")
            print(json.dumps(dict(row, revision=rev, pair=i//2, cache=int(i%4 in (1,2)))), flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    main()
