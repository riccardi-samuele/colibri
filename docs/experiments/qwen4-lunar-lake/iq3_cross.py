"""Build one disposable Qwen4 binary and balance three decode arms at each depth."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
REV = "5e609dfb0e9273c095425664ce6f84eef11d8193"
ARMS = ("base", "vnni", "madd")
ORDER = (0, 0, 1, 2) + sum(itertools.permutations(range(3)), ())
DEPTH = {4: 3980, 8: 8076, 32: 32652}


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source in {path} at {old}")
    path.write_text(text.replace(old, new))


def build(out, compile_engine=True):
    out.mkdir()
    with subprocess.Popen(["git", "archive", REV, "c"], stdout=subprocess.PIPE, cwd=ROOT) as p:
        subprocess.run(["tar", "-xf", "-"], stdin=p.stdout, cwd=out, check=True)
        if p.wait():
            raise RuntimeError("Export failed")
    engine = out / "c"
    subprocess.run([sys.executable, Path(__file__).with_name("iq3_build.py"), engine], check=True)
    header = engine / "ggml_quants.h"
    marker = "static inline __attribute__((always_inline))\nvoid fused("
    replace(header, marker, "static int iq_arm;\n" + marker)
    replace(header, """if (n == 1 && a->S == 1) {
                    fused(ys, rw, (int)rb, xq, dx, I, 0, 0);""",
            """if (iq_arm && n == 1 && a->S == 1 && (I == 512 || I == 2048)) {
                    if (iq_arm == 1) fused(ys, rw, (int)rb, xq, dx, I, 0, 0);
                    else fused(ys, rw, (int)rb, xq, dx, I, 0, 1);""")
    source = engine / "qwen38.c"
    marker = "    Q38Spec spec=q38_spec_begin(m,ids,np);"
    replace(source, marker, marker + """
    static const unsigned char order[] = {""" + ",".join(map(str, ORDER)) + """};
    static unsigned turn;
    if (turn >= sizeof(order)) abort();
    unsigned idx = turn++;
    fprintf(stderr, "[cross] turn=%u arm=%d np=%d\\n", idx, order[idx], np);
    if (idx >= 1 && idx <= 3) {
        char file[32];
        snprintf(file, sizeof(file), "warm-%u.bin", idx);
        g_dump = fopen(file, "wb");
        if (!g_dump) abort();
        g_dump_init = 1;
    }""")
    marker = "        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);"
    replace(source, marker, "        iq_arm = order[idx];\n" + marker + "\n        iq_arm = 0;")
    marker = "    q38_spec_end(m, &spec);"
    replace(source, marker, marker + """
    if (g_dump) { if (fclose(g_dump)) abort(); g_dump = NULL; }""")
    if compile_engine:
        subprocess.run(["make", "ARCH=native", "qwen38"], cwd=engine, check=True, stdout=sys.stderr)


def run(out, model, size, tokens):
    engine = out / "c"
    sys.path.insert(0, str(ROOT / "c/tools"))
    from benchmark_qwen4_context import make_prompt, ordered_codes
    sys.path.insert(0, str(engine))
    # Use the exported server wrapper even though the prompt helper imports the lab copy.
    import importlib.util
    spec = importlib.util.spec_from_file_location("cross_server", engine / "openai_server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    folder = out / str(size)
    folder.mkdir()
    os.chdir(folder)
    env = dict(os.environ, OMP_NUM_THREADS="4", OMP_PROC_BIND="close", OMP_PLACES="cores",
               COLI_VULKAN="0", Q38_KV="f16", Q38_MAXT=str(size * 1024 + 512),
               Q38_MTP="0", COLI_LOOKUP="0", COLI_PREFIX_STORE="0", Q38_PREFIX_DISK="0",
               COLI_TIMERS="1", COLI_PARK_MIN="1048576", COLI_USAGE=str(folder / "usage"))
    depth = DEPTH[size]
    prompt, codes = make_prompt(depth, depth * 1000000 + 41)
    server = mod.Engine(engine / "qwen38", model, cap=256, max_tokens=tokens, env=env)
    try:
        for i, arm in enumerate(ORDER):
            parts = []
            stats = server.generate(prompt, tokens, 0., 1., parts.append)
            text = "".join(parts)
            sha = hashlib.sha256(text.encode()).hexdigest()
            if i == 0:
                reference = sha
            if (sha != reference or not ordered_codes(text, codes) or
                    stats["completion_tokens"] != tokens or abs(stats["prompt_tokens"] - size * 1024) > 10):
                raise ValueError((i, stats, text[:200]))
            digest = None
            if 1 <= i <= 3:
                path = Path(f"warm-{i}.bin")
                if path.stat().st_size != tokens * 248320 * 4:
                    raise ValueError("Incomplete logit capture")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if i == 1:
                    gold = digest
                if digest != gold:
                    raise ValueError("Logits mismatch")
            print(json.dumps(dict(stats, size=size, arm=ARMS[arm], turn=i, block=(i-4)//3,
                                  sha=sha, logits=digest, rev=REV)), flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--size", type=int, choices=DEPTH)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or os.getenv("DUMP") or os.getenv("GQ_EXACT"):
        parser.error("Use a new external directory and unset DUMP and GQ_EXACT")
    os.sched_setaffinity(0, range(4))
    if args.size:
        run(out, args.model.resolve(), args.size, 64)
    else:
        build(out)
