"""Attribute resident matrix time by projection in a disposable CPU build."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from iq3_calls import HERE, REVS
from iq3_cross import replace

TABLE = r"""
static int lab_decode;
typedef struct { const char *name, *format; int input, output, calls; double seconds; } LabMatrix;
static LabMatrix lab_matrix[128];
static int lab_count;
static void lab_add(const char *name,const Q38Weight *w,int I,int O,double seconds) {
    const char *fmt=w->q8 ? "int8" : w->kind==Q38_WEIGHT_GGML ? gq_type_name(w->gq_type) :
                    w->kind==Q38_WEIGHT_F32 ? "F32" : w->kind==Q38_WEIGHT_BF16 ? "BF16" : "other";
    int j=0;
    for (;j<lab_count;j++) {
        LabMatrix *m=lab_matrix+j;
        if(m->input==I && m->output==O && !strcmp(m->name,name) && !strcmp(m->format,fmt)) break;
    }
    if (j==lab_count) {
        if(j>=128)abort();
        lab_matrix[lab_count++]=(LabMatrix){name,fmt,I,O,0,0};
    }
    lab_matrix[j].calls++;
    lab_matrix[j].seconds+=seconds;
}
static void lab_flush(void) {
    for(int j=0;j<lab_count;j++){
        LabMatrix *m=lab_matrix+j;
        fprintf(stderr,"[matrix] %s %s %d %d %d %.9f\n",m->name,m->format,m->input,m->output,m->calls,m->seconds);
    }
    lab_count=0;
}
"""


def build(out):
    out.mkdir()
    with subprocess.Popen(["git", "archive", REVS["pr"], "c"], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-"], cwd=out, stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Export failed")
    c = out / "c"
    header = c / "qwen38_core.h"
    marker = "static void q38_dense_matmul(Model *m,"
    replace(header, marker, TABLE + "static void lab_dense(const char *name,Model *m,")
    marker = "    q38_tm_add(m,Q38_TM_DENSE_MATMUL,started);\n}"
    replace(header, marker, marker[:-1] + """    if(lab_decode)lab_add(name,weight,I,O,now_s()-started);
}
#define q38_dense_matmul(m,y,x,w,s,i,o) lab_dense(#w,m,y,x,w,s,i,o)
""")
    source = c / "qwen38.c"
    marker = "        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);"
    replace(source, marker, "        lab_decode=1;\n" + marker + "\n        lab_decode=0;")
    marker = "    q38_spec_end(m, &spec);"
    replace(source, marker, marker + "\n    lab_flush();")
    subprocess.run(["make", "ARCH=native", "qwen38"], cwd=c, check=True)


def summarize(out, reference):
    def signatures(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return [(r["task"], r["prompt_tokens"], r["completion_tokens"], r["sha"]) for r in rows]

    actual = signatures(out / "profile.jsonl")
    if len(actual) != 5 or actual != signatures(reference):
        raise ValueError("Completion mismatch")
    chunks = (out / "profile.err").read_text().split("request decode: 79 forwards")
    if len(chunks) != 6:
        raise ValueError("Missing decode timers")
    samples = {}
    groups = defaultdict(list)
    for before, after in zip(chunks[1:5], chunks[2:]):
        measured = 0.
        totals = Counter()
        for line in before.splitlines():
            if line.startswith("[matrix] "):
                _, name, fmt, i, o, calls, elapsed = line.split()
                ms = float(elapsed) * 1000 / 79
                measured += ms
                totals[name] += ms
                samples.setdefault((name, fmt, i, o), []).append((int(calls) / 79, ms))
        total = float(re.search(r"resident-mm\s+[\d.]+ s\s+([\d.]+) ms/forward", after)[1])
        print("accounted / timer", round(measured, 3), total)
        if abs(measured / total - 1) > .02:
            raise ValueError("Resident timer gap")
        totals["lm-head"] = float(re.search(r"lm-head\s+[\d.]+ s\s+([\d.]+) ms/forward", after)[1])
        for name, value in totals.items():
            groups[name].append(value)
    for name in sorted(groups, key=lambda k: -median(groups[k])):
        if len(groups[name]) != 4:
            raise ValueError(name)
        print(name, "all formats ms", round(median(groups[name]), 3))
    for key, values in sorted(samples.items(), key=lambda item: -median(x[1] for x in item[1])):
        if len(values) != 4:
            raise ValueError(key)
        print(*key, "calls/step", median(x[0] for x in values), "ms", round(median(x[1] for x in values), 3))


if __name__ == "__main__":
    root, model, reference = (Path(s).resolve() for s in sys.argv[1:])
    if root.is_relative_to(HERE.parents[2]):
        raise SystemExit("Use an external output directory")
    build(root)
    with (root / "profile.jsonl").open("x") as out, (root / "profile.err").open("x") as err:
        subprocess.run([sys.executable, "-B", HERE / "decode_probe.py", root / "c", model,
                        "ref", root / "usage"], stdout=out, stderr=err, check=True)
    summarize(root, reference)
