"""Reject partial runs and separate packing, decode and logit parity evidence."""
import hashlib
import json
from pathlib import Path
import re
from statistics import harmonic_mean, median
import sys

ROOT = Path(sys.argv[1])
ROW = 248320 * 4
TOKENS = 80
RUNS = ("base1", "pr1", "pr2", "base2")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(name, count, prefix=False):
    path = ROOT / (name + ".bin")
    if not prefix:
        require(path.stat().st_size == count * ROW, name + " invalid dump size")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for _ in range(count):
            data = stream.read(ROW)
            require(len(data) == ROW, name + " truncated logits")
            h.update(data)
    return h.hexdigest()


def read(name, count):
    rows = [json.loads(s) for s in (ROOT / (name + ".jsonl")).read_text().splitlines()]
    require(len(rows) == count, name + " incomplete")
    for i, row in enumerate(rows):
        require(row["completion_tokens"] == TOKENS and row["i"] == i and
                row["length_limited"] and row["tokens_per_second"] > 0, name)
    return rows


def signature(rows):
    return [(x["task"], x["prompt_tokens"], x["sha"]) for x in rows]


def compare(runs=RUNS):
    data = {n: read(n, 5) for n in runs}
    ref = signature(data[runs[0]])
    phases = ("resident-mm", "routed-expert", "lm-head", "qsa-index", "qsa-attn")
    for name, rows in data.items():
        require(signature(rows) == ref, name + " output mismatch")
        chunks = (ROOT / (name + ".err")).read_text().split("request decode: 79 forwards")[1:]
        require(len(chunks) == 5, name + " missing timers")
        for row, chunk in zip(rows, chunks):
            for phase in phases:
                match = re.search(rf"{phase}\s+[\d.]+ s\s+([\d.]+) ms/forward",
                                  chunk.split("architecture phases")[0])
                require(match, name + " missing phase")
                row[phase] = float(match[1])
        print(name, "cold", rows[0]["tokens_per_second"], "post-warmup",
              [r["tokens_per_second"] for r in rows[1:]])
    pooled = []
    for arm in ("base", "pr"):
        timed = [row for n in runs if n.startswith(arm) for row in data[n][1:]]
        pooled.append([row["tokens_per_second"] for row in timed])
        print(arm, "pooled", round(harmonic_mean(pooled[-1]), 4), "median phases",
              {p: round(median(x[p] for x in timed), 3) for p in phases})
    a, b = pooled
    changes = [100 * (y/x-1) for x, y in zip(a, b)]
    print("Pooled %", round(100*(harmonic_mean(b)/harmonic_mean(a)-1), 2),
          "median paired %", round(median(changes), 2), "wins", sum(x > 0 for x in changes),
          "pairs %", [round(x, 2) for x in changes])
    return ref


def trace(ref):
    for arm in ("base", "pr"):
        require(signature(read(arm+"-dump", 5)) == ref, arm + " DUMP changed text")
    standard = digest("base", 400)
    require(standard == digest("pr", 400), "PR changes default logits")
    print("400 default rows", standard)
    first = digest("base", TOKENS, True)
    positive = digest("base-positive", TOKENS)
    require(positive != first, "Expected admission difference was not reproduced")
    print("First request SHA-256", first, "forced R16", positive)
    expected = (36*512 + 30*2048) * 8 * (TOKENS-1)
    for forced in (False, True):
        for arm in ("base", "pr"):
            name = arm + ("-positive" if forced else "-trace")
            rows = read(name, 1)
            if not forced:
                require(signature(rows) == ref[:1], name + " changed text")
            require(digest(name, TOKENS) == (positive if forced else first), name + " parity")
            log = (ROOT / (name + ".err")).read_text()
            events = re.findall(r"^\[iq3\] (ready|end) (\d+) (\d+) (\d+)$", log, re.M)
            require([e[0] for e in events] == ["ready", "end"], name + " missing counters")
            start, end = [tuple(map(int, e[1:])) for e in events]
            diff = tuple(y-x for x, y in zip(start, end))
            print(name, "through prefill", start, "decode", diff)
            require(diff[1:] == ((0, expected) if forced else (expected, 0)), name + " row count")
            require((start[0] > 0 and diff[0] > 0) if forced else end[0] == 0,
                    name + " packing calls")


if __name__ == "__main__":
    reference = compare()
    if "--reverse" in sys.argv:
        second = ("pr3", "base3", "base4", "pr4")
        require(compare(second) == reference, "Reverse order mismatch")
        compare(RUNS + second)
    if "--timing-only" not in sys.argv:
        trace(reference)
