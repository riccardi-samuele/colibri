"""Verify an append-only shadow trace against an unmodified harness run."""
import json
from pathlib import Path
from statistics import median
import sys


def row(path):
    lines = (path / "turns.jsonl").read_text().splitlines()
    if len(lines) != 2 or "completion_tokens" not in json.loads(lines[-1]):
        raise ValueError(f"{path}: expected one completed request after load")
    return json.loads(lines[-1])


def summarize(trace, baseline):
    result, ref = row(trace), row(baseline)
    keys = ("prompt_tokens", "completion_tokens", "prompt_sha256", "output_sha256", "retrieved")
    if not ref["retrieved"] or any(result[k] != ref[k] for k in keys):
        raise ValueError("Reference mismatch")
    start = result["prompt_tokens"]
    steps = result["completion_tokens"] - 1
    times = {p: {} for p in range(start, start+steps)}
    for line in (trace / "engine.log").read_text().splitlines():
        if not line.startswith("[shadow] "):
            continue
        _, pos, layer, full, cached = line.split()
        pos, layer = int(pos), int(layer)
        if pos < start:
            continue  # Some prefill chunks have a single row.
        if layer in times[pos] or not (float(full) > 0 and float(cached) > 0):
            raise ValueError(line)
        times[pos][layer] = (float(full), float(cached))
    if any(set(layers) != set(range(3, 40, 4)) for layers in times.values()):
        raise ValueError("Missing or unexpected index layers")
    pairs = [[sum(item[i] for item in layers.values())/1000 for i in range(2)]
             for layers in times.values()]
    a, b = map(median, zip(*pairs))
    print(start, steps, "median ms", round(a, 3), round(b, 3),
          "median paired saving", round(median(x-y for x, y in pairs), 3),
          "wins", sum(y < x for x, y in pairs))


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
