"""Per-forward attribution for single-stream CPU logs from build_decode.py."""
from collections import Counter
import re
import sys
from pathlib import Path


def summarize(path):
    text = path.read_text()
    turns = text.split("[qwen38 timers] request: ")
    groups = Counter()
    types = Counter()
    steps = 0
    for i, (events, report) in enumerate(zip(turns, turns[1:])):
        count = int(re.search(r"request decode: (\d+) forwards", report)[1])
        if i == 0:
            continue
        chunks = events.split("[step] ")[1:]
        if not count or len(chunks) < count:
            raise ValueError(f"Missing step markers on turn {i+1}")
        for step in chunks[-count:]:
            if step.split()[0] != "1":
                raise ValueError("Only plain single-row decode is supported")
            waves, indexes = [], 0
            for line in step.splitlines():
                if line.startswith("[wave] "):
                    _, layer, gate, down, *times = line.split()
                    waves.append(int(layer))
                    load, prep, gu, act, proj = map(float, times)
                    groups.update(dict(load=load, pack=prep, gate_up=gu, activation=act, down=proj))
                    types["gate_up " + gate] += gu
                    types["down " + down] += proj
                elif line.startswith("[matrix] "):
                    _, width, out, fmt, us = line.split()
                    groups[f"{width}x{out} {fmt}"] += float(us)
                elif line.startswith("[index] "):
                    _, blocks, total, sort = line.split()
                    indexes += 1
                    groups["index including sort"] += float(total)
                    groups["sort"] += float(sort)
            if waves != list(range(40)) or indexes != 10:
                raise ValueError(f"Unexpected expert waves or QSA count on turn {i+1}")
            steps += 1
    if len(turns) != 6 or not steps:
        raise ValueError("Expected five complete tasks")
    print(f"{steps} decode forwards after warm-up, mean milliseconds per forward")
    for counts in (groups, types):
        for key, value in counts.most_common():
            print(f"{key:32} {value/(1000*steps):.4f}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
