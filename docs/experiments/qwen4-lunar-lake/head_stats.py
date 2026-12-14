"""Summarize complete balanced blocks from head_replay.c."""
import csv
from pathlib import Path
from statistics import median
import sys

for path in map(Path, sys.argv[1:]):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) % 16:
        raise ValueError(path)
    samples = []
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        if len({r['sample'] for r in group}) != 1 or {r['mode'] for r in group} != set('0123'):
            raise ValueError(group)
        samples.append([float(r['ms']) for r in sorted(group, key=lambda r: r['mode'])])
    blocks = [[sum(col) for col in zip(*samples[i:i+4])] for i in range(0, len(samples), 4)]
    print(path.name, len(samples), 'inputs, median ms, median block time change, faster blocks')
    for j, name in enumerate(('stock', 'fixed', 'compact', 'wide')):
        delta = [100*(b[j]/b[0]-1) for b in blocks]
        print(f'{name:8} {median(s[j] for s in samples):7.3f} {median(delta):+6.2f}% '
              f'{sum(x < 0 for x in delta)}/{len(delta)}')
