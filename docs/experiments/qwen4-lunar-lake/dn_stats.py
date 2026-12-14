"""Report paired time changes on complete six-step rotations only."""
import csv
from pathlib import Path
from statistics import median
import sys

for path in map(Path, sys.argv[1:]):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 36 or len(rows) % 6:
        raise ValueError(path)
    samples = []
    for i in range(0, len(rows), 6):
        group = rows[i:i+6]
        if len({r['step'] for r in group}) != 1 or {r['mode'] for r in group} != set('012345'):
            raise ValueError(group)
        samples.append([float(r['total_ms']) for r in sorted(group, key=lambda r: r['mode'])])
    blocks = [[sum(col) for col in zip(*samples[i:i+6])] for i in range(0,len(samples)-5,6)]
    print(path.name, len(samples), 'steps', len(blocks), 'blocks')
    for key in ('q_ms', 'z_ms'):
        print(key, round(median(float(r[key]) for r in rows if r['mode']=='0'), 3))
    for j, name in enumerate(('stock','fuse','fixed','pair','prefetch','wide')):
        delta = [100*(b[j]/b[0]-1) for b in blocks]
        print(f'{name:8} {median(s[j] for s in samples):7.3f} {median(delta):+6.2f}% '
              f'{sum(x < 0 for x in delta)}/{len(delta)}')
