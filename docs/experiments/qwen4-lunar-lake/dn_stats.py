"""Report paired time changes on complete six-step rotations only."""
import csv
from pathlib import Path
from statistics import median

import argparse
import math


def validate(rows, n):
    if not 6 <= n <= 395 or len(rows) != n*6:
        raise ValueError(f'Expected {n} complete steps, got {len(rows)} rows')
    samples = []
    for i in range(n):
        times = [0.]*6
        for pos, offset in enumerate((0,1,5,2,4,3)):
            row = rows[6*i+pos]
            mode = (i+offset)%6
            if (int(row['step']), int(row['position']), int(row['mode'])) != (395*i//n, pos, mode):
                raise ValueError(f'Invalid rotation at sample {i}, position {pos}')
            total, q, z = (float(row[k]) for k in ('total_ms','q_ms','z_ms'))
            if not math.isfinite(total) or total <= 0 or not (0 < q <= total and 0 < z <= total
                                                              if mode == 0 else q == z == 0):
                raise ValueError(f'Invalid time at sample {i}, position {pos}')
            times[mode] = total
        samples.append(times)
    return samples


def report(path, n, names):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    samples = validate(rows, n)
    blocks = [[sum(col) for col in zip(*samples[i:i+6])] for i in range(0,len(samples)-5,6)]
    print(path.name, len(samples), 'steps', len(blocks), 'blocks')
    for key in ('q_ms', 'z_ms'):
        print(key, round(median(float(r[key]) for r in rows if r['mode']=='0'), 3))
    for j, name in enumerate(names):
        delta = [100*(b[j]/b[0]-1) for b in blocks]
        print(f'{name:8} {median(s[j] for s in samples):7.3f} {median(delta):+6.2f}% '
              f'{sum(x < 0 for x in delta)}/{len(delta)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tune', action='store_true')
    parser.add_argument('--steps', type=int, help='Override the expected sample count')
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    names = (('stock','stock_pf','pair_pf','two_ahead','T1','half') if args.tune
             else ('stock','fuse','fixed','pair','prefetch','wide'))
    for path in args.paths:
        report(path, args.steps if args.steps is not None else (120 if args.tune else 395), names)
