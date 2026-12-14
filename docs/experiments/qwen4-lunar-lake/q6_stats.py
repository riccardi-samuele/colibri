"""Validate the rotation, compare equal-input blocks and estimate effective bandwidth."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

NAMES = ('stock','placebo','dynamic8','dynamic32','paired','pairedT1','pairedT0','paired8','scan')
PREFETCH = ('stock','placebo','T1','T1+2','T1/128','pairedT1','T0','T1/256','scan')
ORDER = (0,1,7,2,6,3,5,4)


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    n = len(rows)//9
    if n<8 or n>400 or n%8 or len(rows)!=9*n:
        raise ValueError('Incomplete series')
    result = []
    for i in range(n):
        sample = [0.]*9
        for j,r in enumerate(rows[i*9:i*9+9]):
            mode = (ORDER[j]+i)%8 if j<8 else 8
            ms = float(r['ms'])
            if ((int(r['row']),int(r['position']),int(r['mode']))!=(400*i//n,j,mode)
                    or not math.isfinite(ms) or ms<=0):
                raise ValueError(f'Bad sample at {i}/{j}')
            sample[mode] = ms
        result.append(sample)
    return result


def summarize(path,names):
    data = read(path)
    blocks = [[sum(col) for col in zip(*data[i:i+8])] for i in range(0,len(data),8)]
    print(path.name,'mode median_ms effective_GB/s median_block_pct pooled_pct wins/blocks')
    for i,name in enumerate(names):
        ms = median(row[i] for row in data)
        delta = [100*(r[i]/r[0]-1) for r in blocks]
        pooled = 100*(sum(r[i] for r in blocks)/sum(r[0] for r in blocks)-1)
        comparison = f'{median(delta):+.2f} {pooled:+.2f} {sum(x<0 for x in delta)}/{len(delta)}'
        print(f'{name:10s} {ms:.3f} {417.1776/ms:.2f}',comparison if i not in (0,8) else '')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--prefetch',action='store_true')
    args = parser.parse_args()
    for path in args.paths:
        summarize(path,PREFETCH if args.prefetch else NAMES)
