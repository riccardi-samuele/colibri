"""Rank full R16 group loops by inclusive elapsed time in native decode."""
import math
from pathlib import Path
import sys
from omp_stats import check_env, records, summary


def parse(log):
    result,block = [],{}
    for line in log.splitlines():
        if line.startswith('[r16] '):
            _,name,cols,rows,n,elapsed = line.split()
            key = (name,int(cols),int(rows))
            n,elapsed = int(n),float(elapsed)
            if (key in block or int(cols)<=0 or int(rows)<=0 or int(rows)%16 or n<=0
                    or n%79 or not math.isfinite(elapsed) or elapsed<=0):
                raise ValueError(line)
            block[key] = (n,elapsed)
        elif line=='[r16-end]':
            counts = {k:v[0] for k,v in block.items()}
            if sum(counts.values())!=391*79 or (result and counts!=reference):
                raise ValueError('Inconsistent R16 shape counts')
            reference = counts
            result.append(block)
            block = {}
    if block or len(result)!=4:
        raise ValueError('Incomplete R16 trace')
    return result


def analyze(root):
    log = (root/'run.err').read_text()
    check_env(log,'200000')
    rows = records(root,'run','0000',False)
    blocks = parse(log)
    for row,block in zip(rows,blocks):
        if sum(v[1] for v in block.values())>row['decode']:
            raise ValueError('Invalid R16 total')
    print(summary(rows[1:]))
    times = {k:sum(b[k][1] for b in blocks[1:])*1000/(3*79) for k in blocks[0]}
    total = sum(times.values())
    print('R16 ms/token',round(total,4))
    for k,t in sorted(times.items(),key=lambda x:-x[1]):
        print(*k,blocks[0][k][0]//79,round(t,4),round(100*t/total,2))


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
