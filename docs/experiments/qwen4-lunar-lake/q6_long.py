"""Run four balanced Q6 crossover blocks and a stock control at one depth."""
import argparse
from pathlib import Path
from q6_context import run
from q6_repeat import order

PLAN = ('0220','2002','AAAA','2002','0220')
ORDER = order(PLAN)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('size',type=int,choices=(4,8,32))
    args = parser.parse_args()
    run(args.engine.resolve(),args.model.resolve(),args.size,order=ORDER)
