"""Time stock Q6 dispatch with and without T1 for at least 900 decode seconds."""
from pathlib import Path
import argparse
from q6_context import run
from q6_repeat import PLANS, order

CYCLES = PLANS * 10
SEQUENCE = '9'+''.join(order(plan)[1:] for plan in CYCLES)


class Budget:
    def __init__(self):
        self.seconds = 0

    def __call__(self,i,stats):
        if i:
            self.seconds += 79/stats['tokens_per_second']
        return i % 12 == 0 and self.seconds >= 900


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('--size',type=int,choices=(0,32),default=0)
    args = parser.parse_args()
    run(args.engine.resolve(),args.model.resolve(),args.size,order=SEQUENCE,stop_after=Budget())
