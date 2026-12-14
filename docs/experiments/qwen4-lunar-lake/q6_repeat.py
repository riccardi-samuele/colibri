"""Repeat the short Q6 crossover with fresh engines and stock placebo blocks."""
from pathlib import Path
import sys
from q6_context import run

# Rotate the placebo across positions. Each session tests both orders.
PLANS = (('0220','2002','AAAA'), ('2002','AAAA','0220'), ('AAAA','0220','2002'))


def order(plan):
    return '9'+''.join(plan).replace('A','0')


if __name__ == '__main__':
    engine, model, index = sys.argv[1:]
    run(Path(engine).resolve(), Path(model).resolve(), 0, order=order(PLANS[int(index)]))
