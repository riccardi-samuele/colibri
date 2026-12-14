"""Reproduce equal-size CPU mask profile reuse in a temporary directory."""
import os
from pathlib import Path
import sys
import tempfile


def probe(model,engine):
    from autotune import SCHEMA_VERSION, load_profile, machine_fingerprint, save_profile
    from resource_plan import build_plan
    initial = os.sched_getaffinity(0)
    masks = [(0,1,2,3),(4,5,6,7),(0,1,4,5),(0,1,2,3)]
    if not set(range(8)).issubset(initial):
        raise RuntimeError('This probe requires CPUs 0 through 7')
    hits = []
    try:
        with tempfile.TemporaryDirectory() as root:
            for i,mask in enumerate(masks):
                os.sched_setaffinity(0,mask)
                if os.sched_getaffinity(0)!=set(mask):
                    raise RuntimeError('Unexpected effective mask')
                plan = build_plan(model,gpus=[],gpu_indices=[],context=4096)
                key = machine_fingerprint(plan,model,engine)
                if i==0:
                    save_profile(dict(schema_version=SCHEMA_VERSION,fingerprint=key,
                                      accepted=True,winner=dict(env={'OMP_NUM_THREADS':'4'})),root)
                hits.append(load_profile(plan,model,engine,root) is not None)
    finally:
        os.sched_setaffinity(0,initial)
    return hits


if __name__ == '__main__':
    source,model,engine = sys.argv[1:]
    sys.path.insert(0,str(Path(source).resolve()))
    print(probe(model,engine))
