"""Report matched whole-expert scheduling results without discarding slow blocks."""
from pathlib import Path
import re
from statistics import median, mean
import sys
from dn_session import schedule
from dn_session_stats import compare, records
from omp_stats import phases, check_env, summary


def analyze(root):
    plan = schedule()
    order = ''.join('0000' if kind=='AA' else seq for kind,seq in plan)
    rows = records(root,'run',order,False)
    log = (root/'run.err').read_text()
    check_env(log,'default')
    if re.findall(r'^\[owner\] mode=(\d+) waves=(\d+)$',log,re.M)!=[(x,'3160') for x in order]:
        raise ValueError('Unexpected schedule or wave count')
    banks = phases(log,len(order))
    for row,bank in zip(rows,banks):
        row['pair'] = bank['routed-expert']
    for label in ('AA','AB'):
        changes = []
        combined = []
        by_source = {}
        for i,(kind,seq) in enumerate(plan[1:]):
            if kind!=label:
                continue
            block = rows[2+i*4:6+i*4]
            changes.append(compare(block,seq))
            combined.extend(block)
            states = {x for r in block for x in r['sources']}
            if len(states)==1:
                by_source.setdefault(states.pop(),[]).append(block)
        for key in ('tps','wall_rate','pair_time'):
            vals = [r[key] for r in changes]
            print(label,'routed_ms_change_pct' if key=='pair_time' else key,
                  round(median(vals),3),[round(x,3) for x in vals])
        if label=='AB':
            for mode in '04':
                arm = [r for r in combined if r['mode']==mode]
                print(mode,summary(arm),'mean routed ms',mean(r['pair'] for r in arm))
            result = compare(combined,''.join(r['mode'] for r in combined))
            result['routed_ms_change_pct'] = result.pop('pair_time')
            print('pooled',result)
            for ac,blocks in by_source.items():
                group = [r for block in blocks for r in block]
                rates = [compare(block,''.join(r['mode'] for r in block))['tps'] for block in blocks]
                delta = compare(group,''.join(r['mode'] for r in group))
                print('AC',ac,'complete blocks',len(blocks),'median TPS change',median(rates),
                      'pooled TPS change',delta['tps'],'routed time change',delta['pair_time'])
    return rows


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
