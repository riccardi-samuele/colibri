"""Synthetic checks for the three-way head crossover."""
import itertools
import unittest
from unittest.mock import patch
from q6_context_stats import ORDER, TRIPLES, parse, summarize


class ContextTest(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(sorted(TRIPLES),[''.join(p) for p in itertools.permutations('025')])
        self.assertEqual(ORDER[0],'9')

    @patch('q6_context_stats.check_env')
    def test_validation(self,_):
        rows = [dict(i=i,mode=m,size=4,prompt_tokens=4099,completion_tokens=80,sha='a',
                     start=i*10,end=i*10+9,tokens_per_second=10 if m!='5' else 12,
                     wait=1,major=0,rss_gb=11) for i,m in enumerate(ORDER)]
        log = ''.join(f'[hq] mode={m} calls=79 seconds={0.4 if m=="5" else 0.8}\n'
                      f'{{"at":{i*10+1},"ac":1,"mhz":2300}}\n' for i,m in enumerate(ORDER))
        r = summarize(parse(rows,log,4))
        self.assertEqual(r['contrasts']['25']['head_wins'],6)
        self.assertAlmostEqual(r['contrasts']['05']['tps_pct'],20)
        self.assertAlmostEqual(r['contrasts']['05']['head_pct'],-50)
        for bad in (log.replace('calls=79','calls=78',1),log.replace('mode=9','mode=2',1),
                    log.replace('seconds=0.8','seconds=99',1)):
            with self.assertRaises(ValueError):
                parse(rows,bad,4)
        for key,value in [('sha','b'),('tokens_per_second',float('nan')),('size',8)]:
            with self.assertRaises(ValueError):
                parse(rows[:-1]+[dict(rows[-1],**{key:value})],log,4)
