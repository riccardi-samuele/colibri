"""Regression tests for the one-process placebo and production crossover."""
import json
from pathlib import Path
import tempfile
import unittest
from dn_session import schedule
from dn_session_stats import compare, records, TEXT


class SessionTest(unittest.TestCase):
    def test_schedule(self):
        plan = schedule()
        self.assertEqual(plan[0],('warm','04'))
        self.assertEqual(len(plan),13)
        for start in range(1,13,3):
            block = plan[start:start+3]
            self.assertEqual(sorted(s for k,s in block if k=='AB'),['0440','4004'])
            self.assertEqual(sum(k=='AA' for k,s in block),1)

    def test_rate(self):
        rows = [dict(decode=t,wall=t+1,pair=t/2) for t in (8,5,7,10)]
        result = compare(rows,'0440')
        self.assertAlmostEqual(result['tps'],50)
        self.assertAlmostEqual(result['pair_time'],-100/3)
        self.assertAlmostEqual(result['wall_rate'],100*(20/14-1))
        with self.assertRaises(ValueError):
            compare(rows,'0004')

    def test_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(i=0,mode='0',completion_tokens=80,sha=TEXT,prompt_tokens=35,
                       tokens_per_second=10,start=0,end=2,cpu=6,wait=1)
            sample = dict(at=1,ac=0,temp=70,watts=30,mhz=3200,load=4)
            log = json.dumps(sample)+'\n[dn] mode=0 calls=1106 seconds=0.5\n'
            (root/'run.jsonl').write_text(json.dumps(row))
            (root/'run.err').write_text(log)
            self.assertEqual(records(root,'run','0',True)[0]['cores'],3)
            for bad in (log.replace('1106','1105'),log.replace('mode=0','mode=4'),
                        log.splitlines()[1],log+log):
                (root/'run.err').write_text(bad)
                with self.assertRaises(ValueError):
                    records(root,'run','0',True)
            (root/'run.err').write_text(json.dumps(sample))
            self.assertEqual(records(root,'run','0',False)[0]['queue'],0.5)
            for key,value in [('sha','bad'),('tokens_per_second',float('nan')),('i',1)]:
                (root/'run.jsonl').write_text(json.dumps(dict(row,**{key:value})))
                with self.assertRaises(ValueError):
                    records(root,'run','0',False)
