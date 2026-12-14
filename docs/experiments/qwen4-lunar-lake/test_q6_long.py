import unittest
from q6_long import ORDER, PLAN
from q6_long_stats import summarize


class LongTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(ORDER[0],'9')
        self.assertEqual(len(ORDER),21)
        self.assertEqual(ORDER.count('2'),8)
        self.assertEqual(sorted(PLAN),['0220','0220','2002','2002','AAAA'])

    def test_controls_excluded(self):
        rows = [dict(sha='a',prompt_tokens=4099,head=8 if m=='2' else 10,
                     decode=200 if 9<=i<=12 else 100,tokens_per_second=10,
                     mhz=2500,wait=0,wall=8,ac=[1],major=0,rss_gb=11)
                for i,m in enumerate(ORDER)]
        result = summarize(rows,dict(sha='a',prompt=4099))
        self.assertEqual(result['pooled']['tps_pct'],0)
        self.assertAlmostEqual(result['pooled']['head_pct'],-20)
        for ref in (dict(sha='a',prompt=4098),dict(sha='b',prompt=4099)):
            with self.assertRaises(ValueError):
                summarize(rows,ref)
