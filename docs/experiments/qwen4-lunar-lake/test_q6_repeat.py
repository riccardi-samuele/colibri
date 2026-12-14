import unittest
from q6_repeat import PLANS, order
from q6_repeat_stats import compare, split


class RepeatTest(unittest.TestCase):
    def test_schedule(self):
        for plan in PLANS:
            self.assertEqual(sorted(plan), ['0220','2002','AAAA'])
            self.assertEqual(order(plan).count('2'),4)
            self.assertTrue(order(plan).startswith('9'))
        self.assertEqual(split(list(range(4)),'AAAA'), ([0,3],[1,2]))
        self.assertEqual(split(list(range(4)),'2002'), ([1,2],[0,3]))
        with self.assertRaises(ValueError):
            split([0,1],'0220')

    def test_matching(self):
        a = dict(decode=100,tokens_per_second=10,head=10,mhz=3000,
                 wait=0,wall=8,ac=[1],major=0)
        b = dict(a,decode=80,tokens_per_second=12.5,head=8)
        result = compare([a],[b])
        self.assertTrue(result['matched'])
        self.assertAlmostEqual(result['head_pct'],-20)
        self.assertAlmostEqual(result['tps_pct'],25)
        for change in (dict(mhz=2700),dict(wait=1),dict(ac=[0]),dict(major=1)):
            self.assertFalse(compare([a],[dict(b,**change)])['matched'])
