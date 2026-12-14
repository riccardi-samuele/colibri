import unittest
from q6_recheck import decompose


class RecheckTest(unittest.TestCase):
    def test_slower_decode_with_faster_head(self):
        result = decompose(dict(stock=dict(tps=10,head=11),trial=dict(tps=8,head=8)))
        self.assertEqual(result['change'],dict(total_ms=25,head_ms=-3,other_ms=28))

    def test_unchanged_remainder(self):
        result = decompose(dict(stock=dict(tps=10,head=30),trial=dict(tps=12.5,head=10)))
        self.assertEqual(result['change']['other_ms'],0)
