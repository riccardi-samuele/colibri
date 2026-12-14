import unittest
from q6_inline import SEQUENCE
from q6_inline_stats import summarize


class InlineTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(decode=10000/79 if m=='0' else 9000/79,
                          tokens_per_second=79/(10 if m=='0' else 9),
                          head=10 if m=='0' else 8,major=0,wait=0,wall=10,
                          ac=[1],mhz=3000,rss_gb=9) for m in SEQUENCE[:97]]

    def test_budget_and_controls(self):
        result = summarize(self.rows)
        self.assertEqual(result['seconds'],928)
        self.assertEqual(result['crossovers']['faster'],16)
        self.assertEqual(result['controls']['faster'],0)
        self.assertAlmostEqual(result['similar']['head_pct'],-20)
        self.assertAlmostEqual(result['pooled']['tps_pct'],100/9)
        for rows in (self.rows[:-1],self.rows[:-12],self.rows+self.rows[-12:]):
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_load_filter(self):
        for r in self.rows:
            r['ac'] = [0]
        result = summarize(self.rows)
        self.assertIsNone(result['similar'])
        self.assertEqual(result['crossovers']['count'],16)
