import unittest
from q6_host import summarize


class HostTest(unittest.TestCase):
    def setUp(self):
        self.lines = [f'{i} {k} {10 if k=="A" else 8}' for i in range(24)
                      for k in ('BAAB' if i%2 else 'ABBA')]

    def test_summary(self):
        result = summarize('\n'.join(self.lines))
        self.assertAlmostEqual(result['median_change_pct'],-20)
        self.assertEqual(result['wins'],24)

    def test_invalid_runs(self):
        for first in ('0 B 10','0 A nan','0 A 0','1 A 10'):
            with self.assertRaises(ValueError):
                summarize('\n'.join([first]+self.lines[1:]))
        with self.assertRaises(ValueError):
            summarize('\n'.join(self.lines[:-1]))
