import unittest
from q6_scale import decide, parse, SIZES


class ScaleTest(unittest.TestCase):
    def test_decision_is_independent_of_later_blocks(self):
        result = decide([[10,8]]*4 + [[10,11]]*12)
        self.assertTrue(result['use_t1'])
        self.assertIsNone(result['break_even'])
        self.assertEqual(result['wins'],0)
        self.assertEqual(result['calibration_ms'],216)
        self.assertEqual(decide([[10,8]]*16)['break_even'],108)
        self.assertFalse(decide([[10,9.5]]*16)['use_t1'])
        self.assertFalse(decide([[10,11]]+[[10,8]]*15)['use_t1'])

    def test_validation(self):
        lines = ['threads 4']
        for i in range(16):
            for j in range(4):
                for arm in ('BAAB' if i%2 else 'ABBA'):
                    lines.append(f'{i} {SIZES[(i+j)%4]} {arm} {10 if arm=="A" else 8}')
        text = '\n'.join(lines)
        self.assertEqual(parse(text,4)['full']['wins'],12)
        for bad in (text.replace('threads 4','threads 3'),text.replace(' A ',' B '),
                    text.replace(' 10\n',' nan\n'),text.replace(' 256 ',' 32 '),text+'\n1'):
            with self.assertRaises(ValueError):
                parse(bad,4)
