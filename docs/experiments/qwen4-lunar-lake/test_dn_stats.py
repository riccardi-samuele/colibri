"""Regression cases for incomplete and duplicated Q5 replay measurements."""
import unittest
from dn_stats import validate


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for i in range(6):
            for j, k in enumerate((0, 1, 5, 2, 4, 3)):
                mode = (i+k)%6
                self.rows.append(dict(position=j, step=i*395//6, mode=mode, total_ms=3,
                                      q_ms=int(mode==0), z_ms=int(mode==0)))

    def test_schedule(self):
        self.assertEqual(len(validate(self.rows, 6)), 6)
        for rows in (self.rows[:6]*6, self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                validate(rows, 6)
        with self.assertRaises(ValueError):
            validate(self.rows, 12)

    def test_timing(self):
        for value in (0, -1, 'nan', 'inf'):
            with self.assertRaises(ValueError):
                validate([dict(self.rows[0], total_ms=value)] + self.rows[1:], 6)


if __name__ == '__main__':
    unittest.main()
