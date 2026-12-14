"""Reject partial, reordered or invalid head measurements."""
from pathlib import Path
import tempfile
import unittest
from q6_stats import ORDER, read


class ReplayTest(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.csv'
            lines = ['row,position,mode,ms']
            for i in range(8):
                for j,k in enumerate(ORDER+(8,)):
                    mode = (k+i)%8 if j<8 else 8
                    lines.append(f'{50*i},{j},{mode},{mode+1}')
            path.write_text('\n'.join(lines))
            self.assertEqual(read(path),[list(range(1,10))]*8)
            for bad in (lines[:-1],lines+[lines[-1]],lines[:1]+lines[2:]+lines[1:2],
                        lines[:-1]+['350,8,8,nan'],lines[:-1]+['350,8,8,0']):
                path.write_text('\n'.join(bad))
                with self.assertRaises(ValueError):
                    read(path)
