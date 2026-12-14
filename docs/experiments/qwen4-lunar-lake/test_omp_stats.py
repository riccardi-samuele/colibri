"""Check the GCC trace gates with synthetic records."""
import unittest
from omp_r16_stats import parse
from omp_stats import check_env, trace, phases, PHASES, rate


class TraceTest(unittest.TestCase):
    def test_regions(self):
        block = '[team] 0x1234 4 3160 6320 1.0 0.1 0.2 0.3 0.5\n[steps] 79\n'
        self.assertEqual(trace(block*4)[1][('0x1234',4)][:2],[3160,6320])
        for bad in (block*3,block.replace('79','78')*4,block.replace('0.2','nan')*4,
                    block.replace('0.2','0.9')*4,block.splitlines()[0]+'\n'+block*4):
            with self.assertRaises(ValueError):
                trace(bad)

    def test_banks(self):
        bank = '[qwen38 timers] request decode: 79 forwards\n'+''.join(
            f'[qwen38 timers]   {k}  0.079 s   1.000 ms/forward\n' for k in PHASES)
        self.assertEqual(phases(bank*4)[1]['lm-head'],1)
        with self.assertRaises(ValueError):
            phases(bank.replace('lm-head','other')*4)

    def test_runtime(self):
        log = ''.join(f"[host] {k} = '{v}'\n" for k,v in dict(
            OMP_NUM_THREADS=4,OMP_PROC_BIND='FALSE',OMP_DYNAMIC='FALSE',
            OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT=1).items())
        check_env(log,'default')
        with self.assertRaises(ValueError):
            check_env(log,'0')
        self.assertEqual(rate([{'decode':5},{'decode':15}]),7.9)

    def test_shapes(self):
        block = '[r16] Q5_Kr16 2048 8192 30889 1.0\n[r16-end]\n'
        self.assertEqual(len(parse(block*4)),4)
        for bad in (block*3,block.replace('30889','79')*4,
                    block*3+block.replace('8192','4096'),block.replace('1.0','nan')*4):
            with self.assertRaises(ValueError):
                parse(bad)
