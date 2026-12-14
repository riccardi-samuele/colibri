"""Check the arm schedule and analysis gates without loading a model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dn_control import TASKS, analyze, schedule
from dn_series import ORDER, read_series


class ControlTest(unittest.TestCase):
    def test_control(self):
        plan,pairs = schedule()
        self.assertEqual(len(plan),36)
        for start,task,mode,seq in pairs:
            self.assertEqual((start-1)//9+1,task)
            self.assertEqual(set(seq),{'0','4'})
            for a,b in zip(plan[start],plan[start+1]):
                self.assertEqual(int(a)+int(b),mode)
        rows = [dict(sha='test',completion_tokens=80,task=t) for t in TASKS[1:] for _ in range(9)]
        log = ''.join(f'[step] {i+1} {s} {arm} 0.1 0.01\n'
                      for i,p in enumerate(plan) for s,arm in enumerate(p))
        with contextlib.redirect_stdout(io.StringIO()):
            analyze(rows,log)
        with self.assertRaises(ValueError):
            analyze(rows,log.replace('[step] 1 0 0','[step] 1 0 4',1))

    def test_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i, flag in enumerate(ORDER):
                path=root/f'speed-{i}.jsonl'
                path.write_text(''.join(json.dumps(dict(switch=flag,combined=False,run=j,
                    completion_tokens=80,prompt_tokens=35,tokens_per_second=10 if j else 1,
                    prompt_hash='prompt',text_hash='text'))+'\n' for j in range(4)))
            samples, rates, _ = read_series(root)
            self.assertEqual(samples,{'0':[10]*12,'1':[10]*12})
            self.assertEqual(len(rates),8)
            path.write_text(path.read_text().replace('"text"', '"other"',1))
            with self.assertRaises(ValueError):
                read_series(root)


if __name__ == '__main__':
    unittest.main()
