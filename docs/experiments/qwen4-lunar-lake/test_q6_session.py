"""Reject incorrect logit hashes and unexpected head dispatches."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from q6_session import analyze, schedule, REFERENCE


class SessionTest(unittest.TestCase):
    def test_analysis(self):
        order = ''.join('0000' if k=='AA' else s for k,s in schedule())
        def lines(seq):
            return ''.join(f'[hq] mode={k} calls=79 seconds=0.7\n' for k in seq)
        rows = [dict(mode=k,decode=10,wall=11,tokens_per_second=7.9,sources=[1],
                     mhz=2300,cores=4,queue=0,temp=70,watts=30,major=0) for k in order]
        with tempfile.TemporaryDirectory() as tmp, patch('q6_session.records',return_value=rows), \
                patch('q6_session.check_env'), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root/'check.jsonl').write_text('{}\n'*5+json.dumps({'logits':REFERENCE}))
            (root/'check.err').write_text(lines('44444'))
            log = root/'run.err'
            log.write_text(lines(order))
            self.assertEqual(len(analyze(root)),32)
            for bad in (lines(order[:-1]),lines(order).replace('79','78',1),
                        lines(order).replace('0.7','10.1',1),lines(order).replace('mode=4','mode=0',1)):
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    analyze(root)
            log.write_text(lines(order))
            (root/'check.jsonl').write_text('{}\n'*5+json.dumps({'logits':'changed'}))
            with self.assertRaises(ValueError):
                analyze(root)
