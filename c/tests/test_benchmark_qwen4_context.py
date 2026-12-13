"""Model-free checks for the Qwen4 context probe."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_qwen4_context as probe


class ContextTest(unittest.TestCase):
    def test_positions(self):
        prompt, codes = probe.make_prompt(8192, 42)
        self.assertEqual((prompt, codes), probe.make_prompt(8192, 42))
        self.assertNotEqual(codes, probe.make_prompt(8192, 43)[1])
        for code, fraction in zip(codes, (0, 0.5, 1)):
            self.assertAlmostEqual(prompt.index(code) / len(prompt), fraction, delta=0.02)

    def test_retrieval(self):
        codes = ["123456", "654321", "333333"]
        self.assertTrue(probe.ordered_codes(", ".join(codes), codes))
        self.assertFalse(probe.ordered_codes(" ".join(reversed(codes)), codes))
        self.assertFalse(probe.ordered_codes(codes[0], codes))

    def test_uses_reported_depth_and_decode_speed(self):
        class FakeEngine:
            context_limit = 512

            def generate(self, prompt, tokens, temperature, top_p, receive):
                receive(" ".join(probe.make_prompt(100, 1)[1]))
                return dict(prompt_tokens=257, tokens_per_second=5.1)

        row = probe.measure(FakeEngine(), 100, 1, 64)
        self.assertEqual(row["tokens_per_second"], 5.1)
        self.assertFalse(row["room_for_256"])
        self.assertTrue(row["retrieved"])


if __name__ == "__main__":
    unittest.main()
