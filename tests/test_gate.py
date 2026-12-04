import unittest

from evalh.gate import check


class GateTests(unittest.TestCase):
    def test_pass_within_tolerance(self):
        self.assertEqual(check({"token_f1": 0.80}, {"token_f1": 0.79}), [])

    def test_fail_on_drop(self):
        out = check({"token_f1": 0.80}, {"token_f1": 0.70})
        self.assertEqual(len(out), 1)
        self.assertIn("dropped", out[0])

    def test_missing_metric_fails(self):
        self.assertEqual(len(check({"token_f1": 0.8}, {})), 1)

    def test_improvement_passes(self):
        self.assertEqual(check({"token_f1": 0.5}, {"token_f1": 0.9}), [])


if __name__ == "__main__":
    unittest.main()
