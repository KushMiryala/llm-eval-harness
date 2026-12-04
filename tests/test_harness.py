import unittest

from evalh.metrics import contains, exact_match, token_f1
from evalh.providers import make_lookup
from evalh.runner import compare, run

DATA = [{"prompt": "a", "reference": "Paris"}, {"prompt": "b", "reference": "the red fox"}]


class MetricTests(unittest.TestCase):
    def test_exact_match_ignores_case_and_punctuation(self):
        self.assertEqual(exact_match("Paris!", "paris"), 1.0)
        self.assertEqual(exact_match("Lyon", "paris"), 0.0)

    def test_contains(self):
        self.assertEqual(contains("It is Paris, France", "paris"), 1.0)

    def test_token_f1_partial(self):
        self.assertAlmostEqual(token_f1("red fox", "the red fox"), 0.8)
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("x", ""), 0.0)


class RunnerTests(unittest.TestCase):
    def test_summary_and_compare(self):
        good = run("good", make_lookup({"a": "Paris", "b": "the red fox"}), DATA)
        bad = run("bad", make_lookup({"a": "Rome", "b": "red fox"}), DATA)
        self.assertEqual(good.summary()["exact_match"], 1.0)
        self.assertEqual(bad.summary()["exact_match"], 0.0)
        table = compare([good, bad])
        self.assertIn("| good |", table)
        self.assertIn("Largest disagreements", table)


if __name__ == "__main__":
    unittest.main()
