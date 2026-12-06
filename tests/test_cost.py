import unittest

from evalh.cost import cost_usd, estimate_tokens, price_for
from evalh.providers import make_lookup
from evalh.runner import run

DATA = [{"prompt": "a" * 40, "reference": "ok"}]


class CostTests(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 1)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("a" * 100), 25)

    def test_price_lookup_exact_and_dated_variant(self):
        self.assertEqual(price_for("gpt-4o"), (2.50, 10.00))
        self.assertEqual(price_for("gpt-4o-2024-08-06"), (2.50, 10.00))
        self.assertIsNone(price_for("no-such-model"))

    def test_cost_usd(self):
        self.assertAlmostEqual(cost_usd("gpt-4o-mini", 1_000_000, 500_000), 0.45)
        self.assertIsNone(cost_usd("no-such-model", 10, 10))

    def test_run_records_cost(self):
        report = run("gpt-4o-mini", make_lookup({"a" * 40: "ok"}), DATA)
        r = report.results[0]
        self.assertEqual(r.input_tokens, 10)
        self.assertEqual(r.output_tokens, 1)
        self.assertAlmostEqual(r.cost_usd, (10 * 0.15 + 1 * 0.60) / 1_000_000)
        s = report.summary()
        self.assertEqual(s["total_tokens"], 11)
        self.assertIsNotNone(s["total_cost_usd"])

    def test_run_prefers_reported_usage(self):
        def fake(prompt):
            fake.last_usage = {"input": 100, "output": 50}
            return "ok"
        fake.last_usage = None
        r = run("gpt-4o", fake, DATA).results[0]
        self.assertEqual((r.input_tokens, r.output_tokens), (100, 50))
        self.assertAlmostEqual(r.cost_usd, (100 * 2.5 + 50 * 10.0) / 1_000_000)

    def test_unpriced_model_cost_is_none(self):
        report = run("my-local-model", make_lookup({"a" * 40: "ok"}), DATA)
        self.assertIsNone(report.results[0].cost_usd)
        self.assertIsNone(report.summary()["total_cost_usd"])


if __name__ == "__main__":
    unittest.main()
