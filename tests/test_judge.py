import unittest

from evalh.judge import DEFAULT_RUBRIC, make_judge, parse_score
from evalh.providers import make_lookup
from evalh.runner import compare, run

DATA = [{"prompt": "capital of France?", "reference": "Paris"}]


class ParseScoreTests(unittest.TestCase):
    def test_standard_format(self):
        self.assertEqual(parse_score("SCORE: 0.8"), 0.8)
        self.assertEqual(parse_score("score: 1"), 1.0)

    def test_clamps_and_normalizes(self):
        self.assertEqual(parse_score("SCORE: 7"), 0.7)  # 0-10 scale reply
        self.assertEqual(parse_score("SCORE: 0"), 0.0)

    def test_no_score(self):
        self.assertIsNone(parse_score("I cannot decide"))
        self.assertIsNone(parse_score(""))


class JudgeTests(unittest.TestCase):
    def test_make_judge_scores_with_provider(self):
        judge_fn = make_judge(lambda p: "SCORE: 0.9")
        self.assertEqual(judge_fn("Paris", "Paris"), 0.9)

    def test_unparseable_reply_scores_zero(self):
        self.assertEqual(make_judge(lambda p: "no verdict")("a", "b"), 0.0)

    def test_judge_receives_rubric_with_both_answers(self):
        seen = []

        def spy(prompt):
            seen.append(prompt)
            return "SCORE: 1"

        make_judge(spy)("the pred", "the ref")
        self.assertEqual(len(seen), 1)
        self.assertIn("the pred", seen[0])
        self.assertIn("the ref", seen[0])
        self.assertEqual(seen[0], DEFAULT_RUBRIC.format(reference="the ref", prediction="the pred"))

    def test_run_with_extra_metric(self):
        report = run("m", make_lookup({"capital of France?": "Paris"}), DATA,
                     metrics=("exact_match",),
                     extra_metrics={"llm_judge": make_judge(lambda p: "SCORE: 0.75")})
        self.assertEqual(report.results[0].scores["llm_judge"], 0.75)
        self.assertEqual(report.summary()["llm_judge"], 0.75)
        self.assertIn("llm_judge", compare([report]))


if __name__ == "__main__":
    unittest.main()
