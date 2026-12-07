"""LLM-as-judge metric: score a prediction against a reference with a rubric.

The judge is any provider callable (str -> str), so grading can use a
different, usually stronger, model than the one being evaluated.
"""
import re

DEFAULT_RUBRIC = """You are grading an answer against a reference answer.

Reference answer:
{reference}

Candidate answer:
{prediction}

Score the candidate from 0.0 to 1.0 on factual agreement with the reference.
1.0 means fully correct and complete; 0.5 means partially correct; 0.0 means
wrong or missing the point. Ignore wording differences when the meaning
matches. Reply with one line in exactly this format:

SCORE: <number>"""


def parse_score(text: str) -> float | None:
    """Extract a 0-1 score from a judge reply; None if no score is present."""
    m = re.search(r"SCORE:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    if not m:
        return None
    value = float(m.group(1))
    if 1.0 < value <= 10.0:  # some judges answer on a 0-10 scale anyway
        value /= 10.0
    return min(1.0, max(0.0, value))


def make_judge(judge_provider, rubric: str = DEFAULT_RUBRIC):
    """Return a (prediction, reference) -> float metric backed by a judge model.

    An unparseable judge reply scores 0.0 rather than crashing the run; the
    disagreement list in the report surfaces those rows for review.
    """
    def judge(pred: str, ref: str) -> float:
        reply = judge_provider(rubric.format(reference=ref, prediction=pred))
        score = parse_score(reply)
        return score if score is not None else 0.0
    return judge
