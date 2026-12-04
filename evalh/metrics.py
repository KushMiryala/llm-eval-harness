"""Scoring functions. Each takes (prediction, reference) and returns a float in [0, 1]."""
import re
from collections import Counter


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if " ".join(_tokens(pred)) == " ".join(_tokens(ref)) else 0.0


def contains(pred: str, ref: str) -> float:
    return 1.0 if ref.strip().lower() in pred.lower() else 0.0


def token_f1(pred: str, ref: str) -> float:
    p, r = Counter(_tokens(pred)), Counter(_tokens(ref))
    if not p or not r:
        return 1.0 if not p and not r else 0.0
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


METRICS = {"exact_match": exact_match, "contains": contains, "token_f1": token_f1}
