"""Regression gate: fail a CI run when a candidate scores worse than a saved baseline."""
import json


def check(baseline: dict, candidate: dict, metrics=("token_f1",), max_drop=0.02) -> list[str]:
    """Return a list of failure messages (empty means the gate passes)."""
    failures = []
    for m in metrics:
        if m not in baseline or m not in candidate:
            failures.append(f"metric {m!r} missing from baseline or candidate")
            continue
        drop = baseline[m] - candidate[m]
        if drop > max_drop:
            failures.append(f"{m} dropped {drop:.3f} (baseline {baseline[m]}, candidate {candidate[m]}, allowed {max_drop})")
    return failures


def load_summary(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    return data[0] if isinstance(data, list) else data
