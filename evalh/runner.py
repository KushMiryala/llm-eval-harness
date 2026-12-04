import statistics
import time
from dataclasses import dataclass, field

from .metrics import METRICS


@dataclass
class Result:
    prompt: str
    reference: str
    prediction: str
    scores: dict
    latency_s: float


@dataclass
class Report:
    name: str
    results: list = field(default_factory=list)

    def summary(self) -> dict:
        out = {"name": self.name, "n": len(self.results)}
        if not self.results:
            return out
        for m in self.results[0].scores:
            out[m] = round(statistics.mean(r.scores[m] for r in self.results), 4)
        lat = sorted(r.latency_s for r in self.results)
        out["latency_p50_s"] = round(statistics.median(lat), 4)
        out["latency_p95_s"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 4)
        return out


def run(name, provider, dataset, metrics=("exact_match", "token_f1")) -> Report:
    """dataset: iterable of {"prompt": str, "reference": str}."""
    report = Report(name)
    for row in dataset:
        t0 = time.perf_counter()
        pred = provider(row["prompt"])
        dt = time.perf_counter() - t0
        scores = {m: METRICS[m](pred, row["reference"]) for m in metrics}
        report.results.append(Result(row["prompt"], row["reference"], pred, scores, dt))
    return report


def compare(reports: list) -> str:
    """Markdown table comparing summaries, plus the prompts where models disagree most."""
    sums = [r.summary() for r in reports]
    cols = [k for k in sums[0] if k not in ("name",)]
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for s in sums:
        lines.append(f"| {s['name']} | " + " | ".join(str(s.get(c, "")) for c in cols) + " |")
    if len(reports) > 1 and "token_f1" in reports[0].results[0].scores:
        spread = []
        for i, base in enumerate(reports[0].results):
            vals = [r.results[i].scores["token_f1"] for r in reports]
            spread.append((max(vals) - min(vals), base.prompt))
        spread.sort(reverse=True)
        lines += ["", "Largest disagreements (token_f1 spread):"]
        lines += [f"- {d:.2f}: {p[:80]}" for d, p in spread[:5] if d > 0]
    return "\n".join(lines)
