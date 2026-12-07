import statistics
import time
from dataclasses import dataclass, field

from .cost import cost_usd, estimate_tokens
from .metrics import METRICS


@dataclass
class Result:
    prompt: str
    reference: str
    prediction: str
    scores: dict
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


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
        out["total_tokens"] = sum(r.input_tokens + r.output_tokens for r in self.results)
        costs = [r.cost_usd for r in self.results if r.cost_usd is not None]
        out["total_cost_usd"] = round(sum(costs), 6) if len(costs) == len(self.results) else None
        return out


def run(name, provider, dataset, metrics=("exact_match", "token_f1"), extra_metrics=None) -> Report:
    """dataset: iterable of {"prompt": str, "reference": str}.

    metrics are names from METRICS; extra_metrics maps names to (pred, ref)
    callables, e.g. an LLM-as-judge from evalh.judge.make_judge.
    """
    report = Report(name)
    for row in dataset:
        t0 = time.perf_counter()
        pred = provider(row["prompt"])
        dt = time.perf_counter() - t0
        usage = getattr(provider, "last_usage", None) or {}
        in_tok = usage.get("input") or estimate_tokens(row["prompt"])
        out_tok = usage.get("output") or estimate_tokens(pred)
        fns = {**{m: METRICS[m] for m in metrics}, **(extra_metrics or {})}
        scores = {m: f(pred, row["reference"]) for m, f in fns.items()}
        report.results.append(Result(
            row["prompt"], row["reference"], pred, scores, dt,
            in_tok, out_tok, cost_usd(name, in_tok, out_tok),
        ))
    return report


def compare(reports: list) -> str:
    """Markdown table comparing summaries, plus the prompts where models disagree most."""
    sums = [r.summary() for r in reports]
    cols = [k for k in sums[0] if k not in ("name",)]
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for s in sums:
        cells = ["" if s.get(c) is None else str(s.get(c, "")) for c in cols]
        lines.append(f"| {s['name']} | " + " | ".join(cells) + " |")
    if len(reports) > 1 and "token_f1" in reports[0].results[0].scores:
        spread = []
        for i, base in enumerate(reports[0].results):
            vals = [r.results[i].scores["token_f1"] for r in reports]
            spread.append((max(vals) - min(vals), base.prompt))
        spread.sort(reverse=True)
        lines += ["", "Largest disagreements (token_f1 spread):"]
        lines += [f"- {d:.2f}: {p[:80]}" for d, p in spread[:5] if d > 0]
    return "\n".join(lines)
