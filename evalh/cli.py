import argparse
import json
import sys

from . import gate, judge, providers
from .runner import compare, run


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evalh", description="Evaluate LLM outputs on a JSONL dataset.")
    ap.add_argument("dataset", help="JSONL with prompt and reference fields")
    ap.add_argument("--model", action="append", required=True,
                    help="model name for an OpenAI-compatible API, or 'echo'. Repeat to compare.")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--metrics", default="exact_match,token_f1")
    ap.add_argument("--judge-model", help="grade each answer with this model's rubric judgment (adds an llm_judge metric)")
    ap.add_argument("--json", action="store_true", help="print JSON summaries instead of a table")
    ap.add_argument("--baseline", help="summary JSON from a previous --json run; exit 1 if scores regress")
    ap.add_argument("--max-drop", type=float, default=0.02, help="allowed score drop vs baseline")
    args = ap.parse_args(argv)

    data = load_jsonl(args.dataset)
    reports = []
    for m in args.model:
        prov = providers.echo if m == "echo" else providers.openai_compatible(m, args.base_url)
        extra = {"llm_judge": judge.make_judge(providers.openai_compatible(args.judge_model, args.base_url))} if args.judge_model else None
        reports.append(run(m, prov, data, tuple(args.metrics.split(",")), extra))
    print(json.dumps([r.summary() for r in reports], indent=2) if args.json else compare(reports))
    if args.baseline:
        base = gate.load_summary(args.baseline)
        fails = gate.check(base, reports[0].summary(), tuple(args.metrics.split(",")), args.max_drop)
        for f in fails:
            print("REGRESSION:", f, file=sys.stderr)
        return 1 if fails else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
