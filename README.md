# llm-eval-harness

A small, dependency-free harness for comparing LLM outputs on a prompt set. Built for the question product and ML teams ask before shipping a model change: "is the new model actually better on our prompts, and where does it differ?"

## Why
Model swaps are usually judged on a handful of eyeballed examples. This gives a repeatable score, latency percentiles, and a list of the prompts where models disagree most, so a PM can review the cases that matter.

## Usage
```bash
export OPENAI_API_KEY=...
python -m evalh.cli examples/qa.jsonl --model gpt-4o-mini --model gpt-4o
python -m evalh.cli examples/qa.jsonl --model echo --json   # offline smoke test
```
Dataset is JSONL: `{"prompt": "...", "reference": "..."}`.

Metrics: `exact_match`, `contains`, `token_f1`. Output: a Markdown comparison table (accuracy, p50/p95 latency, biggest disagreements).

## CI regression gate
Save a baseline once, then fail builds that score worse:
```bash
python -m evalh.cli data.jsonl --model my-model --json > baseline.json
python -m evalh.cli data.jsonl --model my-model --baseline baseline.json --max-drop 0.02
```
Exit code is 1 and a `REGRESSION:` line is printed to stderr if any metric drops more than `--max-drop`.

## Tests
```bash
python -m unittest discover -s tests
```

## Roadmap
- LLM-as-judge metric with rubric prompts
- Cost tracking per model
