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

Metrics: `exact_match`, `contains`, `token_f1`. Output: a Markdown comparison table (accuracy, p50/p95 latency, token totals, cost, biggest disagreements).

## Cost tracking
Every run reports `total_tokens` and `total_cost_usd` per model, so a comparison answers "better, and at what price?" APIs that report usage (OpenAI-compatible endpoints) get exact token counts; others get a 4-chars-per-token estimate. Prices live in `evalh/cost.py` (USD per 1M tokens) and cover dated variants like `gpt-4o-2024-08-06`; an unpriced model reports tokens with cost left blank.

## LLM-as-judge
String metrics miss paraphrases, so a judge model can grade each answer against the reference with a rubric:
```bash
python -m evalh.cli data.jsonl --model my-model --judge-model gpt-4o
```
This adds an `llm_judge` column (0-1 mean score). The judge prompt and scoring live in `evalh/judge.py`; unparseable judge replies score 0 and show up in the disagreement list for review.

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
- Bootstrap confidence intervals on score deltas
- Parallel requests for large datasets
