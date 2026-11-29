# SysOneBench — Phase 0 of OS1

Run Jev, LLM baselines and (later) OS1 on the **same typed questions**, then compare
accuracy, calibration, selective risk, determinism and latency in one table.

## What's here

| Piece | File | What it does |
| --- | --- | --- |
| Schema | `sysonebench/schema.py` | `Item` = state + typed question (`choice` / `score` / `noul`) + label; `Prediction` = probs + latency |
| Datasets | `sysonebench/datasets.py` | 6 public sets recast as typed questions (below) |
| Backends | `sysonebench/backends.py` | `uniform`, `openai` (any OpenAI-compatible server with logprobs), `hf` (local model, exact for any number of options), `jev` |
| Runner | `sysonebench/runner.py` | repeats, resume, per-call latency, errors recorded instead of crashing |
| Metrics | `sysonebench/metrics.py` | accuracy, macro-F1, ECE, Brier, NLL, RPS, AURC, flip rate, p50/p95 |
| Report | `sysonebench/report.py` | markdown + JSON comparison table |

| Dataset | Type | Outcomes | Tests |
| --- | --- | --- | --- |
| boolq | noul | 2 | reading comprehension |
| mnli | choice | 3 | JSON state (premise + hypothesis) |
| ag_news | choice | 4 | easy topic routing |
| banking77 | choice | 77 | high cardinality |
| clinc150 | choice | 151 (incl. out-of-scope) | cardinality + abstention |
| yelp | score | 5 ordered levels | ordinal scoring |

## Setup (Windows PowerShell, Python 3.11 or 3.12)

```bat
cd sysonebench
py -3.12 -m venv .venv
:: cmd:        .venv\Scripts\activate.bat
:: PowerShell: .\.venv\Scripts\Activate.ps1
.venv\Scripts\activate.bat
where python                         :: first line must end in \.venv\Scripts\python.exe
python -m pip install -e ".[data,hf,dev]"
python -m pytest -q                  :: 17 tests, all offline
```

Install all extras in one command so pip picks versions of `datasets`, `transformers` and `huggingface-hub` that work together.

## Step-by-step Phase 0

**1. Build the datasets** (downloads from the Hugging Face Hub, 500 items each):

```powershell
sysonebench build --datasets all --n 500 --out data
```

If a dataset ID has moved, edit its `Spec` in `datasets.py`. Converters are tested offline, so only the ID should need changing.

**2. Run baselines** (3 repeats each; keep `--concurrency 1` while you measure latency):

```powershell
# Local open model, exact probabilities for every dataset (needs a GPU for speed)
pip install -e ".[hf]"
sysonebench run --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --limit 200 --out results/hf-qwen1.5b.jsonl

# Any OpenAI-compatible server with logprobs (OpenAI, vLLM, LM Studio). Max 26 options,
# so skip banking77/clinc150 here.
$env:OPENAI_API_KEY = "..."
sysonebench run --backend openai --model gpt-4o-mini --datasets boolq,mnli,ag_news,yelp --limit 200 --out results/gpt4omini.jsonl

# Jev, once you have early access
$env:TYPESAFE_API_KEY = "..."
sysonebench run --backend jev --model jev-1.14.0 --limit 200 --out results/jev-1.14.0.jsonl
```

Runs resume: re-run the same command after a crash and only the missing or failed items are retried.

**3. Report:**

```powershell
sysonebench report "results/*.jsonl" --out results/report.md
```

**Gate to leave Phase 0:** every baseline's accuracy and ECE stay within ±0.01 across its 3 repeats, and the report reproduces from the raw files.

## Reading the numbers

- **ECE alone can mislead.** A uniform guesser on 5 levels has ECE ≈ 0, because it says 20% and is right 20% of the time. Always read ECE together with **AURC** (does confidence rank right answers above wrong ones?) and **Brier**.
- **`approx`** counts predictions where the backend saw only part of the distribution (e.g. `openai` with more than 20 options, or a Jev answer missing some option probabilities). Exclude these from calibration claims.
- **Jev parsing is defensive.** The docs don't publish the full response schema, so check a few raw responses before a large run.
- **Latency** is wall-clock per call from your machine. Record your hardware and region alongside the results.

## Next (still Phase 0)

- Add your MCP guardrail data as a custom set: write `Item` JSONL and pass the path to `--datasets`.
- Time Jev with 1, 10 and 50 questions on the same state to test whether it shares state encoding.
