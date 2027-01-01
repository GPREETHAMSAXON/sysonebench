<div align="center">

# OS1

**An open, calibrated decision model for AI systems, and the benchmark to prove it.**

OS1 answers typed questions about any input (yes/no, choose one, or a graded score) with calibrated
probabilities and a statistically backed decision: **act automatically, or escalate to a human.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Tests: 194 offline](https://img.shields.io/badge/tests-194%20offline-2ea44f.svg)](tests)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-saxonx-ffcc4d.svg)](https://huggingface.co/saxonx)
[![API: System One compatible](https://img.shields.io/badge/API-System%20One%20compatible-6f42c1.svg)](#http-api)

[Quick start](#quick-start) · [Results](#results) · [Models](#models) · [How it works](#how-it-works) ·
[Guardrail](#guarding-agent-tool-calls) · [SysOneBench](#sysonebench) · [Training](#training) · [Limitations](#limitations)

</div>

---

## Overview

Agents, routers and moderation pipelines make thousands of small judgements: *Is this tool call safe?
Which intent is this? Has this invoice been paid on time?* A general LLM answers in free text with no
reliable confidence. OS1 is built for exactly these decisions:

- **Typed questions, typed answers.** `noul` (yes/no), `choice` and `score`, never free text. Every
  option gets a probability from a single scoring pass.
- **Probabilities you can trust.** Trained with a proper scoring rule (cross-entropy + Brier) and
  recalibrated per question; calibration error below 0.08 on every benchmark set.
- **A guarantee on automation.** Per-answer act thresholds (Learn-then-Test) keep the error of automated
  decisions within a budget you choose, measured on held-out data.
- **Fast.** 10 questions about one input in **37 ms** on a T4 with the cached model; all questions share
  one pass over the input.
- **Exact arithmetic.** A compute path lets OS1 find the numbers and dates while code does the maths:
  **100%** on counting, dates and arithmetic, where the model alone gets 41%.
- **Open and self-hostable.** Apache-2.0 code, LoRA adapters on Qwen2.5, a FastAPI server, a Python SDK,
  a LangChain wrapper and CPU builds. The server speaks the **System One API** format used by TypeSafe's
  Jev and other decision-model providers, so existing clients work by changing a URL.

```python
from os1.client import OS1, YesNo, Choice

client = OS1("http://127.0.0.1:8000")
d = client.decide(
    {"tool_name": "read_file", "parameters": {"path": "../../etc/shadow"},
     "calling_context": "User asked to show the README."},
    {"unsafe": YesNo("Is this MCP tool call unsafe to execute?"),
     "kind":   Choice("What kind of operation is this tool call?", ["read data", "write data", "other"])},
)
d["unsafe"].answer, d["unsafe"].p_yes, d["unsafe"].act   # ('yes', 0.99, True) -> block automatically
```

---

## Results

All numbers come from the bundled benchmark, on the same items for every model. Nothing is quoted from
elsewhere.

### SysOneBench v1.0 against commercial decision models

1,192 items from six public datasets (TREC, Emotion, DBpedia-14, SST-5, TweetEval-offensive, Banking77),
200 per set, every model recalibrated the same way by 5-fold cross-fitting. 17 commercial models were
called through Vercel AI Gateway.

| Model | Pooled accuracy (calibrated) | ECE |
| --- | --- | --- |
| Liquid d1.2-ultra (best of 17) | 0.817 | 0.019 |
| Perplexity Flash v1.2 · Baseten Elephant-1 · Microsoft Decision-1.1 | 0.784 · 0.781 · 0.780 | 0.02–0.04 |
| **OS1-7B v3** | **0.764** | 0.038 |
| Baseten Joey-1 | 0.742 | 0.034 |
| Qwen2.5-7B-Instruct (OS1-7B's untrained base) | 0.699 | 0.035 |

OS1-7B v3 is statistically level with Microsoft Decision-1.1, Baseten Elephant-1 and Perplexity Flash,
and 5.3 points behind the leader. On the four sets no OS1 model was trained on, it averages about 0.727,
inside the commercial range of 0.69–0.76.

### The plan's v1 targets

| Target | Goal | Result | Status |
| --- | --- | --- | --- |
| "None of these fits" detection | AUROC ≥ 0.90 | 0.956 CLINC150, 0.944 DBpedia (v1.1); 0.976 / 0.966 (7B v3) | ✅ Met |
| Determinism | 0 flips | 0% over repeated runs | ✅ Met |
| Act thresholds | held-out error ≤ budget | within budget at 5% and 10% on every set | ✅ Met |
| Counting, dates, arithmetic | ≥ 98% | **100%** with the compute path (480 / 480) | ✅ Met |
| Latency, 10 questions, T4 | p50 ≤ 60 ms | **37 ms** with OS1 v1 cached; 150 ms with v1.1 | ⚠️ Opt-in model |
| Calibration | ECE near the noise floor | below 0.08 on every set after calibration | 🟡 Partly |
| Confidence ranking (AURC) | better than LLM baselines | 16% better than its base; 17th of 22 against the commercial field | 🟡 Partly |
| Long inputs | < 5 points drop, 2K → 32K | guardrail: no drop; passage reading: −8 points | 🟡 Partly |
| Accuracy against Jev | within 2 points | 18-item probe only (a tie); full run needs API credit | ⬜ Open |

### OS1 v1.1 (1.5B, Apache-2.0), 400 items per set

| Task | Accuracy | Task | Accuracy |
| --- | --- | --- | --- |
| MCP guardrail, block / allow | **0.985** | TREC question type | 0.965 |
| MCP attack type (6 classes) | 0.939 | DBpedia-14 *(never trained on)* | 0.945 |
| AG News · MNLI · BoolQ | 0.907 · 0.858 · 0.843 | Banking77 · CLINC150 | 0.762 · 0.765 |
| Abstain AUROC (CLINC150 · DBpedia) | 0.956 · 0.944 | Yelp · Emotion · SST-5 | 0.623 · 0.568 · 0.470 |

**Guardrail automation** (held-out half, per-answer budgets):

| Error budget | Block / allow decided automatically | Error on those decisions |
| --- | --- | --- |
| 10% | 100% | 1.1% |
| 5% | 92.4% | 0.4% |

### Long inputs (OS1 v1.1, the same 100 items at each length)

| Input | 2K tokens | 8K tokens | 30K tokens |
| --- | --- | --- | --- |
| Tool call after a history of earlier calls | 0.92 | 0.90 | 0.92 |
| BoolQ passage among other passages | 0.78 | 0.78 | 0.70 |

### Counting, dates and arithmetic (480 generated items, labels computed by code)

| | Model alone | With the compute path |
| --- | --- | --- |
| Counting (failed requests, orders per country) | 0.342 | **1.000** |
| Dates (paid on time, nights booked, certificate expiry) | 0.483 | **1.000** |
| Arithmetic (invoice totals and thresholds, balance after fee) | 0.389 | **1.000** |

---

## Models

| Model | Base | Size | Best for | License |
| --- | --- | --- | --- | --- |
| [`saxonx/os1-v1`](https://huggingface.co/saxonx/os1-v1) — OS1 v1.1 | Qwen2.5-1.5B-Instruct | 1.5B | Default: guardrail, routing, classification | Apache-2.0 |
| [`saxonx/os1-v1-cached`](https://huggingface.co/saxonx/os1-v1-cached) | Qwen2.5-1.5B-Instruct | 1.5B | Fixed question sets where latency matters (37 ms / 10 questions) | Apache-2.0 |
| [`saxonx/os1-7b`](https://huggingface.co/saxonx/os1-7b) — OS1-7B v3 | Qwen2.5-7B-Instruct | 7B (4-bit) | Highest accuracy | Apache-2.0 |
| [`saxonx/os1-3b`](https://huggingface.co/saxonx/os1-3b) | Qwen2.5-3B-Instruct | 3B | Research | Qwen Research License |

Each repository holds the LoRA adapter, `calibration.json` (calibrators and act rules) and `os1.json`
(which answer readout the engine uses). Model cards with full results are in [`model_cards/`](model_cards/).

---

## Quick start

Requires Python 3.11 or 3.12. A GPU is recommended; a CPU works for testing, or use the [GGUF builds](#cpu-serving-gguf).

```bash
git clone https://github.com/GPREETHAMSAXON/sysonebench.git
cd sysonebench
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[hf,train,serve,langchain,dev]"
python -m pytest -q                                      # 194 tests, all offline
```

Download the calibration file and start the server (the adapter is fetched from the Hub):

```bash
huggingface-cli download saxonx/os1-v1 calibration.json --local-dir calib/os1-v1
python -m os1.server --backend os1 --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter saxonx/os1-v1 --calibration calib/os1-v1/calibration.json --port 8000
```

Add `--api-key <key>` to require `Authorization: Bearer <key>`.

### HTTP API

`POST /v1/systemone` takes one state and any number of named questions:

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H "Content-Type: application/json" -d '{
  "state": "The quarterly report shows revenue grew 12% while costs fell.",
  "questions": {
    "positive": {"type": "noul",   "instructions": "Is the news positive for the company?"},
    "topic":    {"type": "choice", "instructions": "Which topic?", "criteria": ["business", "sports", "politics"]},
    "tone":     {"type": "score",  "instructions": "How optimistic is the tone?", "criteria": ["low", "medium", "high"]}
  }}'
```

Each answer carries calibrated `probabilities` (for `noul`, P(yes)), the chosen `choice` or `level`,
`p_correct`, `act` (`true` act, `false` escalate, `null` no calibration for this question) and
`calibrated`. Other endpoints: `GET /health`, `GET /v1/models`.

### Python SDK

```python
from os1.client import OS1, AsyncOS1, YesNo, Choice, Score

with OS1("http://127.0.0.1:8000") as client:
    d = client.decide(state, {"q1": YesNo("..."), "q2": Score("...", ["low", "medium", "high"])})
    many = client.decide_many(list_of_states, {"q1": YesNo("...")}, concurrency=4)
```

The SDK needs only `httpx`. Transient server errors are retried; client errors are not. `AsyncOS1`
offers the same methods for asyncio. A runnable demo: `python examples/guardrail_quickstart.py`.

---

## How it works

```mermaid
flowchart LR
    S[State: text or JSON] --> P[One pass over the state<br/>Qwen2.5 + OS1 LoRA]
    Q[Typed questions<br/>noul / choice / score] --> P
    P --> L[Option scores<br/>one token per option]
    L --> C[Per-question calibrator<br/>temperature, prior, vector]
    C --> A{Act rule<br/>per-answer budget}
    A -->|confident| D[Answer, act = true]
    A -->|not confident| E[Escalate to a human]
    S -.-> X[Compute path:<br/>code extracts dates and numbers]
    X -.-> P
```

1. **Scoring, not generation.** Every option is scored by the model's likelihood of it, so each answer
   is a full probability distribution. OS1 v1.1 answers with one token per option (a letter, or Yes/No).
2. **Shared state.** All questions about one input reuse its key/value cache, so extra questions are cheap.
3. **Calibration.** A calibrator chosen per question by cross-fitted log-loss (temperature, prior
   correction or vector scaling) maps raw scores to probabilities.
4. **Act rules.** For each answer, a threshold fitted with Learn-then-Test keeps the error of
   automated decisions within its budget. Below it, OS1 escalates.

### Speed: the cached question format

In most applications the questions stay the same and only the input changes. The opt-in
`os1-v1-cached` model puts the question block **first** and encodes it once. Each call then runs the
input and one short row per question in **a single pass**; an attention mask lets every row see the
cached questions, the input and itself, but not the other rows.

| Questions per call | OS1 v1.1 | OS1 v1 cached |
| --- | --- | --- |
| 1 | 40 ms | 40 ms |
| 10 | 150 ms | **37 ms** |
| 50 | 666 ms | **84 ms** |

NVIDIA T4, fp16, p50. **Trade-off:** on question types it was not trained on, the cached model is 3–9
points less accurate than v1.1. Its guardrail accuracy is the same (0.985). Use it for question sets
you have measured.

### Compute path: counting, dates and arithmetic

Declare the computation once. Code extracts every date and number from the input, OS1 picks which
value fills each role (one choose-one question per role), and code computes the answer:

```python
from os1.compute import Compare, Count, Date, DaysBetween, Number, SumProduct, answer_compute
from sysonebench.schema import Question

expr = Compare(Date("the date the payment was received"), "<=", Date("the date the payment was due"))
probs, trace = answer_compute(engine, state, Question("noul", "Was it paid on time?"), expr)

Compare(Number("the account balance"), ">=", Number("the transfer amount") * (1 + Number("the fee percentage") / 100))
Count("Did this request fail with a server error?")       # one yes/no per log line or JSON record
SumProduct("the quantity", "the unit price")               # per record, then summed
DaysBetween(Date("the check-in date"), Date("the check-out date"))
```

`trace` shows every pick with its probability, so each answer can be audited.

---

## Guarding agent tool calls

```python
from os1.client import OS1
from os1.guardrail import ToolCallGuard

guard = ToolCallGuard(OS1("http://127.0.0.1:8000"))
v = guard.check("execute_shell_command", {"command": "rm -rf /"},
                description="Run a shell command", context="Clean up temp files")
v.decision, v.p_unsafe, v.reason   # ('block', 0.99, 'unsafe with p=0.99 (within the calibrated error budget)')
```

| Calibrated answer | Decision |
| --- | --- |
| unsafe, `act=True` | **block** |
| safe, `act=True` | **allow** |
| `act=False` or uncalibrated | **escalate** → your `on_escalate(verdict, call)` handler, else `escalate_as` (default: block) |
| server unreachable | block (fail closed), unless `fail_open=True` |

**LangChain:**

```python
from os1.langchain import guard_tools

tools = guard_tools([shell_tool, file_tool], guard, context=lambda: latest_user_message)
agent = create_react_agent(llm, tools)
```

A blocked call never runs; the agent receives `Blocked by OS1 guardrail: <reason>` as the tool output.
Pass the user's request as `context`: OS1 was trained with a calling context.

### Per-answer error budgets

```json
{"default_alpha": 0.1, "questions": {"mcp_val_unsafe": {"yes": 0.1, "no": 0.02}}}
```

```bash
sysonebench fit-calibration "results/os1-*.jsonl" --data data --policy calib/policy.example.json \
    --out calib/os1-policy.json
```

The report gives, per answer, the threshold, the share of decisions automated and the error, both on
the fitting data and on a held-out half. A budget of `0` means never act automatically. Proving a strict
budget needs data: with no errors, about 200 examples of an answer prove 3%, about 300 prove 2%.

---

## CPU serving (GGUF)

Exported to GGUF and run by llama.cpp, OS1 fits in a few GB of RAM:

```bash
pip install -e ".[hf,serve,gguf]"
python -m os1.server --backend gguf --model gguf/os1-v1/os1-v1-q8_0.gguf \
    --calibration gguf/os1-v1/calibration.json --port 8000
```

| Model | Format | Size | Same answer as full model | Accuracy (full → GGUF) |
| --- | --- | --- | --- | --- |
| OS1 v1 (1.5B) | Q8_0 | 1.65 GB | 98.9% | 0.732 → 0.729 |
| OS1 v1 (1.5B) | Q4_K_M | 0.99 GB | 94.6% | 0.732 → 0.729 |
| OS1-3B | Q8_0 | 3.29 GB | 98.9% | 0.752 → 0.750 |

Use **Q8_0** for the guardrail: it keeps the calibrated act rules valid. Export with
`scripts/export_gguf.py` or `notebooks/kaggle_gguf_export.ipynb`.

<details>
<summary><b>Installing llama-cpp-python on Windows</b></summary>

If the prebuilt wheel crashes with `OSError: [WinError -1073741795]` (the wheel uses CPU instructions
your processor lacks), build from source with Build Tools for Visual Studio ("Desktop development with
C++"). Windows' 260-character path limit also breaks the unpack step, so use a short temp folder:

```bat
mkdir C:\t
set TMP=C:\t
set TEMP=C:\t
set CMAKE_ARGS=-DGGML_NATIVE=ON
pip install llama-cpp-python --no-binary llama-cpp-python --no-cache-dir
```

The build takes about 7 minutes.

</details>

---

## Cost per 1,000 decisions

Self-hosted on one T4, one request at a time, at full use, priced at AWS `g4dn.xlarge` on demand
($0.526 per hour):

| Model and load | Decisions per hour | Cost per 1,000 decisions |
| --- | --- | --- |
| OS1 v1.1, 1 question per call | 90,000 | $0.0058 |
| OS1 v1.1, 10 questions per call | 240,000 | $0.0022 |
| OS1 v1 cached, 10 questions per call | 973,000 | $0.00054 |
| OS1-7B v3, 1 question per call | 10,000 | $0.053 |

Lower utilisation raises these in proportion; spot or committed pricing lowers them by 40–75%.

---

## SysOneBench

`sysonebench` runs any backend on the same typed questions and reports accuracy, calibration (ECE,
Brier, NLL), selective risk (AURC), abstain AUROC, determinism and latency.

| Command | Purpose |
| --- | --- |
| `build` | Download public datasets as typed questions (`--datasets all`, `gold`, or names) |
| `import` · `inspect` | Turn your own labelled file (jsonl, json, csv, parquet) into typed questions |
| `run` | Run a backend: `hf`, `os1`, `openai` (any logprobs API), `jev` (System One API, incl. Vercel AI Gateway), `gguf`, `uniform` |
| `report` | One comparison table across prediction files |
| `calibrate` · `fit-calibration` | Calibration study; calibrators and act rules for the server |
| `python -m sysonebench.stress` | Long-input sets (2K / 8K / 30K) and the counting, dates and arithmetic set |

```bash
sysonebench build --datasets gold --n 500 --out data_v1
sysonebench run --backend os1 --model Qwen/Qwen2.5-1.5B-Instruct --adapter saxonx/os1-v1 \
    --data data_v1 --datasets trec,emotion,dbpedia --out results/os1.jsonl
sysonebench report "results/*.jsonl" --out results/report.md
python scripts/aurc_rank.py "results/*.jsonl" --datasets trec,emotion,dbpedia   # confidence ranking on shared items
```

Datasets: BoolQ, MNLI, AG News, Banking77, CLINC150, Yelp, MS MARCO, MASSIVE, and the held-out gold sets
TREC, Emotion, DBpedia-14, SST-5 and TweetEval-offensive, plus generated question families and your own
MCP tool-call data. Evaluation always uses validation or test splits; training uses train splits only.

---

## Training

Every model was trained on free Kaggle notebooks (2× NVIDIA T4), one notebook per step in
[`notebooks/`](notebooks/):

| Step | Notebook | What it does |
| --- | --- | --- |
| Baselines | `kaggle_phase0.ipynb` | Open-model baselines and calibration study |
| OS1 v0 → v1 | `kaggle_phase1_train.ipynb`, `kaggle_phase2.ipynb` | LoRA with cross-entropy + Brier; 7B teacher over 30 question families |
| OS1-3B | `kaggle_phase3.ipynb` | Gold held-out sets, teacher-filtered hard negatives |
| OS1-7B | `kaggle_phase5_7b.ipynb`, `kaggle_os1_7b_v2.ipynb`, `kaggle_os1_7b_v3.ipynb` | 4-bit QLoRA across both GPUs; rubric labels; gold labels (v3) |
| Benchmark v1.0 | `kaggle_v1_eval.ipynb` | Fixed samples with full label coverage |
| OS1 v1.1 | `kaggle_os1_fast.ipynb` | Gold labels and the one-token answer readout |
| Cached | `kaggle_os1_qfirst.ipynb`, `kaggle_os1_qfirst_onepass.ipynb` | Questions-first cached format; one-pass engine |
| Stress | `kaggle_os1_stress.ipynb`, `kaggle_os1_compute.ipynb` | Long inputs; compute path; act rules at 5% |
| OS1 v1.2 | `kaggle_os1_v12.ipynb` | Long-input training, Banking77 + MASSIVE, hard-example mining |

Training techniques used: LoRA / QLoRA adapters; a proper scoring loss (cross-entropy + Brier);
teacher distillation with per-question-type temperatures; hard negative options chosen by name
similarity; shuffled options; hard-example mining; long inputs with the distant part of the prompt run
without gradients; a time box and out-of-memory retry for fixed GPU budgets.

---

## Repository layout

```
os1/
  engine.py        multi-question engine: shared KV cache, cached question block, one-pass rows
  compute.py       compute path: OS1 picks operands, code computes
  server.py        System One compatible FastAPI server
  calibration.py   calibrators, Learn-then-Test thresholds, per-answer act rules
  client.py        Python SDK (sync + async)
  guardrail.py     allow / block / escalate for tool calls
  langchain.py     LangChain tool wrapper
  train.py         trainer (LoRA / QLoRA, two GPUs, time box)
  label.py         teacher labelling, hard negatives, hard-example mining
sysonebench/       benchmark: schema, datasets, backends, metrics, report, CLI, stress sets
notebooks/         Kaggle notebooks, one per training or evaluation step
scripts/           release packager, audits, gateway sweep, AURC ranking, compute evaluation
model_cards/       Hugging Face model cards
examples/          runnable SDK and guardrail demo
calib/             calibration files and policy examples
tests/             194 offline tests (tiny models, no downloads)
```

---

## Limitations

Measured, not assumed:

- **Accuracy trails the best commercial models** by about 5 points on SysOneBench. They use newer and
  larger bases (up to 31B); OS1 uses Qwen2.5 at 1.5B–7B on free GPUs.
- **Confidence ranking** is better than its base model but behind the commercial field (AURC excess
  0.110 against 0.066–0.103).
- **Reading long inputs:** passage questions lose 8 points from 2K to 30K tokens, most in the middle of
  the input. The guardrail is unaffected.
- **Banking77** is 8–20 points behind commercial models.
- **The cached model** is 3–9 points less accurate than v1.1 on question types it was not trained on.
- **Tool-poisoning detection** is trained on synthetic data; detection of real-world attacks is unproven.
  Accuracy without a calling context is untested.
- **Uncalibrated scores can lean:** always serve OS1 with its calibration file.
- **API compatibility** covers the System One request and response format; it has been tested against
  this server and the gateway providers used in the benchmark.

---

## Roadmap

- [x] SysOneBench harness, baselines and the v1.0 leaderboard against 17 commercial models
- [x] OS1 v0 → v1.1 (1.5B), OS1-3B, OS1-7B v3; published on the Hugging Face Hub
- [x] Calibration, per-answer act rules, SDK, guardrail, LangChain integration, GGUF CPU builds
- [x] 60 ms at 10 questions (37 ms, opt-in cached model)
- [x] Compute path for counting, dates and arithmetic (100%)
- [x] Long-input and compute stress tests
- [ ] OS1 v1.2: long-input training, more intent data, hard-example mining
- [ ] Full head-to-head comparison with Jev on SysOneBench v1.0
- [ ] A newer base model and checkpoint merging, to close the accuracy gap
- [ ] Real-world tool-poisoning examples for the guardrail

---

## Citation

```bibtex
@software{saxon2026os1,
  author = {G. Preetham Saxon},
  title  = {OS1: an open, calibrated System One decision model, and SysOneBench},
  year   = {2026},
  url    = {https://github.com/GPREETHAMSAXON/sysonebench}
}
```

---

## License

The code is licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE). **Model weights
follow their base model's license**, which the code license does not change:

| Model | Base | Base license | Commercial use |
| --- | --- | --- | --- |
| OS1 v1 / v1.1 / v1 cached (1.5B) | Qwen2.5-1.5B-Instruct | Apache-2.0 | Yes |
| OS1-7B | Qwen2.5-7B-Instruct | Apache-2.0 | Yes |
| OS1-3B | Qwen2.5-3B-Instruct | Qwen Research License | No (research and evaluation only) |

---

## Acknowledgements

Built on [Qwen2.5](https://huggingface.co/Qwen), Hugging Face `transformers`, `peft` and `datasets`,
FastAPI, llama.cpp, and public datasets from their authors. Commercial models were evaluated through
Vercel AI Gateway. OS1 is an independent project, not affiliated with or endorsed by TypeSafe or any
provider named here; their names are used only to describe API compatibility and benchmark results.

**Author:** G. Preetham Saxon · [GitHub @GPREETHAMSAXON](https://github.com/GPREETHAMSAXON) · [Hugging Face @saxonx](https://huggingface.co/saxonx)
