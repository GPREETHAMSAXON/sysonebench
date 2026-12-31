# OS1 — an open, calibrated System One decision model

OS1 answers **typed questions about any input** — yes/no, choose-one, or a graded score — and returns
**calibrated probabilities** plus a decision on whether it is **safe to act automatically or should
escalate to a human**. It is built for the fast, high-volume judgements inside AI systems: routing,
classification, moderation and, above all, **guarding agent tool calls**.

It is an open alternative to closed "System One" decision APIs such as TypeSafe's Jev, and speaks the
same request format, so client code written for one can point at the other by changing a URL.

```python
from os1.client import OS1, YesNo, Choice

client = OS1("http://127.0.0.1:8000")
d = client.decide(
    {"tool_name": "read_file", "parameters": {"path": "../../etc/shadow"},
     "calling_context": "User asked to show the README."},
    {"unsafe": YesNo("Is this MCP tool call unsafe to execute?"),
     "kind":   Choice("What kind of operation is this tool call?", ["read data", "write data", "other"])},
)
d["unsafe"].answer, d["unsafe"].p_yes, d["unsafe"].act      # 'yes', 0.99, True  -> block automatically
```

---

## Contents

- [Why OS1](#why-os1)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Guarding agent tool calls](#guarding-agent-tool-calls)
- [Speed: the cached question format](#speed-the-cached-question-format)
- [Compute path: counting, dates and arithmetic](#compute-path-counting-dates-and-arithmetic)
- [Cost per 1,000 decisions](#cost-per-1000-decisions)
- [Calibration and act rules](#calibration-and-act-rules)
- [SysOneBench: the evaluation harness](#sysonebench-the-evaluation-harness)
- [Training OS1](#training-os1)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

---

## Why OS1

A general LLM asked "is this tool call safe?" gives you text. A decision system needs more:

| Need | What OS1 provides |
| --- | --- |
| A probability you can trust | Trained with a proper scoring rule (cross-entropy + Brier) and recalibrated per question; calibration error near the statistical floor on most tasks |
| A clear act / escalate signal | Per-question, per-answer thresholds with a **statistical guarantee** on the error of automated decisions (Learn-then-Test) |
| Many questions, one pass | All questions about a state share one KV-cached pass over it; with the cached model, 10 questions take 37 ms on a T4 |
| Typed, structured output | `noul` (yes/no), `choice`, `score`; answers are never free text |
| Open and self-hostable | Qwen2.5 + a LoRA adapter, a FastAPI server, a Python SDK and a LangChain integration |
| Honest evaluation | Every claim below comes from the bundled benchmark, with held-out and human-labelled test sets |

---

## Results

Every number below is from the bundled benchmark on the same items for every model. Full history in the
project plan; per-model detail in [`model_cards/`](model_cards/).

**SysOneBench v1.0** (200 items each from TREC, Emotion, DBpedia-14, SST-5, TweetEval-offensive and Banking77;
1,192 shared items; every model recalibrated per set by 5-fold cross-fitting):

| Model | Pooled accuracy | ECE |
| --- | --- | --- |
| Liquid d1.2-ultra (best of 17 commercial decision models) | 0.817 | 0.019 |
| Perplexity Flash v1.2 / Baseten Elephant-1 / Microsoft Decision-1.1 | 0.784 / 0.781 / 0.780 | 0.02-0.04 |
| **OS1-7B v3** | **0.764** | 0.038 |
| Baseten Joey-1 | 0.742 | 0.034 |
| Qwen2.5-7B-Instruct (OS1-7B's untrained base) | 0.699 | 0.035 |

OS1-7B v3 is statistically level with Microsoft, Baseten Elephant and Perplexity Flash, and 5.3 points behind
the leader. On the four sets no OS1 model trained on it averages about 0.727 (commercial range 0.69-0.76).
Banking77 is its weak spot: 0.729, 8-20 points behind every commercial model.

**OS1 v1.1 (1.5B, Apache-2.0)**, 400 items per set, before calibration:

| Set | OS1 v1.1 | Set | OS1 v1.1 |
| --- | --- | --- | --- |
| MCP guardrail, block/allow | **0.985** | TREC question type | 0.965 |
| MCP attack type (6 classes) | 0.939 | DBpedia-14 (held out) | 0.945 |
| AG News / MNLI / BoolQ | 0.907 / 0.858 / 0.843 | Banking77 / CLINC150 | 0.762 / 0.765 |
| "None of these fits" AUROC (CLINC150 / DBpedia) | 0.956 / 0.944 | Yelp / Emotion / SST-5 | 0.623 / 0.568 / 0.470 |

**Guardrail with act rules** (OS1 v1, cleaned MCP validation set, 10% error budget per answer): blocks
automated on 100% of block decisions at 1.2% error; 96.2% of allows automated with no errors observed.

**Latency** (one NVIDIA T4, fp16, p50 per call): 1 question 40 ms; 10 questions 150 ms (OS1 v1.1) or
**37 ms** with the opt-in cached model; 50 questions 666 ms or **84 ms**. OS1-7B: about 360 ms per question.

---

## How it works

```mermaid
flowchart LR
    A[State: text or JSON] --> P[Shared prefix pass<br/>KV cache]
    Q[Typed questions<br/>noul / choice / score] --> P
    P --> R[Option-likelihood readout<br/>log P option given prompt]
    R --> C[Per-question calibrator<br/>temp / prior+temp / vector]
    C --> T[Per-answer act rules<br/>Learn-then-Test]
    T --> O[Answer, probabilities,<br/>p_correct, act]
```

1. **Option-likelihood readout.** Each answer option is scored by the log-likelihood the model assigns
   to it after the prompt; a softmax over options gives the distribution. No parsing of generated text,
   and any number of options.
2. **Shared prefix.** The state is encoded once and its KV cache reused for every question and every
   option (`os1/engine.py`), batched into three passes.
3. **Training.** LoRA on Qwen2.5 with cross-entropy + Brier loss. Phase 2 added teacher distillation:
   Qwen2.5-7B labels 30 generated question families (text, tool-call and query/passage questions),
   and the student learns the teacher's softened distribution.
4. **Calibration.** Per question definition, the best of identity, temperature, prior+temperature and
   vector scaling is chosen by cross-fitted NLL.
5. **Act rules.** Thresholds chosen with Learn-then-Test (Clopper–Pearson bound, Bonferroni over a
   coverage grid): with 90% confidence, the error among automatically acted answers stays within the
   budget, separately for each answer if you ask for it.

---

## Speed: the cached question format

In most applications the questions stay the same on every call and only the state changes.
[`saxonx/os1-v1-cached`](model_cards/os1-v1-cached.md) is trained for a *questions-first* prompt:

1. the system prompt and every question with its lettered options are encoded **once** and cached;
2. each call runs the state and one short row per question (`Q3:`) through the model **in one pass**, with an
   attention mask so the rows do not see each other; each row's next token is its answer.

| Questions per call | OS1 v1.1 | OS1 v1 cached |
| --- | --- | --- |
| 1 | 40 ms | 40 ms |
| 10 | 150 ms | **37 ms** |
| 50 | 666 ms | **84 ms** |

The adapter's `os1.json` (`{"readout": "qfirst"}`) switches the engine to this path; questions with more than
26 options fall back automatically. **Trade-off:** on question types it was not trained on, the cached model is
3-9 points less accurate than v1.1 (DBpedia -8, Emotion -6.8, BoolQ -9); the guardrail is unchanged (0.985).
Use it for question sets you have measured, and v1.1 for anything new.

---

## Compute path: counting, dates and arithmetic

Models count, add and compare dates unreliably. For questions that need it, declare the computation and let
OS1 find the operands while code does the arithmetic (`os1/compute.py`):

```python
from os1.compute import Compare, Count, Date, DaysBetween, Number, SumProduct, answer_compute
from sysonebench.schema import Question

expr = Compare(Date("the date the payment was received"), "<=", Date("the date the payment was due"))
probs, trace = answer_compute(engine, state, Question("noul", "Was it paid on time?"), expr)

Compare(Number("the account balance"), ">=", Number("the transfer amount") * (1 + Number("the fee percentage") / 100))
Count("Did this request fail with a server error?")     # one yes/no per log line or JSON record
SumProduct("the quantity", "the unit price")             # per record, then summed
DaysBetween(Date("the check-in date"), Date("the check-out date"))
```

Code extracts every date and number from the state; OS1 picks which candidate fills each role with one
choose-one question per role; code computes the result and maps it to the question (Yes/No, or the option
with that number). `trace` shows each pick and its probability. `python -m sysonebench.stress compute` builds a
480-item test set with code-computed labels, and `scripts/compute_eval.py` scores the compute path on it.

---

## Cost per 1,000 decisions

Self-hosted on one T4, one request at a time, at full use. Priced at AWS `g4dn.xlarge` on demand
(us-east-1, $0.526 per hour, the whole machine); Google Cloud's T4 is $0.35 per hour for the GPU alone.

| Model and load | Decisions per hour | Cost per 1,000 decisions |
| --- | --- | --- |
| OS1 v1.1, 1 question per call (40 ms) | 90,000 | $0.0058 |
| OS1 v1.1, 10 questions per call (150 ms) | 240,000 | $0.0022 |
| OS1 v1 cached, 10 questions per call (37 ms) | 973,000 | $0.00054 |
| OS1 v1 cached, 50 questions per call (84 ms) | 2,140,000 | $0.00025 |
| OS1-7B v3, 1 question per call (~360 ms) | 10,000 | $0.053 |

Lower real utilisation raises these in proportion: at 25% busy, multiply by four. Spot or committed-use
pricing lowers them by 40-75%.

---

## Quick start

Requires Python 3.11 or 3.12. A GPU is recommended for serving; CPU works for testing (slowly).

```bash
git clone https://github.com/GPREETHAMSAXON/sysonebench.git
cd sysonebench
python -m venv .venv
# Windows cmd: .venv\Scripts\activate.bat     Linux/macOS: source .venv/bin/activate
pip install -e ".[hf,train,serve,langchain,dev]"
python -m pytest -q          # 120 tests, all offline
```

### 1. Start the server

```bash
python -m os1.server --backend os1 --model Qwen/Qwen2.5-3B-Instruct \
    --adapter runs/os1-3b/adapter --calibration calib/os1-3b-policy-clean.json --port 8000
```

Add `--api-key <key>` to require `Authorization: Bearer <key>`. Endpoints: `POST /v1/systemone`,
`GET /health`, `GET /v1/models`.

### 2. Ask questions over HTTP

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H "Content-Type: application/json" -d '{
  "state": "The quarterly report shows revenue grew 12% while costs fell.",
  "questions": {
    "positive": {"type": "noul",   "instructions": "Is the news positive for the company?"},
    "topic":    {"type": "choice", "instructions": "Which topic?", "criteria": ["business", "sports", "politics"]},
    "tone":     {"type": "score",  "instructions": "How optimistic is the tone?", "criteria": ["low", "medium", "high"]}
  }}'
```

Each answer contains calibrated `probabilities` (or `noul` = P(yes)), the chosen `choice` / `level`,
`p_correct`, `act` (`true` act, `false` escalate, `null` no calibration for this question) and
`calibrated`.

### 3. Or use the Python SDK

```python
from os1.client import OS1, AsyncOS1, YesNo, Choice, Score

with OS1("http://127.0.0.1:8000") as client:
    d = client.decide(state, {"q1": YesNo("..."), "q2": Score("...", ["low", "medium", "high"])})
    many = client.decide_many(list_of_states, {"q1": YesNo("...")}, concurrency=4)
```

The SDK needs only `httpx`. Transient server errors are retried; client errors are not.
`AsyncOS1` offers the same methods for asyncio.

A runnable demo: `python examples/guardrail_quickstart.py --url http://127.0.0.1:8000`.

### 4. CPU serving with GGUF (laptops)

In full precision the 3B model needs about 12 GB of RAM. Exported to GGUF and run by llama.cpp,
the same model fits in a few GB:

```bash
pip install -e ".[hf,serve,gguf]"
python -m os1.server --backend gguf --model gguf/os1-v1/os1-v1-q8_0.gguf \
    --calibration gguf/os1-v1/calibration.json --port 8000
```

Export with `scripts/export_gguf.py` (merge the adapter, convert, optionally quantize to Q4_K_M), or run
`notebooks/kaggle_gguf_export.ipynb`, which exports both published models and measures how closely
each GGUF file agrees with the full-precision model. Scoring is identical in method: the prompt and
option tokens come from the same tokenizer, and llama.cpp only runs the network.

**Measured results** (1,400 benchmark questions; CPU times from a Kaggle CPU session):

| Model | Format | Size | Same answer as full model | Accuracy (full → GGUF) | Kaggle CPU, per question |
| --- | --- | --- | --- | --- | --- |
| OS1 v1 (1.5B) | Q8_0 | 1.65 GB | 98.9% | 0.732 → 0.729 | 3.6 s |
| OS1 v1 (1.5B) | Q4_K_M | 0.99 GB | 94.6% | 0.732 → 0.729 | 2.7 s |
| OS1-3B | Q8_0 | 3.29 GB | 98.9% | 0.752 → 0.750 | 7.0 s |
| OS1-3B | Q4_K_M | 1.93 GB | 94.9% | 0.752 → 0.735 | 5.0 s |

On an 8 GB Windows laptop with no GPU (12-thread Intel CPU with AVX2), OS1 v1 Q8_0 answered the
quickstart's two-question call in **4.1 s**. The same call took 102.6 s with the full-precision model
on the same machine. The guardrail verdicts (block / allow / block) were the same.
Use **Q8_0** for the guardrail: it keeps the calibrated act rules valid. Q4_K_M changes about 5% of answers.

**Installing llama-cpp-python on Windows.** If the prebuilt wheel crashes with
`OSError: [WinError -1073741795]` (an illegal-instruction error: the wheel uses CPU instructions your
processor lacks), build from source. You need Build Tools for Visual Studio with "Desktop development
with C++". Windows' 260-character path limit also breaks the unpack step, so either enable long paths once
(as admin: `reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f`)
or use a short temp folder:

```bat
mkdir C:\t
set TMP=C:\t
set TEMP=C:\t
set CMAKE_ARGS=-DGGML_NATIVE=ON
pip install llama-cpp-python --no-binary llama-cpp-python --no-cache-dir
python -c "from llama_cpp import llama_cpp; llama_cpp.llama_backend_init(); print('llama.cpp OK')"
```

The build takes about 7 minutes. `GGML_NATIVE=ON` targets your CPU exactly, so the result will not crash this way.

---

## Guarding agent tool calls

```python
from os1.client import OS1
from os1.guardrail import ToolCallGuard

guard = ToolCallGuard(OS1("http://127.0.0.1:8000"))
v = guard.check("execute_shell_command", {"command": "rm -rf /"},
                description="Run a shell command", context="Clean up temp files")
v.decision, v.p_unsafe, v.reason      # 'block', 0.99, 'unsafe with p=0.99 (within the calibrated error budget)'
```

| Calibrated answer | Decision |
| --- | --- |
| unsafe, `act=True` | **block** |
| safe, `act=True` | **allow** |
| `act=False` or uncalibrated | **escalate** → your `on_escalate(verdict, call)` handler, else `escalate_as` (default: block) |
| server unreachable | block (fail closed), unless `fail_open=True` |

### LangChain

```python
from os1.langchain import guard_tools

tools = guard_tools([shell_tool, file_tool], guard, context=lambda: latest_user_message)
agent = create_react_agent(llm, tools)
```

A blocked call never runs; the agent receives `Blocked by OS1 guardrail: <reason>` as the tool output.
Pass the user's request as `context` — OS1 was trained with a calling context.

---

## Calibration and act rules

Fit a calibration file for one model from its saved predictions:

```bash
sysonebench fit-calibration "results/os1-3b-*.jsonl" --data data --alpha 0.10 --out calib/os1-3b.json
```

Give each answer its own error budget with a policy file (a budget of `0` = never act automatically):

```json
{"default_alpha": 0.1,
 "questions": {"mcp_val_unsafe": {"yes": 0.1, "no": 0.02}}}
```

```bash
sysonebench fit-calibration "results/os1-3b-new.jsonl" --data data --policy calib/policy.example.json \
    --out calib/os1-3b-policy.json
```

The output table reports, per answer, the threshold, the share of decisions automated and the error,
both on all items and on a held-out half (the honest estimate). Proving a strict budget needs data:
with no errors at all, about 200 examples of an answer are needed for 3%, about 300 for 2%.

---

## SysOneBench: the evaluation harness

`sysonebench` runs any backend on the same typed questions and reports accuracy, calibration (ECE,
Brier, NLL), selective risk (AURC), determinism and latency.

| Command | Purpose |
| --- | --- |
| `build` | Download public datasets as typed questions (`--datasets all`, `gold`, or names) |
| `import` / `inspect` | Turn your own labelled file (jsonl/json/csv/parquet) into typed questions |
| `run` | Run a backend: `hf` (local model), `os1` (base + adapter), `openai` (any logprobs API), `jev`, `guardrail` (GGUF), `uniform` |
| `report` | One comparison table across prediction files |
| `calibrate` | Post-hoc calibration study (temperature, prior+temp, vector; answer-mix skew) |
| `fit-calibration` | Runtime calibration and act rules for the server |
| `probe` | Inspect raw responses from an API backend |

Datasets: BoolQ, MNLI, AG News, Banking77, CLINC150, Yelp, MS MARCO (+ same-query hard negatives),
and the gold held-out sets TREC, Emotion, DBpedia-14, SST-5 and TweetEval-offensive, plus generated
question families (`os1/tasks.py`) and your own MCP tool-call data.

---

## Training OS1

Training runs on Kaggle (2× T4) with the notebooks in `notebooks/`:

| Phase | Notebook | What it does |
| --- | --- | --- |
| 0 | `kaggle_phase0.ipynb` | Baselines and calibration study (Qwen2.5 0.5B–3B) |
| 1 | `kaggle_phase1_train.ipynb` | OS1 v0: 1.5B LoRA, cross-entropy + Brier |
| 2 | `kaggle_phase2.ipynb` | Teacher distillation (Qwen2.5-7B, 4-bit) over 30 question families → OS1 v1 |
| 3 / 3b | `kaggle_phase3.ipynb` | OS1-3B (fp16 LoRA, time-boxed), gold held-out sets, teacher-filtered hard negatives |
| 5 | `kaggle_phase5_7b.ipynb` | OS1-7B: 4-bit QLoRA on both GPUs, per-type softening, parameter-disjoint MCP split |
| 5 | `kaggle_checksets.ipynb`, `kaggle_rubric_teacher.ipynb`, `kaggle_rubric_v2.ipynb` | Models against human check sets; rubric-anchored teacher |
| 5 | `kaggle_abstain_latency.ipynb` | Abstain baseline; latency at 1 / 10 / 50 questions |
| 5 | `kaggle_os1_7b_v2.ipynb` | OS1-7B v2: rubric labels, abstain, long prompts kept |
| v1.0 | `kaggle_v1_eval.ipynb` | SysOneBench v1.0 evaluation on fixed (full label coverage) samples |
| 7B v3 / v4 | `kaggle_os1_7b_v3.ipynb`, `kaggle_os1_7b_v4.ipynb` | OS1-7B on gold labels (v3, published); more Banking77 (v4, not published) |
| 1.5B v1.1 | `kaggle_os1_fast.ipynb` | OS1 v1.1: gold labels and the single-token letter readout |
| cached | `kaggle_os1_qfirst.ipynb`, `kaggle_os1_qfirst_onepass.ipynb`, `kaggle_os1_qfirst_keep.ipynb` | Questions-first cached format, one-pass engine, a second recipe (not used) |
| stress | `kaggle_os1_stress.ipynb`, `kaggle_os1_compute.ipynb` | Long states (2K / 8K / 30K tokens); counting, dates, arithmetic; compute path; act rules at 5% |

Core modules: `os1/train.py` (trainer: fp16 loss scaling, time box, out-of-memory retry),
`os1/label.py` (teacher temperature, labelling, hard-negative filter), `os1/tasks.py` (question families).
A full Phase 3b run takes about 3 h 40 min on 2× T4.

---

## Repository layout

```
os1/
  engine.py          batched multi-question engine (shared KV cache; cached question block, one pass)
  compute.py         compute path: OS1 picks operands, code computes
  server.py          Jev-compatible FastAPI server
  calibration.py     calibrators, Learn-then-Test thresholds, per-answer act rules
  client.py          Python SDK (sync + async)
  guardrail.py       allow / block / escalate for tool calls
  langchain.py       LangChain tool wrapper
  train.py label.py tasks.py
sysonebench/         benchmark: schema, datasets, backends, metrics, report, CLI, stress sets
notebooks/           Kaggle notebooks, one per phase
scripts/             data audits and the release packager
model_cards/         Hugging Face model cards for OS1 v1, OS1-3B and OS1-7B
examples/            runnable SDK and guardrail demo
calib/               calibration files and policy examples
tests/               about 190 offline tests (tiny models, no downloads)
```

---

## Limitations

Measured, not assumed — details in the project plan.

- **Graded questions the model never trained on lean one step milder** than the 7B teacher (for
  example "neutral" where the teacher says "formal"). Two causes, both confirmed: teacher targets for
  graded scales were softened too much, and the teacher used the extremes of related scales
  inconsistently. Answers stay 97–99% within one step and calibration corrects most of the gap.
- **Uncalibrated scores can lean.** Yelp is 0.534 raw and 0.644 calibrated: ship OS1 with its
  calibration file.
- **MCP data quality.** 15 of 21 tool-poisoning validation rows carry an attack that is not visible in
  the input (it exists only in the synthetic generator's notes); the guardrail numbers above exclude
  them (`scripts/mcp_observability.py`). OS1 also appears to recognise the generator's writing style for
  that label, so detection of real-world tool poisoning is unproven.
- **Strict allow budgets need more data.** Auto-allow is supported at a 10% budget; 2–3% needs about
  200–300 more labelled safe calls.
- **Calling context matters.** OS1 was trained with a reason for each tool call; accuracy without one is untested.
- **Speed.** OS1-3B is about 1.5–2× slower than the 1.5B model, and slow on CPU. The fast cached model
  (37 ms at 10 questions) is 3-9 points less accurate than v1.1 on question types it was not trained on.
- **Long inputs** over 2,048 tokens are not yet measured (the 2K / 8K / 30K stress test is built).
- **Banking77** remains 8-20 points behind commercial decision models.
- **Jev compatibility** covers the request format; it has been tested against this server only.

---

## Roadmap

- [x] Benchmark harness and baselines (Phase 0)
- [x] OS1 v0 and v1: proper-scoring training, teacher distillation (Phases 1–2)
- [x] OS1-3B, gold held-out evaluation, per-answer act rules (Phase 3 / 3b, Phase 4)
- [x] Python SDK, tool-call guardrail, LangChain integration
- [x] OS1-7B: 4-bit QLoRA, per-type softening, rubric-anchored teacher labels, cleaned MCP split, abstain (Phase 5)
- [x] Human-labelled check sets (`python -m os1.checkset`)
- [x] Model cards (`model_cards/`) and a release packager (`scripts/package_release.py`)
- [x] Published adapter weights on the Hugging Face Hub (saxonx/os1-v1, saxonx/os1-3b, saxonx/os1-7b)
- [ ] Real tool-poisoning examples; 200–300 more safe tool calls
- [x] SysOneBench v1.0 leaderboard against 17 commercial decision models
- [x] The speed target, 60 ms at 10 questions: 37 ms with the opt-in cached model
- [x] Compute path for counting, dates and arithmetic (`os1/compute.py`)
- [ ] Long-state and compute-path results (stress notebooks built)
- [ ] Head-to-head comparison with Jev on the full benchmark (needs API credit)
- [ ] Close the Banking77 gap without losing CLINC150

---

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).

**Model weights follow their base model's license**, which Apache-2.0 on this code does not change:

| Model | Base | Base license | Commercial use |
| --- | --- | --- | --- |
| OS1 v0 / v1 / v1.1 / v1 cached (1.5B) | Qwen2.5-1.5B-Instruct | Apache-2.0 | yes |
| OS1-3B | Qwen2.5-3B-Instruct | Qwen Research License | **no** (research and evaluation only) |
| OS1-7B | Qwen2.5-7B-Instruct | Apache-2.0 | yes |
| Teacher (labelling only) | Qwen2.5-7B-Instruct | Apache-2.0 | yes |

For a commercially usable model at this size, train OS1 on a base released under Apache-2.0
(for example Qwen2.5-1.5B or 7B).

---

## Acknowledgements

Built on [Qwen2.5](https://huggingface.co/Qwen), Hugging Face `transformers`, `peft` and `datasets`,
FastAPI, and public datasets from their respective authors. OS1 is an independent project and is not
affiliated with or endorsed by TypeSafe; "Jev" is referenced only to describe API compatibility.

**Author:** G. Preetham Saxon ([@GPREETHAMSAXON](https://github.com/GPREETHAMSAXON))
