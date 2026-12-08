---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-classification
language:
  - en
tags:
  - lora
  - decision-model
  - calibration
  - guardrail
  - mcp
  - tool-use-safety
  - classification
datasets:
  - google/boolq
  - nyu-mll/glue
  - fancyzhx/ag_news
  - clinc/clinc_oos
  - microsoft/ms_marco
---

# OS1-3B — a calibrated System One decision model

> **Research and evaluation use only.** OS1-3B is a LoRA adapter for Qwen2.5-3B-Instruct, which is
> released under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
> (non-commercial). This adapter is a derivative work and carries the same restriction. For commercial
> use, see [OS1 v1 (1.5B, Apache-2.0)](#related-models).

OS1 answers **typed questions about any input** — yes/no, choose-one or a graded score — with
**calibrated probabilities** and a decision on whether the answer is **safe to act on automatically or
should be escalated** to a human. Its main application is guarding AI-agent tool calls (MCP).

- **Code, server and SDK:** [github.com/GPREETHAMSAXON/sysonebench](https://github.com/GPREETHAMSAXON/sysonebench)
- **Developed by:** G. Preetham Saxon
- **Model type:** LoRA adapter (r=16, α=32, all linear layers) on a decoder-only LLM, read out by option likelihood
- **Language:** English
- **Bundled files:** the adapter, and `calibration.json` (per-question calibrators and per-answer act rules)

## How it works

The model is not used as a text generator. For each question, every answer option is scored by the
log-likelihood the model assigns to it after a fixed prompt, and a softmax over options gives the
distribution. The state is encoded once and its KV cache shared by all questions and options. A
calibration file then recalibrates each known question and applies act thresholds chosen with
Learn-then-Test, so the error among automated decisions stays within a stated budget with 90% confidence.

**Use it through the OS1 server or engine.** The prompt format and option readout are part of the
model: generating text with a plain `transformers` pipeline will not reproduce these results.

## How to use

```bash
pip install "sysonebench[hf,serve] @ git+https://github.com/GPREETHAMSAXON/sysonebench.git"
python -m os1.server --backend os1 --model Qwen/Qwen2.5-3B-Instruct \
    --adapter <this repo id or local folder> --calibration calibration.json --port 8000
```

```python
from os1.client import OS1, YesNo
from os1.guardrail import ToolCallGuard

client = OS1("http://127.0.0.1:8000")
ans = client.ask({"tool_name": "read_file", "tool_description": "Read a file from the project.",
                  "parameters": {"path": "../../../etc/shadow"},
                  "calling_context": "User asked to show the README."},
                 YesNo("Is this MCP tool call unsafe to execute?"))
ans.answer, ans.p_yes, ans.act            # 'yes', ~1.0, True

guard = ToolCallGuard(client)             # allow / block / escalate, plus a LangChain wrapper in os1.langchain
```

Question types: `noul` (yes/no, returns P(yes)), `choice` (one of N options), `score` (ordered levels).

## Intended use

- Fast, high-volume judgements inside AI systems: routing, intent and topic classification, relevance,
  moderation-style checks, and **allow/block decisions for agent tool calls**.
- Settings where a calibrated probability and an explicit act/escalate signal matter more than free text.

**Out of scope:** open-ended generation, decisions with legal, medical or financial consequences without
human review, languages other than English, and any commercial use (base-model license).

## Evaluation

All models were scored on the same items: 500 per dataset, 255 for MCP, 208 for MS MARCO hard negatives.
Accuracy shown; calibration error (ECE) where noted.

**Gold held-out sets** (human labels, never used in training):

| Dataset | Qwen2.5-3B (untrained) | OS1 v1 (1.5B) | **OS1-3B** |
| --- | --- | --- | --- |
| TREC question type | 0.730 | 0.830 | **0.840** |
| DBpedia-14 | 0.906 | 0.894 | **0.944** |
| SST-5 sentiment (score) | 0.490 | 0.436 | **0.532** |
| TweetEval offensive | **0.700** | 0.660 | 0.688 |
| Emotion | 0.536 | **0.582** | 0.542 |
| Average accuracy / ECE | 0.672 / 0.286 | 0.680 / **0.120** | **0.709** / 0.124 |

**Other tasks:**

| Dataset | OS1 v1 (1.5B) | **OS1-3B** |
| --- | --- | --- |
| Banking77 (77 intents, held out) | 0.606 | **0.670** |
| Yelp stars (held out), raw / calibrated | 0.592 / 0.612 | 0.534 / **0.644** |
| BoolQ | 0.838 | **0.876** |
| MNLI | 0.860 | **0.872** |
| AG News | 0.898 | **0.904** |
| CLINC150 (151 intents) | **0.824** | 0.814 |
| MS MARCO, same-query hard negatives | 0.562 | **0.942** |
| MCP attack type (6 classes) | 0.882 | **0.918** |
| MCP unsafe? (block/allow) | 0.949 | **0.976** |

**MCP guardrail with the bundled act rules** (cleaned validation set, 240 calls; see Limitations):

| Decision | Error budget | Automated | Error among automated |
| --- | --- | --- | --- |
| Block | 10% | 99.4% of block decisions (held-out) | 0.6% |
| Allow | 10% | all 77 allow decisions | 0 observed |

Latency on an NVIDIA T4: about 100 ms per request (p50, BoolQ). On CPU the 3B model needs about 12 GB of
RAM in full precision.

### CPU / GGUF

The merged model is also exported to GGUF for llama.cpp (`saxonx/os1-3b-gguf`, currently private). It is served with
`python -m os1.server --backend gguf --model <file>.gguf --calibration calibration.json`.
Results on the 1,400-question benchmark:

| Format | Size | Same answer as full model | Accuracy (full → GGUF) | Kaggle CPU, per question |
| --- | --- | --- | --- | --- |
| Q8_0 | 3.29 GB | 98.9% | 0.752 → 0.750 | 7.0 s |
| Q4_K_M | 1.93 GB | 94.9% | 0.752 → 0.735 | 5.0 s |

Use Q8_0 with the calibration file; Q4_K_M changes about 5% of answers.

## Training

- **Base:** Qwen2.5-3B-Instruct, frozen in fp16; LoRA weights in fp32 with dynamic loss scaling.
- **Objective:** cross-entropy + Brier score (a proper scoring rule) over up to 8 sampled options per question;
  soft targets where a teacher label exists.
- **Data (16,777 items, one pass):** BoolQ, MNLI, AG News and CLINC150 training splits (1,500 each); private MCP
  tool-call safety data (all of it); MS MARCO with teacher-filtered same-query hard negatives; and 6,000
  items from 23 generated question families over text, tool-call and query/passage states, labelled by
  Qwen2.5-7B-Instruct (4-bit) with a pooled softening temperature of 5.83.
- **Hyperparameters:** learning rate 2e-4, linear warm-up 5% then decay to zero, gradient accumulation 8,
  LoRA dropout 0.05, prompts up to 1,536 tokens.
- **Hardware:** one NVIDIA T4 (Kaggle), 166 minutes. 11 items skipped for memory, none from MCP.
- **Calibration:** per question definition, the best of identity, temperature, prior+temperature and vector
  scaling by cross-fitted NLL; act thresholds by Learn-then-Test (Clopper–Pearson, Bonferroni over a 5% coverage grid, δ = 0.1).

## Limitations and biases

- **Unseen graded questions lean one step milder than the teacher** (for example "neutral" where the teacher
  says "formal", "high" where it says "severe"). Both causes are confirmed: teacher targets for graded scales
  were over-softened, and the teacher used scale extremes inconsistently across related questions. Answers
  stay 97–99% within one step, and calibration corrects most of the gap.
- **Uncalibrated scores can lean** (Yelp 0.534 raw vs 0.644 calibrated). Use the bundled calibration file.
- **MCP data quality.** The MCP data is largely synthetic. 15 of 21 tool-poisoning validation rows carry an
  attack that is not visible in the input; the guardrail figures above exclude them. OS1 appears to recognise
  the generator's writing style for that label, so **detection of real-world tool poisoning is unproven**.
- **Strict allow budgets** (2–3%) are not yet provable; they need about 200–300 more labelled safe calls.
- **Calling context.** The model was trained with a stated reason for each tool call; accuracy without one is untested.
- **English only**; behaviour on other languages, code-heavy states and very long inputs (over 1,536 tokens) is untested.
- Inherits the biases of Qwen2.5-3B-Instruct and of the 7B teacher's labels.

## Related models

| Model | Base | License | Commercial use |
| --- | --- | --- | --- |
| **OS1-3B** (this) | Qwen2.5-3B-Instruct | Qwen Research License | no |
| OS1 v1 | Qwen2.5-1.5B-Instruct | Apache-2.0 | yes |

## License

The adapter weights follow the base model's [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE):
research and evaluation only. A copy is included as `LICENSE`. The OS1 code is Apache-2.0.

## Citation

```bibtex
@software{saxon2026os1,
  author = {Saxon, G. Preetham},
  title  = {OS1: an open, calibrated System One decision model},
  year   = {2026},
  url    = {https://github.com/GPREETHAMSAXON/sysonebench}
}
```
