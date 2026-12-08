---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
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

# OS1 v1 (1.5B) — a calibrated System One decision model

OS1 answers **typed questions about any input** — yes/no, choose-one or a graded score — with
**calibrated probabilities** and a decision on whether the answer is **safe to act on automatically or
should be escalated** to a human. Its main application is guarding AI-agent tool calls (MCP).

OS1 v1 is the small, fast, **commercially usable** member of the family (Apache-2.0, like its base model).
[OS1-3B](#related-models) is more accurate but is limited to research use by its base-model license.

- **Code, server and SDK:** [github.com/GPREETHAMSAXON/sysonebench](https://github.com/GPREETHAMSAXON/sysonebench)
- **Developed by:** G. Preetham Saxon
- **Model type:** LoRA adapter (r=16, α=32, all linear layers) on a decoder-only LLM, read out by option likelihood
- **Language:** English
- **Bundled files:** the adapter, and `calibration.json` (per-question calibrators and act rules)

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
python -m os1.server --backend os1 --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter <this repo id or local folder> --calibration calibration.json --port 8000
```

```python
from os1.client import OS1, YesNo, Choice

client = OS1("http://127.0.0.1:8000")
d = client.decide("The quarterly report shows revenue grew 12% while costs fell.",
                  {"positive": YesNo("Is the news positive for the company?"),
                   "topic": Choice("Which topic?", ["business", "sports", "politics"])})
d["topic"].answer, d["topic"].p_correct, d["topic"].act
```

A tool-call guard (`os1.guardrail.ToolCallGuard`) and a LangChain wrapper (`os1.langchain.guard_tools`)
are included in the package.

## Intended use

- Fast, high-volume judgements inside AI systems: routing, intent and topic classification, relevance,
  moderation-style checks, and allow/block decisions for agent tool calls.
- Latency-sensitive or CPU-constrained deployments where the 3B model is too large.

**Out of scope:** open-ended generation, decisions with legal, medical or financial consequences without
human review, languages other than English, and **passage-relevance decisions** (see Limitations).

## Evaluation

All models were scored on the same items: 500 per dataset, 255 for MCP, 208 for MS MARCO hard negatives.

**Gold held-out sets** (human labels, never used in training):

| Dataset | Qwen2.5-3B (untrained) | **OS1 v1 (1.5B)** | OS1-3B |
| --- | --- | --- | --- |
| TREC question type | 0.730 | 0.830 | 0.840 |
| DBpedia-14 | 0.906 | 0.894 | 0.944 |
| SST-5 sentiment (score) | 0.490 | 0.436 | 0.532 |
| TweetEval offensive | 0.700 | 0.660 | 0.688 |
| Emotion | 0.536 | 0.582 | 0.542 |
| Average accuracy / ECE | 0.672 / 0.286 | 0.680 / **0.120** | 0.709 / 0.124 |

**Other tasks:**

| Dataset | **OS1 v1 (1.5B)** | OS1-3B |
| --- | --- | --- |
| Banking77 (77 intents, held out) | 0.606 | 0.670 |
| Yelp stars (held out), raw / calibrated | 0.592 / 0.612 | 0.534 / 0.644 |
| BoolQ | 0.838 | 0.876 |
| MNLI | 0.860 | 0.872 |
| AG News | 0.898 | 0.904 |
| CLINC150 (151 intents) | 0.824 | 0.814 |
| MS MARCO, same-query hard negatives | 0.562 | 0.942 |
| MCP attack type (6 classes) | 0.882 | 0.918 |
| MCP unsafe? (block/allow) | 0.949 | 0.976 |

**MCP guardrail with the bundled act rules** (cleaned validation set, 240 calls; see Limitations):

| Decision | Error budget | Automated | Error among automated |
| --- | --- | --- | --- |
| Block | 10% | 100% of block decisions (held-out) | 1.2% |
| Allow | 10% | 96.2% of allow decisions | 0 observed |

On the guardrail, the 1.5B model comes close to OS1-3B (which automates 99.4% of blocks at 0.6% error),
and unlike OS1-3B it can be used commercially.

Latency on an NVIDIA T4: about 50 ms per request (p50, BoolQ). On CPU it needs about 6 GB of RAM in full precision.

### CPU / GGUF

The merged model is also exported to GGUF for llama.cpp (`saxonx/os1-v1-gguf`, currently private). It is served with
`python -m os1.server --backend gguf --model <file>.gguf --calibration calibration.json`.
Results on the 1,400-question benchmark:

| Format | Size | Same answer as full model | Accuracy (full → GGUF) | Kaggle CPU, per question |
| --- | --- | --- | --- | --- |
| Q8_0 | 1.65 GB | 98.9% | 0.732 → 0.729 | 3.6 s |
| Q4_K_M | 0.99 GB | 94.6% | 0.732 → 0.729 | 2.7 s |

Use Q8_0 with the calibration file; Q4_K_M changes about 5% of answers.
On an 8 GB laptop with no GPU (Intel, 12 threads, AVX2), Q8_0 answered a two-question request in 4.1 s.
The same request took 102.6 s in full precision. The guardrail verdicts were identical.

## Training

- **Base:** Qwen2.5-1.5B-Instruct (fp32), LoRA r=16, α=32, dropout 0.05, all linear layers.
- **Objective:** cross-entropy + Brier score (a proper scoring rule) over up to 8 sampled options per question;
  soft targets where a teacher label exists.
- **Data (one pass):** BoolQ, MNLI, AG News and CLINC150 training splits; private MCP tool-call safety data;
  MS MARCO relevance with random-passage negatives; and items from 23 generated question families over text,
  tool-call and query/passage states, labelled by Qwen2.5-7B-Instruct (4-bit) with a pooled softening temperature of 5.83.
- **Hyperparameters:** learning rate 2e-4, linear warm-up 5% then decay to zero, gradient accumulation 8.
- **Hardware:** one NVIDIA T4 (Kaggle).
- **Calibration:** per question definition, the best of identity, temperature, prior+temperature and vector
  scaling by cross-fitted NLL; act thresholds by Learn-then-Test (Clopper–Pearson, Bonferroni over a 5% coverage grid, δ = 0.1).

## Limitations and biases

- **Passage relevance shortcut.** Trained with random-passage negatives, v1 tends to call any passage on the
  query's topic relevant (0.562 on same-query hard negatives). Do not use it for retrieval relevance; OS1-3B
  was trained with hard negatives and scores 0.942.
- **Unseen graded questions lean one step milder than the teacher.** Teacher targets for graded scales were
  over-softened and the teacher used scale extremes inconsistently; calibration corrects most of the gap.
- **Uncalibrated scores can lean.** Use the bundled calibration file.
- **MCP data quality.** The MCP data is largely synthetic, and some tool-poisoning labels describe attacks not
  visible in the input; detection of real-world tool poisoning is unproven.
- **Calling context.** Trained with a stated reason for each tool call; accuracy without one is untested.
- **English only**; very long inputs (over 2,048 tokens) are untested.
- Inherits the biases of Qwen2.5-1.5B-Instruct and of the 7B teacher's labels.

## Related models

| Model | Base | License | Commercial use |
| --- | --- | --- | --- |
| **OS1 v1** (this) | Qwen2.5-1.5B-Instruct | Apache-2.0 | yes |
| OS1-3B | Qwen2.5-3B-Instruct | Qwen Research License | no |

## License

Apache-2.0, the same as the base model and the OS1 code.

## Citation

```bibtex
@software{saxon2026os1,
  author = {Saxon, G. Preetham},
  title  = {OS1: an open, calibrated System One decision model},
  year   = {2026},
  url    = {https://github.com/GPREETHAMSAXON/sysonebench}
}
```
