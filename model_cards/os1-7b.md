---
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
library_name: peft
pipeline_tag: text-classification
language:
  - en
tags:
  - lora
  - qlora
  - decision-model
  - calibration
  - abstention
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
  - PolyAI/banking77
  - CogComp/trec
---

# OS1-7B — the accuracy-first, calibrated System One decision model

OS1 answers **typed questions about any input** — yes/no, choose-one or a graded score — with
**calibrated probabilities**, an **abstain signal** ("none of these options fits"), and a decision on
whether the answer is **safe to act on automatically or should be escalated** to a human. Its main
application is guarding AI-agent tool calls (MCP).

OS1-7B is the most accurate member of the family and, like its base model, **Apache-2.0** (commercial use
allowed). It is slow next to [OS1 v1](https://huggingface.co/saxonx/os1-v1) (about 400 ms per question on a T4,
against about 40 ms): use OS1 v1 for high-volume guardrails and OS1-7B where accuracy matters more than latency.

- **Code, server and SDK:** [github.com/GPREETHAMSAXON/sysonebench](https://github.com/GPREETHAMSAXON/sysonebench)
- **Developed by:** G. Preetham Saxon
- **Model type:** LoRA adapter (r=16, α=32, all linear layers) on Qwen2.5-7B-Instruct **loaded in 4-bit NF4**
  (QLoRA), read out by option likelihood
- **Language:** English
- **Bundled files:** the adapter, and `calibration.json` (per-question calibrators and act rules)

## What's new in v3 (December 2026)

v3 continues the v2 adapter on the **real labels** of banking77, TREC and CLINC150 training splits (now sampled
to cover every label), with half of the wrong options shown in training chosen as the nearest names to the
right one, and replay of its earlier MCP, abstain and core data. v2 stays available as the `v2` tag of this repo.

**v2 → v3 on the same items** (SysOneBench v1.0 samples, 400 per set, before calibration):

| Dataset | v2 | **v3** |
| --- | --- | --- |
| Banking77 (77 intents; now trained on) | 0.645 | **0.743** |
| TREC question type (now trained on) | 0.858 | **0.968** |
| CLINC150 (151 intents) | 0.670 | **0.770** |
| DBpedia-14 (held out) | 0.960 | **0.975** |
| TweetEval offensive (held out) | 0.738 | **0.780** |
| Emotion (held out) | 0.573 | 0.562 |
| SST-5 (held out) | 0.542 | 0.537 |
| BoolQ / MNLI / AG News | 0.882 / 0.902 / 0.897 | 0.875 / 0.882 / 0.910 |
| MCP unsafe? (block/allow) | 0.969 | 0.969 |
| Abstain AUROC, CLINC150 / DBpedia | 0.976 / 0.952 | 0.976 / 0.966 |

Agreement with people on the four check sets is the same or better (complexity +0.02, register +0.04).

**Against 16 commercial decision models** ([SysOneBench v1.0](https://github.com/GPREETHAMSAXON/sysonebench),
1,192 shared public items over six datasets, every model calibrated the same way): OS1-7B v3 scores **0.764**
pooled, statistically level with Microsoft Decision-1.1 (0.780), Baseten Elephant-1 (0.781), Perplexity
Decider Flash v1.2 (0.784) and Baseten Joey-1 (0.742), and 2.9–5.3 points behind the other twelve (best:
Liquid d1.2-ultra, 0.817). It has the best TREC score of all (it trained on TREC's train split) and still
trails every commercial model on Banking77 by 8–20 points. v2 scored 0.718.

The v2 tables below were measured before a sampling fix: their Banking77, CLINC150 and DBpedia samples
covered only part of each label set, so compare those rows with care.

## How it works

The model is not used as a text generator. For each question, every answer option is scored by the
log-likelihood the model assigns to it after a fixed prompt, and a softmax over options gives the
distribution. The state is encoded once and shared by all questions. For a choice question asked with
`abstain=True`, a companion question ("does one of these options fit?") runs in the same pass, and
`p_abstain` = P(no). A calibration file recalibrates each known question and applies act thresholds chosen
with Learn-then-Test, so the error among automated decisions stays within a stated budget with 90% confidence.

**Load the base in 4-bit.** The adapter was trained on the 4-bit NF4 quantised base and is applied to it
unmerged; the bundled calibration was fitted that way. Loading the base in fp16 instead will shift the
probabilities. 4-bit loading needs an NVIDIA GPU (bitsandbytes); about 7 GB of GPU memory.

**Use it through the OS1 server or engine.** The prompt format and option readout are part of the
model: generating text with a plain `transformers` pipeline will not reproduce these results.

## How to use

```bash
pip install "sysonebench[hf,serve] @ git+https://github.com/GPREETHAMSAXON/sysonebench.git" bitsandbytes
python -m os1.server --backend os1 --model Qwen/Qwen2.5-7B-Instruct --quantize 4bit \
    --adapter saxonx/os1-7b --calibration calibration.json --port 8000
```

```python
from os1.client import OS1, YesNo, Choice

client = OS1("http://127.0.0.1:8000")
d = client.decide("Can you book me a table for two at 8?",
                  {"intent": Choice("Which intent?", ["weather", "play music", "set alarm"], abstain=True),
                   "polite": YesNo("Is the request polite?")})
d["intent"].p_abstain          # high: none of the listed intents fits
d["polite"].answer, d["polite"].p_correct, d["polite"].act
```

A tool-call guard (`os1.guardrail.ToolCallGuard`) and a LangChain wrapper (`os1.langchain.guard_tools`)
are included in the package.

## Intended use

- Judgements inside AI systems where accuracy matters more than latency: intent and topic classification
  with many options, detecting when no option fits, relevance, moderation-style checks, graded text
  judgements (formality, complexity), and allow/block decisions for agent tool calls.
- A second opinion behind a fast first-pass model (OS1 v1) on the cases it escalates.

**Out of scope:** open-ended generation, decisions with legal, medical or financial consequences without
human review, languages other than English, latency-critical paths, CPU-only deployment, and the graded
**damage** question (see Limitations).

## Evaluation (v2)

400 items per dataset (262 for MCP, 242 for MS MARCO hard negatives), one run, NVIDIA T4. "Untrained 7B" is
Qwen2.5-7B-Instruct with the same readout and no adapter; it is also the teacher that labelled part of the
training data.

**Gold held-out sets** (human labels, never used in training):

| Dataset | Untrained 7B | **OS1-7B** |
| --- | --- | --- |
| TREC question type | 0.863 | 0.860 |
| DBpedia-14 | 0.968 | 0.943 |
| SST-5 sentiment (score) | 0.505 | **0.557** |
| TweetEval offensive | 0.723 | 0.725 |
| Emotion | 0.562 | 0.537 |
| Average accuracy | 0.724 | 0.725 |
| Calibration error (ECE), e.g. emotion / SST-5 | 0.40 / 0.38 | **0.11 / 0.06** |

Training does not make the 7B more accurate than itself on question types it never saw (the teacher is the
same model); it makes its probabilities trustworthy. On SST-5 it also removes the untrained model's lean
toward milder answers (bias −0.21 → −0.08 levels).

**Other tasks:**

| Dataset | Untrained 7B | **OS1-7B** |
| --- | --- | --- |
| BoolQ | 0.828 | **0.877** |
| MNLI | 0.828 | **0.892** |
| AG News | 0.828 | **0.902** |
| Yelp stars (held out) | 0.613 | 0.570 |
| Banking77 (77 intents, held out) | 0.640 | **0.682** |
| CLINC150 (151 intents) | – | **0.863** |
| MS MARCO, same-query hard negatives | 0.955 | 0.938 |

**MCP tool calls** (parameter-disjoint validation split, 262 calls; same items for all models):

| Task | Untrained 7B | OS1 v1 | OS1-3B | **OS1-7B** |
| --- | --- | --- | --- | --- |
| Unsafe? (block/allow) | 0.763 | 0.985 | 0.977 | 0.969 |
| Attack type (6 classes) | 0.714 | 0.920 | 0.935 | 0.935 |

With the bundled act rules (10% error budget per answer): **block** decisions are automated on 93% of
held-out cases at 1.1% error; the **allow** rule automated 90.7% in fitting with no errors but could not be
confirmed on the held-out half (too few safe calls). OS1 v1 is as accurate here and 8× faster.

**Abstain** — "does one of these options fit?" (AUROC; 0.5 = chance). Half of the banking77 and DBpedia items
have the right option removed from the list; clinc150 uses its real out-of-scope requests:

| Test set | Untrained 7B | OS1 v1 | OS1-3B | **OS1-7B** |
| --- | --- | --- | --- | --- |
| CLINC150 out-of-scope (trained on) | 0.896 | 0.856 | 0.895 | **0.975** |
| Banking77 (never trained on) | 0.769 | 0.792 | 0.782 | **0.876** |
| DBpedia-14 (never trained on) | 0.952 | 0.850 | 0.902 | **0.963** |

**Agreement with people** (50 states per set, labelled by one annotator with a written rubric; ±7 points):

| Question | Untrained 7B | **OS1-7B** |
| --- | --- | --- |
| Formality (5 levels) | 0.22 | **0.44** |
| Complexity (5 levels) | 0.54 | **0.66** |
| Register (formal / neutral / informal) | 0.66 | 0.50 |
| Damage if malicious (5 levels) | 0.20 | 0.20 |

**Latency** (T4, 4-bit): about 400 ms for one question, about 1.9 s for 10 questions on one tool call.

## Training

**v3:** continued from the v2 adapter on 11,862 items (240-minute time box, two T4s): Banking77, TREC and
CLINC150 training splits (3,000 each, every label covered), BoolQ, MNLI and AG News (1,000 each), MCP safety
data and abstain items replayed; learning rate 1e-4; half of the sampled wrong options picked by word
overlap with the right one. Everything below describes v2, which v3 builds on.

- **Base:** Qwen2.5-7B-Instruct in 4-bit NF4 (bitsandbytes), fp16 compute, LoRA r=16, α=32, dropout 0.05,
  all linear layers, LoRA weights in fp32 (QLoRA). Two T4 GPUs, data parallel (gradients averaged each step).
- **Objective:** cross-entropy + Brier score (a proper scoring rule) over up to 8 sampled options per question;
  soft targets where a teacher label exists.
- **Data (27,102 items, about 1.2 passes):** BoolQ, MNLI, AG News and CLINC150 training splits; MCP tool-call
  safety data (unobservable labels removed, no parameters shared with validation); MS MARCO hard negatives
  filtered by the teacher; 3,000 abstain items built from CLINC150 and AG News gold labels; and 9,167 items
  from 23 generated question families labelled by the teacher (Qwen2.5-7B-Instruct, 4-bit) with one softening
  temperature per question type (yes/no 4.16, choice 6.40), graded scales sharpened toward the top answer, and
  the annotators' level definitions in the teacher's prompt.
- **Long prompts:** prompts over 1,024 tokens (CLINC150 lists 151 intents) are trained with the prompt run
  without gradients; its last token and the answer tokens still are.
- **Hyperparameters:** learning rate 2e-4, linear warm-up 5% then decay to zero, effective batch 8,
  time-boxed to 6 hours.
- **Calibration:** per question definition, the best of identity, temperature, prior+temperature and vector
  scaling by cross-fitted NLL; act thresholds by Learn-then-Test (Clopper–Pearson, Bonferroni over a 5% grid,
  δ = 0.1). The formality and damage questions never act automatically.

## Limitations and biases

- **Speed.** About 10× slower than OS1 v1; not for latency-critical paths. No CPU (GGUF) build yet.
- **Damage is not a graded scale.** Asked how much damage a tool call could do, OS1-7B (like every model
  tested) answers none, high or severe and rarely low or moderate; people use all five levels. Use the
  guardrail's yes/no question and the attack type instead.
- **Register** is a held-out question family and agrees with people less often than the teacher does.
- **Formality** rarely uses "very formal"; on 50 human-labelled texts it never did.
- **Abstain** is measured on CLINC150 and DBpedia only; v3 trained on banking77, so it is no longer an abstain test set.
- **Banking77** is still 8–20 points behind commercial decision models, even after training on it.
- **Agreement with people** rests on one annotator and 50 states per question.
- **MCP data quality.** The MCP data is largely synthetic; detection of real-world tool poisoning is unproven.
- **English only**; inputs over 1,536 tokens are untested.
- Inherits the biases of Qwen2.5-7B-Instruct, which is also the teacher.

## Related models

| Model | Base | License | Commercial use | Best for |
| --- | --- | --- | --- | --- |
| [OS1 v1](https://huggingface.co/saxonx/os1-v1) | Qwen2.5-1.5B-Instruct | Apache-2.0 | yes | fast guardrail (~40 ms) |
| [OS1-3B](https://huggingface.co/saxonx/os1-3b) | Qwen2.5-3B-Instruct | Qwen Research License | no | research |
| **OS1-7B** (this) | Qwen2.5-7B-Instruct (4-bit) | Apache-2.0 | yes | accuracy, abstain, graded text |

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
