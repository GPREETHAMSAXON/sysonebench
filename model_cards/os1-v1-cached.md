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
  - low-latency
datasets:
  - google/boolq
  - nyu-mll/glue
  - fancyzhx/ag_news
  - clinc/clinc_oos
  - PolyAI/banking77
  - CogComp/trec
---

# OS1 v1 cached (1.5B) — 10 questions in 37 ms, for question sets you have checked

**Use [OS1 v1.1](https://huggingface.co/saxonx/os1-v1) unless you need this speed.** This is an opt-in
variant of OS1 v1.1 trained for a *questions-first* prompt: the questions are encoded once and cached, and
each call reads only the new input. It is about **4x faster at 10 questions and 8x faster at 50**, with the
same guardrail accuracy as v1.1. It is **less accurate than v1.1 on question types it was not trained on**
(table below), so use it for a fixed set of questions you have measured, such as the MCP tool-call guardrail,
and use v1.1 for anything new.

- **Code, server and SDK:** [github.com/GPREETHAMSAXON/sysonebench](https://github.com/GPREETHAMSAXON/sysonebench)
- **Developed by:** G. Preetham Saxon
- **Model type:** LoRA adapter (r=16, α=32, all linear layers) on Qwen2.5-1.5B-Instruct, single-token readout
- **Bundled files:** the adapter, `os1.json` (`{"readout": "qfirst"}`, which switches the engine to the
  cached path) and `calibration.json`

## How it works

1. **Question block, cached:** the system prompt and every question with its lettered options
   (`Q1: ... Answer: Yes or No`, `Q2: ... Options: A. x  B. y`). Encoded once per question set and kept
   in a small cache (16 sets by default).
2. **One pass per call:** the input (the "state") and one short row per question (`Q3:`) go through the
   model together. An attention mask lets each row see the cached questions, the state and itself, but not
   the other rows. The next token of each row is its answer (a letter, or Yes/No).

Questions with more than 26 options (e.g. Banking77, CLINC150) fall back to the option-text readout
automatically. The one-pass answers equal the two-pass answers (largest difference 0.005 in fp16, same top
answer on 200/200 GPU checks).

## Latency

NVIDIA T4, fp16, median per call over 30 states, a mix of real questions on each state:

| Questions | OS1 v1.1 | **OS1 v1 cached** | p95 (cached) |
| --- | --- | --- | --- |
| 1 | 40 ms | 40 ms | 42 ms |
| 10 (tool calls) | 150 ms | **37 ms** | 39 ms |
| 10 (news text) | 132 ms | **37 ms** | 39 ms |
| 50 (tool calls) | 666 ms | **84 ms** | 88 ms |

The **first call for a new question set** is slower because it encodes the block: about 96 ms for 10
questions and 600 ms for 50. Every later call with the same questions is fast.

## Accuracy against OS1 v1.1 (same items, 400 per set, before calibration)

| Dataset | OS1 v1.1 | **cached** | change |
| --- | --- | --- | --- |
| MCP unsafe? (block/allow) | 0.985 | 0.985 | 0.000 |
| MCP attack type (6 classes) | 0.939 | 0.947 | +0.008 |
| Banking77 (77 intents) | 0.762 | 0.800 | +0.038 |
| CLINC150 (151 intents) | 0.765 | 0.792 | +0.027 |
| TREC question type | 0.965 | 0.965 | 0.000 |
| MNLI | 0.858 | 0.850 | -0.008 |
| AG News | 0.907 | 0.885 | -0.022 |
| **Held out:** SST-5 / offensive | 0.470 / 0.720 | 0.482 / 0.723 | +0.013 / +0.003 |
| **Held out:** DBpedia-14 | 0.945 | 0.865 | **-0.080** |
| **Held out:** Emotion | 0.568 | 0.500 | **-0.068** |
| BoolQ (long passages) | 0.843 | 0.752 | **-0.090** |
| Yelp stars | 0.623 | 0.580 | -0.043 |
| Abstain AUROC, CLINC150 / DBpedia | 0.956 / 0.944 | 0.917 / **0.797** | |

The guardrail question asked **among 10 or 50 other questions** is right as often as asked alone (0.967 on
the latency sample), so questions do not interfere with each other.

## When to use which

| Situation | Use |
| --- | --- |
| MCP tool-call guardrail, the same few questions on every call, latency matters | **cached** |
| Intent routing on the trained intent sets (Banking77, CLINC150, TREC) | **cached** |
| New question types, long documents, "none of these fits" detection on new label sets | **v1.1** |
| Anything you have not measured on your own data | **v1.1** |

## How to use

```bash
pip install "sysonebench[hf,serve] @ git+https://github.com/GPREETHAMSAXON/sysonebench.git"
python -m os1.server --backend os1 --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter saxonx/os1-v1-cached --calibration calibration.json --port 8000
```

Send the **same question set** on every call (same wording, same options) so the block cache is reused.
The engine keys its cache on question type, wording and options.

## Training

Continued from OS1 v1.1 on 15,692 items (166 minutes, two T4s): Banking77, TREC and CLINC150 training splits,
BoolQ, MNLI and AG News, MCP safety data and abstain items. 80% of items were trained in the questions-first
format, with the item's question placed at a random position among 0-9 other real questions; 20% with option
text. Learning rate 1e-4, cross-entropy + Brier score, half of the sampled wrong options chosen as the nearest
names to the right one.

A second run that kept targets close to v1.1 (half v1.1's own answer, half gold, learning rate 5e-5) was
*less* accurate on held-out sets (average -5.4 points against -3.3 here), so this adapter is the first run.

## Limitations

- **Weaker on unfamiliar questions** than v1.1 (DBpedia -8, Emotion -6.8 points) and on long passages
  (BoolQ -9). The cause appears to be the format itself — questions placed before the input — at this model size.
- **"None of these fits" detection on new label sets** is weaker (DBpedia AUROC 0.797, plan target 0.90).
- **First call per question set** pays for encoding the block.
- Everything in OS1 v1.1's limitations also applies (synthetic MCP data, English only, inputs over 2,048 tokens untested).

## License

Apache-2.0, the same as the base model and the OS1 code.
