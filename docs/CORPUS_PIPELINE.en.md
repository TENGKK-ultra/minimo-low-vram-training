# Corpus Pipeline (MINIMO / Local Chinese Small Model)

[**English**](CORPUS_PIPELINE.en.md) | [中文](CORPUS_PIPELINE.md)

## Goals

Build an auditable Chinese-English mixture for a 287M Chinese chat model (pretraining + SFT). Principles:

1. **Registered, auditable sources**: every source records credibility / training value / license status.
2. **License is a hard gate**: `pending_rights` (unclear copyright) data is isolated and never mixed into the main training set; model-card disclosure is not a substitute for permission.
3. **Reproducible**: every token bin has a MANIFEST (source files, URL, license, token counts, train/val split).
4. **Dedup & contamination checks**: 32-token shingle + exact hash filtering against validation.

## Layered mixture (experimental)

| Layer | Target share | Example sources |
|---|---:|---|
| Science, common sense & knowledge | ~30% | cleaned Chinese educational web text (FineWeb-Edu-zh-style), FineWeb-Edu (English) |
| Real dialogue & daily communication | ~20% | LCCC (Tsinghua CoAI), ShareGPT-style, medical QA, public dialogue sets |
| Modern literature & novels | ~20% | Project Gutenberg public-domain literature; pending-rights web novels isolated |
| History, law, philosophy & humanities | ~10% | US Constitution / Bill of Rights / Declaration of Independence / Federalist Papers, UDHR, etc.; OpenStax US Government/Political Science/Philosophy/History; Wikipedia entries |
| Math, logic & causal reasoning | ~5% | GSM8K, ARC, OpenScience, MetaMathQA, NuminaMath, Orca-Math + synthetic basic arithmetic |
| Other general text | ~15% | Wikipedia, news (CC-News / CNN-DailyMail), AI/tech current affairs |

Language: Chinese-dominant (target 85%+); English covers foreign history/law/humanities/math sources (actual English share may rise to ~35% given available public-domain materials).

## SFT data governance (important lessons)

- In the specific public SFT datasets we sampled (samples from MiniMind 428k, and our own exported GPT chat sessions): **~97%+ of samples have >256-token answers**, average 440–620 tokens, 73–99% contain Markdown/lists (this describes only these sampled datasets, not all public SFT data).
- Consequence: models learn "As an AI, here are some suggestions: 1. **…**" long bullet answers; exact-match accuracy on "answer with a single letter" questions is 0/162.
- Fix direction: length-balanced SFT by **sample count** (e.g. 1–32 tokens 40% / 33–128 35% / 129–256 20% / >256 5%), plus short everyday dialogue, format-constrained tasks (e.g. smoltalk-chinese `format-constrain`/`rewrite`/`summary`), and a tracked share of synthetic short QA.
- Always verify: role markers, loss mask (assistant content + EOS only), truncation direction for >max-length samples (keep the question, not the tail).

## Comparable datasets / work

- **FineWeb / FineWeb-Edu** (HuggingFace): web cleaning and educational quality filtering — we follow the "filter for quality first" philosophy for science/encyclopedia buckets.
- **SmolLM / SmolLM2 / smoltalk** (HuggingFace): small-model token budgets + synthetic dialogue/instruction SFT (including ~2k simple everyday conversations); we use `smoltalk` / `smoltalk-chinese` subsets for SFT ablations.
- **MiniMind** (jingyaogong): low-cost from-scratch training pipeline and SFT data — engineering reference. Its 64M chat model still hallucinates / repeats in our testing, so data and evaluation strategy should not be copied blindly.
- **LCCC** (Tsinghua CoAI): Chinese everyday dialogue corpus.
- **OpenStax** (Rice University, CC-BY): civic/history/science textbooks.
- **Project Gutenberg**: public-domain classics.
- **CC-News / CNN-DailyMail / enwiki**: general news and encyclopedia.
