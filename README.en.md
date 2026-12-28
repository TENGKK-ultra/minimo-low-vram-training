# Accelerating AI Model Training on Low-VRAM, Low-Compute GPUs (8 GB FP32-Master Training Playbook)

**MINIMO · Low-VRAM Training Playbook**: PSA bank rotation (1.50× faster) · optimizer-state CPU offload · lossless width growth 300M→438M · real 8 GB VRAM measurements

> Engineering notes and reference code from training a 287M-parameter Chinese chat model from scratch on a single **RTX 4060 Ti 8 GB**:
> **PSA bank rotation** (partial FP32-master weight rotation), **optimizer-state CPU offload**, **function-preserving width growth (300M → 438M)**, and measured 8 GB VRAM/throughput data.

> ⚠️ This is an experimental engineering log, not a peer-reviewed paper. Numbers come from small-scale personal ablations (limited seeds / small eval sets). Treat them as reproducible ideas and observations, not final claims.

🌐 [中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

## ⚡ Headline numbers (TL;DR)

- **PSA bank rotation (4 banks)**: 300M model **7,698.5 tok/s vs 5,118.6 tok/s full-parameter → 1.50× faster**, with slightly better val loss (4.9618 vs 5.0147) at 4,056 MB peak VRAM
- **438M FP32-master model fits in 8 GB**: 4 banks, steady-state **6,415 tok/s**, peak **6,000 MB** — no CPU offload needed
- **The 8 GB trap**: a 600M model under Windows WDDM showed **98.8% GPU utilization but only 77.8 W and 1,749 tok/s** (shared-memory paging cliff; 440M: 5,917 tok/s) → keep ≥1 GB VRAM headroom
- **Lossless width growth 300M → 438M**: logits/loss diff 0.0 and top-1/top-5 agreement 1.0 right after expansion

---

## 1. Why this exists

Training with **FP32 master weights** (not pure BF16) on an 8 GB consumer GPU is a tight memory budget for a 287M model:

| Item | 287M model (FP32 master + BF16 autocast) |
|---|---|
| FP32 master weights | ~2.19 GB (with full AdamW states) |
| BF16 compute weights | 548 MB |
| FP32 gradients | ~1.1 GB full; ~275 MB with 1/4 of banks active |
| AdamW moments (FP32) | ~2× params full; ~1/4 when only active banks are optimized |
| Activations (seq=1024, micro-batch 2) | ~1.8 GB |
| CUDA context + desktop (Windows WDDM) | ~1.0–1.5 GB |

On a 600M model, we observed a **WDDM shared-memory cliff**: GPU utilization 98.8%, power only 77.8 W, throughput collapsed to 1,749 tok/s (vs 5,917 tok/s for 440M under the same setup). High `utilization.gpu` does **not** mean the GPU is doing useful work — that is the failure mode to avoid on 8 GB cards.

## 2. Core technique: PSA / Bank Rotation

**Idea:** split parameters into `B` layer-wise banks. At each step only the **currently active bank** is unfrozen and optimized; the other banks have `requires_grad=False`, no gradients, no optimizer update. Banks rotate in a fixed/random order.

- Master weights stay FP32 all the time; compute runs in BF16 autocast (FP32 master + BF16 compute, standard mixed precision).
- Gradients and optimizer moments are only allocated/updated for the active bank → ~1/B memory.
- Granularity: `--banks 4/8/16`, rotation period `--rotate-every N` (every step or every N steps).
- Optional **optimizer-state CPU offload** (`--offload-optimizer`): inactive banks' AdamW moments live in 64 GB system RAM and are swapped into GPU only when active.

**Implementation notes** (`code/psa_rotate_fp32.py`):

1. `bank_map(model, n_banks)`: layers split evenly into banks; `embed.weight` → bank 0, final `norm.weight` → last bank; asserts every parameter belongs to exactly one bank.
2. `build_plan(...)`: a random permutation of banks per cycle, each repeated `rotate_every` steps.
3. Every step: freeze inactive banks (`requires_grad=False`, `grad=None`), compute forward/backward and optimizer step only for the active bank.
4. **Numerical audit**: bit-exact check of frozen parameters before/after a step (`torch.equal`), plus NaN/Inf count — catches silent bugs such as AdamW weight decay touching "frozen" parameters. Audit frequency matters: per-step Python audits dropped throughput from ~6,400 to 2,254 tok/s; sampling 4–16 checks per group restored speed.

### Measured results (300M, FP32 master, seed 11, 5M tokens, 4×1024 effective batch)

| Setup | Time (s) | tok/s | Peak VRAM | val loss |
|---|---:|---:|---:|---:|
| **Rotate (4 banks, 1/4 params updated per step)** | 649.1 | **7,698.5** | 4,056 MB | **4.9618** |
| Full (all params) | 976.3 | 5,118.6 | 5,217 MB | 5.0147 |

- Rotation is **1.50× faster** than full-parameter training with slightly better val loss (4.9618 vs 5.0147).
- 438M model (FP32 master, 4 banks, 8 GB card): steady-state **6,415 tok/s**, peak **6,000 MB**; 16 banks was slower than 4 (switching/scheduling overhead).
- These are small-scale ablations (5M tokens, mostly one seed). Whether rotation stays equivalent at much larger scale needs more validation — we treat it as an engineering tool to run FP32-master training inside 8 GB, not as a claim of equivalence to full-parameter large-batch training.

## 3. Memory movement: optimizer-state CPU offload (`--offload-optimizer`)

For wider models (e.g., full-parameter FP32 438M or SFT), `psa_rotate_fp32.py` has an optional switch:

- **GPU**: full model weights, current gradients, AdamW states of the active bank.
- **CPU RAM (64 GB)**: AdamW states of inactive banks; swapped with the active bank on rotation.
- Design notes:
  1. Rotate every tens/hundreds of steps instead of every step to amortize PCIe transfers.
  2. PCIe transfer time must be counted in throughput; do not multiply independent speedups (rotation 1.50× × local 2.75×) — they overlap.
  3. Verify that parameter updates after a CPU round-trip match the pure-GPU version numerically.
- On our 8 GB card, 300M/438M with 4-bank rotation **fits without offload** (peak ~6 GB); offload is reserved for larger models or full-parameter SFT. Background in `docs/8GB_VRAM_PLAYBOOK.en.md`.

**Compared with related methods**

| Method | Granularity | Memory saving | Difference from ours |
|---|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Shards params/grads/optimizer across data-parallel ranks; offload to CPU/NVMe | Sharding + CPU offload | Single-GPU, layer-wise bank freezing/rotation; no multi-rank replication requirements |
| PyTorch FSDP | Shards params/grads/optimizer across ranks | Sharding | Not applicable to a single 8 GB card |
| GaLore / ReLoRA | Low-rank gradient/optimizer projection or low-rank updates | Compressed state | We keep full rank and optimize a subset each step; simpler, keeps FP32 master |
| LOMO | Fused gradient + update, no full gradient storage | No gradient copy | We still keep gradients/moments, scaled by banks; can be combined |
| Gradient checkpointing | Recompute activations in backward | Activation memory | Complementary; can be enabled together |

## 4. Function-preserving width growth (300M → 438M without retraining)

`model_v3.py` provides `split_ffn_inplace` / `merge_ffn_inplace` (zero-padded split/merge aligned to head/hidden dims), used by the progressive-width experiments in `psa_stage1.py`:

- Old base: 24-layer FFN width 2816 (pretrained on 1B tokens). Expanding to a wider model uses **function-preserving zero-initialized copies/splits**; new columns start at 0 → logits/loss are unchanged at the moment of expansion (measured `loss_diff = 0.0`, top-1/top-5 agreement 1.0).
- Same family as Net2Net (Chen et al., ICLR 2016), LiGO (Wang et al., ICML 2023), Progressive Growing: expand losslessly first, then continue training.
- Limitations: new gate/up columns may have zero gradients on the first step; monitor their actual updates. Re-measure memory/throughput after expansion (438M b4 is ~20% slower than 300M b4).

## 5. Other 8 GB engineering notes (details in `docs/8GB_VRAM_PLAYBOOK.en.md`)

- **Dynamic length bucketing + dynamic padding**: buckets ≤128 / 256 / 512 / 1024+, with different micro-batch caps per bucket.
- **SFT loss only on supervised tokens**: only compute LM-head logits/loss where `y != -100`; normalize loss by the number of supervised tokens.
- **Windows WDDM paging cliff**: watch throughput + power + actual `nvidia-smi memory.used`, not just `utilization.gpu`; keep ≥1 GB headroom for a 287M model.
- **Core isolation**: bind training/UI to different CPU core sets; close GPU-consuming desktop apps (Douyin, hardware-accelerated browsers) — observed 5k → 6.3k tok/s.
- **Checkpointing**: keep FP32 master and BF16 deploy weights separate; save full resume state (weights + optimizer + RNG + data cursor + LR schedule) every 200–1,000 steps.
- **Overclocking**: 4060 Ti power limit 160 W default (max 176 W); mild OC (core +100–150 MHz, memory +1000–1500 MT/s) may give +5–10%, but stability over multi-day runs must be verified; not enabled by default.

## 6. Corpus pipeline (what we are doing)

Full notes in `docs/CORPUS_PIPELINE.en.md`:

- **Three-axis source registry**: every source records `credibility / training value / license status (cleared / platform_license / pending_rights / unknown_no_use)`. Licensing is a hard gate — high credibility does not mean trainable.
- **Layered mixture**: Chinese 85–90% / English 10–15%, split into science & knowledge / real dialogue / literature / history-law-humanities / math & logic / general text.
- **Cleaning**: 32-token shingle + exact-hash dedup against validation, template/low-quality filtering, PII masking (names, phones, IDs, API keys, passwords), and pending-rights isolation.
- **SFT data governance**: public SFT corpora are ~97% long (>256-token) Markdown-list answers, which teach models "AI assistant with bullet points". We run a length-distribution controlled experiment (e.g. 40% 1–32 tokens / 35% 33–128 / 20% 129–256 / 5% >256 by sample count) with short everyday replies, format-constrained tasks, and a documented share of synthetic data.
- **Comparable work**: FineWeb / FineWeb-Edu (HuggingFace) for web-corpus filtering; SmolLM / SmolLM2 / smoltalk (HuggingFace) for small-model recipes & synthetic SFT; MiniMind (jingyaogong) for low-cost training pipelines; LCCC (Tsinghua CoAI) for Chinese dialogue; OpenStax (Rice University), Project Gutenberg, CC-News, CNN-DailyMail, Wikipedia.

## 7. Repository layout

```
.
├── README.md / README.en.md
├── LICENSE (Apache-2.0)
├── code/
│   ├── model_v2.py            # 287M decoder Transformer (RMSNorm/RoPE/GQA/QK-Norm/SwiGLU/sliding-window + ring KV)
│   ├── model_v3.py            # function-preserving width growth (split/merge FFN inplace)
│   ├── psa_stage1.py          # PSA partial-submodel adaptation Stage 1 trainer
│   ├── psa_rotate_fp32.py     # FP32-master bank rotation (+ --offload-optimizer)
│   └── train_pretrain_fp32.py # FP32 master + BF16 autocast pretrainer (bucketing, resume checkpoints)
└── docs/
    ├── PSA_BANK_ROTATION(.en).md
    ├── 8GB_VRAM_PLAYBOOK(.en).md
    ├── CORPUS_PIPELINE(.en).md
    └── RELATED_WORK(.en).md
```

> Absolute local paths in `code/` were replaced with relative/default paths. You need your own tokenizer, `.bin` (uint16 token) data and CLI arguments to run them.

## 8. References

See `docs/RELATED_WORK.en.md`.

## License

Apache-2.0 (see LICENSE). Third-party datasets and papers remain under their own licenses.
