# Accelerating AI Model Training on Low-VRAM, Low-Compute GPUs (8 GB FP32-Master Training Playbook)

**MINIMO · Low-VRAM Training Playbook**: PSA bank rotation (1.50× throughput) · optimizer-state CPU offload (M2 async offload saves 40.2% VRAM) · lossless width growth 300M→438M · real 8 GB VRAM measurements

> Engineering notes and reference code from training a 287M-parameter Chinese chat model from scratch on a single **RTX 4060 Ti 8 GB**:
> **PSA bank rotation** (partial FP32-master weight rotation), **optimizer-state CPU offload**, **function-preserving width growth (300M → 438M)**, and measured 8 GB VRAM/throughput data.

> ⚠️ This is an experimental engineering log, not a peer-reviewed paper. Numbers come from small-scale personal ablations (limited seeds / small eval sets). Treat them as reproducible ideas and observations, not final claims.

🌐 [中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

## ⚡ Headline numbers (TL;DR)

- **PSA bank rotation (4 banks) — 1.50× throughput**: 300M model **7,698.5 tok/s vs 5,118.6 tok/s full-parameter** (same 5M-token budget, single seed); val loss 4.9618 vs 5.0147. Caveats: (1) this is a per-step **speed/throughput** gain (1/4 parameters updated per step, so faster is expected); (2) loss ≈5 at 5M tokens is very early — it does **not** establish quality equivalence; (3) loss curves at equal compute/token budget and 100M tokens × 3 seeds are not done yet (future work)
- **M2 single-slot async optimizer-state offload (Engine V0, 438M, 30 warmup + 200 timed steps)**: peak VRAM **6,000.0 → 3,587.8 MiB (-40.2%, saves 2.355 GiB)**, throughput **6,130.8 → 6,147.3 tok/s (100.3%, essentially free)**, median exposed copy wait 0 ms ← ⚠️ old measurement bug (Event lacked enable_timing; see errata); throughput/VRAM numbers unaffected. Only a 200-step benchmark, **no long-run quality validation**; numerics are not bit-identical to M0 (weights max_abs≈0.0116, m/v max≈0.0082, floating/optimizer-path nondeterminism scale; M0 repeat-noise floor not measured)
- **438M FP32-master model fits in 8 GB**: PSA 4 banks, steady-state **6,415 tok/s**, peak **6,000 MB** — no offload needed
- **The 8 GB trap (suspected WDDM paging)**: a 600M model showed **98.8% GPU utilization but only 77.8 W and 1,749 tok/s** (440M: 5,917 tok/s); **suspected** Windows WDDM shared-memory paging/eviction — no direct paging monitor, inferred from utilization/power/throughput combination → keep ≥1 GB VRAM headroom
- **Lossless width growth 300M → 438M**: mathematically function-preserving (new down columns are zero); measured loss_diff 0.0 and top-1/top-5 agreement 1.0 (single float measurement, not bitwise identity). 300M→438M has extra=dup, so no zero-init channels; repo code fixes the zero_new>0 case: random small init for gate/up, zero only for new down columns, avoiding a zero-gradient dead zone

---

## 1. Why this exists

Training with **FP32 master weights** (not pure BF16) on an 8 GB consumer GPU is a tight memory budget for a 287M model:

| Item | 287M model (287,363,072 params, theoretical) |
|---|---|
| FP32 master weights | **1.149 GB** (1.07 GiB, parameters only) |
| BF16 compute weights (if full copy resident) | 0.575 GB (0.535 GiB; not necessarily resident as a full copy) |
| FP32 full gradients | 1.149 GB (~0.287 GB with 1/4 bank active) |
| AdamW first moment (FP32) | 1.149 GB |
| AdamW second moment (FP32) | 1.149 GB |
| Activations (seq=1024, micro-batch 2) | ~1.8 GB (varies with batch/seq) |
| CUDA context + desktop (Windows WDDM) | ~1.0–1.5 GB |

> Theoretical total (weights + full grads + both moments, **excluding activations, caches, CUDA context and temporaries**) ≈ **5.75 GB** (1.149×5 + small terms). Real peak also depends on gradient checkpointing, optimizer offload, and whether the BF16 compute copy is resident.

On a 600M model, we observed a cliff: GPU utilization 98.8%, power only 77.8 W, throughput collapsed to 1,749 tok/s (vs 5,917 tok/s for 440M under the same setup). This is **suspected** Windows WDDM shared-memory paging/eviction (inferred from the utilization/power/throughput combination; no direct paging monitor was attached). High `utilization.gpu` does **not** mean the GPU is doing useful work — that is the failure mode to avoid on 8 GB cards.

## 2. Core technique: PSA / Bank Rotation

**Idea:** split parameters into `B` layer-wise banks. At each step only the **currently active bank** is unfrozen and optimized; the other banks have `requires_grad=False`, no gradients, no optimizer update. Banks rotate in a fixed/random order.

- Master weights stay FP32 all the time; compute runs in BF16 autocast
- **Forward still runs the full model**: frozen banks still participate in forward compute and in propagating input gradients (gradients for upstream layers must flow back through frozen layers); frozen banks simply get **no parameter gradients and no updates**
- **Gradients** are computed/kept only for the active bank (~1/B). **Optimizer moments**: without `--offload-optimizer`, AdamW states are lazily created when a bank is first active and stay on GPU (after all 4 banks have rotated, all states are resident); with `--offload-optimizer`, inactive banks' moments live in CPU RAM and only ~1/B stays on GPU
- The 300M 4-bank vs full memory difference (5,217→4,056 MB, -22.3%) **comes mainly from gradient memory** (1.15 GB full → 1/4), not from fewer moments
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

- Rotation gives **1.50× higher throughput** than full-parameter training (1/4 params updated per step — the speedup is expected); under the same 5M-token budget val loss is 4.9618 vs 5.0147, slightly lower, but loss is still ≈5 and this is a single seed — **it does not establish quality equivalence or superiority**.
- 438M model (FP32 master, 4 banks, 8 GB card): steady-state **6,415 tok/s**, peak **6,000 MB**; 16 banks was slower than 4 (switching/scheduling overhead).
- Fair comparison needs **loss curves at equal wall-clock time or equal token budget**, repeated over at least 100M tokens and 3 seeds (not done yet, future work). Current positioning: an engineering tool to fit FP32-master training into 8 GB, not a proven equivalent of full-parameter training.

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

### M2 single-slot async optimizer-state offload (Engine V0 micro-benchmark, 2026-12-25)

438M V3_B (b4 4-block plan/sample replay, 30 warmup + 200 timed steps, FP32 master + BF16 autocast, full pinned CPU m/v 3.507 GB), five memory-movement modes (implementation in `code/engine_v0.py`, full report in `docs/ENGINE_V0_M2.md`):

| Mode | Implementation | tok/s (timed) | Peak alloc MiB | Saving vs M0 | Median exposed wait | Verdict |
|---|---|---:|---:|---:|---:|---|
| M0 | All m/v on GPU | 6,130.8 | 6,000.0 | — | 0 | default when VRAM allows |
| M1 | Single-slot sync | 5,641.9 | 3,587.8 | 2,412.2 MiB (2.355 GiB) | 0 (serial cost ~94 ms/step) | only 92.0% throughput, rejected |
| **M2** | **Single-slot async** | **6,147.3** | **3,587.8** | **2,412.2 MiB (-40.2%)** | 0\* | **recommended memory-saving mode (saves ≥1.5 GiB, ≥95% throughput)** |
| M3 | Double-slot prefetch | 6,249.9 | 4,519.9 | 1,480.1 MiB | 0 | below 1.5 GiB line; speed candidate |
| M4 | M3 + GC disabled | 3,322.0 | 6,362.5 | worse | 0 | disabling GC is 54% slower, rejected |

Notes & limitations (\* exposed-wait column invalid due to missing `enable_timing`; re-measurement needed; see Errata):
- M2 stores inactive banks' m/v in pinned CPU memory and uses a dedicated copy stream for single-slot async H2D/D2H; average ~0.80 GB/step (185 GB over 230 steps incl. flush), copies overlap compute (median exposed wait 0)
- **It is a 200-step throughput/VRAM benchmark, not a long-run quality validation**; numerics are not bit-identical to M0 (438M weights max_abs≈0.010–0.0125, mean≈2.7–4.0e-4; m/v max≈0.004–0.0087 — floating/optimizer-path nondeterminism scale; M0 repeat-noise floor not measured, recommended next step)
- CPU side needs full pinned m/v (~3.5 GB system RAM for 438M)
- Tiny-model M0–M3 weight/m/v checks are bit-identical (0.0); standalone benchmark/verification scripts are `bench_rotate_m2.py` / `verify_rotate_m2.py` (also included in `code/`)

## 4. Function-preserving width growth (300M → 438M without retraining)

`model_v3.py` provides `split_ffn_inplace` / `merge_ffn_inplace` (zero-padded split/merge aligned to head/hidden dims), used by the progressive-width experiments in `psa_stage1.py`:

- Old base: 24-layer FFN width 2816 (pretrained on 1B tokens). Expansion has two channel classes: (1) copies/splits of old channels (contribution splitting, mathematically exactly function-preserving); (2) remaining new channels when extra > old_h (zero_new channels): **gate/up randomly small-initialized** (symmetry breaking, avoids dead units), **only new down columns zero**. Since output = down·h, zero down columns leave the function unchanged. Measured after expansion: `loss_diff = 0.0`, top-1/top-5 agreement 1.0 (single float measurement, not bitwise identity). Our 300M→438M has extra=dup, zero_new=0, so it did not use the random-init branch.
- Same family as Net2Net (Chen et al., ICLR 2016), LiGO (Wang et al., ICML 2023), Progressive Growing: expand losslessly first, then continue training.
- **The zero-gradient dead-zone pitfall**: if new channels have gate, up AND down all zero, then silu(0)·0=0 and down columns are zero → those channels get zero gradient forever (not just the first step). `code/model_v3.py` is fixed to 'random small init for gate/up + zero new down columns': on step 1 the new down columns already get nonzero gradients, then gate/up follow; after a few hundred steps verify the new weights actually changed. Old all-zero code would leave a dead zone whenever zero_new>0.
- Limitations: re-measure memory/throughput after expansion (438M b4 is ~20% slower than 300M b4).

## 5. Other 8 GB engineering notes (details in `docs/8GB_VRAM_PLAYBOOK.en.md`)

- **Dynamic length bucketing + dynamic padding**: buckets ≤128 / 256 / 512 / 1024+, with different micro-batch caps per bucket.
- **SFT loss only on supervised tokens**: only compute LM-head logits/loss where `y != -100`; normalize loss by the number of supervised tokens.
- **Suspected Windows WDDM paging cliff**: watch throughput + power + actual `nvidia-smi memory.used`, not just `utilization.gpu`; keep ≥1 GB headroom for a 287M model.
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
│   ├── train_pretrain_fp32.py # FP32 master + BF16 autocast pretrainer (bucketing, resume checkpoints)
│   └── engine_v0.py           # M0–M4 sync/async optimizer-state offload reference (M2 async)
├── scripts/smoke_test.py     # 30s CPU smoke test: rotation freeze audit + expansion function-preservation/dead-zone check
└── docs/
    ├── ENGINE_V0_M2.md        # M2 async offload report (M0–M4 tables + numeric audit)
    ├── PSA_BANK_ROTATION(.en).md
    ├── 8GB_VRAM_PLAYBOOK(.en).md
    ├── CORPUS_PIPELINE(.en).md
    └── RELATED_WORK(.en).md
```

> Absolute local paths in `code/` were replaced with relative/default paths. You need your own tokenizer, `.bin` (uint16 token) data and CLI arguments to run them.


## ⚠️ Known issues & errata (after the 2026-12-28 source review)

1. **M2 "median exposed wait 0 ms" was a measurement bug and is NOT evidence of fully hidden copies**: `engine_v0.py` created `torch.cuda.Event()` without `enable_timing=True`, so `elapsed_time()` raised and was swallowed by `except: pass`; an empty list was reported as 0.0. Fixed in code (`enable_timing=True`; reports `None` + error samples when empty). **Throughput and peak-VRAM numbers come from independent timing and are unaffected**, but exposed wait must be re-measured in a fresh benchmark.
2. **PSA rotation timing scope**: the old `psa_rotate_fp32.py` ran `offload_bank()/restore_bank()` (synchronous CPU↔GPU copies) before `step_t0`, so with `--offload-optimizer` `tok_s_train_only` excluded transfer cost. It now reports both **tok_s_train_only (pure compute)** and **tok_s_e2e / wall_time_s (end-to-end incl. transfers, logging, saving)**. Our 300M/438M 4-bank results used no offload and are unaffected.
3. **Pretraining resume step off-by-one**: old `save_full()` stored the 0-based loop variable `step` in `ckpt["step"]` while `tokens_seen` corresponded to `step+1` → resuming repeated a step and misaligned LR/cursor. Fixed to store `st["step"]`, with automatic legacy-ckpt correction on resume (`tokens_seen == (start_step+1)*toks_per_step` → `start_step += 1`).
4. **Rotation weight checkpoints are not lossless resume checkpoints**: `final_fp32.pt` holds FP32 master weights only (no optimizer state/RNG/data cursor); report now includes `optimizer_state_saved: False` and a note.
5. **`--batch` in the rotation script**: `build_data()` fixes 4 samples/step (`sample_index[step][4]`), while the old token accounting used `batch×accum×seq` — wrong for non-default batch. The script now requires `batch×accum == 4` at startup and exits otherwise.
6. **M2 bank-level optimizer step counts**: each bank is a single flattened tensor, so every element in a bank shares the same optimizer `step` counter; `store.bank_step[bi]` records actual updates per bank and is written to the report for checking against the plan.
7. **Raw experiment data uploaded**: `results/raw/` contains `psa_rotate_fp32_*.json`, `rotate_m2_*.json` (incl. the 30-minute stability benchmark), `verify_rotate_m2.json`, and `ENGINE_V0_REPORT.md` (paths sanitized). **Not yet done**: same-condition BAdam / LISA baselines and time-to-equal-quality comparisons (future work).

## 8. References

See `docs/RELATED_WORK.en.md`.

## License

Apache-2.0 (see LICENSE). Third-party datasets and papers remain under their own licenses.
