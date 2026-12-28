# 8 GB GPU Training Playbook (RTX 4060 Ti / Windows 11 / PyTorch 2.x)

[**English**](8GB_VRAM_PLAYBOOK.en.md) | [中文](8GB_VRAM_PLAYBOOK.md)

## Hardware & environment

- GPU: NVIDIA RTX 4060 Ti 8 GB (Ada, ~88 TFLOPS BF16 dense nominal)
- CPU: Intel i7-12700KF (8P+4E, 20 threads), 64 GB DDR4-3600
- Windows 11 + WDDM driver (behaves differently from Linux/WSL)
- PyTorch 2.14 + CUDA 13.0

## Memory budget (287M model, seq=1024)

Theoretical (287,363,072 params):
- FP32 master **1.149 GB** (1.07 GiB); BF16 compute weights 0.575 GB (full copy)
- FP32 full gradients 1.149 GB (~0.287 GB with 1/4 bank active)
- AdamW first moment 1.149 GB + second moment 1.149 GB
- Weights + full grads + both moments ≈ 5.75 GB (excluding activations/caches/CUDA context/temporaries)
- Activations (seq=1024, micro-batch 2) ~1.8 GB; CUDA context + desktop ~1.0–1.5 GB

torch-reported numbers at batch2 × accum2: BF16 params 548 MB; FP32 grads ~1,096 MB; AdamW states counted ~1,096 MB (script accounting; two theoretical moments ~2.19 GB, see handover); activations ~1,808 MB; peak allocated ~4,548 MB, `memory_reserved` ~4,694 MB; whole-card `nvidia-smi` usage (CUDA context + desktop) ~6.0–6.4 GB

## Most important: the WDDM shared-memory "fake high utilization" cliff

Scaling the same training code:
- 440M: 5,917 tok/s, `util_avg 98%`, card used 6,736 MB
- 600M: **1,749 tok/s**, `util_avg 98.8%`, power only 77.8 W, card used 7,680 / 8,188 MB

High `utilization.gpu` ≠ doing useful work: near the 8 GB limit Windows pages VRAM to system RAM and the GPU idles waiting on paging. **Note: this is suspected WDDM shared-memory paging (inferred from utilization/power/throughput), no direct paging monitor was attached — not confirmed.**
**Rule of thumb**: always watch throughput + power + `nvidia-smi memory.used` together; keep ≥1 GB headroom on 8 GB cards.

## Memory/speed checklist (by impact)

1. **PSA bank rotation** — see `PSA_BANK_ROTATION.en.md`; fits FP32 master inside 8 GB (1.50× throughput; quality equivalence needs larger-scale validation)
2. **Optimizer-state CPU offload / M2 single-slot async** — `--offload-optimizer` or `code/engine_v0.py` (M2: 438M peak 6,000→3,587.8 MiB, -40.2%, throughput 6,130.8→6,147.3 tok/s, 200-step benchmark; see `ENGINE_V0_M2.md`); rotate ≥32 steps
3. **Gradient checkpointing** — saves activations at ~20–30% speed cost
4. **Dynamic length bucketing + padding** — length buckets ≤128/256/512/1024+ with per-bucket batch caps
5. **SFT loss only on supervised tokens** — skip LM-head on prompt tokens; normalize by supervised token count
6. **Resume checkpoints** — weights + optimizer + RNG + data cursor + LR schedule + seed every 200–1000 steps; FP32 master separate from BF16 deploy weights
7. **OS-level**: bind training and UI to disjoint CPU core sets; close GPU-consuming apps (WeChat/Douyin/hardware-accelerated browsers): measured 5k → 6.3k tok/s

## Precision observations (preliminary)

- Same 200M-token SFT stage: FP32 master + BF16 autocast gave val 4.43 / strict 33/100; pure BF16 training gave val 4.71–4.76 / strict 26/100 (small eval; preliminary). Keep FP32 master when possible and solve memory via rotation/offload.
- Mixed-precision conventions: Micikevicius et al., ICLR 2018 (see RELATED_WORK).

## Overclocking (optional, not default)

- RTX 4060 Ti default power limit 160 W (max 176 W); during training ~99 W / ~55 °C — not power/thermal-limited
- Mild OC (core +100–150 MHz, memory +1000–1500 MT/s) may give +5–10%; must check WHEA/stability over multi-day runs; not enabled by default.
