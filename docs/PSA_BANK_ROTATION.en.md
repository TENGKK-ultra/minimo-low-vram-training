# PSA Bank Rotation (Partial FP32-Master Weight Rotation)

[**English**](PSA_BANK_ROTATION.en.md) | [中文](PSA_BANK_ROTATION.md)

## Idea

Training a 287M model (287,363,072 params) with **FP32 master weights** on an 8 GB GPU normally requires keeping everything resident (theoretical):
- FP32 master: **1.149 GB** (1.07 GiB, parameters only); BF16 compute weights (if a full copy is resident): 0.575 GB; FP32 gradients: 1.149 GB full (~0.287 GB with 1/4 bank active); AdamW first/second moments: 1.149 GB each (FP32); activations: ~1.8 GB at seq=1024, micro-batch 2; CUDA context + desktop: ~1.0–1.5 GB (not included in the 5.75 GB weights+grads+moments total above).

Exceeding 8 GB triggers Windows WDDM shared-memory paging: `utilization=98.8%` but `power=77.8 W` and throughput drops from 5,917 to 1,749 tok/s.

**PSA (Partial-Submodel Adaptation) rotation**: split parameters into `B` layer-wise banks; each step activates only one bank:

1. Inactive banks: `requires_grad=False`, `grad=None`, no optimizer update.
2. Active bank: normal forward/backward + AdamW step.
3. Every `rotate_every` steps, switch to the next bank in a random permutation.
4. Master weights stay FP32 throughout; compute uses BF16 autocast.

Benefits, stated precisely:
- **Forward still runs the full model**; frozen banks take part in forward and propagate input gradients, they just get no parameter gradients and no updates.
- **Gradients** are only allocated/computed for the active bank (~1/B) → the main memory saving.
- **Optimizer moments**: without `--offload-optimizer`, AdamW states are lazily created when a bank is first active and stay on GPU (after one full cycle, all banks have resident moments); with `--offload-optimizer`, inactive banks' moments live on CPU and only ~1/B stays on GPU (async variant: see `docs/ENGINE_V0_M2.md`, M2 saves 40.2% VRAM at 100.3% throughput).
- 1/4 of parameters are updated per step, so the **1.50× is a throughput/per-step speed gain** (expected), not proven quality equivalence; the 5M-token single-seed val difference (4.9618 vs 5.0147) is an early observation (loss still ≈5). Equal-budget / equal-time loss curves at 100M tokens × 3 seeds are not done yet.

## Implementation (`code/psa_rotate_fp32.py`)

- `bank_map(model, n_banks)`: `embed.weight` → bank 0, `norm.weight` → last bank, `blocks.{l}` split evenly by `round(i*nl/n_banks)`; asserts every parameter belongs to exactly one bank.
- `build_plan(n_banks, rotate_every, steps, seed)`: one `rng.permutation(n_banks)` per cycle, each bank held for `rotate_every` steps.
- Per step: freeze inactive bank params; unfreeze current bank; `loss.backward()`; `optimizer.step()`.
- **Numerical audit**: bit-exact equality of frozen params (`torch.equal`), NaN/Inf count = 0. Early per-step Python audits dropped throughput from ~6,400 to 2,254 tok/s; sampling 4–16 audits per group restores speed.
- `--offload-optimizer`: optional; inactive banks' AdamW states live in system RAM (64 GB), only active bank states are moved to GPU. Suggest rotation period ≥32 steps. For 300M/438M with 4 banks, offload is not needed (peak ~6,000 MB); reserved for larger models / full-parameter SFT.

## Measurements (seed 11, 5M tokens, lr 3e-4 warmup 50 cosine→0.1, 4×1024)

| Setup | banks | rotate_every | Time (s) | tok/s | Peak MB | val loss |
|---|---:|---:|---:|---:|---:|---:|
| RotFP32_300M_b4 | 4 | 1 | 649.1 | **7,698.5** | 4,056 | **4.96182** |
| RotFP32_300M_full | – | – | 976.3 | 5,118.6 | 5,217 | 5.01469 |
| RotFP32_438M_b16 | 16 | 1 | 1,244.5 | 4,015.3 | 5,598 | 4.94207 |
| RotFP32_438M_b4 (post-audit-fix, 200-step steady state) | 4 | 1 | – | 6,415.5 | 6,000 | 4.96293 |
| RotFP32_438M_b8 | 8 | 1 | 819.1 | 6,100.9 | 5,699 | 4.98997 |
| RotFP32_438M_b4_e32 | 4 | 32 | 809.3 | 6,174.6 | 6,000 | 5.01726 |

Takeaways (small-scale, preliminary):
- 300M rotation has 1.50× higher **throughput** than full-parameter training; 5M-token single-seed val 4.9618 vs 5.0147, but loss≈5 is early — **not a quality-equivalence claim**.
- 438M: 4 banks faster than 8/16; FP32-master fits within 8 GB (peak 6 GB).
- Rotation period 1 vs 32 shows no clear difference at 5M tokens; larger-scale validation (≥100M tokens, ≥3 seeds, loss vs equal time/tokens) still needed.
- The memory saving (300M: 5,217→4,056 MB, -22.3%) comes from ~1/B gradient memory, not fewer moments (unless `--offload-optimizer`).
