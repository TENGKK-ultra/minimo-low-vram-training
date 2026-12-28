# Related Work & Papers

[**English**](RELATED_WORK.en.md) | [中文](RELATED_WORK.md)

## Low-VRAM training / sharding & offload

| Work | Affiliation | Relation to this repository |
|---|---|---|
| **LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning** (Liu, Pi, Zhang, Diao, Pan et al., NeurIPS 2024) [arXiv:2403.17919](https://arxiv.org/abs/2403.17919) | — | Randomly freezes most middle layers via layerwise importance sampling (Layerwise Importance Sampled AdamW); closest to our random bank rotation. Differences: ours uses fixed equal-layer banks, keeps FP32 master weights, and supports bank-wise optimizer-state CPU/async offload |
| **BAdam: A Memory Efficient Full Parameter Optimization Method for Large Language Models** (Luo, Yu, Li, NeurIPS 2024) [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/2c570b0f9938c7a58a612e5b00af9cc0-Paper-Conference.pdf) | Peking University et al. | Block coordinate descent + Adam, optimizing one block at a time (full parameters, memory-efficient). Differences: BAdam targets fine-tuning with sequential block updates and no async CPU state movement; ours targets from-scratch/continued pretraining on 8 GB consumer GPUs |
| **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** (Rajbhandari et al., SC 2020) [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) / [DeepSpeed](https://github.com/microsoft/DeepSpeed) | Microsoft Research | Shards params/grads/optimizer across ranks; **ZeRO-Offload** moves states to CPU RAM. Our `--offload-optimizer` is similar in spirit but single-GPU and layer-bank-grained |
| **PyTorch FSDP** | Meta / PyTorch | Data-parallel sharding; not applicable to one 8 GB GPU, listed for comparison |
| **GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection** (Zhao et al., ICML 2024) [arXiv:2403.03507](https://arxiv.org/abs/2403.03507) | Caltech et al. | Low-rank projection of gradients/optimizer; we keep full rank and optimize a 1/B parameter subset each step |
| **ReLoRA** (Lialin et al., 2023) [arXiv:2307.05695](https://arxiv.org/abs/2307.05695) | — | Low-rank updates + periodic merging; same family of partial/low-rank updates |
| **LOMO: Low-memory Optimization** (Zhao et al., 2023) [arXiv:2306.09782](https://arxiv.org/abs/2306.09782) | — | Fused gradient/update, no full gradients; combinable with bank rotation |
| **8-bit Optimizers via Block-wise Quantization** (Dettmers et al., ICLR 2022) [arXiv:2110.02861](https://arxiv.org/abs/2110.02861) | University of Washington et al. | Quantized AdamW states; we keep FP32 states but time-share them by bank |
| **Mixed Precision Training** (Micikevicius et al., ICLR 2018) [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | Baidu / NVIDIA | Rationale for FP32 master + BF16/FP16 compute |
| **Training Deep Nets with Sublinear Memory Cost** (Chen et al., 2016) [arXiv:1604.06174](https://arxiv.org/abs/1604.06174) | — | Activation checkpointing; complementary |

## Width growth / progressive training

| Work | Relation |
|---|---|
| **Net2Net: Accelerating Learning via Knowledge Transfer** (Chen et al., ICLR 2016) [arXiv:1511.05641](https://arxiv.org/abs/1511.05641) | Function-preserving expansion (copy/split neurons with small noise) |
| **LiGO: Learning to Grow Pretrained Models** (Wang et al., ICML 2023) [arXiv:2306.02098](https://arxiv.org/abs/2306.02098) | Learned linear growth operators; our `split_ffn_inplace/merge_ffn_inplace` is a simpler zero-padded split/merge with unchanged loss/logits at expansion |
| **Progressive Growing of GANs** (Karras et al., ICLR 2018) [arXiv:1710.10196](https://arxiv.org/abs/1710.10196) | Early progressive-scaling representative (different domain) |

## Small models & data recipes

| Work | Relation |
|---|---|
| **FineWeb / FineWeb-Edu** (HuggingFace, 2024) [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) / [fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Web cleaning and educational-quality filtering; reference for our science/encyclopedia buckets |
| **SmolLM / SmolLM2** (HuggingFace) [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) / [smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | Small-model training with huge token budgets + synthetic SFT (including ~2k simple everyday conversations); we use subsets for SFT ablations |
| **MiniMind** (jingyaogong) [GitHub](https://github.com/jingyaogong/minimind) / [minimind-3](https://huggingface.co/jingyaogong/minimind-3) | Personal low-cost from-scratch training project; engineering reference. Its 64M chat model still hallucinates identity, rambles in greetings, and is unstable at arithmetic — a reminder not to treat reference recipes as success criteria |
| **LCCC** (Tsinghua CoAI) [OpenDataLab/LCCC](https://huggingface.co/datasets/OpenDataLab/LCCC) | Chinese everyday dialogue |
| **OpenStax** (Rice University, CC-BY-4.0) [openstax.org](https://openstax.org) | Civic/history/science textbooks |
| **Project Gutenberg** [gutenberg.org](https://www.gutenberg.org) | Public-domain classics |
| **OpenHermes / UltraChat / OASST1** etc. (HuggingFace) | Public English dialogue/instruction SFT sources (only clearly licensed versions used) |

## Disclaimer

This repository shares engineering techniques and corpus methodology only. It contains no third-party model weights, copyrighted texts, or real user conversations.
