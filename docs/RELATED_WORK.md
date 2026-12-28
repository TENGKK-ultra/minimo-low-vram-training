# 相关工作与论文对照

[English](RELATED_WORK.en.md) | **中文**

## 低显存训练 / 分片与卸载

| 工作 | 机构/作者 | 与本项目关系 |
|---|---|---|
| **LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning**（Liu, Pi, Zhang, Diao, Pan 等，NeurIPS 2024）[arXiv:2403.17919](https://arxiv.org/abs/2403.17919) | — | 随机冻结大多数中间层做逐层重要性采样（Layerwise Importance Sampled AdamW），与我们的随机 bank 轮换最接近；区别：我们按固定层数均分为 bank、保留 FP32 master、并支持 bank 级优化器状态 CPU/异步卸载 |
| **BAdam: A Memory Efficient Full Parameter Optimization Method for Large Language Models**（Luo, Yu, Li，NeurIPS 2024）[论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/2c570b0f9938c7a58a612e5b00af9cc0-Paper-Conference.pdf) | 北京大学等 | 块坐标下降 + Adam，每次只优化一个块（全参数、内存高效）；区别：BAdam 关注微调、按块串行优化且不涉及异步 CPU 状态搬运；我们面向从零/续训与 8GB 消费级卡 |
| **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models**（Rajbhandari et al., SC 2020）[arXiv:1910.02054](https://arxiv.org/abs/1910.02054) / [DeepSpeed](https://github.com/microsoft/DeepSpeed) | Microsoft Research | 参数/梯度/优化器分片与 **ZeRO-Offload** 把状态放到 CPU 内存。我们的 `--offload-optimizer` 思路与之相近，但粒度是**单卡按层 bank**，不是跨卡分片 |
| **PyTorch FSDP** | Meta / PyTorch | 数据并行分片；单卡 8GB 场景不适用，仅作对照 |
| **GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection**（Zhao et al., ICML 2024）[arXiv:2403.03507](https://arxiv.org/abs/2403.03507) | Caltech 等 | 用低秩投影压缩梯度/优化器；我们保留全秩、每次只优化 1/B 参数块，实现更直接 |
| **ReLoRA: High-Rank Training Through Low-Rank Updates**（Lialin et al., 2023）[arXiv:2307.05695](https://arxiv.org/abs/2307.05695) | — | 低秩增量 + 周期性合并；思路同属“部分参数/低秩更新省显存”，但我们是精确子集全秩更新 |
| **LOMO: Low-memory Optimization**（Zhao et al., 2023）[arXiv:2306.09782](https://arxiv.org/abs/2306.09782) | — | 融合梯度与更新、不保存全量梯度；可与 bank 轮换叠加 |
| **8-bit Optimizers via Block-wise Quantization**（Dettmers et al., ICLR 2022）[arXiv:2110.02861](https://arxiv.org/abs/2110.02861) | University of Washington 等 | AdamW 状态量化省显存；我们的方案保留 FP32 状态但按 bank 分时驻留 |
| **Mixed Precision Training**（Micikevicius et al., ICLR 2018）[arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | Baidu / NVIDIA | FP32 master weights + BF16/FP16 计算的标准依据 |
| **Training Deep Nets with Sublinear Memory Cost**（Chen et al., 2016）[arXiv:1604.06174](https://arxiv.org/abs/1604.06174) | — | 激活重计算；我们的互补省显存手段 |

## 宽度扩展 / 渐进训练

| 工作 | 与本项目关系 |
|---|---|
| **Net2Net: Accelerating Learning via Knowledge Transfer**（Chen et al., ICLR 2016）[arXiv:1511.05641](https://arxiv.org/abs/1511.05641) | 函数保持式扩容（复制/拆分神经元 + 小噪声） |
| **LiGO: Learning to Grow Pretrained Models**（Wang et al., ICML 2023）[arXiv:2306.02098](https://arxiv.org/abs/2306.02098) | 学习线性增长算子做无损扩容；我们的 `split_ffn_inplace/merge_ffn_inplace` 是零填充拆分/合并的简化实现，实测扩容瞬间 loss/logits 不变 |
| **Progressive Growing of GANs**（Karras et al., ICLR 2018）[arXiv:1710.10196](https://arxiv.org/abs/1710.10196) | 渐进增加模型规模的早期代表（不同领域） |

## 小模型与语料配方

| 工作 | 与本项目关系 |
|---|---|
| **FineWeb / FineWeb-Edu**（HuggingFace, 2024）[FineWeb arXiv:2406.17557](https://arxiv.org/abs/2406.17557) / [fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 网页数据清洗与教育质量分级；我们科普/百科桶的清洗与筛选思路参考 |
| **SmolLM / SmolLM2**（HuggingFace）[SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) / [smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | 小模型大量 token 训练 + 合成 SFT（包含约 2k 条简单日常对话以改善寒暄/身份/话题），我们用其部分子集做 SFT 对照实验 |
| **MiniMind**（jingyaogong）[GitHub](https://github.com/jingyaogong/minimind) / [minimind-3](https://huggingface.co/jingyaogong/minimind-3) | 个人开发者的低成本从零训练项目；工程链路参考；实测 64M 对话版同样存在身份幻觉、寒暄啰嗦、算术不稳，提示不能把“参考配方”当成功标准 |
| **LCCC**（清华大学 CoAI）[OpenDataLab/LCCC](https://huggingface.co/datasets/OpenDataLab/LCCC) | 中文日常对话语料（用于真实对话桶） |
| **OpenStax**（Rice University, CC-BY-4.0）[openstax.org](https://openstax.org) | 公民/历史/科学教材 |
| **Project Gutenberg** [gutenberg.org](https://www.gutenberg.org) | 公版经典文学/历史/政治哲学 |
| **OpenHermes / UltraChat / OASST1** 等（HuggingFace） | 公开英文对话/指令 SFT 素材（我们只使用许可清晰的公开版本） |

## 声明

本仓库只分享训练工程技术与语料方法；不包含任何第三方模型权重、受版权保护的文本或真实用户对话数据。
