# 8GB 显卡训练实战笔记（RTX 4060 Ti / Windows 11 / PyTorch 2.x）

[English](8GB_VRAM_PLAYBOOK.en.md) | **中文**

## 硬件与环境

- GPU：NVIDIA RTX 4060 Ti 8GB（Ada，88 TFLOPS BF16 标称）
- CPU：Intel i7-12700KF（8P+4E，20 线程），64GB DDR4-3600
- Windows 11 + WDDM 驱动（非 WSL/Linux，显存共享行为不同）
- PyTorch 2.14 + CUDA 13.0

## 显存账（287M 模型，seq=1024）

batch2 accum2 训练时 torch 统计：
- BF16 参数 548MB；FP32 梯度 ~1,096MB；AdamW 状态 ~1,096–2,190MB；激活 ~1,808MB
- 峰值 allocated ~4,548MB，`memory_reserved` ~4,694MB，整卡 nvidia-smi 已用（含 CUDA context+桌面）~6.0–6.4GB

## 最重要的一条：WDDM 共享显存换页的“假高利用率”

同一套训练代码，缩放模型：
- 440M：5,917 tok/s，`util_avg 98%`，整卡已用 6,736MB
- 600M：**1,749 tok/s**，`util_avg 98.8%`，但功耗只有 77.8W，整卡已用 7,680/8,188MB

`utilization.gpu` 高 ≠ 在干活：靠 8GB 上限时 Windows 会把显存页换到系统内存、GPU 空转等换页。
**实操建议**：同时看 吞吐、功耗、nvidia-smi `memory.used` 三个指标；8GB 卡上留 ≥1GB 余量（287M 峰值控制在 6GB 内）。

## 省显存/提速清单（按收益排序）

1. **分区 FP32 主权重轮换（PSA）**：见 `PSA_BANK_ROTATION.md`；FP32 master 不降精度也能 8GB 训练
2. **优化器状态 CPU 卸载**：`--offload-optimizer`，非激活 bank 动量放 64GB 内存；轮换周期 ≥32 步
3. **激活重计算**（gradient checkpointing）：省激活，代价 ~20–30% 速度
4. **动态长度分桶 + padding**：SFT 用按长度分桶（≤128/256/512/1024+）不同 batch 上限，减少 padding 浪费
5. **SFT 只在监督 token 计算 loss**：跳过 prompt 位置的 LM head；按有效 token 数归一化 loss
6. **断点续训**：完整保存（权重+优化器+RNG+数据游标+LR 调度+seed），每 200–1000 步；FP32 master 与 BF16 部署权重分开存
7. **系统层面**：训练进程绑 P 核、UI/后台绑 E 核；关掉抖音/浏览器硬件加速/其它占 GPU 程序（实测桌面 GPU 争用会让训练从 6.3k 掉到 5k tok/s）

## 精度选择（实测现象，仅供参考）

- 同一 200M-token SFT 阶段：FP32 主权重 + BF16 autocast 的 val 4.43 / 严格 33/100，纯 BF16 训练 val 4.71–4.76 / 严格 26/100（eval 集较小，属初步观察）；结论是**尽量保留 FP32 master**，用轮换/卸载解决显存问题
- 混合精度惯例参考 Micikevicius et al., ICLR 2018（见 RELATED_WORK）

## 超频（可选，未纳入默认）

- RTX 4060 Ti 默认功率上限 160W（max 176W）；训练时功耗 ~99W、温度 ~55°C 时不是功耗/温度瓶颈
- 温和超频（核心 +100~150MHz、显存 +1000~1500MT/s）理论 +5%~10%；8 天连续训练需做 WHEA/稳定性检查，仓库不默认开启
