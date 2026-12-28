# 低显存低算力显卡训练 AI 模型加速方式（8GB 显卡 FP32 主权重训练实践）

**MINIMO · Low-VRAM Training Playbook**：分区 FP32 主权重轮换（1.50× 加速）· 优化器状态 CPU 卸载 · 无损宽度扩展 300M→438M · 8GB 显存实战数据

🌐 [中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> 一套在 **RTX 4060 Ti 8GB** 上从零训练 287M 中文小模型时总结的低显存训练工程实践：
> **分区 FP32 主权重轮换（PSA / Bank Rotation）**、**优化器状态 CPU 卸载（显存搬运）**、
> **函数保持式宽度扩展（300M → 438M）**、以及 8GB 卡上的显存/吞吐实测数据。

> ⚠️ 这是实验性工程记录，不是论文；数值来自个人小规模对照实验（seed 有限、评测集较小），
> 结论以“可复现的思路 + 实测现象”为主，欢迎验证和改进。

## ⚡ 最值得看的速度数据（TL;DR）

- **分区 FP32 主权重轮换（4 banks）**：300M 模型 **7,698.5 tok/s vs 全参 5,118.6 tok/s → 1.50× 加速**，val loss 反而略好（4.9618 vs 5.0147），峰值显存 4,056 MB
- **438M FP32 master 也能塞进 8GB 卡**：4 banks 稳态 **6,415 tok/s**、峰值 **6,000 MB**（无需 CPU 卸载）
- **8GB 卡最大坑**：600M 模型在 Windows WDDM 下出现「利用率 98.8%、功耗仅 77.8W、吞吐 1,749 tok/s」的共享显存换页断崖（同配置 440M 为 5,917 tok/s）→ 8GB 卡预留 ≥1GB 显存
- **无损扩宽 300M→438M（零重训）**：扩容瞬间 logits/loss 差异 0.0、top-1/top-5 一致率 1.0

---

## 1. 为什么做这个

在 8GB 消费级显卡上做 **FP32 主权重**（不是纯 BF16 训练）训练，显存账很紧：

| 项目 | 287M 模型（FP32 master + BF16 autocast） |
|---|---|
| FP32 主权重 | ~2.19 GB（? 取决于是否分片/冻结，见下） |
| BF16 计算权重 | 548 MB |
| FP32 梯度 | 全参 ~1.1 GB；只激活 1/4 区块时 ~275 MB |
| AdamW 一/二阶动量（FP32） | 全参 ~2×参数；按区块激活时 ~1/4 |
| 激活（seq=1024, micro-batch 2） | ~1.8 GB |
| CUDA context + 桌面 | ~1.0–1.5 GB（Windows WDDM） |

当 600M 参数模型在 8GB 卡上训练时，实测出现**“利用率 98.8% 但功耗只有 77.8W、吞吐暴跌到 1,749 tok/s”**的断崖（同配置 440M 是 5,917 tok/s）——这是 Windows WDDM 共享显存换页/驱逐导致的“假高利用率”，是 8GB 卡最需要避免的情况。

## 2. 核心技术：分区 FP32 主权重轮换（PSA / Bank Rotation）

**核心思想**：不把整个模型都放进一步优化，而是把参数按层分成 `banks` 个区块，每步只解冻/优化**当前激活的一个区块**，其余区块 `requires_grad=False`、不产生梯度、不更新；按固定或随机顺序轮换。

- 主权重全程保持 FP32；计算用 BF16 autocast（FP32 master + BF16 compute，同混合精度训练惯例）
- 优化器只为当前激活区块创建/激活状态 → 梯度、动量都只占 1/`banks`
- 轮换粒度：`--banks 4/8/16`，轮换周期 `--rotate-every N`（每步 / 每 N 步切换一次）
- 可选 **优化器状态 CPU 卸载**（见第 3 节）

**实现要点**（见 `code/psa_rotate_fp32.py`）：

1. `bank_map(model, n_banks)`：按层号均分到各 bank，`embed.weight` 归 bank0，`norm.weight` 归最后 bank，所有参数恰好被覆盖一次（断言校验）。
2. `build_plan(...)`：每个循环对 bank 做一次随机排列，每个 bank 连续 `rotate_every` 步；支持 `rotate_every=1`（每步轮换）或几十/几百步（减少切换开销）。
3. 每步：冻结非激活 bank（`p.requires_grad=False`，清 `grad=None`），只对激活 bank 前向/反向；优化器 step 只更新激活参数。
4. 数值审计：对冻结参数在更新前后做**位级一致检查**，并检查非有限参数（NaN/Inf）数量——避免“看起来冻结了其实被 AdamW 的 weight decay 动了”这种隐蔽 bug。

### 实测结果（300M，FP32 主权重，seed 11，5M token，4×1024 有效 batch）

| 方案 | 训练秒 | tok/s | 峰值显存 | val loss |
|---|---:|---:|---:|---:|
| **Rotate（4 banks，随机轮换 1/4 参数/步）** | 649.1 s | **7,698.5** | 4,056 MB | **4.9618** |
| Full（全部参数更新） | 976.3 s | 5,118.6 | 5,217 MB | 5.0147 |

- 轮换比全参 **快 1.50×**，val loss 反而略好（4.9618 vs 5.0147）
- 438M 模型（FP32 主权重 + 4 banks，8GB 卡）：稳态 **6,415 tok/s**、峰值 **6,000 MB**；16 banks 反而不如 4 banks（切换/调度开销增大）
- 这些是小规模对照（5M token、单一 seed 为主）的初步结果；更大规模是否仍然等效需要更多验证——我们目前的做法是把它当作“8GB 卡上跑得动 FP32 主权重”的工程手段，而不是宣称它等价于全参大 batch 训练。

## 3. 显存搬运：优化器状态的 CPU 卸载（`--offload-optimizer`）

针对更宽的模型（例如 438M 全参 FP32，或 SFT 阶段），`psa_rotate_fp32.py` 里有可选开关：

- **GPU**：完整模型权重、当前训练梯度、当前激活 bank 的 AdamW 状态（一/二阶动量）
- **CPU 内存（64GB 系统内存）**：非激活 bank 的 AdamW 状态，轮换时与 GPU 上当前 bank 的状态交换
- 设计要点：
  1. 轮换周期应从每步切换到每几十/几百步，减少状态来回搬运次数（PCIe 带宽是瓶颈）
  2. PCIe 搬运时间必须计入吞吐；不要假设“轮换加速 1.50× × 局部 2.75×”能相乘（两者有重叠）
  3. 需验证“CPU 恢复后的参数更新”与纯 GPU 版本数值一致
- 在我们 8GB 卡上的实测：300M/438M 的 4-bank 轮换**不需要卸载**就能装下（峰值 ~6GB）；卸载主要留给更大模型或 SFT 全参场景。相关背景与思路记录在 `docs/8GB_VRAM_PLAYBOOK.md`。

**与业界方法的异同**

| 方法 | 粒度 | 省显存手段 | 与我们的区别 |
|---|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload（Microsoft） | 跨 data-parallel rank 分片参数/梯度/优化器；Offload 到 CPU/NVMe | 分片 + CPU 卸载 | 我们是**单卡、按层分 bank 的参数级冻结/轮换**，不为每卡保存全量副本，不依赖多卡 |
| PyTorch FSDP | 跨 rank 分片参数/梯度/优化器 | 分片 | 同上，单卡不适用 FSDP 分片 |
| GaLore / ReLoRA（低秩投影） | 对梯度/优化器做低秩投影或低秩增量 | 压缩状态 | 我们**保留全秩**，只每次优化子集；实现更简单，适合“8GB 卡上保留 FP32 master” |
| LOMO（low-memory optimization） | 融合梯度计算与参数更新、不保存全量梯度 | 不存梯度 | 我们仍保留梯度/动量，但按 bank 缩放；可叠加 |
| 激活重计算（Gradient Checkpointing） | 前向不存全部激活、反向重算 | 省激活 | 互补手段，可同时开启 |

## 4. 函数保持式宽度扩展（300M → 438M，不重训）

`model_v3.py` 提供 `split_ffn_inplace` / `merge_ffn_inplace`（对齐 head_dim / 隐藏维度的零填充拆分与合并），配合 `psa_stage1.py` 的渐进宽度实验：

- 旧基座 24 层 FFN 宽度 2816（已学过 1B token）；向更宽模型扩展时对原神经元做**函数保持的零初始化复制/拆分**，新增列初始化为 0 → 扩容瞬间 logits/loss 与旧模型一致（实测 `loss_diff = 0.0`，top-1/top-5 一致率 1.0）
- 与 Net2Net（Chen et al., ICLR 2016）、LiGO（Wang et al., ICML 2023）、Progressive Growing 思路同源：先无损扩容，再继续训练新宽度
- 局限：新增 gate/up 在第一步梯度可能为 0、需后续观察更新；扩容后显存/吞吐要重新实测（438M b4 比 300M b4 慢约 20%）

## 5. 8GB 卡上的其他工程经验（详见 `docs/8GB_VRAM_PLAYBOOK.md`）

- **动态长度分组 + 动态 padding**：按 token 长度分桶（≤128 / 256 / 512 / 1024+）设不同 micro-batch 上限，短样本批量更大
- **只在监督位置计算 logits/loss**（SFT）：只对 `y != -100` 的位置算语言模型 loss，省去 prompt 位置的 LM head 计算
- **token 归一化 loss**：`loss` 按批内有效监督 token 数归一化，而非按样本平均
- **Windows WDDM 共享显存换页的“假高利用率”**：`utilization.gpu` 高不代表在算；同时看功耗/吞吐/`nvidia-smi` 实际已用显存；8GB 卡上 287M 训练峰值 4–6GB 是安全区
- **数据加载与 UI/其他进程隔离**：训练绑 P 核、UI 后台绑 E 核；关掉吃 GPU 的桌面应用（抖音、浏览器硬件加速）可让 4060 Ti 从 ~5k 回到 ~6.3k tok/s
- **checkpoint 策略**：FP32 master 与 BF16 部署权重分开保存；完整断点（权重+优化器+RNG+数据游标+LR 调度）定期保存，断点续训后 LR/数据位置严格对齐

## 6. 语料管线（我们正在做的事）

完整说明见 `docs/CORPUS_PIPELINE.md`，这里只列要点：

- **三轴来源登记表**：每条来源独立记录 `可信度 / 训练价值 / 授权状态（cleared / platform_license / pending_rights / unknown_no_use）`；授权是硬闸门，高可信度不等于可训练
- **分层配比**：中文 85–90% / 英文 10–15%，内部再分 科普 / 对话 / 百科 / 文学 / 数学逻辑 / 历史人文 / 其他通用；
- **数据清洗**：逐文档 32-token shingle + 短文档精确哈希去重、模板/低质/拼接过滤、敏感信息（姓名/电话/身份证/API key/密码等）替换与复检、pending-rights 隔离不混入主训练
- **SFT 数据治理**：统计回答长度分布（现有公开 SFT 语料 97%+ 为 >256 token 的长 Markdown 清单回答 → 模型学会“列小作文”，这是我们要用短答比例实验修正的重点）
- **同类工作对照**：数据配方参考了 HuggingFace **FineWeb / FineWeb-Edu**（网页教育语料清洗与质量分级）、**SmolLM / SmolLM2 / smoltalk**（小模型配方与合成对话 SFT）、**MiniMind**（低成本从零训练链路）、**LCCC**（清华大学 CoAI 中文对话语料）；方法上的家族关系：
  - 数据分级 + 清洗 → 类似 FineWeb-Edu 的 educative quality classifier 路线
  - 小模型 + 大量 token + 分阶段 SFT → 类似 SmolLM2 的“小模型多吃数据”路线（我们的算力只有 8GB 桌面卡，量级完全不同）
  - 8GB 低显存轮换训练 → 与 ZeRO-Offload / GaLore / LOMO 同属低显存训练家族（见第 3 节表）

## 7. 仓库结构

```
.
├── README.md
├── LICENSE (Apache-2.0)
├── code/
│   ├── model_v2.py            # 287M 解码器 Transformer（RMSNorm/RoPE/GQA/QK-Norm/SwiGLU/滑窗+环形KV）
│   ├── model_v3.py            # 函数保持式宽度扩展（split/merge FFN inplace）
│   ├── psa_stage1.py          # PSA 公开子集自适应 Stage 1 训练脚本
│   ├── psa_rotate_fp32.py     # 分区 FP32 主权重轮换训练（banks / rotate-every / offload-optimizer）
│   └── train_pretrain_fp32.py # FP32 master + BF16 autocast 预训练（动态分桶/分钟级 checkpoint/断点续训）
└── docs/
    ├── PSA_BANK_ROTATION.md   # 轮换训练原理、实验结果、审计方法
    ├── 8GB_VRAM_PLAYBOOK.md   # 8GB 显存账、WDDM 换页现象、硬件与调优记录
    ├── CORPUS_PIPELINE.md     # 语料来源/授权/清洗/配比与相关公开数据集
    └── RELATED_WORK.md        # 论文与开源项目对照（带链接）
```

> `code/` 里的脚本为便于阅读，已把本机绝对路径替换为相对/默认路径；跑起来需要按你的数据目录调整参数、准备 tokenizer 与 `.bin`（uint16 token）数据。

## 8. 引用与链接（相关论文/项目）

见 `docs/RELATED_WORK.md`。如果这个仓库对你有帮助，欢迎 Star / Issue 交流。

## License

Apache-2.0（见 LICENSE）。第三方数据集与论文各自遵循其原始许可。
