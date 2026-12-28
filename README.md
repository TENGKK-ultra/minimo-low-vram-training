# 低显存低算力显卡训练 AI 模型加速方式（8GB 显卡 FP32 主权重训练实践）

**MINIMO · Low-VRAM Training Playbook**：分区 FP32 主权重轮换（吞吐 1.50×）· 优化器状态 CPU 卸载（M2 单槽异步卸载省显存 40.2%）· 无损宽度扩展 300M→438M · 8GB 显存实战数据

🌐 [中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> 一套在 **RTX 4060 Ti 8GB** 上从零训练 287M 中文小模型时总结的低显存训练工程实践：
> **分区 FP32 主权重轮换（PSA / Bank Rotation）**、**优化器状态 CPU 卸载（显存搬运）**、
> **函数保持式宽度扩展（300M → 438M）**、以及 8GB 卡上的显存/吞吐实测数据。

> ⚠️ 这是实验性工程记录，不是论文；数值来自个人小规模对照实验（seed 有限、评测集较小），
> 结论以“可复现的思路 + 实测现象”为主，欢迎验证和改进。

## ⚡ 最值得看的速度数据（TL;DR）

- **PSA 分区轮换（4 banks）——吞吐 1.50×**：300M 模型 **7,698.5 tok/s vs 全参 5,118.6 tok/s**（相同 5M token 预算、单 seed）；val loss 4.9618 vs 5.0147。注意：① 这是**每步速度/吞吐**提升（每步只更新 1/4 参数，快是预期的）；② 5M token 时 loss≈5 还很早期，**不能据此说质量等价**；③ 同算力/同 token 预算的 loss 对比、100M token × 3 seeds 尚未做（列为后续工作）
- **M2 单槽异步优化器状态卸载（Engine V0，438M，30 预热+200 计时步）**：峰值显存 **6,000.0 → 3,587.8 MiB（-40.2%，省 2.355 GiB）**，吞吐 **6,130.8 → 6,147.3 tok/s（100.3%，基本无损）**，「暴露拷贝等待中位 0 ms」← ⚠️ 旧测量有 bug（Event 未开 enable_timing，见勘误），吞吐/显存数字不受影响。仅为 200 步基准、**未做长期训练质量验证**；数值与 M0 非逐位一致（权重 max_abs≈0.0116、m/v max≈0.0082，属浮点/优化器路径非确定性量级；M0 重复噪声底线尚未测）
- **438M FP32 master 装进 8GB 卡**：PSA 4 banks 稳态 **6,415 tok/s**、峰值 **6,000 MB**（无需卸载）
- **8GB 卡最大坑（疑似 WDDM 显存换页）**：600M 模型出现「利用率 98.8%、功耗仅 77.8W、吞吐 1,749 tok/s」（同配置 440M 为 5,917 tok/s）；**疑似** Windows WDDM 共享显存换页/驱逐，无直接换页监控证据（依据为利用率/功耗/吞吐异常组合）→ 8GB 卡预留 ≥1GB 显存
- **无损扩宽 300M→438M（零重训）**：数学上函数保持（新增 down 列为 0）；该次实测扩容后 loss_diff=0.0、top-1/top-5 一致率 1.0（单次浮点测量，非位级恒等）。300M→438M 的 extra=dup，没有零初始化通道；仓库代码已修复 zero_new>0 情形：gate/up 随机小初始化、仅 down 新列为 0，避免零梯度死区

---

## 1. 为什么做这个

在 8GB 消费级显卡上做 **FP32 主权重**（不是纯 BF16 训练）训练，显存账很紧：

| 项目 | 287M 模型（287,363,072 参数，理论值） |
|---|---|
| FP32 主权重 | **1.149 GB**（1.07 GiB，参数本体） |
| BF16 计算权重（若驻留完整副本） | 0.575 GB（0.535 GiB；不一定始终作为完整副本驻留） |
| FP32 全参梯度 | 1.149 GB（只激活 1/4 bank 时约 0.287 GB） |
| AdamW 一阶动量（FP32） | 1.149 GB |
| AdamW 二阶动量（FP32） | 1.149 GB |
| 激活（seq=1024, micro-batch 2） | ~1.8 GB（随 batch/seq 变化） |
| CUDA context + 桌面（Windows WDDM） | ~1.0–1.5 GB |

> 理论合计（权重+全参梯度+一/二阶动量，**不含激活、缓存、CUDA context 与临时张量**）≈ **5.75 GB**（1.149×5 + 少量）。实际峰值还取决于是否开梯度 checkpoint、是否启用优化器状态卸载、以及 BF16 计算权重是否常驻。

当 600M 参数模型在 8GB 卡上训练时，实测出现**“利用率 98.8% 但功耗只有 77.8W、吞吐暴跌到 1,749 tok/s”**的断崖（同配置 440M 是 5,917 tok/s）。这**疑似**是 Windows WDDM 共享显存换页/驱逐导致的“假高利用率”（依据是利用率、功耗、吞吐的异常组合；未做直接换页监控），是 8GB 卡最需要避免的情况。

## 2. 核心技术：分区 FP32 主权重轮换（PSA / Bank Rotation）

**核心思想**：不把整个模型都放进一步优化，而是把参数按层分成 `banks` 个区块，每步只解冻/优化**当前激活的一个区块**，其余区块 `requires_grad=False`、不产生梯度、不更新；按固定或随机顺序轮换。

- 主权重全程保持 FP32；计算用 BF16 autocast
- **前向仍跑完整模型**：冻结 bank 也参与前向计算与输入梯度传递（上游层的梯度要经过冻结层回传）；冻结 bank 只是**不求参数梯度、不被更新**
- **梯度**只为激活 bank 计算/保存（约 1/B）；**优化器动量**：不带 `--offload-optimizer` 时，AdamW 状态在某个 bank 首次激活时惰性创建并常驻 GPU（4 个 bank 轮换过后全部常驻）；带 `--offload-optimizer` 时非激活 bank 的动量放 CPU，GPU 只保留激活 bank 的约 1/B
- 300M 4-bank 轮换 vs 全参的显存差（5,217→4,056 MB，-22.3%）**主要来自梯度的减少**（全参梯度 1.15 GB → 1/4），不是动量减少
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

- 轮换比全参 **吞吐快 1.50×**（每步只更新 1/4 参数，速度提升本身是预期的）；同 5M token 预算下 val loss 4.9618 vs 5.0147 略低，但 loss 仍在 5 左右、仅单 seed，**不能据此下“质量等价/更优”结论**
- 438M 模型（FP32 主权重 + 4 banks，8GB 卡）：稳态 **6,415 tok/s**、峰值 **6,000 MB**；16 banks 反而不如 4 banks（切换/调度开销增大）
- 公平对比应看**相同训练时间或相同 token 预算下的 loss 曲线**，并至少在 100M token、3 个 seed 上重复（尚未做，列为后续工作）。当前定位：8GB 卡上跑得动 FP32 主权重的工程手段，而非已证明与全参训练等价的方案。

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

### M2 单槽异步优化器状态卸载（Engine V0 小规模验证，2026-12-25）

在 438M V3_B（b4 4-block plan/样本回放，30 预热 + 200 计时步，FP32 主权重+BF16 autocast，全量 pinned CPU m/v 3.507 GB）上对比五种显存搬运模式（实现见 `code/engine_v0.py`，完整报告见 `docs/ENGINE_V0_M2.md`）：

| 组 | 实现 | tok/s（计时） | 峰值 alloc MiB | 相对 M0 节省 | 暴露等待中位 ms | 结论 |
|---|---|---:|---:|---:|---:|---|
| M0 | 全 GPU m/v | 6,130.8 | 6,000.0 | — | 0 | 显存足够时默认 |
| M1 | 单槽同步 | 5,641.9 | 3,587.8 | 2,412.2 MiB（2.355 GiB） | 0（串行代价 ~94 ms/步） | 吞吐仅 92.0%，不采用 |
| **M2** | **单槽异步** | **6,147.3** | **3,587.8** | **2,412.2 MiB（-40.2%）** | 0\* | **推荐省显存方案（达标：省≥1.5GiB 且吞吐≥95%）** |
| M3 | 双槽预取 | 6,249.9 | 4,519.9 | 1,480.1 MiB | 0 | 省显存未达线，作速度候选 |
| M4 | M3+关闭 GC | 3,322.0 | 6,362.5 | 变差 | 0 | 无 GC 反而慢 54%，拒绝 |

要点与局限（\* 旧版 exposed-wait 列因 Event 未开 `enable_timing` 无效，修复后需重跑；见 Errata）：
- M2 用 pinned CPU 存放非激活 bank 的 m/v，并用独立 copy stream 做单槽异步 H2D/D2H；每步平均搬运 ≈0.80 GB（总 185 GB/230 步，含 flush），复制基本与计算重叠（暴露等待中位 0）
- **只是 200 步吞吐/显存基准，不是长期训练质量验证**；数值与 M0 非逐位一致（438M 上权重 max_abs≈0.010–0.0125、mean≈2.7–4.0e-4；m/v max≈0.004–0.0087，属浮点/优化器路径非确定性量级；M0 重复噪声底线尚未测，建议后续补 M0 复跑并设容差）
- CPU 侧需全量 pinned m/v（438M 约 3.5 GB 系统内存）
- 还有 tiny 模型 M0–M3 权重/m/v 逐位一致（0.0）的正确性检查，以及 `bench_rotate_m2.py`/`verify_rotate_m2.py` 的独立基准与验证脚本（见 `code/`）

## 4. 函数保持式宽度扩展（300M → 438M，不重训）

`model_v3.py` 提供 `split_ffn_inplace` / `merge_ffn_inplace`（对齐 head_dim / 隐藏维度的零填充拆分与合并），配合 `psa_stage1.py` 的渐进宽度实验：

一、旧基座 24 层 FFN 宽度 2816（已学过 1B token）；扩容分两类通道：(1) 复制/拆分旧通道（贡献拆分，数学上函数严格保持）；(2) 剩余新增通道（extra > old_h 时的 zero_new 通道）：**gate/up 随机小初始化**（打破对称、避免死区）、**仅 down 新列置 0**。因为输出 = down·h，down 列为 0 使函数输出不变。扩容后实测 `loss_diff = 0.0`、top-1/top-5 一致率 1.0（单次浮点测量，不代表位级恒等）。本项目 300M→438M 的 extra=dup，zero_new=0，因此没有走随机初始化分支
- 与 Net2Net（Chen et al., ICLR 2016）、LiGO（Wang et al., ICML 2023）、Progressive Growing 思路同源：先无损扩容，再继续训练新宽度
- **零梯度死区的坑**：如果新增通道的 gate、up、down 全置 0，则 silu(0)·0=0 且 down 列为 0，该通道梯度永远为 0（不只是第一步）。仓库 `code/model_v3.py` 已修正为“gate/up 随机小初始化 + down 新列 0”：第 1 步 down 新列即有非零梯度，随后 gate/up 也获得梯度；训几百步后应检查新权重确实变化。若使用旧版全零初始化代码，zero_new>0 的扩容会有死区
- 局限：扩容后显存/吞吐要重新实测（438M b4 比 300M b4 慢约 20%）

## 5. 8GB 卡上的其他工程经验（详见 `docs/8GB_VRAM_PLAYBOOK.md`）

- **动态长度分组 + 动态 padding**：按 token 长度分桶（≤128 / 256 / 512 / 1024+）设不同 micro-batch 上限，短样本批量更大
- **只在监督位置计算 logits/loss**（SFT）：只对 `y != -100` 的位置算语言模型 loss，省去 prompt 位置的 LM head 计算
- **token 归一化 loss**：`loss` 按批内有效监督 token 数归一化，而非按样本平均
- **疑似 Windows WDDM 共享显存换页的“假高利用率”**：`utilization.gpu` 高不代表在算；同时看功耗/吞吐/`nvidia-smi` 实际已用显存；8GB 卡上 287M 训练峰值 4–6GB 是安全区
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
│   ├── engine_v0.py           # M0–M4 单槽/双槽 同步/异步优化器状态卸载参考实现（M2 异步）
│   └── train_pretrain_fp32.py # FP32 master + BF16 autocast 预训练（动态分桶/分钟级 checkpoint/断点续训）
├── scripts/smoke_test.py     # 30 秒 CPU 冒烟测试：轮换冻结审计 + 扩宽函数保持/非死区检查
└── docs/
    ├── ENGINE_V0_M2.md        # M2 异步卸载报告（M0–M4 全表与数值审计）
    ├── PSA_BANK_ROTATION.md   # 轮换训练原理、实验结果、审计方法
    ├── 8GB_VRAM_PLAYBOOK.md   # 8GB 显存账、WDDM 换页现象、硬件与调优记录
    ├── CORPUS_PIPELINE.md     # 语料来源/授权/清洗/配比与相关公开数据集
    └── RELATED_WORK.md        # 论文与开源项目对照（带链接）
```

> `code/` 里的脚本为便于阅读，已把本机绝对路径替换为相对/默认路径；跑起来需要按你的数据目录调整参数、准备 tokenizer 与 `.bin`（uint16 token）数据。


## ⚠️ 已知问题与勘误（Errata，2026-12-28 源码复审后修正）

1. **M2 「暴露等待中位 0 ms」是测量 bug，不能作为“传输完全隐藏”的证据**：`engine_v0.py` 中 `torch.cuda.Event()` 未传 `enable_timing=True`，`elapsed_time()` 抛异常被 `except: pass` 吞掉，列表为空时报告函数返回 0.0。代码已修复（`enable_timing=True`，无样本时输出 `None` 并记录错误）；**吞吐与峰值显存数字来自独立计时，不受影响**，但暴露等待需重跑基准才能重新给出。
2. **轮换脚本的计时口径**：旧版 `psa_rotate_fp32.py` 把 `offload_bank()/restore_bank()`（含同步 CPU↔GPU 拷贝）放在 `step_t0` 之前，开启了 `--offload-optimizer` 时 `tok_s_train_only` 会漏掉搬运开销。已改为同时报告 **tok_s_train_only（纯计算）** 与 **tok_s_e2e / wall_time_s（含搬运、日志、保存等端到端）**。本项目 300M/438M 的 4-bank 轮换结果未开 offload，不受影响。
3. **预训练断点恢复的 step 索引偏差**：旧版 `save_full()` 把 0-based 循环变量 `step` 存入 `ckpt["step"]`，而 `tokens_seen` 是已完成步数 `step+1` → 恢复时重复一步、LR/游标错位。已修为保存 `st["step"]`，并在恢复时对旧断点自动校正（`tokens_seen == (start_step+1)*toks_per_step` 时 `start_step += 1`）。
4. **轮换脚本的权重 checkpoint 不是无损续训断点**：`final_fp32.pt` 只含 FP32 master 权重，不含优化器状态/RNG/数据游标（报告已加 `optimizer_state_saved: False` 字段与说明）。
5. **轮换脚本 `--batch` 参数**：`build_data()` 固定每步 4 个样本（`sample_index[step][4]`），旧代码按 `batch×accum×seq` 记账，非默认 batch 时 token 统计会错。现已在入口强制 `batch×accum == 4`（不符直接报错退出）。
6. **M2 的 bank 级优化器步数**：每个 bank 是一个扁平化单张量，同 bank 内所有元素的 optimizer `step` 计数天然相同；`store.bank_step[bi]` 记录每 bank 实际更新次数并在报告中输出，可与 plan 中该 bank 的出现次数核对。
7. **原始实验数据已上传**：`results/raw/` 下放了 `psa_rotate_fp32_*.json`、`rotate_m2_*.json`（含 30 分钟稳定性基准）、`verify_rotate_m2.json`、`ENGINE_V0_REPORT.md`（路径已脱敏），方便独立分析；**尚未做**：同条件 BAdam / LISA 对照、达到相同质量所需时间对比（均列为后续工作）。

## 8. 引用与链接（相关论文/项目）

见 `docs/RELATED_WORK.md`。如果这个仓库对你有帮助，欢迎 Star / Issue 交流。

## License

Apache-2.0（见 LICENSE）。第三方数据集与论文各自遵循其原始许可。
