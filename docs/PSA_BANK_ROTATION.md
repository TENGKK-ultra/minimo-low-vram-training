# PSA 分区 FP32 主权重轮换（Bank Rotation）

[English](PSA_BANK_ROTATION.en.md) | **中文**

## 思路

在 8GB 显存上训练 287M 参数（287,363,072）、保留 **FP32 主权重**时，标准全参 AdamW 需要同时驻留（理论值）：
- FP32 master 权重：**1.149 GB**（1.07 GiB，参数本体）
- BF16 计算权重（若常驻完整副本）：0.575 GB
- FP32 梯度：全参 1.149 GB（只激活 1/4 bank 时 ~0.287 GB）
- AdamW 一/二阶动量：各 1.149 GB（FP32）
- 激活（seq=1024、micro-batch 2 时 ~1.8 GB）
- CUDA context + 桌面：~1.0–1.5 GB（不含在上面的权重+梯度+动量合计 5.75 GB 内）

很容易越过 8GB 物理显存触发 Windows WDDM 共享内存换页（表现为 `utilization=98.8%` 但 `power=77.8W`、吞吐从 5,917 掉到 1,749 tok/s）。

**PSA（Partial-Submodel Adaptation）轮换训练**：把参数按层分成 `B` 个 bank，每一步只“激活”一个 bank：

1. 非激活 bank：`requires_grad=False`、`grad=None`，优化器不更新
2. 激活 bank：正常前向/反向 + AdamW 更新
3. 每隔 `rotate_every` 步，按随机排列切换到下一个 bank
4. 全程 FP32 master 权重 + BF16 autocast 计算

收益与准确口径：
- **前向仍跑完整模型**；冻结 bank 参与前向和输入梯度回传，只是不求参数梯度、不更新。
- **梯度**只为激活 bank 分配/计算（约 1/B）→ 显存下降主因。
- **优化器动量**：不带 `--offload-optimizer` 时，AdamW 状态在 bank 首次激活时惰性创建并常驻 GPU（轮换过一轮后所有 bank 的动量都在 GPU）；带 `--offload-optimizer` 时非激活 bank 的动量在 CPU，GPU 只留约 1/B（异步搬运版本见 `docs/ENGINE_V0_M2.md`，M2 省显存 40.2%、吞吐 100.3%）。
- 每步只更新 1/4 参数，**1.50× 是吞吐/每步速度提升**（预期结果），不等于质量等价；5M token 单 seed 的 val 差异（4.9618 vs 5.0147）只是早期观察（loss 仍≈5），需 100M token × 3 seeds 的等预算/等时间 loss 曲线对比（未做）。

## 关键实现（`code/psa_rotate_fp32.py`）

- `bank_map(model, n_banks)`：`embed.weight`→bank0，`norm.weight`→最后 bank，`blocks.{l}` 按 `round(i*nl/n_banks)` 均分；断言所有参数恰好属于一个 bank
- `build_plan(n_banks, rotate_every, steps, seed)`：每轮 `rng.permutation(n_banks)`，每个 bank 连续 `rotate_every` 步
- 每步：
  - 冻结非激活 bank：`for p in bank_params: p.requires_grad = False; p.grad = None`
  - 激活当前 bank：`p.requires_grad = True`
  - `loss.backward()` → 只激活 bank 有梯度
  - `optimizer.step()`（优化器只持有激活参数或按 bank masks 更新）
- **数值审计**（必须做）：
  - 抽查冻结参数更新前后是否**位级相同**（`torch.equal`）
  - 统计非有限参数（NaN/Inf）为 0
  - 早期实验踩过坑：审计每步执行大量 Python 检查导致吞吐从 6,400 掉到 2,254 tok/s；改为低频抽查（每组 4–16 次）后恢复
- `--offload-optimizer`：可选，把非激活 bank 的 AdamW 状态放 CPU（64GB 内存），仅当前 bank 状态换入 GPU；轮换周期建议 ≥32 步以减少 PCIe 搬运。300M/438M 的 4-bank 轮换无需卸载即可放进 8GB（峰值 ~6,000MB），该选项主要为大模型/SFT 场景预留

## 实测（seed 11, 5M token, lr 3e-4 warmup50 cosine→0.1, 4×1024）

| 组 | banks | rotate_every | 训练秒 | tok/s | 峰值 MB | val 均值 |
|---|---:|---:|---:|---:|---:|---:|
| RotFP32_300M_b4 | 4 | 1 | 649.1 | **7,698.5** | 4,056 | **4.96182** |
| RotFP32_300M_full | - | - | 976.3 | 5,118.6 | 5,217 | 5.01469 |
| RotFP32_438M_b16 | 16 | 1 | 1,244.5 | 4,015.3 | 5,598 | 4.94207 |
| RotFP32_438M_b4 | 4 | 1 | 2,216.9 → 修复审计后 200 步稳态 6,415.5 | 6,415.5 | 6,000 | 4.96293 |
| RotFP32_438M_b8 | 8 | 1 | 819.1 | 6,100.9 | 5,699 | 4.98997 |
| RotFP32_438M_b4_e32 | 4 | 32 | 809.3 | 6,174.6 | 6,000 | 5.01726 |

结论（小规模初步）：
- 300M 上轮换比全参**吞吐**快 1.50×；5M token 单 seed 下 val 4.9618 vs 5.0147，但 loss≈5 属早期，**不能下质量等价结论**
- 438M 上 4 banks 比 8/16 banks 更快；b4 在 8GB 内可跑 FP32 master（峰值 6GB）
- 轮换周期 1 vs 32 步在 5M token 内差别不明显；更大规模（≥100M token、≥3 seeds、按相同时间或 token 预算比较 loss）需要继续验证
- 显存节省（300M：5,217→4,056 MB，-22.3%）来自梯度 ~1/B；不是动量减少（除非开 `--offload-optimizer`）
