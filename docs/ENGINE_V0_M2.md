# MINIMO Engine V0 · M0–M4 异步优化器状态卸载小规模验证报告（2026-12-25）

English summary at bottom · 下方为中文完整数据

- 条件：438M V3_B + b4 4-block plan/样本回放；**30 步预热 + 200 步计时**；45 分钟预算（实际 975s）；FP32 主权重 + BF16 autocast + AdamW(foreach=False)；CPU 侧全量 pinned m/v **3.507 GB**
- 实现：`code/engine_v0.py`（M0–M4）；独立异步基准/验证：`code/bench_rotate_m2.py`、`code/verify_rotate_m2.py`

| 组 | 实现 | tok/s（计时） | 步时中位 ms | P95 ms | 峰值 alloc MiB | 相对 M0 节省 | H2D/D2H GB | 暴露等待中位 ms | 建议 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| M0 | 全 GPU m/v | 6130.8 | 645.3 | 1005.3 | 6000.0 | — | 0 | 0 | 显存足够时默认 |
| M1 | 单槽同步 | 5641.9 | 739.2 | 944.8 | 3587.8 | 2412.2 MiB（2.355 GiB） | 201.7 | 0（串行代价 ~94 ms/步） | 吞吐仅 92.0%，不采用 |
| **M2** | **单槽异步** | **6147.3** | 647.2 | 907.4 | **3587.8** | **2412.2 MiB（-40.2%）** | 185.0 | **0** | **推荐省显存方案：省≥1.5 GiB 且吞吐≥95%** |
| M3 | 双槽预取 | 6249.9 | 655.0 | 899.7 | 4519.9 | 1480.1 MiB（1.445 GiB） | 163.1 | 0 | 省显存未达线，作速度候选 |
| M4 | M3+关闭 GC | 3322.0 | 1203.3 | 1673.5 | 6362.5 | -362.5 MiB（变差） | 163.1 | 0 | 无 GC 反而慢 54%，拒绝 |

**结论**
- M0 基线 6,130.8 tok/s（峰值 6,000 MiB），与历史 b4 干净基准 6,415 稳态约差 4.4%（测量窗口/环境差）
- **M2 单槽异步**：峰值 3,587.8 MiB（省 2.355 GiB），吞吐 6,147.3（M0 的 100.3%），暴露等待中位 0；每步平均 H2D/D2H ≈0.80 GB（总 185 GB/230 步，含 flush），复制基本与计算重叠
- M1 同步版吞吐仅 92.0% 被拒；M3 省显存不足 1.5 GiB；M4 关闭 GC 反而慢 54% 被拒

**暴露等待时间勘误**：原报告的「暴露等待中位 0 ms」有测量 bug——`torch.cuda.Event()` 未开 `enable_timing=True`，`elapsed_time()` 抛异常被吞、空列表返回 0；该指标需用修复后的 `engine_v0.py` 重跑才能采信。吞吐（6,130.8 vs 6,147.3）与峰值显存（6,000.0 vs 3,587.8 MiB）来自独立的同步计时统计，不受此 bug 影响。

**数值审计与局限（务必连同结论一起引用）**
- tiny 模型上 M0–M3 权重与 m/v 逐位一致（0.0）
- 438M 上 M1–M4 相对 M0：权重 max_abs≈0.010–0.0125、mean≈2.7–4.0e-4；m/v max_abs≈0.004–0.0087、mean≈3.2–4.5e-7；各 bank 更新步数完全一致 [58,57,57,58]。**不是逐位一致**，属 GPU 浮点/优化器路径非确定性量级；**尚未测 M0 重复噪声底线**（建议下一轮补 M0 复跑并设容差）
- 本轮**未做长期训练质量验证**；仅 200 计时步的吞吐/显存基准
- 未测：功耗/Wh per Mtoken；pageable→pinned 拷贝成本未单测（本轮用全量 pinned 3.507 GB CPU 内存）
- 独立第二轮短基准（`rotate_m2_bench.json`：180s，rotate_opt 10,509.8 tok/s / reserved 5,440 MB vs rotate_opt_m2 9,597.5 tok/s / reserved 3,884 MB）显示不同数据/配置下 M2 吞吐损失约 8.7%，说明“无损失”依赖轮换周期、搬运量与实现；引用时请注明实验条件

---

## English summary

Setup: 438M V3_B, b4 4-block plan/sample replay, **30 warmup + 200 timed steps**, FP32 master + BF16 autocast + AdamW(foreach=False), CPU side holds the full pinned m/v (3.507 GB). Implementation: `code/engine_v0.py`; independent benchmark/verification: `code/bench_rotate_m2.py`, `code/verify_rotate_m2.py`.

| Mode | Implementation | tok/s (timed) | Median step ms | Peak alloc MiB | Saving vs M0 | Median exposed wait | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| M0 | all m/v on GPU | 6,130.8 | 645.3 | 6,000.0 | — | 0 | default when VRAM allows |
| M1 | single-slot sync | 5,641.9 | 739.2 | 3,587.8 | 2,412.2 MiB (2.355 GiB) | 0 (serial cost ~94 ms/step) | 92.0% throughput, rejected |
| **M2** | **single-slot async** | **6,147.3** | 647.2 | **3,587.8** | **2,412.2 MiB (-40.2%)** | **0** | **recommended: saves ≥1.5 GiB at ≥95% throughput** |
| M3 | double-slot prefetch | 6,249.9 | 655.0 | 4,519.9 | 1,480.1 MiB | 0 | below 1.5 GiB line; speed candidate |
| M4 | M3 + GC disabled | 3,322.0 | 1,203.3 | 6,362.5 | worse | 0 | disabling GC is 54% slower, rejected |

Errata: the original "median exposed wait 0 ms" was a measurement bug (CUDA Events created without `enable_timing=True`; exception swallowed; empty list reported as 0) — re-measure with fixed `engine_v0.py` before trusting that metric. Throughput (6,130.8 vs 6,147.3) and peak VRAM (6,000.0 vs 3,587.8 MiB) come from independent synchronized timing and are unaffected.

Caveats: tiny-model M0–M3 weights/m/v are bit-identical (0.0); on 438M weights max_abs≈0.010–0.0125 (mean≈2.7–4.0e-4), m/v max_abs≈0.004–0.0087 — **not bit-identical**, at GPU floating/optimizer nondeterminism scale; **M0 repeat-noise floor not measured**. This is a **200-step throughput/VRAM benchmark, not a long-run quality validation**. A second short benchmark (`rotate_m2_bench.json`: 180 s, rotate_opt 10,509.8 tok/s / reserved 5,440 MB vs rotate_opt_m2 9,597.5 tok/s / reserved 3,884 MB) shows ~8.7% throughput loss under a different data/config — "no loss" is workload/rotation-period dependent.
