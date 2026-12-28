# 低VRAM・低演算GPUでAIモデル学習を加速する方法（8GB GPUでのFP32マスター学習実践）

**MINIMO · Low-VRAM Training Playbook**: PSAバンクローテーション（1.50倍高速）・オプティマイザ状態のCPUオフロード・損失なしの幅拡張 300M→438M・8GB実測データ

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | **日本語** | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ 実験的なエンジニアリング記録であり、査読論文ではありません。数値は小規模な個人実験（シード少なめ／小さい評価セット）によるものです。再現可能なアイデアとして扱ってください。

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ 目を引く速度データ（TL;DR）

- **PSAバンクローテーション（4バンク）**：300Mモデルで **7,698.5 tok/s 対 全パラメータ 5,118.6 tok/s → 1.50倍高速**、val loss はむしろわずかに改善（4.9618 vs 5.0147）、ピークVRAM 4,056MB
- **438MのFP32マスターも8GBに収まる**：4バンクで定常 **6,415 tok/s**、ピーク **6,000MB**、CPUオフロード不要
- **8GBの罠**：600MモデルはWindows WDDMで **GPU使用率98.8%なのに消費電力77.8W・スループット1,749 tok/s**（共有メモリのページング。440Mは同条件で5,917 tok/s）→ VRAMに1GB以上の余裕を
- **損失なしの幅拡張 300M→438M**：拡張直後のlogits/loss差は0.0、top-1/top-5一致率1.0

## 1. 中核技術：PSAバンクローテーション

パラメータを層ごとに `B` 個のバンクへ分割し、各ステップで **現在のアクティブバンクだけ** を解凍して最適化します。他のバンクは `requires_grad=False`、勾配なし、更新なし。`rotate_every` ステップごとにランダム順でバンクを切り替えます。マスター重みは常にFP32、計算はBF16 autocast。

- 勾配・オプティマイザ状態は1/Bのみ → メモリ大幅減、スループット約1.50倍
- `--banks 4/8/16`、`--rotate-every N`
- `--offload-optimizer`：非アクティブバンクのAdamW状態をシステムRAM（64GB）に置き、アクティブ時のみGPUへ転送
- 数値監査：凍結パラメータのビット一致（`torch.equal`）とNaN/Inf数；毎ステップ監査は速度を約6,400→2,254 tok/sに落としたため、4–16回/グループの抜き取りに変更

### 実測結果（300M、FP32マスター、seed 11、5Mトークン、実効バッチ4×1024）

| 設定 | 時間(s) | tok/s | ピークVRAM | val loss |
|---|---:|---:|---:|---:|
| **ローテーション（4バンク）** | 649.1 | **7,698.5** | 4,056MB | **4.9618** |
| 全パラメータ | 976.3 | 5,118.6 | 5,217MB | 5.0147 |

438M（FP32マスター、4バンク、8GB）：**6,415 tok/s**、ピーク **6,000MB**。16バンクは4バンクより遅い。小規模な予備結果です。

## 2. オプティマイザ状態のCPUオフロード

- **GPU**：全重み、現在の勾配、アクティブバンクのAdamW状態
- **CPU（64GB）**：非アクティブバンクのAdamW状態。ローテーション時に交換
- 数十〜数百ステップごとにローテーションしてPCIe転送を償却；転送時間を必ず計上；独立な加速倍率を掛け算しない
- 8GBでは300M/438Mの4バンクは **オフロードなしで収まる**。オフロードはより大きいモデルや全パラメータSFT向け

### 関連手法との比較

| 手法 | 粒度 | 本手法との違い |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload（Microsoft） | ランク間シャーディング＋CPUオフロード | 単一GPU、層単位バンクの凍結・ローテーション |
| PyTorch FSDP | ランク間シャーディング | 単一8GB GPUには不適用 |
| GaLore / ReLoRA | 低ランク射影・低ランク更新 | フルランクを維持し部分集合を最適化 |
| LOMO | 全勾配を保存しない | バンクローテーションと併用可能 |
| Gradient checkpointing | 活性化再計算 | 補完的 |

## 3. 関数保存型の幅拡張（300M → 438M）

`model_v3.py` に `split_ffn_inplace` / `merge_ffn_inplace`（ゼロ埋め分割・結合）を実装。拡張直後のlogits/lossは不変（`loss_diff = 0.0`、top-1/top-5一致率1.0）。Net2Net（ICLR 2016）、LiGO（ICML 2023）、Progressive Growing と同じ系統。

## 4. 8GB向けメモ（詳細は英語docs）

- `utilization.gpu` が高くても実作業とは限らない：スループット＋電力＋`memory.used` を同時に監視
- 動的長さバケット＋動的パディング、SFTは監督トークンのみloss計算
- 完全なチェックポイント（重み＋オプティマイザ＋RNG＋データカーソル＋LR）を200–1,000ステップごと
- GPUを使うアプリ（ハードウェアアクセラレーションのブラウザ、抖音など）を閉じる：5k → 6.3k tok/s

## 5. コーパスパイプラインとリポジトリ構成

`docs/CORPUS_PIPELINE.en.md`、`docs/PSA_BANK_ROTATION.en.md`、`docs/8GB_VRAM_PLAYBOOK.en.md`、`docs/RELATED_WORK.en.md` を参照。

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## ライセンス

Apache-2.0。第三者のデータセット・論文はそれぞれの元のライセンスに従います。
