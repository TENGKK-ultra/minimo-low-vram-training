# KI-Modelltraining auf GPUs mit wenig VRAM und wenig Leistung beschleunigen (FP32-Master-Training auf 8 GB)

**MINIMO · Low-VRAM Training Playbook**: PSA-Bank-Rotation (1,50× schneller) · Auslagerung des Optimizer-Zustands auf die CPU · verlustfreies Breitenwachstum 300M→438M · echte 8-GB-Messungen

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | **Deutsch** | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ Experimentelles Ingenieurprotokoll, kein peer-reviewtes Paper. Die Zahlen stammen aus kleinen persönlichen Ablationen (wenige Seeds / kleine Evaluierungssets). Als reproduzierbare Ideen zu verstehen, nicht als endgültige Aussagen.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Kernzahlen (TL;DR)

- **PSA-Bank-Rotation (4 Banken)**: 300M-Modell **7.698,5 tok/s gegenüber 5.118,6 tok/s mit allen Parametern → 1,50× schneller**, mit etwas besserer Validierungs-Loss (4,9618 vs. 5,0147) bei 4.056 MB Spitzen-VRAM
- **Ein 438M-Modell mit FP32-Master passt in 8 GB**: 4 Banken, Dauerzustand **6.415 tok/s**, Spitze **6.000 MB**, ohne CPU-Auslagerung
- **Die 8-GB-Falle**: Ein 600M-Modell zeigte unter Windows WDDM **98,8 % GPU-Auslastung, aber nur 77,8 W und 1.749 tok/s** (Shared-Memory-Paging; 440M: 5.917 tok/s) → ≥1 GB VRAM frei halten
- **Verlustfreies Breitenwachstum 300M → 438M**: Logits-/Loss-Differenz 0,0 und Top-1/Top-5-Übereinstimmung 1,0 direkt nach der Erweiterung

## 1. Kerntechnik: PSA-Bank-Rotation

Parameter werden schichtweise in `B` Banken aufgeteilt. Pro Schritt wird nur die **aktive Bank** freigegeben und optimiert; die übrigen haben `requires_grad=False`, keine Gradienten, keine Updates. Die Banken rotieren in zufälliger Reihenfolge alle `rotate_every` Schritte. Master-Gewichte bleiben durchgehend FP32; die Berechnung nutzt BF16-Autocast.

- Gradienten und Optimizer-Momente nur für 1/B der Parameter → deutlich weniger Speicher und ~1,50× Durchsatz
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: AdamW-Momente inaktiver Banken liegen im System-RAM (64 GB) und werden beim Aktivieren getauscht
- Numerische Prüfung: bitgenaue Gleichheit eingefrorener Parameter (`torch.equal`) und NaN/Inf-Zählung; Prüfung bei jedem Schritt senkte den Durchsatz von ~6.400 auf 2.254 tok/s, daher Stichproben mit 4–16 Prüfungen pro Gruppe

### Gemessene Ergebnisse (300M, FP32-Master, Seed 11, 5M Tokens, effektive Batch 4×1024)

| Einstellung | Zeit (s) | tok/s | Spitzen-VRAM | val loss |
|---|---:|---:|---:|---:|
| **Rotation (4 Banken)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Vollständig | 976,3 | 5.118,6 | 5.217 MB | 5,0147 |

438M (FP32-Master, 4 Banken, 8 GB): **6.415 tok/s**, Spitze **6.000 MB**; 16 Banken waren langsamer als 4. Vorläufige Kleinskalenergebnisse.

## 2. CPU-Auslagerung des Optimizer-Zustands

- **GPU**: vollständige Gewichte, aktuelle Gradienten, AdamW-Zustände der aktiven Bank
- **CPU (64 GB)**: AdamW-Zustände inaktiver Banken, bei Rotation ausgetauscht
- Alle Dutzenden/Hunderte Schritte rotieren, um PCIe-Transfers zu amortisieren; Transferzeit einrechnen; unabhängige Beschleunigungen nicht multiplizieren
- Auf 8 GB passen 300M/438M mit 4 Banken **ohne Auslagerung**; Auslagerung ist für größere Modelle oder vollparametrisches SFT gedacht

### Vergleich mit verwandten Verfahren

| Verfahren | Granularität | Unterschied zu unserem |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Sharding über Ranks + CPU-Offload | Einzel-GPU, schichtweise Banken mit Einfrieren/Rotation |
| PyTorch FSDP | Sharding über Ranks | Für eine einzelne 8-GB-GPU nicht anwendbar |
| GaLore / ReLoRA | Niedrigrang-Projektion/-Updates | Wir behalten vollen Rang und optimieren eine Teilmenge |
| LOMO | Keine vollständigen Gradienten | Mit Bank-Rotation kombinierbar |
| Gradient Checkpointing | Aktivierungs-Neuberechnung | Ergänzend |

## 3. Funktionserhaltendes Breitenwachstum (300M → 438M)

`model_v3.py` bietet `split_ffn_inplace` / `merge_ffn_inplace` (Teilen/Zusammenführen mit Null-Auffüllung): Bei der Erweiterung bleiben Logits/Loss unverändert (`loss_diff = 0.0`, Top-1/Top-5-Übereinstimmung = 1.0). Gleiche Familie wie Net2Net (ICLR 2016), LiGO (ICML 2023), Progressive Growing.

## 4. Hinweise für 8 GB (siehe englische Docs)

- Hohe `utilization.gpu` bedeutet keine nützliche Arbeit: Durchsatz + Leistung + `memory.used` gemeinsam beobachten
- Dynamisches Längen-Bucketing; SFT-Loss nur auf überwachten Tokens
- Vollständige Checkpoints (Gewichte + Optimizer + RNG + Daten-Cursor + LR) alle 200–1.000 Schritte
- GPU-hungrige Apps schließen (beschleunigte Browser, Douyin): 5k → 6,3k tok/s

## 5. Korpus-Pipeline und Repo-Struktur

Siehe `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Lizenz

Apache-2.0. Dritt-Datasets und Paper behalten ihre ursprünglichen Lizenzen.
