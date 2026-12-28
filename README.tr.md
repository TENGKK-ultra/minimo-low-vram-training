# Düşük VRAM'li ve düşük güçlü GPU'larda yapay zeka modeli eğitimini hızlandırma (8 GB'da FP32 master eğitim rehberi)

**MINIMO · Low-VRAM Training Playbook**: PSA bank rotasyonu (1,50× daha hızlı) · optimizatör durumunun CPU'ya taşınması · kayıpsız genişlik büyümesi 300M→438M · gerçek 8 GB ölçümleri

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | **Türkçe**

> ⚠️ Deneysel mühendislik kaydı, hakemli makale değil. Sayılar küçük ölçekli kişisel deneylerden (az seed / küçük değerlendirme setleri) gelir. Tekrarlanabilir fikirler olarak alın, kesin iddia olarak değil.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Öne çıkan hız sayıları (TL;DR)

- **PSA bank rotasyonu (4 bank)**: 300M model **7.698,5 tok/s, tüm parametrelerde 5.118,6 tok/s → 1,50× daha hızlı**, val loss hafifçe daha iyi (4,9618 vs 5,0147), tepe VRAM 4.056 MB
- **438M FP32 master 8 GB'a sığar**: 4 bank, kararlı durum **6.415 tok/s**, tepe **6.000 MB**, CPU'ya taşımaya gerek yok
- **8 GB tuzağı**: 600M model Windows WDDM altında **%98,8 GPU kullanımı ama yalnızca 77,8 W ve 1.749 tok/s** gösterdi (paylaşımlı bellek sayfalaması; 440M: 5.917 tok/s) → ≥1 GB VRAM boş bırakın
- **Kayıpsız genişlik büyümesi 300M → 438M**: genişletmeden hemen sonra logits/loss farkı 0,0, top-1/top-5 uyumu 1,0

## 1. Temel teknik: PSA bank rotasyonu

Parametreleri katmanlara göre `B` banka bölün. Her adımda yalnızca **etkin bank** dondurulmadan açılır ve optimize edilir; diğerlerinde `requires_grad=False`, gradient yok, güncelleme yok. Banklar her `rotate_every` adımda rastgele sırayla değişir. Master ağırlıklar her zaman FP32; hesaplama BF16 autocast ile.

- Gradient ve optimizatör momentleri parametrelerin yalnızca 1/B'si için → çok daha az bellek, ~1,50× çıktı hızı
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: etkin olmayan bankların AdamW momentleri sistem RAM'inde (64 GB) durur, etkinleşince değiştirilir
- Sayısal denetim: dondurulmuş parametrelerin bit düzeyinde eşitliği (`torch.equal`) ve NaN/Inf sayımı; her adımda denetim hızı ~6.400'den 2.254 tok/s'ye düşürdü, bu yüzden grup başına 4–16 örnek alınır

### Ölçülen sonuçlar (300M, FP32 master, seed 11, 5M token, etkin batch 4×1024)

| Kurulum | Süre (s) | tok/s | Tepe VRAM | val loss |
|---|---:|---:|---:|---:|
| **Rotasyon (4 bank)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Tam parametre | 976,3 | 5.118,6 | 5.217 MB | 5.0147 |

438M (FP32 master, 4 bank, 8 GB): **6.415 tok/s**, tepe **6.000 MB**; 16 bank 4'ten yavaş. Küçük ölçekli ön sonuçlar.

## 2. Optimizatör durumunun CPU'ya taşınması

- **GPU**: tüm ağırlıklar, güncel gradientler, etkin bankın AdamW durumları
- **CPU (64 GB)**: etkin olmayan bankların AdamW durumları, rotasyonda değişir
- PCIe maliyetini karşılamak için onlarca/yüzlerce adımda bir döndürün; transfer süresini hesaba katın; bağımsız hızlanmaları çarpmayın
- 8 GB'da 300M/438M 4 bankla **taşımadan sığar**; taşıma daha büyük modeller veya tüm parametreli SFT içindir

### İlgili yöntemlerle karşılaştırma

| Yöntem | Ayrıntı | Bizimkinden farkı |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Rank'ler arası parçalama + CPU'ya taşıma | Tek GPU, katman bankı dondurma/rotasyon |
| PyTorch FSDP | Rank'ler arası parçalama | Tek 8 GB GPU'da uygulanamaz |
| GaLore / ReLoRA | Düşük ranklı izdüşüm/güncelleme | Tam rankı koruyup bir alt küme optimize ediyoruz |
| LOMO | Tam gradient saklamaz | Bank rotasyonuyla birleştirilebilir |
| Gradient checkpointing | Aktivasyon yeniden hesabı | Tamamlayıcı |

## 3. İşlevi koruyan genişlik büyümesi (300M → 438M)

`model_v3.py` içinde `split_ffn_inplace` / `merge_ffn_inplace` (sıfır dolgulu bölme/birleştirme): genişletmeden hemen sonra logits/loss değişmez (`loss_diff = 0.0`, top-1/top-5 uyumu 1.0). Net2Net (ICLR 2016), LiGO (ICML 2023), Progressive Growing ile aynı aile.

## 4. 8 GB notları (ayrıntılar İngilizce docs'ta)

- Yüksek `utilization.gpu` faydalı iş demek değil: çıktı hızı + güç + `memory.used` birlikte izlenmeli
- Dinamik uzunluk kovalama (bucketing); SFT kaybı yalnızca denetimli tokenlarda
- Tam checkpoint (ağırlık + optimizatör + RNG + veri imleci + LR) her 200–1.000 adımda
- GPU kullanan uygulamaları kapatın (hızlandırmalı tarayıcılar, Douyin): 5k → 6,3k tok/s

## 5. Korpus hattı ve depo yapısı

Bkz. `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Lisans

Apache-2.0. Üçüncü taraf veri setleri ve makaleler kendi lisanslarıyla kalır.
