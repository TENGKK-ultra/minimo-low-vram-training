# Mempercepat pelatihan model AI di GPU dengan VRAM dan tenaga rendah (Panduan pelatihan master FP32 di 8 GB)

**MINIMO · Low-VRAM Training Playbook**: rotasi bank PSA (1,50× lebih cepat) · offload state optimizer ke CPU · pertumbuhan lebar tanpa kehilangan 300M→438M · pengukuran nyata di 8 GB

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | **Bahasa Indonesia** | [Türkçe](README.tr.md)

> ⚠️ Catatan rekayasa eksperimental, bukan paper peer-reviewed. Angka berasal dari ablation pribadi skala kecil (sedikit seed / set evaluasi kecil). Anggap sebagai ide yang dapat direproduksi, bukan klaim akhir.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Angka kecepatan utama (TL;DR)

- **Rotasi bank PSA (4 bank)**: model 300M **7.698,5 tok/s vs 5.118,6 tok/s dengan semua parameter → 1,50× lebih cepat**, dengan val loss sedikit lebih baik (4,9618 vs 5,0147), puncak VRAM 4.056 MB
- **Model 438M dengan master FP32 muat di 8 GB**: 4 bank, kondisi stabil **6.415 tok/s**, puncak **6.000 MB**, tanpa offload CPU
- **Jebakan 8 GB**: model 600M di Windows WDDM menunjukkan **98,8% utilisasi GPU tetapi hanya 77,8 W dan 1.749 tok/s** (paging memori bersama; 440M: 5.917 tok/s) → sisakan ≥1 GB VRAM
- **Pertumbuhan lebar tanpa kehilangan 300M → 438M**: selisih logits/loss 0,0 dan kecocokan top-1/top-5 = 1,0 tepat setelah perluasan

## 1. Teknik inti: rotasi bank PSA

Bagi parameter per layer menjadi `B` bank. Tiap langkah hanya **bank aktif** yang dibekukan-dilepas dan dioptimalkan; lainnya `requires_grad=False`, tanpa gradient dan tanpa update. Bank bergiliran dalam urutan acak setiap `rotate_every` langkah. Bobot master selalu FP32; komputasi memakai autocast BF16.

- Gradient dan momen optimizer hanya untuk 1/B parameter → memori jauh lebih kecil, throughput ~1,50×
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: momen AdamW bank nonaktif tinggal di RAM sistem (64 GB) dan ditukar saat aktif
- Audit numerik: kesamaan bit-per-bit parameter beku (`torch.equal`) dan hitungan NaN/Inf; audit tiap langkah menurunkan throughput dari ~6.400 ke 2.254 tok/s, jadi diambil sampel 4–16 pemeriksaan per grup

### Hasil pengukuran (300M, master FP32, seed 11, 5M token, batch efektif 4×1024)

| Konfigurasi | Waktu (s) | tok/s | Puncak VRAM | val loss |
|---|---:|---:|---:|---:|
| **Rotasi (4 bank)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Penuh | 976,3 | 5.118,6 | 5.217 MB | 5,0147 |

438M (master FP32, 4 bank, 8 GB): **6.415 tok/s**, puncak **6.000 MB**; 16 bank lebih lambat dari 4. Hasil awal skala kecil.

## 2. Offload state optimizer ke CPU

- **GPU**: semua bobot, gradient saat ini, state AdamW bank aktif
- **CPU (64 GB)**: state AdamW bank nonaktif, ditukar saat rotasi
- Rotasi tiap puluhan/ratusan langkah agar transfer PCIe teramortisasi; hitung waktu transfer; jangan mengalikan percepatan yang independen
- Di 8 GB, 300M/438M dengan 4 bank **muat tanpa offload**; offload untuk model lebih besar atau SFT semua parameter

### Perbandingan dengan metode terkait

| Metode | Granularitas | Perbedaan dengan kami |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Sharding antar-rank + offload CPU | Satu GPU, pembekuan/rotasi bank per layer |
| PyTorch FSDP | Sharding antar-rank | Tidak berlaku untuk satu GPU 8 GB |
| GaLore / ReLoRA | Proyeksi/update rank rendah | Kami mempertahankan rank penuh dan mengoptimalkan subset |
| LOMO | Tanpa gradient penuh | Bisa digabung dengan rotasi bank |
| Gradient checkpointing | Rekursi aktivasi | Komplementer |

## 3. Pertumbuhan lebar yang menjaga fungsi (300M → 438M)

`model_v3.py` menyediakan `split_ffn_inplace` / `merge_ffn_inplace` (pemisahan/penggabungan dengan padding nol): tepat setelah perluasan logits/loss tidak berubah (`loss_diff = 0.0`, kecocokan top-1/top-5 = 1.0). Satu keluarga dengan Net2Net (ICLR 2016), LiGO (ICML 2023), Progressive Growing.

## 4. Catatan untuk 8 GB (detail di docs bahasa Inggris)

- `utilization.gpu` tinggi bukan berarti kerja berguna: pantau throughput + daya + `memory.used`
- Bucketing panjang dinamis; loss SFT hanya pada token tersupervisi
- Checkpoint lengkap (bobot + optimizer + RNG + kursor data + LR) tiap 200–1.000 langkah
- Tutup aplikasi yang memakai GPU (browser berakselerasi, Douyin): 5k → 6,3k tok/s

## 5. Pipeline korpus dan struktur repo

Lihat `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Lisensi

Apache-2.0. Dataset dan paper pihak ketiga tetap mengikuti lisensi aslinya.
