# Accelerare l'addestramento di modelli IA su GPU con poca VRAM e poca potenza (Guida all'addestramento con master FP32 su 8 GB)

**MINIMO · Low-VRAM Training Playbook**: rotazione dei banchi PSA (1,50× più veloce) · offload dello stato dell'ottimizzatore su CPU · crescita di larghezza senza perdite 300M→438M · misurazioni reali su 8 GB

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | **Italiano** | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ Registro di ingegneria sperimentale, non un articolo peer-reviewed. I numeri provengono da ablation personali su piccola scala (pochi seed / piccoli set di valutazione). Prendili come idee riproducibili, non come affermazioni definitive.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Numeri chiave (TL;DR)

- **Rotazione dei banchi PSA (4 banchi)**: modello 300M **7.698,5 tok/s contro 5.118,6 tok/s a parametri interi → 1,50× più veloce**, con val loss leggermente migliore (4,9618 vs 5,0147), picco VRAM 4.056 MB
- **Un modello 438M con master FP32 entra in 8 GB**: 4 banchi, regime stabile **6.415 tok/s**, picco **6.000 MB**, senza offload su CPU
- **La trappola degli 8 GB**: un modello 600M su Windows WDDM ha mostrato **98,8 % di utilizzo GPU ma solo 77,8 W e 1.749 tok/s** (paging in memoria condivisa; 440M: 5.917 tok/s) → tenere ≥1 GB libero
- **Crescita di larghezza senza perdite 300M → 438M**: differenza logits/loss 0,0 e accordo top-1/top-5 = 1,0 subito dopo l'espansione

## 1. Tecnica principale: rotazione dei banchi PSA

Dividere i parametri in `B` banchi per strati. A ogni passo si scongela e ottimizza solo il **banco attivo**; gli altri hanno `requires_grad=False`, nessun gradiente, nessun aggiornamento. I banchi ruotano in ordine casuale ogni `rotate_every` passi. I pesi master restano in FP32; il calcolo usa autocast BF16.

- Gradienti e momenti dell'ottimizzatore solo per 1/B dei parametri → molta meno memoria e ~1,50× di throughput
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: i momenti AdamW dei banchi inattivi risiedono nella RAM di sistema (64 GB) e vengono scambiati all'attivazione
- Audit numerico: uguaglianza bit per bit dei parametri congelati (`torch.equal`) e conteggio NaN/Inf; l'audit a ogni passo riduceva il throughput da ~6.400 a 2.254 tok/s, quindi si campionano 4–16 controlli per gruppo

### Risultati misurati (300M, master FP32, seed 11, 5M token, batch effettivo 4×1024)

| Configurazione | Tempo (s) | tok/s | Picco VRAM | val loss |
|---|---:|---:|---:|---:|
| **Rotazione (4 banchi)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Completo | 976,3 | 5.118,6 | 5.217 MB | 5,0147 |

438M (master FP32, 4 banchi, 8 GB): **6.415 tok/s**, picco **6.000 MB**; 16 banchi più lento di 4. Risultati preliminari su piccola scala.

## 2. Offload dello stato dell'ottimizzatore su CPU

- **GPU**: pesi completi, gradienti correnti, stati AdamW del banco attivo
- **CPU (64 GB)**: stati AdamW dei banchi inattivi, scambiati alla rotazione
- Ruotare ogni decine/centinaia di passi per ammortizzare il PCIe; contare il tempo di trasferimento; non moltiplicare accelerazioni indipendenti
- Su 8 GB, 300M/438M con 4 banchi **entrano senza offload**; l'offload serve a modelli più grandi o SFT a parametri interi

### Confronto con metodi correlati

| Metodo | Granularità | Differenza dal nostro |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Sharding tra rank + offload su CPU | GPU singola, congelamento/rotazione per banchi di strati |
| PyTorch FSDP | Sharding tra rank | Non applicabile a una singola GPU da 8 GB |
| GaLore / ReLoRA | Proiezione/aggiornamenti a basso rango | Manteniamo rango pieno e ottimizziamo un sottoinsieme |
| LOMO | Nessun gradiente completo | Combinabile con la rotazione dei banchi |
| Gradient checkpointing | Ricalcolo delle attivazioni | Complementare |

## 3. Crescita di larghezza che preserva la funzione (300M → 438M)

`model_v3.py` fornisce `split_ffn_inplace` / `merge_ffn_inplace` (divisione/fusione con riempimento di zeri): subito dopo l'espansione logits/loss non cambiano (`loss_diff = 0.0`, accordo top-1/top-5 = 1.0). Stessa famiglia di Net2Net (ICLR 2016), LiGO (ICML 2023), Progressive Growing.

## 4. Note per 8 GB (dettagli nei docs inglesi)

- `utilization.gpu` alto non significa lavoro utile: guardare throughput + potenza + `memory.used`
- Bucketing dinamico per lunghezza; loss SFT solo sui token supervisionati
- Checkpoint completi (pesi + ottimizzatore + RNG + cursore dati + LR) ogni 200–1.000 passi
- Chiudere app che usano la GPU (browser accelerati, Douyin): 5k → 6,3k tok/s

## 5. Pipeline del corpus e struttura del repo

Vedi `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Licenza

Apache-2.0. Dataset e articoli di terzi restano sotto le rispettive licenze.
