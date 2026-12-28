# Accélérer l'entraînement de modèles d'IA sur GPU à faible VRAM et faible puissance (Guide d'entraînement avec maître FP32 sur 8 Go)

**MINIMO · Low-VRAM Training Playbook** : rotation de bancs PSA (1,50× plus rapide) · déport de l'état de l'optimiseur vers le CPU · croissance de largeur sans perte 300M→438M · mesures réelles sur 8 Go

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | **Français** | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ Journal d'ingénierie expérimental, pas un article évalué par les pairs. Les chiffres proviennent d'ablations personnelles à petite échelle (peu de graines / petits jeux d'évaluation). À prendre comme des idées reproductibles, pas comme des affirmations définitives.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Chiffres clés (TL;DR)

- **Rotation de bancs PSA (4 bancs)** : modèle 300M **7 698,5 tok/s contre 5 118,6 tok/s en tous paramètres → 1,50× plus rapide**, avec une perte de validation légèrement meilleure (4,9618 vs 5,0147), 4 056 Mo de VRAM en pointe
- **Un modèle 438M à maître FP32 tient dans 8 Go** : 4 bancs, régime établi **6 415 tok/s**, pointe **6 000 Mo**, sans déport CPU
- **Le piège des 8 Go** : un modèle 600M sous Windows WDDM a montré **98,8 % d'utilisation GPU mais seulement 77,8 W et 1 749 tok/s** (pagination mémoire partagée ; 440M : 5 917 tok/s) → garder ≥1 Go de marge
- **Croissance de largeur sans perte 300M → 438M** : différence logits/loss 0,0 et accord top-1/top-5 de 1,0 juste après l'expansion

## 1. Technique centrale : rotation de bancs PSA

Découpez les paramètres en `B` bancs par couches. À chaque étape, seul le **banc actif** est dégelé et optimisé ; les autres ont `requires_grad=False`, aucun gradient, aucune mise à jour. Les bancs tournent dans un ordre aléatoire toutes les `rotate_every` étapes. Les poids maîtres restent en FP32 ; le calcul utilise l'autocast BF16.

- Gradients et moments de l'optimiseur seulement pour 1/B des paramètres → beaucoup moins de mémoire et ~1,50× de débit
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer` : les moments AdamW des bancs inactifs vivent dans la RAM système (64 Go) et sont échangés à l'activation
- Audit numérique : égalité bit à bit des paramètres gelés (`torch.equal`) et comptage NaN/Inf ; auditer à chaque étape faisait chuter le débit de ~6 400 à 2 254 tok/s, d'où un échantillonnage de 4–16 vérifications par groupe

### Résultats mesurés (300M, maître FP32, graine 11, 5M tokens, lot effectif 4×1024)

| Configuration | Temps (s) | tok/s | VRAM pointe | val loss |
|---|---:|---:|---:|---:|
| **Rotation (4 bancs)** | 649,1 | **7 698,5** | 4 056 Mo | **4,9618** |
| Complet | 976,3 | 5 118,6 | 5 217 Mo | 5,0147 |

438M (maître FP32, 4 bancs, 8 Go) : **6 415 tok/s**, pointe **6 000 Mo** ; 16 bancs plus lent que 4. Résultats préliminaires à petite échelle.

## 2. Déport CPU de l'état de l'optimiseur

- **GPU** : poids complets, gradients courants, états AdamW du banc actif
- **CPU (64 Go)** : états AdamW des bancs inactifs, échangés à la rotation
- Tourner toutes les dizaines/centaines d'étapes pour amortir le PCIe ; compter le temps de transfert ; ne pas multiplier les accélérations indépendantes
- Sur 8 Go, 300M/438M à 4 bancs **tiennent sans déport** ; le déport sert aux modèles plus grands ou au SFT tous paramètres

### Comparaison avec les méthodes voisines

| Méthode | Granularité | Différence avec la nôtre |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Partitionnement entre rangs + déport CPU | Mono-GPU, gel/rotation par bancs de couches |
| PyTorch FSDP | Partitionnement entre rangs | Inapplicable à un seul GPU 8 Go |
| GaLore / ReLoRA | Projection/mises à jour bas rang | Nous gardons le rang complet et optimisons un sous-ensemble |
| LOMO | Sans gradients complets | Combinable avec la rotation |
| Gradient checkpointing | Recalcul des activations | Complémentaire |

## 3. Croissance de largeur préservant la fonction (300M → 438M)

`model_v3.py` fournit `split_ffn_inplace` / `merge_ffn_inplace` (division/fusion avec remplissage de zéros) : à l'expansion, logits/loss inchangés (`loss_diff = 0.0`, accord top-1/top-5 = 1.0). Même famille que Net2Net (ICLR 2016), LiGO (ICML 2023), Progressive Growing.

## 4. Notes pour 8 Go (voir docs en anglais)

- Une `utilization.gpu` élevée ne signifie pas un travail utile : surveiller débit + puissance + `memory.used`
- Bucketing dynamique par longueur ; perte SFT uniquement sur les tokens supervisés
- Checkpoints complets (poids + optimiseur + RNG + curseur de données + LR) toutes les 200–1 000 étapes
- Fermer les applications gourmandes en GPU (navigateurs accélérés, Douyin) : 5k → 6,3k tok/s

## 5. Pipeline de corpus et structure du dépôt

Voir `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Licence

Apache-2.0. Les jeux de données et articles tiers conservent leurs licences d'origine.
