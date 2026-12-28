# Acelerar el entrenamiento de modelos de IA en GPUs de poca VRAM y poca potencia (Guía de entrenamiento con maestro FP32 en 8 GB)

**MINIMO · Low-VRAM Training Playbook**: rotación de bancos PSA (1,50× más rápido) · descarga del estado del optimizador a CPU · crecimiento de ancho sin pérdida 300M→438M · mediciones reales en 8 GB

[中文](README.md) | [English](README.en.md) | **Español** | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ Registro de ingeniería experimental, no un artículo revisado por pares. Los números provienen de ablaciones personales a pequeña escala (pocas semillas / conjuntos de evaluación pequeños). Tómelo como ideas reproducibles, no como afirmaciones definitivas.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Cifras destacadas (TL;DR)

- **Rotación de bancos PSA (4 bancos)**: modelo 300M **7.698,5 tok/s frente a 5.118,6 tok/s con todos los parámetros → 1,50× más rápido**, con una pérdida de validación ligeramente mejor (4,9618 vs 5,0147) y 4.056 MB de VRAM máxima
- **Un modelo de 438M con maestro FP32 cabe en 8 GB**: 4 bancos, estado estable **6.415 tok/s**, pico **6.000 MB**, sin descarga a CPU
- **La trampa de los 8 GB**: un modelo de 600M bajo Windows WDDM mostró **98,8 % de utilización de GPU pero solo 77,8 W y 1.749 tok/s** (paginación a memoria compartida; 440M: 5.917 tok/s) → deje ≥1 GB libre
- **Crecimiento de ancho sin pérdida 300M → 438M**: diferencia de logits/loss 0,0 y coincidencia top-1/top-5 de 1,0 justo tras la expansión

## 1. Técnica principal: rotación de bancos PSA

Divida los parámetros en `B` bancos por capas. En cada paso solo se desbloquea y optimiza el **banco activo**; el resto tiene `requires_grad=False`, sin gradientes ni actualización. Los bancos rotan en orden aleatorio cada `rotate_every` pasos. Las ponderaciones maestras permanecen en FP32 todo el tiempo; el cálculo usa autocast BF16.

- Gradientes y momentos del optimizador solo para 1/B de los parámetros → mucha menos memoria y ~1,5× de rendimiento
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: los momentos AdamW de los bancos inactivos viven en la RAM del sistema (64 GB) y solo se intercambian al activarse
- Auditoría numérica: verificación bit a bit de parámetros congelados (`torch.equal`) y conteo de NaN/Inf; auditar cada paso redujo el rendimiento de ~6.400 a 2.254 tok/s, por eso se muestrea 4–16 veces por grupo

### Resultados medidos (300M, maestro FP32, semilla 11, 5M tokens, lote efectivo 4×1024)

| Configuración | Tiempo (s) | tok/s | VRAM pico | val loss |
|---|---:|---:|---:|---:|
| **Rotación (4 bancos)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Completo | 976,3 | 5.118,6 | 5.217 MB | 5,0147 |

438M (maestro FP32, 4 bancos, 8 GB): **6.415 tok/s**, pico **6.000 MB**; 16 bancos fue más lento que 4. Resultados preliminares a pequeña escala.

## 2. Descarga a CPU del estado del optimizador

- **GPU**: pesos completos, gradientes actuales, estados AdamW del banco activo
- **CPU (64 GB)**: estados AdamW de los bancos inactivos, intercambiados al rotar
- Rote cada decenas/cientos de pasos para amortizar PCIe; cuente el tiempo de transferencia; no multiplique velocidades independientes
- En 8 GB, 300M/438M con 4 bancos **caben sin descarga**; la descarga queda para modelos mayores o SFT de todos los parámetros

### Comparación con métodos relacionados

| Método | Granularidad | Diferencia con el nuestro |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Fragmentación entre ranks + descarga a CPU | Una sola GPU, congelación/rotación por bancos de capas |
| PyTorch FSDP | Fragmentación entre ranks | No aplica a una sola GPU de 8 GB |
| GaLore / ReLoRA | Proyección/actualizaciones de bajo rango | Nosotros mantenemos rango completo y optimizamos un subconjunto |
| LOMO | Sin gradientes completos | Combinable con la rotación de bancos |
| Gradient checkpointing | Recálculo de activaciones | Complementario |

## 3. Crecimiento de ancho que preserva la función (300M → 438M)

`model_v3.py` ofrece `split_ffn_inplace` / `merge_ffn_inplace` (división/fusión con relleno de ceros): al expandir, los logits/loss no cambian (`loss_diff = 0.0`, acuerdo top-1/top-5 = 1.0). Misma familia que Net2Net (ICLR 2016), LiGO (ICML 2023) y Progressive Growing.

## 4. Notas para 8 GB (ver docs en inglés)

- La alta `utilization.gpu` no significa trabajo útil: vigile rendimiento + potencia + `memory.used`
- Bucketing dinámico por longitud; pérdida SFT solo en tokens supervisados
- Checkpoints completos (pesos + optimizador + RNG + cursor de datos + LR) cada 200–1.000 pasos
- Cierre aplicaciones que usan GPU (navegadores acelerados, Douyin): 5k → 6,3k tok/s

## 5. Canal de datos y estructura del repositorio

Consulte `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Licencia

Apache-2.0. Los conjuntos de datos y artículos de terceros conservan sus licencias originales.
