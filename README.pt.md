# Acelerar o treinamento de modelos de IA em GPUs com pouca VRAM e pouca potência (Guia de treinamento com mestre FP32 em 8 GB)

**MINIMO · Low-VRAM Training Playbook**: rotação de bancos PSA (1,50× mais rápido) · descarregamento do estado do otimizador para a CPU · crescimento de largura sem perdas 300M→438M · medições reais em 8 GB

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Português** | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ Registro de engenharia experimental, não um artigo revisado por pares. Os números vêm de ablations pessoais em pequena escala (poucas sementes / conjuntos de avaliação pequenos). Trate como ideias reproduzíveis, não como afirmações definitivas.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ Números de destaque (TL;DR)

- **Rotação de bancos PSA (4 bancos)**: modelo 300M **7.698,5 tok/s contra 5.118,6 tok/s em todos os parâmetros → 1,50× mais rápido**, com val loss ligeiramente melhor (4,9618 vs 5,0147), pico de VRAM 4.056 MB
- **Um modelo 438M com mestre FP32 cabe em 8 GB**: 4 bancos, regime estável **6.415 tok/s**, pico **6.000 MB**, sem descarregamento para CPU
- **A armadilha dos 8 GB**: um modelo 600M sob Windows WDDM mostrou **98,8 % de utilização de GPU mas apenas 77,8 W e 1.749 tok/s** (paginação em memória compartilhada; 440M: 5.917 tok/s) → mantenha ≥1 GB livre
- **Crescimento de largura sem perdas 300M → 438M**: diferença de logits/loss 0,0 e concordância top-1/top-5 de 1,0 logo após a expansão

## 1. Técnica central: rotação de bancos PSA

Divida os parâmetros em `B` bancos por camadas. A cada passo, apenas o **banco ativo** é descongelado e otimizado; os demais têm `requires_grad=False`, sem gradientes nem atualização. Os bancos giram em ordem aleatória a cada `rotate_every` passos. Os pesos mestres permanecem em FP32; o cálculo usa autocast BF16.

- Gradientes e momentos do otimizador apenas para 1/B dos parâmetros → muito menos memória e ~1,50× de vazão
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: momentos AdamW de bancos inativos ficam na RAM do sistema (64 GB) e são trocados ao ativar
- Auditoria numérica: igualdade bit a bit de parâmetros congelados (`torch.equal`) e contagem de NaN/Inf; auditar a cada passo reduzia a vazão de ~6.400 para 2.254 tok/s, então amostra-se 4–16 verificações por grupo

### Resultados medidos (300M, mestre FP32, seed 11, 5M tokens, lote efetivo 4×1024)

| Configuração | Tempo (s) | tok/s | VRAM pico | val loss |
|---|---:|---:|---:|---:|
| **Rotação (4 bancos)** | 649,1 | **7.698,5** | 4.056 MB | **4,9618** |
| Completo | 976,3 | 5.118,6 | 5.217 MB | 5,0147 |

438M (mestre FP32, 4 bancos, 8 GB): **6.415 tok/s**, pico **6.000 MB**; 16 bancos foi mais lento que 4. Resultados preliminares em pequena escala.

## 2. Descarregamento do estado do otimizador para a CPU

- **GPU**: pesos completos, gradientes atuais, estados AdamW do banco ativo
- **CPU (64 GB)**: estados AdamW dos bancos inativos, trocados na rotação
- Gire a cada dezenas/centenas de passos para amortizar o PCIe; conte o tempo de transferência; não multiplique acelerações independentes
- Em 8 GB, 300M/438M com 4 bancos **cabem sem descarregamento**; o descarregamento é para modelos maiores ou SFT de todos os parâmetros

### Comparação com métodos relacionados

| Método | Granularidade | Diferença em relação ao nosso |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | Fragmentação entre ranks + descarga para CPU | GPU única, congelamento/rotação por bancos de camadas |
| PyTorch FSDP | Fragmentação entre ranks | Não se aplica a uma única GPU de 8 GB |
| GaLore / ReLoRA | Projeção/atualizações de baixo posto | Mantemos posto completo e otimizamos um subconjunto |
| LOMO | Sem gradientes completos | Combinável com a rotação de bancos |
| Gradient checkpointing | Recálculo de ativações | Complementar |

## 3. Crescimento de largura que preserva a função (300M → 438M)

`model_v3.py` traz `split_ffn_inplace` / `merge_ffn_inplace` (divisão/fusão com preenchimento de zeros): logo após a expansão, logits/loss não mudam (`loss_diff = 0.0`, concordância top-1/top-5 = 1.0). Mesma família de Net2Net (ICLR 2016), LiGO (ICML 2023) e Progressive Growing.

## 4. Notas para 8 GB (detalhes nos docs em inglês)

- `utilization.gpu` alto não significa trabalho útil: veja vazão + potência + `memory.used`
- Bucketing dinâmico por comprimento; loss de SFT apenas nos tokens supervisionados
- Checkpoints completos (pesos + otimizador + RNG + cursor de dados + LR) a cada 200–1.000 passos
- Feche aplicativos que usam a GPU (navegadores acelerados, Douyin): 5k → 6,3k tok/s

## 5. Pipeline de corpus e estrutura do repositório

Veja `docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md`.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## Licença

Apache-2.0. Conjuntos de dados e artigos de terceiros permanecem sob suas licenças originais.
