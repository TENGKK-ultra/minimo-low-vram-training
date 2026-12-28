# 저 VRAM·저 연산 GPU에서 AI 모델 학습 가속하기 (8GB GPU FP32 마스터 학습 실전)

**MINIMO · Low-VRAM Training Playbook**: PSA 뱅크 로테이션(1.50× 가속) · 옵티마이저 상태 CPU 오프로드 · 무손실 폭 확장 300M→438M · 8GB 실측 데이터

[中文](README.md) | [English](README.en.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Русский](README.ru.md) | [日本語](README.ja.md) | **한국어** | [Português](README.pt.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Italiano](README.it.md) | [Bahasa Indonesia](README.id.md) | [Türkçe](README.tr.md)

> ⚠️ 실험적 엔지니어링 기록이며 동료 검토 논문이 아닙니다. 수치는 소규모 개인 실험(적은 시드 / 작은 평가 셋)에서 나왔습니다. 재현 가능한 아이디어로 봐 주세요.

> 📌 详细修正与 M2 异步卸载结果见 [README.en.md](README.en.md) / [README.md](README.md)（本页为摘要翻译）。

## ⚡ 핵심 속도 수치 (TL;DR)

- **PSA 뱅크 로테이션(4 뱅크)**: 300M 모델 **7,698.5 tok/s vs 전체 파라미터 5,118.6 tok/s → 1.50× 빠름**, val loss는 오히려 약간 좋음(4.9618 vs 5.0147), 피크 VRAM 4,056MB
- **438M FP32 마스터도 8GB에 들어감**: 4 뱅크, 안정 상태 **6,415 tok/s**, 피크 **6,000MB**, CPU 오프로드 불필요
- **8GB의 함정**: 600M 모델은 Windows WDDM에서 **GPU 이용률 98.8%인데 전력 77.8W·처리량 1,749 tok/s**(공유 메모리 페이징, 440M은 같은 조건 5,917 tok/s) → VRAM 1GB 이상 여유 확보
- **무손실 폭 확장 300M→438M**: 확장 직후 logits/loss 차이 0.0, top-1/top-5 일치율 1.0

## 1. 핵심 기법: PSA 뱅크 로테이션

파라미터를 레이어별로 `B`개 뱅크로 나누고, 매 스텝 **현재 활성 뱅크만** 언프리즈해 최적화합니다. 나머지는 `requires_grad=False`, 그래디언트 없음, 업데이트 없음. `rotate_every` 스텝마다 무작위 순서로 뱅크를 바꿉니다. 마스터 가중치는 항상 FP32, 계산은 BF16 autocast.

- 그래디언트와 옵티마이저 상태가 1/B만 필요 → 메모리 대폭 절감, 처리량 약 1.50×
- `--banks 4/8/16`, `--rotate-every N`
- `--offload-optimizer`: 비활성 뱅크의 AdamW 상태를 시스템 RAM(64GB)에 두고 활성화될 때만 GPU로 교체
- 수치 감사: 동결 파라미터의 비트 단위 일치(`torch.equal`)와 NaN/Inf 개수; 매 스텝 감사는 처리량을 약 6,400→2,254 tok/s로 떨어뜨려 4–16회/그룹 샘플링으로 변경

### 실측 결과 (300M, FP32 마스터, seed 11, 5M 토큰, 유효 배치 4×1024)

| 설정 | 시간(s) | tok/s | 피크 VRAM | val loss |
|---|---:|---:|---:|---:|
| **로테이션(4 뱅크)** | 649.1 | **7,698.5** | 4,056MB | **4.9618** |
| 전체 파라미터 | 976.3 | 5,118.6 | 5,217MB | 5.0147 |

438M(FP32 마스터, 4 뱅크, 8GB): **6,415 tok/s**, 피크 **6,000MB**; 16 뱅크는 4 뱅크보다 느림. 소규모 예비 결과.

## 2. 옵티마이저 상태 CPU 오프로드

- **GPU**: 전체 가중치, 현재 그래디언트, 활성 뱅크의 AdamW 상태
- **CPU(64GB)**: 비활성 뱅크의 AdamW 상태, 로테이션 시 교체
- 수십~수백 스텝마다 교체해 PCIe 전송 비용 상각; 전송 시간 반드시 계산; 독립 가속 배수를 곱하지 말 것
- 8GB에서는 300M/438M 4 뱅크가 **오프로드 없이 들어감**; 오프로드는 더 큰 모델/전체 파라미터 SFT용

### 관련 기법 비교

| 기법 | 세분도 | 우리와의 차이 |
|---|---|---|
| DeepSpeed ZeRO / ZeRO-Offload (Microsoft) | 랭크 간 샤딩 + CPU 오프로드 | 단일 GPU, 레이어 뱅크 동결·로테이션 |
| PyTorch FSDP | 랭크 간 샤딩 | 단일 8GB GPU에는 부적용 |
| GaLore / ReLoRA | 저랭크 투영/저랭크 업데이트 | 우리는 풀랭크 유지, 부분집합 최적화 |
| LOMO | 전체 그래디언트 미저장 | 뱅크 로테이션과 결합 가능 |
| Gradient checkpointing | 활성화 재계산 | 보완적 |

## 3. 함수 보존형 폭 확장 (300M → 438M)

`model_v3.py`에 `split_ffn_inplace` / `merge_ffn_inplace`(제로 패딩 분할/병합) 구현. 확장 직후 logits/loss 불변(`loss_diff = 0.0`, top-1/top-5 일치율 1.0). Net2Net(ICLR 2016), LiGO(ICML 2023), Progressive Growing과 같은 계열.

## 4. 8GB 메모 (자세한 내용은 영문 docs)

- `utilization.gpu`가 높다고 실제 작업이 아님: 처리량 + 전력 + `memory.used` 동시 확인
- 동적 길이 버킷 + 패딩, SFT는 감독 토큰에만 loss 계산
- 완전한 체크포인트(가중치 + 옵티마이저 + RNG + 데이터 커서 + LR) 200–1,000 스텝마다
- GPU를 쓰는 앱(하드웨어 가속 브라우저, 더우인 등) 닫기: 5k → 6.3k tok/s

## 5. 코퍼스 파이프라인과 저장소 구조

`docs/CORPUS_PIPELINE.en.md`, `docs/PSA_BANK_ROTATION.en.md`, `docs/8GB_VRAM_PLAYBOOK.en.md`, `docs/RELATED_WORK.en.md` 참조.

```
README.md / README.en.md / README.<lang>.md
LICENSE (Apache-2.0)
code/  model_v2.py, model_v3.py, psa_stage1.py, psa_rotate_fp32.py, train_pretrain_fp32.py
docs/  PSA_BANK_ROTATION, 8GB_VRAM_PLAYBOOK, CORPUS_PIPELINE, RELATED_WORK (zh + en)
```

## 라이선스

Apache-2.0. 제3자 데이터셋과 논문은 각자의 원래 라이선스를 따릅니다.
