# Masked waveform 초기화 결과

2026-12-01 분석. Vast RTX 3090 / torch 2.14.1+cu130, source commit `c0742fd`, 실행 `20261130T154857Z`. Train folds 1–8의 17,084 ECG, validation fold 9의 2,146 ECG/1,917명, seed 42. Fold 10은 사용하지 않았다.

**이 masked 복원 초기화 recipe는 채택하지 않는다.** Random two-view JS를 기준으로 유지하고 [대표 파형 보조 경로](../template_morphology/README.md)를 비교한다.

| 조건 | Macro-AUROC | Macro-AP | Sample-centric Fmax | 최악 offset AUROC | 학습 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random control | 0.932089 | 0.826145 | 0.812495 | 0.928893 | 181.9 |
| Masked → 전체 fine-tuning | 0.929759 | 0.817199 | 0.808068 | 0.925061 | 80.1 + 192.6 |

Fmax는 validation에서 threshold를 선택한 sample-centric 지표로 micro-F1이 아니다. 최악 offset은 같은 token을 유지한 0/±20/±40 ms 중 최소 AUROC다. 분류 학습은 둘 다 20 epoch 실행, 최소 validation BCE인 epoch 15를 선택했다. Control은 기존 JS의 AUROC 0.932091/AP 0.826143을 매우 가깝게 재현했다. 환경이 다른 두 실행의 weight가 bitwise 동일하다는 뜻은 아니다.

## 환자 단위 paired 비교

500회, 고정 weight, masked−control:

| 지표 | 차이 | 95% bootstrap 구간 |
| --- | ---: | --- |
| Macro-AUROC | −0.002330 | [−0.004541, −0.000133] |
| Macro-AP | −0.008946 | [−0.015681, −0.001985] |
| 최악 offset AUROC | −0.003832 | [−0.005936, −0.000571] |
| 비영 offset 평균 AUROC | −0.002650 | [−0.004674, −0.000449] |

MI AUROC는 0.932464→0.928134, NORM은 0.947981→0.944741로 낮아졌다. HYP AUROC의 +0.000525는 불확실하며 AP는 0.677753→0.659975로 낮아졌다. 특정 클래스의 작은 AUROC 증가로 전체 손실을 상쇄했다고 해석하지 않는다. 이 구간에는 seed 분산과 반복 validation 선택 편향이 포함되지 않는다.

## 학습과 전이 해석

Masked train MSE는 첫 epoch 0.61257에서 마지막 0.30129로 감소했다. 최소는 epoch 18의 0.28039지만 사전 지정한 마지막 20 epoch를 그대로 사용했다. 낮은 복원 오차가 진단에 필요한 표현을 보장하지 않는다. 분류 최소 BCE는 control 0.26482, masked 0.26998이었다. 전체 곡선에서도 masked가 대체로 더 높아 단순히 마지막 epoch 과적합으로만 설명하기 어렵다.

파형 MSE와 진단 목적의 차이, zero-fill 입력과 downstream의 차이, 현재 작은 encoder/전이 방식이 원인 후보지만 이 실험으로 각각을 분리하지는 못했다. 모든 self-supervised learning의 실패로 일반화하지 않는다. 명확한 원인 없이 mask/LR grid를 추가하지 않고 원래 계획의 대표 형태 정보 후보로 전환한다.

## 재검증 및 보존

원본은 `checkpoints/active/masked_pretraining/20261130T154857Z/`에 보존한다. 학습 기록·manifest·QRS 해시·validation ID/label·offset별 token 수를 점검하고 저장 weight로 fold 9 전부를 CPU replay했다. GPU export와 확률의 최대 절대 오차는 control 5.25e−7, masked 7.46e−7이었다. 별도로 복원 checkpoint와 `pretraining.json`의 메타데이터, 실제 train ID 17,084개의 해시, downstream에 기록된 source SHA-256도 일치함을 확인했다.

```powershell
python ecg/beat/audit_study.py --study pretrain --checkpoint-dir checkpoints/active/masked_pretraining/20261130T154857Z
```

재검증 출력은 `outputs/active/masked_pretraining/20261130T154857Z/`의 `replay.json`, `robustness_paired_deltas.csv`, `audit.png`다. 원본 checkpoint/지표는 수정하지 않는다.

![Crop robustness and learning curves](../../../reports/figures/masked_pretraining_audit.png)
