> **보관 실험**: 현재 후속 학습에는 채택하지 않았다. 아래는 당시 설계와 재현 기록이다. [현재 결정과 실험 장부](../../../reports/RESEARCH_SUMMARY.md)를 먼저 확인한다.

# 5-class 오류·상보성 분석과 학습률 대조

2026-11-30. 기존 예측만으로 분석을 실행했다. 새 모델 학습은 실행하지 않았으며 Colab용 코드/노트북을 준비했다. 목표 label은 CD/HYP/MI/NORM/STTC로 동일하다.

후속: 사용자가 Colab에서 학습한 4개 결과를 검증했다. [결과와 결정](RESULTS.md), [로컬 중심 다음 실험](../temporal_scale/README.md)을 참조한다. 아래는 당시 설계/오류 분석 기록이다.

## 확인한 결과

공식 fold 9의 2,146건/1,917명이다. 전체 labeled validation ID, metadata에서 재구성한 label, run의 class/seed/QRS/scaling/augmentation, token 수와 저장된 지표를 대조했다. 기존 checkpoint의 재추론 검증은 A4에서 완료했다. 이번에는 저장 예측을 사용하고 원 신호는 전압 분포 계산에만 읽었다.

| 모델 | Macro-AUROC | Macro-AP | Fmax | STTC 비동반 HYP AUROC |
| --- | ---: | ---: | ---: | ---: |
| Mean | 0.931182 | 0.820768 | 0.806971 | 0.879768 |
| Class-attention | 0.931701 | 0.821045 | 0.808491 | 0.876563 |
| 고정 1:1 확률 평균 | 0.932158 | 0.822579 | 0.809979 | 0.879178 |

Ensemble의 가중치는 미리 정한 0.5/0.5이며 fitting이나 grid 탐색을 하지 않았다. Fmax는 같은 validation에서 threshold를 탐색한 sample-centric 설명 지표다.

500회 환자 paired bootstrap의 macro-AUROC 차이:

| 비교 | 차이 | 95% 구간 |
| --- | ---: | --- |
| Attention − mean | +0.000519 | [−0.000778,+0.001884] |
| Ensemble − mean | +0.000976 | [+0.000290,+0.001673] |
| Ensemble − attention | +0.000457 | [−0.000277,+0.001130] |

약한 상보성은 있지만 attention보다 확실히 개선됐다고 말하기 어렵다. Ensemble의 AP 상승도 양쪽 비교에서 구간이 0을 포함한다. 학습 seed 변동과 반복적인 validation 선택 효과를 포함하지 않는 탐색 결과다.

## 다섯 클래스의 오류

아래 FP/FN은 공통 threshold 0.5에서만 집계했다. Recall/precision 차이와 calibration의 영향을 받으며 최적 F1의 오류 건수로 해석하지 않는다.

| 클래스 | 양성 n | Mean AUROC/AP | Attention AUROC/AP | Mean FP/FN | Attention FP/FN | 두 모델 모두 오류 |
| --- | ---: | --- | --- | --- | --- | ---: |
| CD | 495 | 0.93376 / 0.86032 | 0.93598 / 0.86274 | 86 / 145 | 79 / 138 | 201 |
| HYP | 268 | 0.91078 / 0.67896 | 0.90827 / 0.66523 | 55 / 136 | 46 / 148 | 171 |
| MI | 540 | 0.93123 / 0.84180 | 0.93226 / 0.84574 | 112 / 135 | 99 / 152 | 223 |
| NORM | 955 | 0.94571 / 0.92935 | 0.94625 / 0.93046 | 176 / 105 | 168 / 101 | 253 |
| STTC | 528 | 0.93442 / 0.79342 | 0.93574 / 0.80106 | 100 / 177 | 91 / 179 | 245 |

전체 10,730개 record-class 판정 중 두 모델 모두 틀린 것은 1,093개, mean만 맞힌 것은 108개, attention만 맞힌 것은 134개다. 적어도 한 모델이 틀린 1,335개 중 81.9%가 공통 오류다. 클래스별 `p−y` 잔차 상관은 0.9824–0.9893이고 양성군/음성군 안의 score 상관도 높다. 따라서 단순 결합으로 큰 성능 도약을 기대하기보다 공통 오류를 줄일 학습/표현을 확인한다.

HYP가 가장 약하다. Attention의 STTC 비동반 HYP는 1,618건 중 양성 136건, AUROC/AP 0.87656/0.43875다. STTC 동반 집단은 528건 중 양성 132건, 0.93618/0.85728이다. 서로 다른 양성·음성 구성과 prevalence가 있어 AP 차이를 그대로 모델 의존성으로 해석할 수 없다.

Train 환자 기록에서 정한 raw RMS 전압 삼분위에 따라 validation을 나누면 HYP 양성은 16/55/197건이다. Attention AUROC는 0.8505/0.8608/0.8658이다. 특히 낮은 전압 집단은 표본이 작고 불확실하다. 전압 strata 안에서는 전체 0.9083보다 구분이 어려운 관찰이지만 전압 shortcut의 인과 증거는 아니다. Age/sex/device/beat 수와 노이즈 주석별 결과도 `slices.csv`에 기록했다. 노이즈 주석 부재를 검증된 무잡음 상태로 간주하지 않는다. 작은 양성/음성 support(<20)를 표시했고, 단일 label 집단에는 AUROC/AP를 만들지 않았다. 특정 집단을 제거하거나 가중치를 fitting하지 않았다.

## 정렬 안정성도 완전히 상보적이지 않음

기존 offset 예측의 동일 24,246개 token/전체 2,146건을 재검증했다. 원래 전체 token 지표와 matched-token 0 ms 기준은 구별한다.

| Offset | Mean AUROC | Attention AUROC | 고정 평균 AUROC |
| --- | ---: | ---: | ---: |
| −40 ms | 0.916984 | 0.911224 | 0.915482 |
| −20 ms | 0.926058 | 0.925063 | 0.926576 |
| 0 ms | 0.931061 | 0.931704 | 0.932098 |
| +20 ms | 0.928084 | 0.927606 | 0.928866 |
| +40 ms | 0.922394 | 0.917796 | 0.921556 |

±20 ms에서는 평균이 약간 낫지만 ±40 ms에서는 mean 단독보다 낮다. Ensemble을 새로운 단일 대표로 교체하거나, 이를 근거로 새 혼합 pooling 구조를 바로 도입하지 않는다.

## 다음 실험: 구조 고정, 학습률만 변경

두 기존 모델 모두 epoch 15가 최소 validation BCE였다. 이후 20까지 train loss는 감소했지만 validation은 개선되지 않았다. 예를 들어 attention은 train 0.22357→0.20927, validation 0.26991→0.27593이었다. 같은 학습률의 학습 연장과 학습률 감소를 직접 비교한다.

| 조건 | 고정 LR | 감소 LR |
| --- | --- | --- |
| 모델 | Mean, class-attention 각각 | 같은 두 모델 각각 |
| Epoch 1–10 | 3e-4 | 3e-4 |
| Epoch 11–40 | 3e-4 | Cosine로 감소, epoch 40에서 3e-6 |
| 총 학습 | 모두 40 epoch | 모두 40 epoch |
| 조기 종료 | 사용 안 함 | 사용 안 함 |
| Checkpoint 선택 | 원래 위치 validation BCE 최솟값 | 동일 |

총 4회, seed 42, batch 128, AdamW weight decay 0.01, train-only ±40 ms jitter, 기존 raw/QRS/train RMS를 유지한다. 각 실행은 처음부터 새로 학습하며 기존 checkpoint에서 이어서 학습하지 않는다. LR 값은 epoch 시작 전에 설정하고 history/tqdm에 실제 적용값을 남긴다. Cosine는 warm restart가 없고, 첫 10 epoch의 모델 초기값·학습률·데이터 난수 순서가 각 모델 쌍에서 같아야 한다.

동일 step 수를 보장하려고 양쪽 모두 조기 종료를 끈다. 큰 고정 LR의 후기 과적합이 있더라도 best BCE checkpoint를 선택한다. 비교 대상은 **새로운 40-epoch constant 대 cosine**이며, 과거 20-epoch checkpoint는 맥락 설명용이다. 기존 A/B 실행은 `--lr-study`를 주지 않으면 원래 default 20 epoch/patience 5/파일명을 그대로 유지한다.

새 실행의 첫 10 epoch train/val loss와 초기 state hash를 대조하고, 설정·전체 epoch 수·LR 궤적·BCE 선택 기준을 검증한 뒤 지표 표를 만든다. 주 비교는 각 모델 안의 cosine−constant이며 환자 paired bootstrap을 계산한다. Fold 9를 이미 반복 확인한 탐색 실험임을 유지하며, seed 일반화나 확정 검증 결과로 표현하지 않는다. 이번에 split이나 selection 지표를 바꾸지 않는다. Fold 10과 3-seed는 계속 보류한다.

## Colab 사용과 산출물

[colab_lr_study.ipynb](colab.ipynb)를 열어 GPU 런타임에서 위에서 아래로 실행한다.

- 데이터: `MyDrive/ecg_data`, 기존 raw/QRS cache: `MyDrive/ecg_data/cache`.
- Packed raw 파일만 최초 한 번 `/content/ptbxl_cache`로 옮기며 기존 진행 표시를 사용한다. 개별 ECG 파일 복사나 새 cache 생성은 없다.
- 결과: **`MyDrive/ecg_checkpoints/archive/lr_schedule/`**.
- 새 이름: `a_lr-{constant|cosine}_{beat-mean-jitter|beat-class-attention-jitter}_qrs-v1_seed42.pt`.
- 모델마다 `_validation/` 예측·지표·history와 선택적 `_alignment/`를 저장한다.
- `environment.json`, `comparison.csv`, `paired_deltas.csv`, `prefix_replay.json`, `learning_curves.png`, `alignment.csv`를 함께 공유한다.
- 완료한 run은 같은 환경·설정일 때 재실행을 건너뛴다. 코드/GPU/환경이 달라지면 새 OUTPUT_DIR에서 4개를 함께 실행한다.

원래 A/B checkpoint는 덮어쓰지 않는다. Alignment는 checkpoint 선택에 사용하지 않는 후속 고정 가중치 평가다. Tqdm은 모델당 하나로 epoch, 단계, loss, best, LR과 진행량을 보여 준다.

로컬 분석 재현(학습 없음):

```powershell
& 'C:/ProgramData/anaconda3/python.exe' ecg/beat/analysis.py
```

출력은 `outputs/reference/beat_models/complementarity/`의 comparison/per_class/error_overlap/paired_deltas/slices/record_errors/alignment CSV, 예측 파일 hash·정의가 있는 provenance, 클래스별 그림이다. 로컬 산출물에는 환자 ID가 있으므로 Git에는 요약 문서와 코드만 기록한다.

학습 후 비교 재생성: `python experiments/archive/lr_schedule/study.py --checkpoint-dir <lr_study folder> --data-dir <PTB-XL metadata folder>`.

검증은 synthetic 분석, LR 경계/단조성, 가짜 batch·optimizer로 실행 흐름 및 legacy 조기 종료, notebook 명령 routing을 확인한다. 이 과정은 실제 신호 학습이나 optimizer step을 수행하지 않는다. Colab GPU에서의 새 학습 결과는 아직 확인하지 않았다.
