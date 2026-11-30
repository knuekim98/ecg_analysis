# 기존 baseline의 validation 오류 분석

## 실행 조건과 산출물

- 체크포인트: `cnn_superdiag5_100hz.pt`, `ae_tf_superdiag5_100hz_mixup0.2.pt`.
- PTB-XL 1.0.3, 100 Hz, 기록·유도별 z-score 캐시. Fold 9의 2,146건 / 1,917명. 학습 환자와의 중복이 없음을 확인했다.
- 가중치 재학습이나 fold 10 추론은 수행하지 않았다. 두 체크포인트 모두 seed 42다.
- 분류 오류는 별도 threshold 탐색 없이 0.5에서 집계했다. Fmax는 같은 validation에서 선택한 값이므로, 독립적인 threshold 성능 추정으로 해석하지 않는다.
- 상세 표와 그림: [REPORT.md](REPORT.md). 기록별 정답·확률·AE 복원 오차: [validation_predictions.csv](../../../../outputs/reference/baselines/record_zscore/validation_predictions.csv). 체크포인트 SHA-256 및 실행 환경: [summary.json](../../../../outputs/reference/baselines/record_zscore/summary.json).

프로젝트 루트에서 재실행:

```powershell
python experiments/reference/preprocessing_audit/error_analysis.py
```

의존성은 torch, numpy, pandas, scikit-learn, matplotlib, tqdm이다. 이번 실행에서는 설치된 `C:/ProgramData/anaconda3/python.exe`의 PyTorch 1.12.1 CPU 환경을 사용했다. 스크립트는 기존 캐시에서 fold 9 행만 읽는다.

## 1. 이 체크포인트 쌍에서는 CNN의 ranking 성능이 더 높다

| 모델 | Macro-AUROC | Macro-AP | Fmax |
| --- | ---: | ---: | ---: |
| CNN | 0.9009 | 0.7495 | 0.7781 |
| Transformer | 0.8931 | 0.7360 | 0.7768 |

환자 단위 paired bootstrap 500회의 Transformer−CNN macro-AUROC 차이 95% 구간은 **−0.0125 ~ −0.0030**이다. 현재 고정된 두 모델과 validation 표본에서는 CNN이 우세하다. 이 구간은 학습 seed에 따른 변동을 포함하지 않으므로, 구조 전체의 우열을 일반화할 근거는 부족하다.

## 2. 공통 병목은 HYP다

| 클래스 | CNN AUROC / AP | Transformer AUROC / AP |
| --- | ---: | ---: |
| CD | 0.9203 / 0.8184 | 0.9101 / 0.8116 |
| HYP | **0.8195 / 0.4646** | **0.8001 / 0.4185** |
| MI | 0.9123 / 0.7947 | 0.9048 / 0.7818 |
| NORM | 0.9317 / 0.9021 | 0.9292 / 0.8999 |
| STTC | 0.9206 / 0.7678 | 0.9212 / 0.7682 |

HYP 양성은 268건(12.49%)이다. AP는 클래스 빈도의 영향을 받지만, AUROC도 두 모델에서 HYP가 가장 낮다. Threshold 0.5에서 HYP recall은 CNN 13.43%, Transformer 20.90%다.

추가 탐색에서 **STTC 동반 여부에 따른 HYP 검출 격차**가 확인됐다. 아래 STTC는 모델 예측이 아닌 정답 라벨이다.

| HYP 양성 그룹 | 양성 수 | CNN recall | Transformer recall |
| --- | ---: | ---: | ---: |
| STTC 없음 | 136 | 2.94% (4/136) | 4.41% (6/136) |
| STTC 동반 | 132 | 24.24% (32/132) | 37.88% (50/132) |

HYP 양성·음성을 모두 포함하되 STTC가 없는 기록들 안에서 계산한 HYP AUROC도 CNN **0.7595**, Transformer **0.7354**로 낮다. 따라서 이 현상은 0.5라는 cutoff만으로 설명되지는 않는다. 다만 이 결과가 모델의 STTC 특징 의존, 전압 소실, HYP subtype 차이 중 무엇 때문인지는 아직 검증하지 않았다. AP는 그룹별 유병률이 달라 그대로 비교하기 어렵다. 상세값: [hyp_strata.csv](../../../../outputs/reference/baselines/record_zscore/hyp_strata.csv).

공통 고확신 FN 사례인 ECG 16303은 HYP 라벨이 있으나 HYP 확률이 CNN 0.0119, Transformer 0.0133이다. [파형 그림](../../../../outputs/reference/baselines/record_zscore/shared_fn_example.png)과 [원문 report를 포함한 사례 목록](../../../../outputs/reference/baselines/record_zscore/shared_hard_cases.csv)을 남겼다. 이는 데이터 라벨과의 불일치이며, 임상 판독으로 오류를 확정한 사례는 아니다.

## 3. 동시 진단과 잡음 주석

0.5 기준 라벨별 오류율은 단일 라벨 1,637건에서 CNN 10.37% / Transformer 9.70%, 복수 라벨 509건에서 21.41% / 23.81%였다. 복수 진단 기록에서 놓치는 라벨을 더 살펴볼 가치가 있다. 클래스 구성도 다르므로 복수 라벨 자체가 원인이라고 해석하지 않는다.

잡음 주석이 있는 528건과 없는 1,618건의 라벨별 오류율은 CNN 13.41% 대 12.86%, Transformer 13.90% 대 12.77%다. 이번 집계에서는 잡음 주석에 따른 큰 차이가 관찰되지 않았다. 주석이 없다고 깨끗한 신호임이 보장되는 것은 아니다. Extra-beat 주석 187건의 오류율은 CNN 16.68%, Transformer 16.04%였으나 진단 구성의 영향을 통제하지 않았다. Pacemaker(2건), electrode problem(4건) 그룹은 해석하기에 너무 작다.

## 4. 공유 오류와 AE

두 모델의 공통 라벨 오류는 1,042개, CNN만 틀린 라벨은 352개, Transformer만 틀린 라벨은 358개였다. 각 모델 오류의 약 75%를 공유한다. 이 결과만으로 ensemble 효과를 판단할 수는 없지만, 공통된 입력 정보와 전처리의 제약을 조사할 근거가 된다.

정상-only AE의 복원 MSE를 별도로 평가하면, 비정상(5개 라벨 중 CD/HYP/MI/STTC 하나 이상) AUROC는 **0.7796**, AP는 0.8374다. 비정상 비율은 57.41%다. 현재 분류에서는 AE 표현과 점수가 Transformer에 연결되지 않는다. 이 수치는 분류 macro-AUROC와 다른 과제의 점수다.

## 다음 실험 결정

우선 **동일 CNN에서 전압을 보존하는 전처리 대조 실험**을 진행한다. 이전 데이터 감사에서 절대 전압 크기가 캐시에서 제거됨을 확인했고, 이번 분석에서 HYP 및 STTC 비동반 HYP가 공통 약점으로 드러났다. 둘의 인과 연결을 검증하는 것이 목적이다.

- 기준: 현재 기록별·유도별 z-score.
- 비교: train fold에서만 추정한 고정 통계로 scaling. 특히 원래 유도 간 선형 관계를 보존하려면 공통 scalar scaling 조건을 포함한다.
- 고정할 조건: 데이터와 라벨, 모델 구조, 학습 설정, early stopping 기준, seed.
- 판단: validation macro-AUROC, HYP AUROC/AP, STTC 비동반 HYP AUROC, 전체 클래스별 변화. 먼저 seed 42로 확인하고 유망하면 3개 이상의 seed로 재확인한다.

이 대조 결과 이후 beat/global 모델(A)과 lead 모델(B)의 실험 입력을 결정한다. 이번 오류 분석만으로 R-peak나 lead attention이 개선을 보장한다고 결론내리지 않는다.
