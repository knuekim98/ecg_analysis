# PTB-XL 5-superclass 분류 · Fold 10 1차 보고서

2026-12-02. **EMA·CNN–BiGRU·grid 동일 확률 평균은 fold 10에서 macro-AUROC 0.93146, macro-AP 0.83494를 기록했다.** 동일한 EMA 세 seed만 평균한 대조군 대비 각각 +0.00173, +0.00435였다. 두 차이의 환자 단위 95% 신뢰구간이 모두 0보다 높았다. 앙상블은 ECG당 9회, EMA 대조군은 3회 forward를 사용했다.

## 평가 방법

PTB-XL v1.0.3의 5-superclass 다중 레이블 과제를 사용했다. SCP 진단 코드를 CD·HYP·MI·NORM·STTC로 합치고 최소 하나의 해당 레이블이 있는 ECG를 포함했다. 공식 환자 분할에서 folds 1–8 학습 17,084건, fold 9 validation 2,146건, fold 10 test 2,158건을 사용했다. Fold 10은 1,877명이며 세 분할 사이 환자 ID 중복이 없었다. [PTB-XL 데이터 설명](https://physionet.org/content/ptb-xl/1.0.3/) · [2021 벤치마크 공식 코드](https://github.com/helme/ecg_ptbxl_benchmarking)

두 후보는 test 추론 전에 `b13de2e`에서 고정했다. 기존 Vast run의 folds 1–8 가중치를 재사용했다. EMA(.99)는 0.8초 QRS 중심 beat를 1D CNN과 class-attention으로 처리한다. Grid는 같은 100 Hz 파형을 250 Hz로 보간하고 beat CNN의 커널과 stride를 조정한다. CNN–BiGRU는 10초 100 Hz 파형에서 CNN과 양방향 GRU로 시퀀스를 처리한다. Beat 경로에서는 기존 절차대로 500 Hz II/V2/V5에서 QRS 위치를 검출했다. Fold 10의 모든 ECG에서 consensus QRS를 얻어 모델 입력을 구성했다.

각 계열은 seed 42·43·44와 고정 epoch(EMA 23, BiGRU 9, grid 19)를 사용했다. 각 seed에서 세 계열의 sigmoid 확률을 동일 가중으로 평균한 뒤 세 seed를 평균했다. EMA 대조군에는 같은 세 EMA 가중치를 사용했다. Train-only RMS 0.232224 mV를 학습 ECG에서 다시 계산해 가중치에 저장된 값과 대조했다. 체크포인트 9개의 SHA-256과 학습·검증 ECG 목록도 확인했다.

## Fold 10 성능

| 후보 | Macro-AUROC | Macro-AP | Sample-centric Fmax | Micro-F1 | Macro-F1 | Forward/ECG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMA·BiGRU·grid 평균 | **0.93146** | **0.83494** | **0.81494** | **0.78175** | **0.75335** | 9 |
| EMA 계열 평균 | 0.92974 | 0.83059 | 0.80664 | 0.77582 | 0.74659 | 3 |
| 앙상블 − EMA | +0.00173 | +0.00435 | +0.00831 | +0.00593 | +0.00676 | +6 |

Micro/Macro-F1에는 fold 9에서 각 class의 F1을 최대화한 임계값을 고정해 적용했다. 이 설정에서 앙상블은 EMA보다 micro-precision이 높았고(0.74235 대 0.72839), micro-recall은 소폭 낮았다(0.82557 대 0.82987). Fmax는 프리프린트 정의에 따라 test 예측에서 단일 공통 임계값을 순회해 계산한 비교용 지표다. [Fmax 정의, Section II-C](https://arxiv.org/pdf/2004.13701)

| 지표 | 앙상블 95% CI | EMA 95% CI | 앙상블 − EMA 95% CI |
| --- | ---: | ---: | ---: |
| Macro-AUROC | [0.92417, 0.93767] | [0.92260, 0.93581] | [+0.00054, +0.00295] |
| Macro-AP | [0.81830, 0.84873] | [0.81398, 0.84464] | [+0.00138, +0.00743] |
| Fmax | [0.80282, 0.82828] | [0.79418, 0.82012] | [+0.00371, +0.01304] |

같은 환자를 두 후보에 짝지어 1,000회 복원 추출했다. 환자의 여러 ECG는 함께 표집했다. 구간은 고정한 모델과 seed에 조건부인 fold 10 환자 표본 불확실성이다.

| 진단 | 양성 ECG | 앙상블 AUROC | EMA AUROC | 앙상블 AP | EMA AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| CD | 496 | 0.92409 | 0.92182 | 0.85559 | 0.85111 |
| HYP | 262 | 0.91359 | 0.91364 | 0.69998 | 0.69706 |
| MI | 550 | 0.92993 | 0.92720 | 0.84443 | 0.83544 |
| NORM | 963 | 0.94866 | 0.94675 | 0.93242 | 0.93048 |
| STTC | 521 | 0.94106 | 0.93927 | 0.84231 | 0.83885 |

MI의 AP 증가가 가장 컸고(+0.00899), HYP의 AUROC는 거의 같았다. 동일한 EMA 가중치를 공유하므로 두 후보 간 차이는 이번 평가 조건에서 BiGRU와 grid를 함께 추가했을 때의 효과다.

## 2021 벤치마크와의 비교

| 문헌 모델 | Super-diag. Macro-AUROC · 2021 출판본 | Sample-centric Fmax · 공개 프리프린트 |
| --- | ---: | ---: |
| xresnet1d101 | 0.928 | 0.815 |
| resnet1d_wang | 0.930 | 0.823 |
| 벤치마크 ensemble | 0.934 | 0.825 |

우리 앙상블의 macro-AUROC는 xresnet1d101보다 +0.00346 높고, 논문의 ensemble보다 −0.00254 낮았다. Fmax는 xresnet1d101과 소수 셋째 자리까지 같았다. 데이터 릴리스, QRS에 이용한 500 Hz 정보, 모델 학습·결합 방식에 차이가 있어 공개 점 추정치 수준으로 비교한다. 프로젝트 초기에 baseline의 test 지표를 열람한 이력도 있다. [2021 출판본 Table I](https://smaeland.github.io/reference-manager/pdfs/Deep_Learning_for_ECG_Analysis_Benchmarks_and_Insights_from_PTB-XL.pdf) · [프리프린트 Table II](https://arxiv.org/pdf/2004.13701)

## 재현

양쪽 후보의 예측은 로컬 `outputs/active/ensemble_selection/fold10/predictions.npz`에 보존했다. 이 파일에서 확률 평균, 정답·환자·ECG 정렬, macro-AUROC와 Fmax를 독립적으로 재계산해 일치를 확인했다. [가중치 해시 및 지표 JSON](tables/fold10_summary.json) · [Bootstrap CSV](tables/fold10_patient_bootstrap.csv) · [실행 코드](../experiments/active/ensemble_selection/benchmark_fold10.py)

프로젝트 루트에서 기존 `checkpoints/active/ensemble_selection/20261201T150024Z` 묶음과 PTB-XL cache를 사용한다. 아래 명령은 로컬 검증에 사용한 Windows 환경 기준이다. QRS 준비 환경은 WFDB 4.3.1, 평가 환경은 PyTorch 1.12.1 CPU다.

```powershell
.venv/Scripts/python.exe experiments/active/ensemble_selection/benchmark_fold10.py prepare-qrs
C:/ProgramData/anaconda3/python.exe experiments/active/ensemble_selection/benchmark_fold10.py evaluate
C:/ProgramData/anaconda3/python.exe experiments/active/ensemble_selection/benchmark_fold10.py intervals
```
