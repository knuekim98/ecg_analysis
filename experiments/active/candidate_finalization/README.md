# 조합 전 후보 확정: 사전 고정 설계

2026-12-01. 사용자가 CNN–BiGRU와 선형 추세 제거를 포함한 후보를 좁히고 각 설정을 확정하도록 요청했다. 이번 단계는 **후보별 독립 평가와 버전 고정**이다. 통계적 우월성을 모든 후보에서 증명한다는 뜻은 아니다. 앙상블·stacking·후보 간 조합·새 fold9/10 평가는 수행하지 않는다.

**완료:** [결과](RESULTS.md)에21개 신규 궤적/33개 checkpoint 감사와 통계를 기록했다. [고정 목록](FROZEN_CANDIDATES.json)의 `selected`는 사전 규칙을 통과한 보존 목록이고 `priorities`는 비용·목적을 고려한 사후 주/예비 분류다. 기준 A, 주 후보 EMA/250 Hz/BiGRU .2, 예비 Gaussian/detrend/GELU/wander로 확정했다. 아래 설계·적격 규칙은 학습 전 기록을 유지한다.

## 확인할 후보와 21회 신규 학습

| 후보 | 확인 질문 | 새 학습 |
| --- | --- | ---: |
| 원 A+JS / EMA .99 | 과거 TF32 설정의 결과를 현재 IEEE FP32에서 확인. 같은 궤적 online과 EMA를 각각 선택하며 기존 A와 가중치 일치를 검사 | 3 trajectories, 6 checkpoints |
| GELU residual head | 과거3-seed 방향이 현재 정밀도에서도 유지되는가. EMA를 결합하지 않음 | 3 |
| 선형 추세 제거 | seed42의 AP/MI 개선과 STTC 손실이 반복되는가 | 43/44의2 |
| 느린 기저선 .02mV / Gaussian .02mV | 단일seed의 작은 이득이 반복되는가. 난수소비를 맞춘 각0진폭 대조를 함께 학습 | 각각4, 총8 |
| 원100→250 Hz 경로 | 추가 정보 없는 보간 경로의 AP 이득이 반복되는가 | 43/44의2 |
| CNN–BiGRU head dropout .4 | Train/validation gap에 근거한 **한 가지** 규제 대조. 기존 .2 대비 초기 weights/모델 크기/LR.001/나머지 모든 학습 설정 고정 | 3 |

합계21 trajectories다. 기존 seed42 및 BiGRU3-seed에서9개 checkpoint를 재사용하고, 새24개 checkpoint와 합쳐11arms×3seed=33개 단독 모델을 감사한다. Base3개를 새로 학습하는 EMA 궤적에서 얻되 EMA shadow가 online RNG/weights를 바꾸지 않았음을 과거 A와 비교한다. 기존 GELU/EMA의 TF32 이력을 덮어쓰지 않고 새 결과로 분리한다. 증강 대조군은 난수 소비와 crop 순서가 달라 일반 A로 대체하지 않는다.

BiGRU의 dropout .4는 seed42 결과와 무관하게 세seed 모두 실행하고 좋은 seed만 남기지 않는다. LR/층수/폭/augmentation/EMA까지 동시에 변경하지 않는다. 다른 후보는 설정을 바꾸지 않는 재현 평가다. 250 Hz stress는 원100 Hz raw 단계에서 오염시킨 뒤 기존 보간을 수행하며 과거 clean 입력은 그대로다.

## 평가와 선택 규칙

Train1–7/development8, seeds42/43/44, train-only 공통 RMS, 같은 QRS cache. A 계열은 원 max40/patience5/AdamW3e-4/WD.01/JS1이며 BiGRU는 기존 max40/patience8/AdamW.001/WD.01/single-view BCE다. 모든 checkpoint는 각 조건의 최소 unweighted validation BCE로 선택한다. AMP/TF32 off, 동일 GPU/라이브러리를 유지한다.

Primary는 각 matched 대조의 seed별 macro-AUROC 차이 평균이다. Macro-AP,5-class AUROC/AP, Fmax, matched-token offset, 합성Gaussian.02mV/baseline.05mV, 비용을 보조로 기록한다. Patient/seed paired bootstrap1,000회로 고정세seed 환자 구간과 공동 구간을 함께 보고한다. Class별 구간은 다중 비교를 보정한 확증이 아니며, 반복development 선택 편향은 남는다. 확률 평균은 하지 않는다.

Online/EMA 파일의 시간은 동일 궤적의 공유 시간이며 두 번 합산하지 않는다. 이 시간에는 shadow update와 추가 validation이 포함되므로 다른 후보 대비 순수 online 학습 속도로 해석하지 않는다. Offset·합성잡음은 세 seed의 점 추정과 하락폭을 보조로 비교한다. 전체 파형 BiGRU의 QRS-offset은 해당 없음이다. A/BiGRU의 residual 상관과 고정 .5 판정 오류 교집합도 기록하지만 이 수치는 threshold에 의존하며 실제 앙상블 이득을 대신하지 않는다.

합성잡음은 같은 ECG ID에 같은 오염을 적용하고 기존 clean QRS cache를 유지한다. QRS를 다시 검출한 end-to-end 잡음 검사가 아니며 실제 센서/기관 분포의 robustness로 일반화하지 않는다. Worst offset은 원래 모든 token 점수가 아니라 같은 안전 token 집합의 중앙 위치와 비교한다.

다음 결합 단계의 **주 후보**에는 mean ΔAUROC>0 및 mean ΔAP≥0이고 두 지표가 각각2/3 이상 같은 방향인 요소를 우선한다. CI가0을 포함한다고 자동 제외하지 않는다. 평균 class AUROC 손실이.003 이상이고2/3 이상에서 같은 class 손실이 반복되면 주 후보 대신 제외/보조로 분류한다. 이.003은 이번 후보 선별의 실용적 guardrail이며 임상적 중요도나 유의성 기준이 아니다. 큰 추론/입력 비용의250 Hz는 이 조건 외에 mean AUROC +.0005 또는 AP +.002 이상의 신호가 있어야 주 후보로 남긴다.

BiGRU는 기존 .2 버전을 기본 이질적 후보로 두며, .4가 위 방향/클래스 규칙을 만족할 때만 버전을 교체한다. A보다 낮아도 구조적 후보로 남길 수 있으나 실제 앙상블 이득은 아직 주장하지 않는다. Detrend 등의 class tradeoff는 평균 점수에 가려 버리지 않는다. 결과를 보고 규칙을 바꾸거나 primary를 AP로 교체하지 않는다. 규칙을 통과한 후보가 많으면 비용과 목적을 명시해 주 후보/보조 후보로 구분한다.

이미 반복했지만 작은/불일치 신호였던 affine head, pooling shrinkage, ranking, 정량 특징과 큰 비용의 SAM·미세 temporal residual·maxout은 첫 조합 단계의 주 후보에서 제외한다. 효과 없음의 증명이 아니라 제한된 후보 수를 위한 우선순위 결정이다. 고정3-crop은 모델이 아닌 추론 정책이며 이번에 확률 평균을 새로 평가하지 않는다. BCE checkpoint 선택을 유지하고 AUROC/AP selector는 별도 보조 기록으로 보존한다. STFT/record-BN/폭 확대 등 손실·가치 부족 방향은 다시 grid하지 않는다.

## 완료 기준과 재현

원격 종료코드0, 전체 파일SHA,33개 저장모델의 전체 validation CPU 재추론, cohort/label/RMS/초기화/새seed 확인, 통계와 비용 분석 후 `FROZEN_CANDIDATES.json`에 주 후보·보조·제외 및 정확한 recipe를 고정한다. 결과는 `RESULTS.md`와 reports의 계획·후보 장부에 반영한다. “추가 확인 필요” 상태만 남기지 않고 이번 결합 단계에 넣을지 제외할지 결정한다. 원래 증거의 불확실성은 그대로 기록한다.

```powershell
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --study finalize
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action status
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action fetch
C:/ProgramData/anaconda3/python.exe experiments/active/candidate_finalization/analyze.py --checkpoint-dir checkpoints/active/candidate_finalization/RUN_ID
C:/ProgramData/anaconda3/python.exe experiments/active/candidate_finalization/plot.py
```
