# JS 모델의 신호 품질·정량 형태 오류 분석

2026-12-01. 새 ECG 모델을 학습하지 않고 고정한 two-view JS의 fold-9 예측을 분석한다. Model weights, labels, raw/QRS cache와 threshold를 변경하지 않는다. 아래 변수·보정·판단 기준을 오류와 결합하기 전에 정했다.

## 범위

- 기준: `checkpoints/reference/crop_consistency/consistency_beat-two-view-js_qrs-v1_seed42`.
- Train folds 1–8은 파형 변수의 사분위 경계와 device 빈도만 계산한다. 오류 분석은 fold 9의 2,146 ECG에 한정하며 fold 10 신호·예측은 사용하지 않는다.
- 이미 계산한 ECGDeli global 자동 fiducial의 기록별 QRS 폭/PR 간격을 재사용한다. 전문가 정답이나 배포 가능한 새 입력으로 간주하지 않는다. PR 누락은 unknown이며 자동 측정 outlier를 보고한다.

## 사전 지정 주 분석 변수 8개

1. `artifact_flag`: baseline_drift/static_noise/burst_noise/electrodes_problems 중 하나라도 주석이 있음. 미표기는 **unflagged**이며 깨끗한 ECG라는 보장은 없다. Extra beats와 pacemaker를 잡음으로 묶지 않는다.
2. `baseline_power_ratio`: 100 Hz 원 신호에서 lead별 DC를 제거한 FFT의 0.1–0.5 Hz power / 0.1–45 Hz power, 12 lead 합산. 저주파 성분 지표이며 잡음 정답이 아니다.
3. `beat_residual_ratio`: 유효 beat 각각의 앞 100 ms 평균을 lead별로 빼고, median template와의 제곱 오차를 beat 중앙값으로 집계해 template energy로 나눈 값. Beat가 3개 미만이거나 energy가 0이면 unknown. 잡음 외에 실제 형태 변동·검출 위치 차이도 반영한다.
4. `chest_qrs_ptp_mv`: 각 beat의 R±100 ms에서 V1–V6 중 최대 peak-to-peak 전압을 구한 뒤 beat 중앙값. 임상 LVH 전압 criterion을 구현한 것은 아니다.
5. `median_rr_ms`: 선택된 QRS500 peak의 인접 RR 중앙값. Edge window를 제거하기 전 peak를 사용한다.
6. `rr_cv`: 최소 3개 RR의 SD/mean. 10초 내 변동이며 장시간 HRV로 해석하지 않는다.
7. `qrs_duration_ms`: 기존 자동 fiducial에서 계산한 기록별 median QRS 폭.
8. `pr_ms`: 기존 자동 fiducial에서 계산한 기록별 median P onset→QRS onset 간격.

원본 RMS와 네 품질 주석은 보조 표에도 남긴다. Waveform 변수의 low/middle/high 경계는 train 25/75 percentile이다. Annotation 변수는 기존 train 주석이 없으므로 QRS `<100 / 100–120 / ≥120 ms`, PR `<160 / 160–200 / ≥200 ms`로 고정한 기술적 구간을 사용한다. 이 구간은 임상 진단 규칙이 아니다.

## 통계와 판단

주 outcome은 기록별 5-class 평균 BCE다. 연속 변수는 validation 내 outcome-blind percentile rank로 변환해 **50 percentile 증가당 BCE 차이**를 추정한다. 품질 flag는 0→1 차이다. 각 변수를 별도로 선형 회귀해 원래 차이와 보정 후 차이를 나란히 남긴다. 이는 저장된 오류의 연관 분석이며 새로운 진단 모델이나 validation 성능 향상 측정이 아니다.

주 보정은 **전체 5-label 조합 + 연령 구간 + sex**다. 연령 90 이상 및 300대 익명화 값은 90+로 묶고 missing은 별도다. 추가 감도 분석은 train에서 100건 이상인 device와 기타/unknown을 보정한다. 환자 cluster-robust CRV1 covariance, 작은 표본 보정과 patient 수−1 자유도의 t 구간을 사용한다. 주 보정 8개 p-value에 BH-FDR을 적용한다. 비선형성·미관측 confounding·반복 validation 탐색을 해결하는 방법은 아니다.

각 집단에는 n/환자 수/양성률/AUROC/AP/BCE/양성·음성 BCE/고정 0.5의 FP/FN을 출력한다. 양성 또는 음성 20개 미만은 작은 표본으로 표시한다. AP·BCE 집단 차이를 유병률·동시 진단과 분리해서 해석한다. Superclass 동반 집단도 기술 통계로 비교하며 subclass head나 새 라벨은 도입하지 않는다.

품질 변수가 보정 후에도 일관되게 높은 오류와 연결되면 품질 관련 증강/전처리 후보를 구체화한다. 형태/interval 변수가 더 뚜렷하면 해당 클래스와 오류 방향을 먼저 특정한다. 관찰된 연관만으로 필터나 feature fusion의 개선을 주장하지 않는다.

## 재현

기존 분석 의존성에 `statsmodels`가 필요하다(현재 로컬 환경에 설치됨).

기존 JS checkpoint와 `_validation` export, 원본 mV/QRS cache, metadata가 필요하다. 자동 간격은 [기존 문맥 감사](../context_windows/README.md)의 `outputs/reference/context_windows/record_intervals.csv`와 `provenance.json`을 재사용한다. 두 스크립트는 아래 순서대로 프로젝트 루트에서 실행한다. `analyze.py`는 입력/특징 코드 hash가 같으면 추출한 파형 특징을 재사용한다. 환자별 상세 CSV는 Git 제외이며 집계표와 그림은 이 결과 문서에 보존한다.

```powershell
python experiments/reference/quality_morphology/analyze.py
```

출력은 `outputs/reference/quality_morphology/`다. 기존 모델·데이터는 읽기만 한다. 특징 추출 진행률은 tqdm으로 표시한다. 결과·결정은 `RESULTS.md`에 기록한다.

## 연관 분석 후 정한 기전 점검

주 분석을 본 뒤, residual 연관이 심박/박동 수/전압 차이에 의존하는지도 확인한다. 기존 label 조합·age·sex·device에 median RR, RR CV, 유효 beat 수, 흉부 QRS 전압, 저주파 power의 outcome-blind rank를 추가 보정한다. 이 한 가지 **사후 민감도 분석**은 주 분석의 8개 검정과 별도 표에 남기며, 새로 유의한 조합을 찾는 탐색은 하지 않는다.

주 분석에서 beat residual의 보정 연관이 남은 뒤 **탐색적 후속 분석**으로 정했다. 고정 JS에서 각 기록의 residual 상위 25%(내림)의 beat를 제거하는 경우와, seed 42/ECG ID로 같은 수를 무작위 제거하는 경우를 원래 입력과 비교한다. 유효 beat 4개 이상 및 finite residual에만 적용한다. 나머지는 원래 입력을 유지한다. 모델을 재학습하지 않고 데이터나 peak cache도 고치지 않는다.

전체 fold 9와 사전 train Q3 경계보다 residual이 높은 집단에서 AUROC/AP/평균 BCE를 기록한다. BCE 차이의 구간은 환자 paired bootstrap 500회로 계산한다. 원래 attention이 제거 대상 beat에 둔 질량도 남기되 attention을 인과 설명으로 해석하지 않는다. 이는 새로운 배포 방식의 성능 확증이 아니며, 이상한 beat를 단순히 제거해도 되는지 점검하는 진단적 ablation이다.

```powershell
python experiments/reference/quality_morphology/ablate.py
```

## 자료

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/): 품질 주석, 공식 환자 split, 익명화 연령의 정의.
- [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/): ECGDeli 자동 측정과 적용 한계. 자동 진단 statement는 사용하지 않는다.
- [Statsmodels robust covariance](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html): cluster covariance와 자유도 보정.
