# 고정 JS 모델의 신호 품질·정량 형태 오류 분석

2026-12-01. **기존 two-view JS를 유지한다. 변동이 큰 beat를 일괄 제거하는 방법은 채택하지 않는다.** 다음 후보는 원래 beat를 보존한 상태에서 RR·형태 변동 등 정량 정보의 추가 예측 가치를 검증하는 것이다. 이번 분석만으로 feature fusion의 성능 향상을 입증한 것은 아니다.

## 범위와 기준

- 공식 fold 9: **2,146 ECG / 1,917명**, 5 superclass. Train folds 1–8의 17,084 ECG는 파형 변수의 사분위 경계 및 device 빈도 산출에만 사용했다.
- 고정 checkpoint: `checkpoints/reference/crop_consistency/consistency_beat-two-view-js_qrs-v1_seed42.pt`. Macro-AUROC **0.932091**, macro-AP **0.826143**. 이번에는 새 ECG 모델을 학습하지 않았다.
- Raw mV/100 Hz, 기존 QRS500 consensus와 R−300/+500 ms window, train-only 공통 RMS를 그대로 사용했다. Fold 10은 평가하지 않았다.
- 주 분석 8개 변수 및 보정법은 예측 오류와 결합하기 전에 [프로토콜](README.md)에 정했다. 이후 추가 보정과 beat 제거는 주 결과를 보고 정한 **탐색적 후속 분석**으로 분리한다.
- 원본 예측과 CPU 재추론의 최대 확률 차이는 **5.35×10⁻⁷**. 입력·예측·checkpoint·코드 hash는 `outputs/reference/quality_morphology/*provenance.json`에 남겼다.

## 1. 품질 주석보다 박동 간 형태 변동이 더 뚜렷한 단서였다

Outcome은 기록별 5-class 평균 BCE다. 각 변수를 별도로 분석하고 **5-label 전체 조합 + 연령 구간 + 성별**을 보정했다. 환자 단위 cluster-robust 95% 구간이며, q는 주 분석 8개 검정의 BH-FDR 값이다. 연속 변수의 효과는 관측 순위가 50 percentile 증가할 때의 BCE 차이, 품질 flag는 0→1 차이다. 이는 집단 연관이며 모델 입력을 바꾼 인과적 효과가 아니다.

| 변수 | 보정 BCE 차이 | 95% 구간 | BH q |
| --- | ---: | --- | ---: |
| 품질 주석 flag | +0.00529 | [−0.02039, +0.03097] | 0.6865 |
| 저주파 power 비율 | +0.01460 | [−0.00429, +0.03349] | 0.2076 |
| **Beat 형태 residual** | **+0.03216** | **[+0.01060, +0.05371]** | **0.0278** |
| 흉부 QRS peak-to-peak 전압 | +0.02457 | [+0.00042, +0.04872] | 0.0923 |
| Median RR | −0.02897 | [−0.05201, −0.00594] | 0.0549 |
| RR CV | +0.00532 | [−0.01597, +0.02660] | 0.6865 |
| 자동 QRS 폭 | −0.02656 | [−0.05193, −0.00119] | 0.0923 |
| 자동 PR 간격 | −0.01338 | [−0.03549, +0.00872] | 0.3136 |

품질 주석이 있는 기록은 528건, unflagged는 1,618건이다. Flagged군에서 모든 클래스가 일관되게 나쁘지는 않았다. 예를 들어 CD AUROC는 0.9220 대 unflagged 0.9361이지만 HYP는 0.9291 대 0.9042였다. 기록별 질환 구성과 주석의 불완전성을 고려해야 한다. **Unflagged를 잡음 없는 ECG라고 부르지 않는다.** PTB-XL 품질 항목 중 baseline drift/static noise/burst noise/electrode problem만 묶었으며 extra beats/pacemaker는 잡음 flag에 포함하지 않았다. [자료 정의](https://physionet.org/content/ptb-xl/1.0.3/)

Residual은 beat별 초기 100 ms의 lead별 평균을 뺀 뒤 median template와의 제곱 차이를 template energy로 나눈 값이다. **잡음, 실제 beat 형태 변동, R 정렬 오차가 함께 반영될 수 있어 noise score가 아니다.** Train Q1/Q3는 0.041388/0.123775였다.

| 클래스 | 낮은 residual군 AUROC (n=434) | 높은 residual군 AUROC (n=608) |
| --- | ---: | ---: |
| CD | 0.9662 | 0.9188 |
| HYP | 0.9193 | 0.8724 |
| MI | 0.9511 | 0.9162 |
| NORM | 0.9547 | 0.9327 |
| STTC | 0.9557 | 0.8972 |

이 집단별 AUROC는 기술 통계다. 서로 다른 질환 구성의 영향을 제거한 성능 차이나 인과 효과로 해석하지 않는다.

**민감도 분석은 해석을 제한한다.** Device까지 추가 보정하면 residual 효과는 +0.03058 [0.00874, 0.05242]였다. 그러나 median RR·RR CV·beat 수·흉부 전압·저주파 power까지 함께 보정한 사후 분석에서는 **+0.02471 [−0.00698, +0.05641], p=0.1264**로 구간에 0이 포함됐다. 따라서 심박·전압 등과 독립적인 형태 변동이 오류의 원인이라고 결론내릴 수 없다. 변수가 서로 관련되어 추정 불확실성이 커졌을 가능성도 있으며, 이것 역시 독립 효과가 없다는 증명은 아니다.

## 2. 전압과 자동 간격은 해석상의 주의점이 컸다

HYP 양성 중 낮은 흉부 전압군의 median p(HYP)는 **0.0867**(17건), 중간군 0.2340(79건), 높은 군 0.6101(172건)이었다. 경계는 train Q1=1.6809/Q3=2.6220 mV다. 낮은 전압의 HYP를 놓치는 패턴은 있으나 **17건으로 작고 다른 동반 소견 차이도 있다.** 사용한 전압은 R±100 ms에서 V1–V6 최대 peak-to-peak이며 임상 LVH 기준 자체가 아니다. 이미 진폭을 보존한 입력을 사용하고 있으므로, 같은 전압을 추가해도 개선된다고 가정하지 않는다.

QRS 폭은 2,146건 모두 자동 값이 있었지만 **2,145건이 100 ms 이상**이었다. 나머지 1건은 QRS 40 ms/PR 16 ms였고, 100 ms 미만 CD 양성은 없었다. PR은 2,122건에 존재했다. 자동 global boundary의 분포와 outlier를 점검하지 않은 채 일반적인 임상 간격으로 해석하거나 fusion에 넣는 것은 부적절하다. 이 분포의 원인이 delineator, global aggregation, 측정 정의 중 무엇인지는 확정하지 않았다.

보정 전에는 QRS/PR이 길수록 평균 BCE가 커졌지만 label 조합 보정 후 방향이 바뀌었다. 질환 구성 차이를 조절하지 않으면 반대 결론을 얻을 수 있는 사례다. 이번 간격은 [PTB-XL+ ECGDeli 자동 fiducial](https://physionet.org/content/ptb-xl-plus/1.0.1/)에서 얻었으며 전문가 정답이 아니다. 자동 진단 statement나 하위 진단 예측 head는 사용하지 않았다.

![보정 연관 및 전압·자동 간격별 양성 점수](../../../reports/figures/quality_morphology.png)

## 3. 변동이 큰 beat를 제거해도 좋아지지 않았다

동일 checkpoint에서 입력 mask만 바꿨다. 각 기록의 beat residual 상위 `floor(N×0.25)`개를 제거하고, seed 42와 ECG ID로 정한 **같은 개수의 무작위 제거**를 대조했다. 모든 2,146건이 적용 가능했고, 내림으로 인해 실제 제거 비율은 기록별 평균 21.51%였다. 재학습·threshold 조절은 없다.

| 입력 | 전체 AUROC | 전체 AP | 전체 평균 BCE | 높은 residual군 AUROC |
| --- | ---: | ---: | ---: | ---: |
| 원래 전체 beat | **0.932091** | **0.826143** | **0.264814** | **0.907474** |
| 큰 residual beat 제거 | 0.930718 | 0.821772 | 0.267667 | 0.905590 |
| 같은 수 무작위 제거 | 0.931367 | 0.825817 | 0.266180 | 0.906992 |

전체 BCE의 paired-patient bootstrap 500회 결과:

- 큰 residual 제거 − 원래 입력: **+0.002853 [0.000999, 0.004806]**.
- 무작위 제거 − 원래 입력: +0.001365 [0.000014, 0.002715].
- 큰 residual 제거 − 무작위 제거: +0.001488 [−0.000324, 0.003685].

Residual이 높은 608건에서도 큰 residual 제거 − 원래 입력은 +0.003365 [0.000138, 0.007316]였다. 무작위 제거와의 차이는 +0.001257 [−0.003233, 0.005525]로 불확실했다. **Residual 기반 제거의 이득은 없었고, 무작위 제거보다 확실히 더 나쁘다는 결론까지 내리지는 않는다.** 이 구간은 사후 탐색용이며 다중 비교 보정은 하지 않았다. AUROC/AP의 차이는 여기서는 점 추정만 보고한다.

원 모델은 제거 대상 beat에 클래스별 평균 19.4–19.9%의 attention을 부여했다. 평균 제거 비율 21.5%보다 조금 낮아, 변동이 큰 beat가 attention을 과도하게 독점한다는 단순 설명도 지지되지 않는다. Attention 질량은 인과적 중요도 지표가 아니다.

![고정 모델의 beat 제거에 따른 BCE 변화](../../../reports/figures/beat_removal_effects.png)

이는 **고정 모델의 입력 개입**이다. 제거를 포함해 재학습한 모델의 성능이나 병적 beat의 필요성을 확증하는 실험은 아니다. 다만 지금 단계에서 필터링을 기본 처리로 채택할 근거는 부족하다.

## 다음 우선순위

1. **JS 및 원래 beat를 유지한다.** Noise 제거/정규화 변경/추가 template branch는 채택하지 않는다.
2. **정량 정보가 추가 예측 정보를 주는지 작은 대조로 검증한다.** 현재 attention 경로는 RR 입력을 사용하지 않으며, 평균 형태만으로 요약되지 않는 변동 정보도 명시적으로 전달하지 않는다. 이미 추출한 median RR, RR CV, beat residual, 흉부 전압, 저주파 power의 5개 값과 결측 flag를 후보로 고정한다. 자동 QRS/PR, age/sex/device, 진단문은 입력에서 제외한다.
3. 향후 실험은 동일 JS + 작은 보조 head에 **실제 특징 대 영벡터**를 주는 용량 대조로 좁힌다. 모든 beat, 기존 분류 경로, 초기 출력, 학습 budget을 맞추고 median/IQR 및 결측 대체값은 학습 환자에서만 구한다. 추가 정보의 이득을 먼저 확인하며 큰 구조 탐색을 시작하지 않는다.
4. 새 설정 선택은 train 내부 folds 1–7/8에서 수행하는 것이 우선이다. **현재 checkpoint는 fold 8로 학습했으므로 그 내부 비교의 초기 모델로 재사용하지 않는다.** 새 학습 부분에서 RMS도 다시 맞춘다. 내부 대조에서 후보를 정한 뒤 folds 1–8로 재학습하고 fold 9에서 확인한다. Fold 8은 과거 연구와 완전히 독립적인 test라는 뜻은 아니다.

이번 턴에는 위 학습 실험을 구현·실행하지 않았다. 데이터 특징 추출, 고정 모델 추론, 통계 분석 및 보고만 완료했다. 3-seed와 fold 10은 계속 보류한다. 환자 단위 구간은 고정한 weights의 표본 불확실성만 나타내며, seed 변동·반복적인 fold-9 탐색·미측정 confounding을 해결하지 않는다.

## 재현·보존

`analyze.py` → `ablate.py` 순으로 실행한다. `features.py`에 측정 정의가 있고, 진행은 tqdm으로 표시한다. `outputs/reference/quality_morphology/`에 기록별 특징/예측, 집단별 지표, 주 연관/민감도, 제거 대조, attention 및 provenance가 저장된다. Git에는 코드·집계 CSV·이 문서·대표 그림을 보존한다. 단위 검증 101개가 통과했으며, 새 검증은 물리량 scaling, 결측, 환자 clustering, confounding 보정, 제거 개수·padding·batch 순서 독립성을 확인했다.

집계 원본: [연관 분석](tables/associations.csv), [추가 보정](tables/residual_sensitivity.csv), [제거 후 지표](tables/ablation_metrics.csv), [제거 효과의 구간](tables/ablation_effects.csv).
