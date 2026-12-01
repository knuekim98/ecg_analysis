# 외부 동결 표현의 전압·HYP 오류 점검

2026-12-01. [동결 probe 결과](RESULTS.md)를 본 뒤 수행한 **사후 기술 분석**이다. 새 모델 학습, threshold 최적화, ensemble은 하지 않았다. Train1–7의 전압 사분위로 validation8을 나누고, 같은2,129 ECG/1,854명의 원 A control과 pretrained probe를 비교했다.

전압 변수는 외부 입력과 동일한 중심9초·0.67–40Hz 필터 뒤, **z-score 이전 전체12lead 표준편차(mV)**다. 임상 LVH 전압 기준이나 기존 흉부 QRS peak-to-peak와 다른 변수다. Train Q1=.144561mV/Q3=.215105mV를 고정했다.

| HYP 비교 | 낮은 전압 | 중간 전압 | 높은 전압 |
| --- | ---: | ---: | ---: |
| ECG 수 / HYP 양성 수 | 560 / 14 | 1,022 / 75 | 547 / 179 |
| A AUROC | .883830 | .896037 | .885293 |
| 외부 probe AUROC | .738749 | .776262 | .761416 |
| A 양성 median p(HYP) | .148965 | .232365 | .700724 |
| 외부 양성 median p(HYP) | .051628 | .148027 | .471228 |

외부 probe의 HYP 약점은 전압 strata를 나눈 뒤에도 관찰됐다. 낮은 전압의 양성은14건뿐이고 집단별 질환 구성도 다르므로 이 표에 인과·확정 subgroup 우위 해석을 붙이지 않는다. 확률의 차이는 표현뿐 아니라 calibration도 포함한다. 낮은 전압군에서는 두 모델 모두0.5 threshold에서14건을 놓쳤지만, 이는 검증에서 선택한 임상적 operating point가 아니다.

16개 validation 기록에 전체 lead의 전압을 .5배/2배로 바꾸면 외부 전처리 출력은 **최대오차0으로 같았다**. Global z-score가 절대 전압 크기를 지운다는 변환의 특성을 확인한 것이며, 이 정보 제거가 HYP 손실의 원인이라고 입증한 실험은 아니다. 현재 마지막block 적응 역시 같은 입력을 유지하므로 제거된 단일 global scale을 직접 복원할 수는 없다. 다만 형태·유도 간 상대 전압 등 연관 정보로 예측이 나아질 가능성은 남는다.

두 모델 score Spearman 상관은 CD .736/HYP .751/MI .851/NORM .930/STTC .891이다. 상관이 낮다는 사실만으로 오류 상보성이나 ensemble 이득을 주장하지 않는다. 현재 외부표현을 A에 결합하지 않는다. [마지막block 적응](../external_adaptation/README.md) 결과를 먼저 확인하고, 이후에도 약점이 남을 때 입력 정보 보존 또는 다른 외부표현 선택을 별도 가설로 정한다.

코드: [error_analysis.py](error_analysis.py). 입력캐시 전체SHA, 두 예측파일의 동일ID·label을 확인했다. [strata 전체표](tables/errors/amplitude_strata.csv), [상관](tables/errors/score_correlation.csv), [검증](tables/errors/verification.json). 이 분석은 새 독립 검증 fold나 통계적 확인 연구가 아니다.

![HYP와 전압 strata](tables/errors/hyp_amplitude.png)
