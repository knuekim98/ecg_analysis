# 주석 신뢰도와 오류의 연관

2026-12-01. **낮은 명시적 진단 likelihood를 포함한 기록은 보정 후에도 BCE가 높았다. 사람이 검토하지 않은 기록이 더 어렵다는 근거는 없었다.** 이는 annotation의 오류율이나 인과 효과를 측정한 결과가 아니다. 고정된 기준 모델의 fold8 오류를 설명하며, 정답 변경이나 기록 제거는 하지 않았다.

## 관측

[사전 정의](README.md)에 따라 원 class-attention+JS의 고정 IEEE control을 사용했다. Fold8 2,129 ECG/1,854환자, train1–7 14,955 ECG다. 공식 likelihood0은 unknown으로 유지했다.

| 주석 특성 | Train / fold8 비율 | 보정 BCE 차이 [95%구간] | Primary BH q |
| --- | --- | --- | ---: |
| Human 미검토 | 32.26% / 31.38% | −.04021 [−.07009,−.01033] | .02097 |
| Second opinion | 2.47% / 2.30% | +.08101 [−.00301,+.16502] | .07348 |
| 자동 생성 초안 | 36.26% / 35.32% | −.03362 [−.06139,−.00585] | .02948 |
| 1–79 likelihood인 superclass 포함 | 19.73% / 18.37% | **+.14599 [.10123,.19075]** | 1.00e−9 |
| Unknown likelihood인 superclass 포함 | .60% / .47% | +.16419 [−.19210,+.52047] | .36623 |

Label pattern/age band/sex를 보정한 OLS와 환자 cluster CRV1 구간이다. Device까지 추가했을 때 낮은 likelihood의 연관은 +.14741 [.10244,.19238]로 유지됐다. Human 미검토/자동 초안의 차이는 각각−.01845/+.02043이 되어 구간이0을 포함했다. 자동 주석이나 미검토 여부만으로 나쁜 학습 자료를 가려낼 근거는 없다.

HYP 양성268건 중107건, MI 양성538건 중209건이1–79 group이다. 고정.5 threshold의FN 비율은 HYP 저/고confidence 66.4%/36.0%, MI53.1%/14.9%였다. 낮은 confidence가 모호한 실제 파형·질병 복잡도·라벨 불확실성 중 무엇을 반영하는지는 이 관찰로 분리할 수 없다. Unknown은10건뿐이어서 별도의 학습 규칙을 만들 근거가 약하다. CD의 low group도9건이라 제한적으로 해석한다.

Folds1–8의17,084 labeled raw100Hz 기록을 전체12lead/10초 float32 byte hash로 검사한 결과 완전중복0, train↔val 완전중복0이었다. **근접중복이나500Hz 차이까지 배제한 결과는 아니다.** 공식1.0.3의 중복 제거 이력과 양립하지만, 이 검사만으로 모든 자료 누출을 배제했다고 쓰지 않는다.

## 다음 가설

현재presence 기반5-class 정답과 전체평가 cohort를 유지한다. 다음 독립 가설은 낮은 명시적confidence의 positive loss를 제한적으로 줄이는 방법이다. 단순히 HYP/MI의 positive 가중치를 줄인 효과와 구별하도록 **기존 BCE / class별 평균 가중 대조 / 개별confidence 가중** 세 조건을 별도 사전 설계한다. 이를 모델 입력에 넣거나 low-confidence validation을 제거하지 않는다. 전체 및 낮은confidence positive의 순위가 나빠지는지도 함께 보고하며, 현재 관찰을 성공 보장으로 해석하지 않는다.

[분포](tables/distribution.csv), [보정 분석](tables/associations.csv), [class별 진단](tables/confidence_slices.csv), [중복 검사](tables/exact_duplicates.csv), [checkpoint·자료 SHA](tables/provenance.json)를 보존한다. Fold9/10 예측·파형을 새로 읽지 않았다.

![확신도별 고정 모델 오류](tables/confidence.png)
