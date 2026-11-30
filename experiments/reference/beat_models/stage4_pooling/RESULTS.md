# A 4단계 결과: 진단별 attention과 다음 방향

## 결과와 판단

`beat-class-attention-jitter`는 원래 위치에서 현재 가장 높은 validation macro-AUROC와 Fmax를 보였다. 여기서 **0 ms는 추론 시 crop을 이동하지 않은 조건**이다. 학습에는 세 모델 모두 ±40 ms crop jitter를 사용했다.

| 모델 | Macro-AUROC | Macro-AP | Fmax | HYP AUROC | HYP AP | ±40 ms 범위 최저 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean-Jitter | 0.93118 | 0.82077 | 0.80697 | **0.91078** | **0.67896** | **0.91698** |
| Shared-Attention | 0.93018 | 0.81585 | 0.80474 | 0.90127 | 0.63816 | 0.90882 |
| **Class-Attention** | **0.93170** | **0.82104** | **0.80849** | 0.90827 | 0.66523 | 0.91122 |

앞의 지표는 원래 전체 24,483개 토큰, 위치 스트레스는 모든 offset에서 같은 24,246개 토큰을 사용한 결과다. 기록 2,146건/환자 1,917명, fold 9, seed 42가 동일하다. 두 후보 checkpoint와 run metadata/QRS hash를 확인했고, validation 전체를 CPU로 재추론한 최대 확률 차이는 각각 4.70e-7/7.76e-7 미만이었다. 위치별 파일의 ID·라벨·토큰 수와 AUROC도 검증했다.

Class-Attention은 CD/MI/NORM/STTC의 AUROC/AP가 Mean-Jitter보다 높지만, HYP는 낮다. 전체 점수 차이가 작은 이유는 이 손익이 상쇄되기 때문이다. STTC 비동반 HYP AUROC도 0.87977→0.87656으로 개선되지 않았다. Mean-Jitter는 안정성과 HYP 참조로 함께 보존한다.

환자 단위 paired bootstrap 500회:

| 비교 | Macro-AUROC 차이 | 95% 구간 |
| --- | ---: | ---: |
| Shared-Attention − Mean-Jitter | −0.00100 | −0.00326 ~ +0.00123 |
| Class-Attention − Mean-Jitter | +0.00052 | −0.00078 ~ +0.00188 |
| Class-Attention − Shared-Attention | +0.00152 | −0.00024 ~ +0.00349 |

현재의 작은 차이를 학습 seed까지 재현되는 우위로 확정하지 않는다. 이 구간은 고정 가중치에 대한 환자 표본 변동만 반영한다. 3-seed 실험은 계속 보류한다. Fmax는 같은 validation에서 threshold를 탐색한 지표다.

## 위치 이동 시 성능

| Offset | Mean-Jitter | Shared-Attention | Class-Attention |
| --- | ---: | ---: | ---: |
| −40 ms | **0.91698** | 0.90882 | 0.91122 |
| −20 ms | **0.92606** | 0.92423 | 0.92506 |
| 0 ms | 0.93106 | 0.93019 | **0.93170** |
| +20 ms | **0.92808** | 0.92495 | 0.92761 |
| +40 ms | **0.92239** | 0.91795 | 0.91780 |

Class-Attention의 최대 감소폭은 0.02048로, Mean-Jitter의 0.01408보다 크다. 작은 원래 입력 점수 상승과 정렬 안정성 사이의 tradeoff가 있다. 이는 합성 crop 이동 실험이며 실제 검출기의 오차 분포를 측정하지 않는다.

## Attention이 실제로 작동했는가?

동일한 학습 encoder/classifier를 고정하고, attention weight만 균등하게 바꾸는 추론 실험을 추가했다.

| 학습된 모델 | 학습 attention 사용 | 같은 가중치에서 균등 집계 강제 |
| --- | ---: | ---: |
| Shared-Attention | 0.93018 | 0.92796 |
| Class-Attention | 0.93170 | 0.93009 |

학습한 집계가 현재 예측에 기여한다. 다만 이 비교는 **같은 encoder의 추론 readout만 바꾼 것**으로, 처음부터 mean으로 학습한 모델 대비 인과적 개선량과 같지 않다.

Class-Attention의 effective beat fraction 중앙값은 CD 0.847, HYP 0.935, MI 0.825, NORM 0.852, STTC 0.844다. 균등 가중치이면 1이다. 소수 박동에 완전히 몰리지는 않았으며 HYP는 특히 평균에 가깝다. Attention weight 자체는 전문가 beat annotation이나 인과적 진단 근거가 아니다.

## 다음 결정: B로 전환

A의 구조 탐색은 여기서 잠시 마무리한다. Class-Attention을 원래 입력 점수가 가장 높은 후보로, Mean-Jitter를 안정성/HYP 참조로 보존한다. 집계의 추가 튜닝이나 외부 XResNet 구축은 진행하지 않는다.

**B는 Class-Attention-Jitter의 encoder/집계를 유지하고 유도 입력단만 바꾼다.** 다음 세 후보를 같은 조건에서 Colab 학습하도록 구현했다.

1. I·II·V1–V6의 8유도를 직접 입력.
2. 같은 8유도로 12유도를 고정 재구성.
3. 박동별 유도 전압 통계에서 작은 gate를 학습하고 12유도로 재구성.

단순 압축이 자동으로 성능을 높인다고 가정하지 않는다. 고정 재구성과 직접 입력으로 표현/최적화 효과를 보고, 세 번째 후보로 입력에 따른 유도 가중치의 효과를 확인한다. Class-Attention의 HYP 약점이 이 변경에서 개선되는지도 본다. [B 모델·실행·검증 계획](../../../archive/lead_geometry/README.md).

## 산출물

`python experiments/reference/beat_models/analyze.py --stage 4`로 전체 지표, F1 정의, 환자 bootstrap 및 그림을 재계산한다. 결과는 `outputs/reference/beat_models/stage4/`에 저장했다. Attention 통계와 균등 readout 분석 CSV/JSON도 같은 폴더에 있다. 이번 분석에서는 학습이나 fold 10 평가를 수행하지 않았다.
