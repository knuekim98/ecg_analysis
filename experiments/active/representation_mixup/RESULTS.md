# 표현 공간 보간 규제 결과

2026-12-01. **현재 mixup은 전체 순위 성능 개선 근거가 없고 HYP에 손실을 보였다.** Primary AUROC −.000749 [−.003003,+.001680]는 불확실하지만 HYP −.006967 [−.013755,−.001115]가 나빠졌다. Fmax/AP의 작은 상승만으로 채택하지 않고 α·비중 grid를 중단한다.

## 같은 encoder와 JS에서의 비교

[설계](README.md): 두 조건 모두 원100 Hz/.8초/215,461 parameters, 같은 전체 초기화·crop RNG, JS1. Candidate는 원 BCE절반 + 고정Beta(.4,.4) 표현보간 BCE절반이다. Affine head 때문에 post-pooling feature 보간을 logit에서 정확히 계산했다. 실제 파형이나 독립 환자를 합성했다는 뜻은 아니다. Validation은 원입력/unweighted BCE로 선택했다.

| 조건 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best / 종료 | 학습 초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Control | .943000 | .854637 | .827761 | .939758 | 18 / 23 | 180.1 |
| Mixup | .942251 | .855136 | .831538 | .939818 | 25 / 30 | 236.4 |

AP +.000499 [−.003990,+.005645], 최악 offset +.000060 [−.002741,+.002129]. 하락폭 차이 −.000838 [−.001964,+.001022]도 불확실하다. Fmax는 sample-centric validation-tuned 값이며 고정 threshold 일반화 성능과 다르다.

Class별 AUROC 차이는 CD+.003078/HYP−.006967/MI+.002383/NORM+.000225/STTC−.002466. HYP를 제외한 구간은0을 포함했다. STTC 비동반 HYP도 .910506→.898526으로 낮아졌다. Class별 구간은 탐색용이며 다중 비교 보정하지 않았다.

## 판단과 검증

전체 AUROC의 음의 점 차이를 확정 손실로 과장하지 않는다. 그러나 목표상 중요한 HYP 손실과 약1.31배 학습시간에서 전체/AP/robustness 이득이 불확실하므로, 현recipe는 **class tradeoff가 불리한 후순위**로 분류한다. 모든 mixup이나 합성 방법이 무효라는 결론은 아니다. 다른 후보에 누적하거나 α탐색을 하지 않는다.

Bundle `checkpoints/active/representation_mixup/20261201T061441Z`, source `e9d3064`, exit0. 38파일SHA 검증, CPU 전체예측 최대오차 **1.25e-6**. Train1–7/development8/seed42, 2,129 ECG/1,854명. 환자 bootstrap500회는 seed/반복development 선택 편향을 포함하지 않는다. Fold9/10 미사용.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [재현](tables/replay.json).

![Robustness와 학습](tables/audit.png)
