# 고정 mean/attention pooling 결과

2026-12-01. **단일 seed에서 AUROC/AP/최악 offset이 함께 상승한 작은 후보**다. Primary AUROC +.001299 [−.000262,+.002872]는 아직 불확실하며, AP +.004269 [.000725,.007640]의 양의 구간도 고정 weights에서의 환자 표본 불확실성이다. MI 개선과 STTC 손실을 함께 보존하고 고정 .5의 3-seed 확인으로 넘어간다. 비율 grid나 기존 후보 조합을 시작하지 않는다.

## 같은 encoder의 비교

[설계](README.md): 215,461 parameters, 같은 전체 초기 tensors/RNG, 원100 Hz/.8초/JS1. 추가 gate 없이 유효 beat의 균등 weight와 class-attention weight를 절반씩 더했다. 학습된 두 모델의 ensemble이 아니다.

| 조건 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best / 종료 | 학습 초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Control | .943000 | .854637 | .827761 | .939758 | 18 / 23 | 172.4 |
| Half | .944299 | .858907 | .828303 | .941575 | 22 / 27 | 207.3 |

최악 offset +.001817 [−.000119,+.003265], nonzero offset 평균 +.001190 [−.000282,+.002729]. Zero-to-worst 하락폭 차이 −.000557 [−.001223,+.000806]는 불확실하다. 약1.20배 학습시간은 더 늦은 선택·종료를 포함한다. Fmax는 sample-centric validation-tuned 값이다.

Class AUROC 차이는 CD+.001345/HYP+.001061/**MI+.005970**/NORM+.000793/**STTC−.002673**. MI 구간 [.002593,.009678], STTC [−.005112,−.000245], 나머지는0을 포함한다. Class별 구간은 다중 비교 미보정 탐색용이다. STTC 비동반 HYP는 .910506→.908919로 개선되지 않았다.

## Weight 집중도와 판단

Effective beat fraction은 `1/(N×sum(weight²))`이며 1이면 유효 beat 균등 가중이다. Control의 class별 평균 .828–.934에서 Half의 **실제 적용 weight**는 .875–.953으로 높아졌다. Uniform 대비 total variation도 모든 class에서 낮아졌다. 반면 Half의 혼합 전 learned attention은 .697–.858로 더 집중됐다. 네트워크가 규제에 일부 적응했지만 최종 pooling은 더 균등해졌다는 관찰이다. Attention weight를 임상적 원인 설명으로 해석하지 않는다.

현 결과는 작지만 복수 지표가 같은 방향인 후보로 보존한다. [3-seed 설계](REPRO_PLAN.md)에서 MI/STTC tradeoff와 새두seed 평균을 별도로 확인한다. AP의 양의 환자 구간만으로 seed 일반화나 우위를 확정하지 않는다.

Bundle `checkpoints/active/pooling_shrinkage/20261201T062423Z`, source `844d11a`, exit0. 38파일SHA 검증, CPU 전체예측 최대오차 **6.04e-7 미만**. Train1–7/development8/seed42, 2,129 ECG/1,854명, paired bootstrap500회. Fold9/10 미사용.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [weight](tables/pooling_weights.csv), [robustness](tables/robustness_paired_deltas.csv), [재현](tables/replay.json).

![학습과 robustness](tables/audit.png)
