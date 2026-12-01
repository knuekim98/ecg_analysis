# 작은 기록 단위 잡음 증강 결과

2026-12-01. **Clean·이동 평가에서 작은 양의 신호가 있어 미래 후보로 보존한다.** 확정 우위나 잡음 특이 robustness 개선으로 채택하지 않으며, 즉시 다른 후보에 결합하지 않는다.

## 고정 비교

[설계](README.md): 원class-attention+JS1,215,461parameters/같은 초기화, train1–7/val8, seed42, float32/TF32 off. Raw mV에std.02mV Gaussian 잡음을 추가한10초 기록에서 두 crop을 만든다. Control도 같은 난수 호출을 하고 잡음에0을 곱하므로 crop RNG를 맞췄다. 이 추가난수 호출 때문에 과거 control과는 학습 경로가 달라 **이번 paired control만 primary 기준**이다. QRS는 바꾸지 않았다.

| 모델 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 학습시간 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Matched control | .943680 | .855796 | .829068 | .940075 | 18/23 | 214.5초 |
| Gaussian .02mV | .944521 | .859153 | .833267 | .941323 | 22/27 | 256.9초 |

Primary ΔAUROC **+.000840 [−.000756,+.002317]**, ΔAP **+.003357 [−.000139,+.006303]**, worst offset **+.001248 [−.000582,+.002716]**. 모두 환자 대응500회 탐색 구간에0이 포함된다. MI AUROC는+.003867 [.000638,.007496]로 높은 신호가 있었지만 class 다중비교 보정 없는 보조 결과다. STTC는−.001275로 방향이 반대이며 구간은0을 포함한다. STTC 비동반 HYP도 .914069→.912707로 약해져 모든 오류가 줄었다고 해석하지 않는다.

## 고정 잡음 스트레스

학습을 끝낸 두 checkpoint에 같은record ID 기반 고정Gaussian(seed1701)을 추가했다. QRS/token은 고정하고 std0/.02/.05mV를 사전 지정했다. 원 기록의 실제잡음은 별도로 측정한 것이 아니며 임상잡음/검출기 전체의 성능을 뜻하지 않는다.

| 추가std | Control AUROC / AP | 증강 AUROC / AP | ΔAUROC [환자95%구간] |
| --- | --- | --- | --- |
| 0 | .943680 / .855796 | .944521 / .859153 | +.000840 [−.000756,+.002317] |
| .02mV | .943526 / .855441 | .944308 / .858674 | +.000783 [−.000832,+.002238] |
| .05mV | .942359 / .853335 | .943076 / .855884 | +.000718 [−.000891,+.002236] |

Candidate의 절대점수는 높지만 clean→.05mV AUROC 하락은control .001322/candidate .001444로 더 작지 않다. 따라서 **잡음 강도가 커질수록 이득이 증가하거나 잡음 민감도가 감소했다는 증거는 없다.** .05mV의Fmax도 .824665/.824550로 비슷하다. 주 근거는 작은 regularization 성능 신호다.

## 판단·보존

Control보다4epoch 더 학습했고 총시간1.20배였다. 단일seed·반복사용fold8의 불확실성을 유지하며 반경 grid나 조합을 시작하지 않는다. 이후 후보를 압축할 때 새seed와 MI/STTC tradeoff를 확인할 우선순위를 부여한다. 지금은 기존 계획의 독립SAM optimizer 및 입력대역/학습데이터양 가설을 먼저 진행한다.

Bundle `checkpoints/active/signal_noise/20261201T044201Z`, source`f925ff0`, exit0,38파일SHA 확인. CPU재추론 최대차이9.62e-7, 같은2,129기록/1,854환자·정규화·QRS/token·최소BCE 선택 확인. Fold9/10 미사용. [비교](tables/comparison.csv), [paired](tables/paired_deltas.csv), [class](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [noise 비교](tables/noise_stress/comparison.csv), [noise paired](tables/noise_stress/paired_deltas.csv), [재현](tables/replay.json).

![학습과 이동](tables/audit.png)

![고정 잡음 스트레스](tables/noise_stress/noise_stress.png)
