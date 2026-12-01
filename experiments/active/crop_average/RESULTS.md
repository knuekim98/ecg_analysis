# 3-crop 평균: clean 이득은 불확실, 작은 이동에는 개선 신호

2026-12-01. [사전 고정한](README.md) −20/0/+20 ms 확률 평균을 fold8 seed42의 6개 모델에 적용했다. 새 학습은 없다. **Primary linear EMA의 중앙 위치 AUROC/AP 개선은 없었지만, 세 중심의 최악 AUROC에는 양의 구간이 있었다.** 주 성능 개선 모델로 바로 채택하지 않고 추론 비용을 감수할 수 있는 robustness 후보로 보존한다.

## 중앙 위치의 matched 대조

| 모델 | Single macro-AUROC | 3-crop macro-AUROC | Δ AUROC [95% 구간] | Δ AP [95% 구간] |
| --- | ---: | ---: | --- | --- |
| Linear online | .943049 | .943232 | +.000183 [−.000426,+.000686] | +.000626 [−.000742,+.002156] |
| **Linear EMA (primary)** | .944542 | .944504 | −.000038 [−.000538,+.000499] | −.000611 [−.001866,+.000670] |
| Affine online | .943229 | .943606 | +.000377 [−.000237,+.000991] | +.000331 [−.001239,+.001874] |
| Affine EMA | .944595 | .944806 | +.000211 [−.000350,+.000793] | −.000180 [−.001542,+.001206] |
| GELU online | .943539 | .943774 | +.000236 [−.000331,+.000812] | +.000640 [−.000848,+.002256] |
| GELU EMA | .944609 | .944911 | +.000302 [−.000260,+.000863] | +.000271 [−.001155,+.001672] |

6개 모두 clean AUROC/AP 차이 구간에 0이 포함된다. 가장 높은 .944911을 사후 primary로 바꾸지 않는다. Primary의 Fmax도 .831707→.831126으로 올랐다고 할 수 없다. Class AUROC 차이 구간에도 모두 0이 포함된다.

## 이동과 비용

Linear EMA의 중심 −20/0/+20 ms AUROC는 단일 crop에서 .943644/.944542/.943338, 평균 추론에서 .944308/.944504/.944182였다. **이 세 조건의 worst 차이 +.000844 [.000251,.001413]**, 양쪽 이동 평균 차이 +.000754 [.000265,.001206]였다. 중앙→worst 하락폭 감소 자체의 구간은 [−.001847,+.000104]로 불확실하다.

Affine/GELU EMA의 세 중심 worst도 +.000750/+.000666이며 보조 구간은 양수였다. 그러나 이는 여러 탐색 비교 중의 결과이고, **기존 0/±20/±40 ms 다섯 중심 robustness와 다른 평가 범위**다. 평균 추론의 중심 ±40 ms를 계산하려면 ±60 ms의 추가 검증이 필요하다. 현재 결과가 QRS 검출 오류 전반이나 임상 잡음 내성을 보장하지 않는다.

![Primary 이동 곡선과 중앙 위치 차이](../../../reports/figures/crop_average.png)

실제 사용 시 forward3회가 필요하며, 여기서는 저장된 예측을 재사용해 latency를 측정하지 않았다. 모든 arm/offset이 같은 2,129 ECG/1,854명/23,994 token을 사용했다. 원래 24,223 token 평가와 matched-zero를 구분하여 경계 token 229개 제외 효과를 통제했다. 원래 전체 token 점수도 [전체 표](tables/comparison.csv)에 남겼다.

환자 bootstrap500은 고정 seed/checkpoint에 조건부다. [중앙 구간](tables/paired_deltas.csv), [세 중심 robustness 구간](tables/robustness_paired_deltas.csv), [입력 파일·checkpoint SHA와 protocol](tables/provenance.json)을 기록했다. 모델 checkpoint는 [factorial](../residual_ema/RESULTS.md)에서 CPU replay까지 검증했다. 알고리즘 검사에는 세 중심의 정확한 이웃 평균, 확률/shape 검사와 3조건 robustness 계산을 포함했고 전체159개 검증 통과 후 분석했다.

판정은 **robustness 후보, clean 개선 미확정**이다. 기본 추론을 자동 변경하거나 fold9/10 평가를 하지 않았다. 3-seed 모델 비교의 checkpoint 선택에도 평균 추론 점수를 사용하지 않는다.
