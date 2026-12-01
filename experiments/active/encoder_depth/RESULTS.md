# Encoder 내부 시간축 residual: 작은 신호, 우위 미확정

2026-12-01. [사전 계획](README.md)의 primary temporal−pointwise macro-AUROC는 **+.000226 [−.000653,+.000990]**였다. 원 control 대비는 +.000098 [−.001195,+.001421]로 더 작았다. Temporal의 AP·Fmax·이동 성능은 높고 BCE는 낮았지만, clean/robustness의 대응 구간은0을 포함했다. 현재 구조를 새 기준으로 채택하거나 kernel/width grid로 확대하지 않는다. **단일 seed의 작은 성능·robustness 신호를 보존하는 후보**로 남긴다.

## 같은 조건의 세 모델

Train1–7/val8, seed42, 2,129 ECG/1,854명이다. Input0.8초/QRS/normalization/JS/optimizer/selection 정책은 동일하다. 이번 독립 프로토콜은 float32, AMP off, cuDNN·matmul TF32 off이며 control도 새로 학습했다.

| 지표 | Control | Pointwise residual | Temporal residual |
| --- | ---: | ---: | ---: |
| Parameters | 215,461 | 240,037 | 240,037 |
| Macro-AUROC | .943000 | .942873 | .943099 |
| Macro-AP | .854637 | .855286 | .855595 |
| Validation BCE | .243280 | .243156 | .242322 |
| Fmax | .827761 | .829447 | .831481 |
| 최악 offset AUROC | .939758 | .939858 | .940611 |
| Best / 종료 epoch | 18 / 23 | 18 / 23 | 18 / 23 |
| 학습 시간(초) | 177.79 | 186.82 | 181.10 |

세 학습 합계545.71초다. 두 후보는 추가 파라미터 수와 초기 함수를 맞췄지만 hidden width는 다르므로 시간축 대 채널축 용량 배분의 비교다. 원 control보다 파라미터가11.4% 늘었다. 이 짧은 단일 실행의 시간 차이를 일반적인 처리량 우위로 해석하지 않는다.

## 대응 구간과 tradeoff

환자 bootstrap500의 고정 seed/checkpoint 조건부 탐색95% 구간이다.

| 비교 | ΔAUROC | ΔAP | Δ최악 offset AUROC |
| --- | --- | --- | --- |
| Pointwise−control | −.000127 [−.001141,+.000953] | +.000649 [−.001884,+.003515] | +.000100 [−.001052,+.001248] |
| Temporal−control | +.000098 [−.001195,+.001421] | +.000958 [−.002088,+.004058] | +.000853 [−.000619,+.002216] |
| Temporal−pointwise | +.000226 [−.000653,+.000990] | +.000309 [−.002042,+.002480] | +.000753 [−.000246,+.001662] |

Temporal−control의 matched-zero→worst 하락폭 차이는 −.000778 [−.001606,+.000090]으로 개선 방향이지만 역시0을 포함한다. Mean offset 차이 +.000633도 미확정이다. Class AUROC는 CD +.001221, NORM +.000706, HYP +.000317, MI −.000189, STTC −.001562이며 모두 구간에0이 포함된다. 낮은 전체 BCE가 모든 클래스의 순위 개선을 의미하지는 않는다.

![이동 성능과 학습 곡선](../../../reports/figures/encoder_depth.png)

## 검증과 다음 결정

- Source `7b88d9a`, bundle `checkpoints/active/encoder_depth/20261201T030320Z`, RTX3090/torch2.14.1+cu130. 전송 중 연결이 한 번 끊겼으나 재전송 후52개 파일 SHA를 모두 검증했다.
- 초기 logits/기존 weight/RNG, 동일 추가 parameter 수, masking/gradient, temporal support와 고정 precision/dispatch를 포함한 전체167개 검증 통과. 세 run의 shared initialization hash와 normalization도 일치했다.
- CPU 재추론 최대 확률 차이는9.79e-7 이하([replay](tables/replay.json)). Zero-initialized 최종 conv의 학습 후 norm이 pointwise2.567/temporal2.467로0이 아니어서, 추가 경로가 전혀 업데이트되지 않은 실험은 아니다.
- 이전 TF32 허용 control과 weight가 bitwise 같지는 않았다. 예상한 precision 정책 변경이며 이번의 matched IEEE control로만 효과를 계산했다. [검증 기록](tables/control_verification.json), [환경](tables/environment.json), [원래 위치 구간](tables/paired_deltas.csv), [이동 구간](tables/robustness_paired_deltas.csv)을 보존한다.

Temporal은 약한 조합 후보로 남기고 pointwise는 현재 추가 가치가 작은 대조로 기록한다. 두 모델 모두 효과 없음의 동등성 검정을 통과했다는 뜻은 아니다. 이미 반복 근거가 더 있는 EMA .99/GELU 후보를 유지하면서, 다음은 구조 확장보다 **selection fold와 assessment fold를 분리한 BCE/AUROC/AP checkpoint 선택 대조**를 우선한다. [다음 실험 계획](../../../reports/NEXT_STUDY.md)에 고정 조건과 미실행 상태를 명시했다. Fold9/10은 사용하지 않았다.
