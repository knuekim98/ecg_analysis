# B 3단계: 학습 상한 확대와 temporal lead attention 비교

2026-11-30. `checkpoints/archive/lead_geometry/stage3_temporal/`의 네 checkpoint와 원래 위치/offset 예측을 직접 검증했다. Fold 9의 2,146개 기록, 1,917명 환자, seed 42다. Fold 10과 로컬 모델 학습은 사용하지 않았다.

## 학습이 더 진행되지 않은 것인가?

네 모델 모두 **25 epoch까지 실제 실행됐고 best는 20 epoch**였다. Patience 5에 따라 21–25 epoch의 validation BCE가 best보다 높아 종료됐다. 기존 free attention의 train BCE는 20 epoch `0.227223`에서 25 epoch `0.219538`로 내려갔지만, validation BCE는 best `0.269185`를 갱신하지 못했다. Epoch 인자가 무시되거나 gradient 갱신이 중단된 결과가 아니다.

기존 post-compression 두 모델은 B2와 비교해 다음이 모두 **정확히 일치**했다.

- 첫 20 epoch의 train/validation loss 이력.
- 선택된 checkpoint의 모든 model state tensor.
- 저장된 validation 확률.

따라서 이 두 모델의 동일한 점수는 단순 반올림이 아니라 동일한 20-epoch 가중치를 다시 선택한 결과다. 현재 AdamW/lr/early-stopping 조건에서 학습 상한만 확대하는 실험은 종료한다. 다른 optimizer/schedule의 모든 가능성을 부정하는 결론은 아니다.

## 구조 비교 결과

| 모델 | Macro-AUROC | Fmax | STTC 비동반 HYP AUROC | Offset 최저 AUROC |
| --- | ---: | ---: | ---: | ---: |
| A mean-jitter | 0.931182 | 0.806971 | 0.879768 | **0.916984** |
| A class-attention | **0.931701** | 0.808491 | 0.876563 | 0.911224 |
| B3 post / free | 0.931252 | 0.809375 | **0.885201** | 0.907808 |
| B3 post / geometry | 0.931292 | 0.809633 | **0.885300** | 0.907766 |
| B3 time / free | 0.930520 | 0.810976 | 0.877689 | 0.911116 |
| B3 time / geometry | 0.930500 | 0.811012 | 0.877719 | 0.911078 |

Post는 유도별 `16×20→32` 시간 특징 압축 후, time은 압축 전에 lead attention을 적용한다. 새 QRS나 RR 정보를 추가하지 않았다. Fmax는 같은 validation에서 threshold를 탐색한 sample-centric 지표이며 micro/macro-F1이 아니다.

Time/free는 post/free 대비 macro-AP `0.822162→0.822435`, Fmax `0.809375→0.810976`, offset 최저값 `0.907808→0.911116`으로 일부 개선됐다. 그러나 AUROC가 낮아졌고 CD/HYP 약점도 회복하지 못했다. 시간 위치 보존의 효과가 전혀 없었던 것은 아니지만, 현재 형태의 전반적 우위로 이어지지는 않았다.

환자 단위 paired bootstrap 500회의 AUROC 차이:

| 비교 | 차이 | 95% 구간 |
| --- | ---: | --- |
| time/free − post/free | −0.000732 | [−0.002704, +0.001160] |
| time/geometry − post/geometry | −0.000792 | [−0.002777, +0.001113] |
| time/geometry − time/free | −0.000020 | [−0.000080, +0.000039] |
| time/free − A class-attention | −0.001181 | [−0.004268, +0.002017] |

차이는 작으며 구간은 0을 포함한다. 고정 가중치에 조건부인 환자 표본의 불확실성이며 학습 seed 변동을 포함하지 않는다. 3-seed 확인은 계속 보류한다.

## CD와 위치 이동

Time/free의 CD AUROC는 post/free 대비 `0.924072→0.922153`으로 낮아졌다. CD 양성 하위군 대 CD 음성 1,651건의 CD score ranking에서도 1AVB는 `0.893920→0.893996`으로 거의 같고 IVCD는 `0.789910→0.777377`로 낮아졌다. 기존 A는 각각 `0.920147/0.824722`였다. 겹치는 탐색적 하위군이며 별도 subclass 분류기의 평가가 아니다.

Matched-token 0 ms에서 최대 AUROC 하락은 time/free `0.019323`, time/geometry `0.019339`로 post의 약 `0.0235`보다 작다. Time 계열의 최악 offset은 −40 ms였다. A mean-jitter의 하락폭 `0.014077`과 최저값 `0.916984`보다 좋지는 않다. 모든 offset에 공통인 24,246개 박동/2,146개 기록을 사용하며 원래 위치 전체의 24,483개 박동과 구분했다.

같은 가중치에서 time/free mixer를 항등 연산으로 바꾸면 AUROC는 `0.930520→0.909301`이다. 반면 time/geometry의 bias만 0으로 바꾸면 `0.930500→0.930532`다. Lead attention에는 의존하지만 geometry bias의 추가 이득은 이번에도 보이지 않았다. 재학습 없는 제거 검사이므로 mixer 없는 모델을 학습했을 때의 우열이나 임상적 인과를 보여 주지는 않는다.

## 검증과 다음 판단

네 checkpoint의 validation 전체 재추론 최대 확률 차이는 post/free `5.67e-7`, post/geometry `9.32e-7`, time/free `6.30e-7`, time/geometry `1.23e-6`이다. ID/라벨/source/박동 수, QRS manifest/hash, 정규화, 설정과 checkpoint metadata를 대조했다. 모든 비교 모델과 offset의 기록별 라벨/박동 수도 일치했다.

재현: `python experiments/archive/lead_geometry/analyze_results.py --stage 3 --replay`. 결과는 로컬 `outputs/archive/lead_geometry/stage3/`의 comparison/per_class/paired_deltas/history/alignment/cd_cohorts/budget_checks/summary, counterfactuals, geometry_coefficients 및 그림에 저장한다. 기존 `--stage 2` 분석도 유지한다.

**판단: 이 lead-wise attention 계열의 epoch/위치/bias 미세 조정은 멈춘다.** 기존 joint 12-lead CNN 경로를 유지하는 signed 차분 보조 branch에서 해부학적 이웃 대 scrambled 대조군 한 쌍만 다음 실험으로 삼는다. 현재 결과가 raw 경로를 유지할 이유가 되지만 CD 회복이나 성능 향상을 보장하지는 않는다. [4단계 계획](../stage4_contrast/PLAN.md).
