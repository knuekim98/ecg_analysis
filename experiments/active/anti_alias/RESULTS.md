# 고정 저역통과: 이 설정에서는 clean·이동 성능이 낮아짐

2026-12-01. [사전 설계](README.md)의 동일 파라미터/연산 경로에서 identity와 binomial filter를 비교했다. **Blur−identity AUROC −.001967와 최악 offset −.001949의 구간은 음수였다.** 이 kernel/위치 조합을 새 기준이나 EMA 조합에 넣지 않는다. 모든 anti-alias 방법이 무효라는 결론은 아니다.

## 수치와 비용

Train1–7/val8, seed42, 기존 0.8초 JS·RMS·학습/선택 정책을 유지했다. 두 조건 모두215,461개 학습 파라미터이며 고정 filter만 다르다.

| 지표 | Identity control | Binomial blur |
| --- | ---: | ---: |
| Macro-AUROC | .942997 | .941031 |
| Macro-AP | .854627 | .851892 |
| Validation BCE | .243296 | .245410 |
| Validation Fmax | .827717 | .826164 |
| 최악 offset AUROC | .939758 | .937809 |
| Best / 종료 epoch | 18 / 23 | 13 / 18 |
| 학습 시간(초) | 176.74 | 139.50 |

두 학습 합계316.24초다. Blur가 빨리 끝난 것은 early stopping 때문이며 더 빠른 처리량을 뜻하지 않는다. Identity는 원래 stride2 연산과 수학적으로 같지만 GPU 알고리즘/rounding으로 원 JS와 bitwise 같은 경로는 아니다. 점수는 원 JS .943004와 매우 가까웠다.

환자 paired bootstrap500, 고정 seed/checkpoint에 조건부인 탐색 구간이다.

- Primary AUROC 차이 **−.001967 [−.003955,−.000164]**. AP −.002735 [−.007340,+.002131].
- STTC AUROC −.003288 [−.006331,−.000479]. MI 점차이만 약간 양수였고 모든 다른 class 점차이는 음수였다. 보조 class 비교의 다중성은 보정하지 않았다.
- 최악 offset −.001949 [−.003935,−.000104], 양쪽 이동 평균 −.001898 [−.003780,−.000149]. Matched-zero→worst 하락폭 차이는 −.000044 [−.001106,+.001148]로 개선 근거가 없다. JS train loss가 더 작아도 진단 순위나 이동 성능이 개선된 것은 아니다.

![이동 곡선과 학습](../../../reports/figures/anti_alias.png)

## TF32 차이를 분리한 재추론 검증

최초 CPU replay는 최대 확률 차이가 control .000536 / blur .000693으로 기존2e-5 기준을 넘었다. 이를 무시하거나 tolerance를 늘리지 않았다. 같은 RTX3090에서 **전체2,129 ECG**를 TF32 on/off로 다시 추론해 원인을 확인했다.

| 검증 | Control 최대 확률 오차 | Blur 최대 확률 오차 |
| --- | ---: | ---: |
| GPU TF32 on − 저장된 GPU export | 2.97e-8 | 2.98e-8 |
| CPU − GPU TF32 off(IEEE) | 6.56e-7 | 5.36e-7 |

두 검증 모두 기존2e-5 기준을 통과했다. Tensor dtype은 float32/AMP 미사용이지만 cuDNN TF32는 허용돼 있었다. TF32-off로 추론할 때 AUROC는 control .943002, blur .941034로 변해 차이 방향과 크기는 유지됐다. 이 확인은 **동일한 학습 weight의 추론 정밀도 감사**이며 IEEE-only 재학습을 수행한 것은 아니다.

일반 감사 기준은 그대로다. 이 실험에 한해 해시·cohort·label·정규화가 일치하는 전체 GPU 참조를 명시적으로 제공해야 CPU↔IEEE/GPU↔export 두 검증을 수행한다. [검증 코드](precision.py), [정밀도 기록](tables/precision.json), [정밀도별 점수](tables/precision_scores.csv), [재추론 기록](tables/replay.json)을 보존했다. 향후 계산 정책은 [평가 절차](../../../reports/EVALUATION_PROTOCOL.md)에 명시한다.

## 판정과 provenance

학습 source `37506ee`, bundle `checkpoints/active/anti_alias/20261201T021811Z/`, RTX3090/torch2.14.1+cu130. 원본38개 파일 SHA-256과 추가 정밀도 예측/실행 script 해시를 검증했다. 모델/gradient/identity/DC/Nyquist 및 protocol 검증을 포함한156개 검증 통과 후 학습했으며, 정밀도 참조 검증을 더한 최신 suite는164개 통과했다. [전체 지표](tables/comparison.csv), [원래 위치 구간](tables/paired_deltas.csv), [이동 구간](tables/robustness_paired_deltas.csv)을 기록했다.

현재 구현은 **손실 근거가 있는 후보**로 분류한다. 진단에 필요한 고주파/형태 정보를 줄였을 가능성은 있으나 기전으로 확정하지 않는다. Kernel 길이/위치 grid에 즉시 예산을 쓰지 않고, residual 단독·EMA 조합의 고정3-seed 확인을 우선한다. Fold9/10은 사용하지 않았다.
