# 5-superclass 조합별 BCE 기여 조정 결과

2026-12-01. [사전 설계](README.md)의 두 조건을 학습·평가했다. **조합별 가중 BCE는 사전 채택 기준을 통과하지 못했다.** Macro-AP 점수는 조금 높았지만 macro-AUROC/BCE/이동 후 절대 성능은 낮아졌고 STTC AUROC 하락 구간은 0을 포함하지 않았다. EMA 0.99는 향후 조합 후보로 보존하며 이번 대조에는 포함하지 않았다.

## 고정한 조건

- 학습 14,955 ECG/12,969명, 검증 2,129 ECG/1,854명. Raw mV + train-only 공통 RMS, 기존 100 Hz/0.8초 QRS cache와 215,461-parameter class-attention을 유지한다. 새로운 캐시·subclass label·외부 weight는 사용하지 않는다.
- 두 조건은 같은 초기화, record shuffle, two-view crop, AdamW LR 3e-4/weight decay .01/batch 128, JS weight 1이다. 각 조건은 최대 40 epoch/비가중 validation BCE patience 5로 종료하며 같은 비가중 BCE의 최소 epoch를 선택한다.
- Train 조합 빈도 30 이상은 `clip(c/sqrt(n),.5,2)`, 30 미만은 1이다. Clipping 후 전체 record 평균이 1이 되도록 `c`를 계산했다. 두 view의 가중 BCE를 평균하고 비가중 JS를 더하며, batch weight 합으로 다시 나누지 않는다. 서로 다른 조건의 train BCE는 같은 척도가 아니다.
- Train-only 적합에서 `c=39.858819332766345`, NORM 단독 0.500035, HYP 단독 2.0, HYP+STTC 1.657908이었다. HYP 양성 BCE 기여 비중은 12.38%→23.42%, NORM은 44.56%→25.25%다. 기록의 실제 prevalence나 sampling 비율이 바뀐 것은 아니다.
- Source `6e91349c35c68c953468a147c8f8082e4519ec96`, 결과 `checkpoints/active/class_balance/20261201T002240Z/`. 기존 Vast RTX 3090/PyTorch 2.14.1+cu130/FP32/workers 2/CPU threads 4에서 실행했다.

## 판정 기준

주 지표 macro-AUROC, 보조 macro-AP/5-class 지표 및 matched-token 0/±20/±40 ms robustness다. 환자 paired bootstrap 500회의 AUROC 차이 구간 하한 >0, AP 점 차이 ≥0, 클래스별/최악 offset AUROC 구간 전체가 음수가 아닐 때만 추가 seed 확인 후보로 삼는다. Fmax는 validation-tuned sample-centric 지표이며 micro-F1과 다르다. 한 seed와 반복 사용한 개발 fold에 조건부인 분석이다.

## 전체 지표와 비용

| 지표 | Uniform JS | Bounded BCE + JS | Bounded − uniform |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.943004 | 0.941124 | −0.001880 |
| Macro-AP | 0.854634 | 0.855233 | +0.000599 |
| 비가중 validation BCE | 0.243282 | 0.248227 | +0.004946 |
| Sample-centric Fmax | 0.827761 | 0.826126 | −0.001635 |
| 최악 offset AUROC | 0.939755 | 0.937370 | −0.002385 |
| STTC 비동반 HYP AUROC | 0.910539 | 0.911884 | +0.001345 |
| Best / 실행 epoch | 18 / 23 | 23 / 28 | — |
| 학습 시간 (초) | 193.37 | 229.24 | +35.87 |

총 두 번 학습, **422.61초(7분 3초)**였다. 학습 중 validation 비용은 포함하고 사후 평가·bootstrap·전송은 제외한다. 가중 조건은 더 늦은 epoch에서 선택됐지만 최종 비가중 BCE도 더 높았다. 같은 최대 epoch/patience 규칙이며 고정 update 수의 비교는 아니다.

환자 paired bootstrap 500회에서 ΔAUROC의 95% 구간은 **[−0.004260,0.000464]**, ΔAP는 **[−0.005270,0.007053]**다. 전체 AUROC의 유의한 하락까지 확정할 수는 없지만 개선을 지지하는 구간도 아니며, 작은 AP 상승 역시 확정적이지 않다.

## 클래스별 tradeoff

| 클래스 | Δ AUROC | AUROC 차이 95% 구간 | Δ AP | Δ BCE |
| --- | ---: | --- | ---: | ---: |
| CD | −0.004348 | [−0.010855,0.001281] | +0.000014 | +0.006236 |
| HYP | −0.001009 | [−0.007498,0.005262] | +0.008348 | +0.002341 |
| MI | +0.002881 | [−0.001135,0.007451] | +0.001936 | −0.000004 |
| NORM | −0.002200 | [−0.004988,0.000491] | −0.002777 | +0.009636 |
| STTC | −0.004722 | [−0.009241,−0.000809] | −0.004526 | +0.006520 |

HYP AP와 MI AUROC의 점 개선은 보존한다. 그러나 HYP 전체 AUROC/BCE는 좋아지지 않았고, STTC는 사전에 정한 클래스별 보호 기준을 위반했다. 클래스별 구간은 다중 비교 보정 없는 탐색 결과다. AP 차이의 클래스별 구간을 추가 계산하지 않았으므로 HYP AP의 확정적 개선을 주장하지 않는다.

고정 0.5 threshold에서 HYP FN은 129→112로 줄었지만 FP는 40→64로 늘었다. NORM FN은 101→139, FP는 142→116이었다. CD/MI도 FN 감소와 FP 증가가 함께 나타났다. 이는 진단 순위 개선과 확률·운영점 이동을 구분해야 함을 보여 주며 0.5가 최적 임상 운영점이라는 뜻은 아니다. 이 결과를 보고 threshold나 checkpoint를 다시 고르지 않았다.

## 조합별 오류와 HYP의 조건부 결과

| Validation 조합 | 기록 수 | Uniform record BCE | Bounded record BCE |
| --- | ---: | ---: | ---: |
| HYP 단독 | 64 | 0.522990 | 0.392138 |
| CD+HYP | 31 | 0.490103 | 0.428686 |
| MI 단독 | 266 | 0.316361 | 0.271469 |
| NORM 단독 | 889 | 0.103791 | 0.144162 |
| STTC 단독 | 241 | 0.246657 | 0.287877 |
| HYP+STTC | 72 | 0.322210 | 0.324111 |

가중 기여를 늘린 일부 어려운 조합의 오류는 줄었으나 큰 집단과 다른 조합에 손실이 생겼다. 여기의 BCE는 **기록당 다섯 출력의 평균**이고 각 집단의 질환 난이도를 통제한 인과 추정은 아니다. 조합별 추가 구간은 계산하지 않았다.

STTC− 집단(1,615건/HYP+ 122건)의 HYP AUROC/AP는 0.910539/0.547681→0.911884/0.572320, 양성 HYP BCE는 1.458348→1.173008이었다. STTC+ 집단(514건/HYP+ 146건)도 AUROC/AP가 0.916859/0.839517→0.917064/0.843200으로 조금 높았다. 같은 stratum의 두 모델 비교이며 서로 다른 prevalence를 가진 strata의 AP를 직접 우열 비교하지 않는다.

두 stratum 내부 AUROC가 높아져도 전체 HYP AUROC는 낮아질 수 있다. 전체는 **서로 다른 stratum의 양성·음성 쌍**까지 포함하기 때문이다. 모든 HYP 양성 268건 × 음성 1,861건의 498,748쌍을 분해해 원래 pooled AUROC를 재구성했다.

| HYP 양성 / 음성의 STTC 상태 | 전체 쌍 비중 | Uniform AUROC | Bounded AUROC |
| --- | ---: | ---: | ---: |
| − / − | 36.52% | 0.910539 | 0.911884 |
| − / + | 9.00% | 0.818625 | 0.841701 |
| + / − | 43.71% | 0.964827 | 0.956592 |
| + / + | 10.77% | 0.916859 | 0.917064 |

어려웠던 STTC− HYP 양성 대 STTC+ 음성의 순위는 좋아졌지만, 비중이 큰 반대 방향 쌍의 순위 저하가 이를 상쇄했다. 이는 단순히 HYP support를 늘리면 전체 순위도 개선된다는 가정의 한계를 보여 준다. 쌍들은 같은 기록을 반복 포함하므로 독립 표본으로 취급하거나 쌍 수로 신뢰구간을 축소하지 않았다. 탐색적 기술 분석이며 기저 shortcut의 원인을 입증하지 않는다.

## Crop robustness

최악 offset은 양쪽 모두 +40 ms였다. Bounded−uniform 최악 offset AUROC 차이는 **−0.002385 [−0.004969,−0.000106]**, 비영 offset 평균 차이는 **−0.002455 [−0.004737,−0.000215]**였다. 사전 최악 offset 보호 기준도 충족하지 못했다.

다만 matched-zero에서 최악 offset까지의 하락폭은 0.003294→0.003722이며, 하락폭 차이 +0.000428의 구간은 [−0.000934,0.001781]로 0을 포함했다. **이동 후 절대 점수 저하와 위치 민감도 증가의 확정적 증거는 구분한다.** 원래 crop과 matched-zero도 경계 token 구성이 다르다.

![고정 checkpoint의 crop 이동 성능과 학습 곡선](../../../reports/figures/class_balance.png)

## 검증과 결정

- 원격 exit 0, **38개 결과 파일의 SHA-256** 원격·로컬 일치. 두 checkpoint의 CPU 재추론 최대 확률 오차는 각각 1.012×10⁻⁶/1.732×10⁻⁶으로 허용 2×10⁻⁵ 이내였다.
- 두 조건의 초기 state가 같았다. 새 uniform 대조는 이전 EMA 3-seed 묶음의 seed-42 online JS와 **선택 가중치·공통 학습 이력·예측이 정확히 같았다.** 추가적인 fit 절차가 기존 경로를 바꾸지 않았다.
- 138개 회귀 검증을 통과했고 실제 metadata에서 train-only counts/가중치/hash를 재검증했다. Summary/record export, 환자·label·token, 정규화·cache, loss 식과 checkpoint 선택도 확인했다. HYP 쌍 분해의 합은 원 pooled AUROC와 일치했다.

**이번 bounded-combination BCE는 채택하지 않고 uniform JS를 유지한다.** Primary AUROC 기준, STTC 보호 기준, 최악 offset 보호 기준에 미달하므로 추가 seed/fold-9 확인으로 확대하지 않는다. AP 또는 HYP 단독 BCE의 점 개선을 전체 진단 성능 개선으로 바꾸어 해석하지 않는다. 단일 seed의 한 가중 방식에 대한 결과이므로 모든 불균형 보정이 무효라는 뜻은 아니다. 새 근거 없이 가중치 계수 sweep을 추가하지 않는다.

EMA 0.99는 별도 실험의 부분적 이득에 근거해 **향후 유망한 변경과 조합할 후보로 계속 보존**한다. 현재 가중 방식에 바로 얹어 성능을 복구하려고 하지는 않는다. 이번에는 설계한 두 모델의 구현·학습·분석까지 완료했으며, EMA 조합과 추가 seed/fold 9/10은 실행하지 않았다.

원본 표: [전체](tables/comparison.csv), [클래스별](tables/per_class.csv), [환자 구간](tables/paired_deltas.csv), [학습 가중치](tables/experiment_training_weights.csv), [label 기여](tables/experiment_label_contributions.csv), [조합 오류](tables/experiment_combination_errors.csv), [HYP strata](tables/experiment_hyp_sttc_strata.csv), [HYP 쌍 분해](tables/experiment_hyp_pair_strata.csv), [robustness 구간](tables/experiment_robustness_paired_deltas.csv), [판정](tables/experiment_decision.json), [검증](tables/experiment_verification.json).
