# Residual × EMA: 단독 이득을 더할 수는 없었다

2026-12-01, seed42 factorial. **EMA 위의 residual 추가 AUROC는 매우 작고 불확실했다.** Residual 단독 AP 신호는 보존하지만 조합이 단독 이득을 합산해 주지는 않았다. [3-seed 계획](REPRO_PLAN.md)에 따라 단독 효과와 EMA 위의 효과를 구분해 반복 확인한다. 이 문서는 최초 단일 seed 결과이며 후속 결과로 덮어쓰지 않는다.

## 같은 학습 경로에서의 비교

Fold1–7/8, seed42, 원래 0.8초 JS/RMS/균일 BCE/AdamW3e-4를 유지했다. 모든 online 경로는 best18/종료23 epoch였다. EMA는 같은 budget 안에서 자기 최소 BCE를 선택했다.

| 설정 | AUROC | AP | BCE | Validation Fmax | 최악 offset AUROC | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear online | .943004 | .854634 | .243282 | .827761 | .939755 | 18 |
| Linear EMA | .944535 | .859454 | .239770 | .831522 | .941976 | 23 |
| Affine online | .943212 | .857617 | .242818 | .831026 | .940500 | 18 |
| Affine EMA | .944583 | .860385 | .239502 | .834465 | .942037 | 21 |
| GELU online | .943496 | .856589 | .242031 | .832716 | .940194 | 18 |
| GELU EMA | .944604 | .860173 | .238866 | .835988 | .942007 | 21 |

추론 파라미터는 linear215,461, residual236,266이다. EMA는 checkpoint 하나의 추론으로 추가 forward가 없다. **학습 경로3개/결과 checkpoint6개**, 시간 합계 676.14초다(195.56+240.08+240.51). 공유 경로의 시간을 두 번 더하지 않는다. Epoch validation은 포함하고 사후 평가/전송은 제외한다.

## 추가 가치와 상호작용

환자 paired bootstrap500, 고정 seed/checkpoint의 탐색적 구간이며 보조 다중 비교를 보정하지 않았다.

| 대조 | Δ AUROC [95% 구간] | Δ AP [95% 구간] |
| --- | --- | --- |
| Affine EMA − linear EMA | +.000049 [−.000966,+.001034] | +.000931 [−.001203,+.003497] |
| GELU EMA − linear EMA | +.000069 [−.000889,+.001009] | +.000720 [−.001505,+.003473] |
| GELU EMA − affine EMA | +.000020 [−.000622,+.000628] | −.000211 [−.001727,+.001213] |
| Affine EMA interaction | −.000159 [−.000837,+.000551] | −.002053 [−.003876,−.000166] |
| GELU EMA interaction | −.000423 [−.001010,+.000255] | −.001236 [−.002938,+.000583] |

상호작용은 `(residual EMA−residual online)−(linear EMA−linear online)`이다. 모든 모델에 같은 재표집 환자를 사용했다. Affine의 AP 이중 차이는 음수로, 단독 residual AP 이득의 일부가 EMA와 중복된다는 해석에 부합한다. 선택 epoch가 달라 순수한 평균 연산 기전을 분리한 검정은 아니다. GELU 상호작용 구간은 0을 포함한다.

EMA는 각 residual 자체보다 높았다(affine AUROC +.001372, GELU +.001108). 이것을 “residual이 EMA보다 우수하다”로 바꿔 읽으면 안 된다. 핵심 추가 가치는 위 첫 두 행이다. 두 조합 모두 STTC AUROC 점차이는 음수지만 class별 구간은 모두 0을 포함한다. 큰 손실은 확인되지 않았으나 동등성을 입증한 것도 아니다.

최악 offset 추가 차이도 affine +.000061 [−.001052,+.001012], GELU +.000031 [−.000860,+.000896]로 작았다. EMA만으로 얻은 이동 이득 +.002221과 구별한다. [학습/이동 곡선](../../../reports/figures/residual_ema.png)에서 EMA 세 조건은 거의 겹친다.

## 검증과 판정

- Source `4250ace`, Vast RTX3090/torch2.14.1+cu130, bundle `checkpoints/active/residual_ema/20261201T020031Z/`. 다운로드 연결이 한 번 중단됐으나 재전송 후 **94개 파일 모두 SHA-256 검증**했다.
- Online 세 조건의 weight와 원래 학습 이력은 이전 head 실험과 정확히 일치했다. Linear EMA weight도 이전 EMA 실험과 정확히 같았다. [검증 기록](tables/control_verification.json)을 보존한다. CPU 재추론 최대 확률 차이는 1.49e-6 이하([replay](tables/replay.json)).
- 조합 source 실행 전 전체156개 검증 통과. 후속 3-crop/seed 집계까지 포함한 최신 suite는162개 통과했다. 검증에는 초기화/RNG, shared budget, own BCE 선택, 단일 경로의 EMA export, joint interaction 및 seed/cost 정합성이 포함된다.
- [원래 위치 구간](tables/paired_deltas.csv), [robustness 구간](tables/robustness_paired_deltas.csv), [class 지표](tables/per_class.csv), [전체 점수](tables/comparison.csv)를 함께 보존한다.

**분류:** residual은 단독 AP의 양의 신호가 있는 후보이며, 현재 EMA 조합의 추가 가치는 작은 미확정 신호다. 곧바로 두 조합 중 winner를 확정하거나 coefficient grid를 하지 않는다. Seed43/44의 고정 비교로 이 구분을 보강한다. Fold9/10은 사용하지 않았다.
