# Residual 3-seed: 단독의 작은 신호와 EMA 위 중복을 구별

2026-12-01. [사전 계획](REPRO_PLAN.md)의 seed42 재사용 +43/44 고정 비교를 완료했다. **GELU 단독은 세 seed 모두 AUROC/AP/최악 offset 점수가 높았지만 공동 구간은0을 포함했다. EMA 위 추가 이득은 두 head 모두 거의0이었다.** GELU를 약한 조합 후보로 보존하되, 새 head grid나 즉시 fold9 검증보다 encoder 표현 대조를 우선한다. 불확실성을 동등성 또는 효과 없음의 입증으로 해석하지 않는다.

## 같은 validation에서의 평균

Train1–7/val8, 2,129 ECG/1,854명. 각 seed의 점수를 평균한 값이며 예측 ensemble 점수가 아니다. Online/EMA는 같은 경로에서 각자 최소 validation BCE를 선택했다.

| 모델 | Macro-AUROC | Macro-AP | BCE | 최악 offset AUROC | Fmax |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear control | .942974 | .855512 | .243040 | .939664 | .828727 |
| Linear EMA .99 | .944812 | .860391 | .239265 | .941756 | .832054 |
| Affine residual | .943134 | .856936 | .243295 | .940230 | .829233 |
| Affine + EMA | .944840 | .860424 | .239334 | .941552 | .832465 |
| GELU residual | .943262 | .856756 | .242594 | .940284 | .829969 |
| GELU + EMA | .944884 | .860520 | .238838 | .941739 | .833755 |

## 대응 비교와 불확실성

동일 환자를 모든 seed/arm에 공유하고 seed도 재표집한1,000회 탐색95% 구간이다. 환자만 재표집한 구간도 [원표](tables/repro_bootstrap.csv)에 함께 보존한다. Seed3개와 seed42 기반 후속 선택, 반복 사용한 fold8의 한계가 있으며 다중 비교 보정이나 독립 confirmatory 검정이 아니다.

| 비교 | 평균 ΔAUROC [95% 구간] | 평균 ΔAP [95% 구간] | AUROC/AP/worst 양의 seed 수 |
| --- | --- | --- | --- |
| Affine−control | +.000160 [−.000846,+.001134] | +.001424 [−.001281,+.004400] | 2/3 · 2/3 · 2/3 |
| GELU−control | +.000287 [−.000709,+.001282] | +.001244 [−.001070,+.004251] | 3/3 · 3/3 · 3/3 |
| Affine+EMA−EMA | +.000029 [−.000725,+.000822] | +.000033 [−.001760,+.002018] | 2/3 · 1/3 · 2/3 |
| GELU+EMA−EMA | +.000073 [−.000687,+.000887] | +.000129 [−.001757,+.002132] | 2/3 · 2/3 · 2/3 |

새 seeds43/44만 보면 standalone GELU AUROC +.000185/AP +.000889, standalone affine +.000136/+.000644다. EMA 위 추가 AP는 affine −.000416/GELU −.000167로, seed42에서의 작은 양의 AP 신호가 새 seed에서 유지되지 않았다. 평균 최악 offset 차이는 standalone affine +.000565/GELU +.000619, EMA 위에서는 −.000204/−.000018이다. 이 평균 offset 차이에 별도 seed+환자 joint CI를 계산한 것으로 표현하지 않는다. 각 seed의 paired robustness 구간을 별도로 제공한다.

![Residual의 standalone/EMA 추가 차이](../../../reports/figures/residual_ema_repro.png)

## Class 관찰과 후보 분류

Standalone GELU의 평균 HYP AP +.009891/AUROC +.001627은 보존할 신호다. 반면 MI AP −.001976, STTC AP −.002993/AUROC −.000685여서 모든 진단이 함께 좋아진 것은 아니다. Affine도 HYP AP +.010742, MI/STTC AP −.002564/−.002227의 방향이었다. 이는 탐색적 class 평균이며 class별 joint 유의성을 주장하지 않는다. EMA 위 GELU의 HYP AP 차이는 +.002576으로 작아지고 STTC AP −.002122도 남았다.

- **EMA .99:** 내부 반복 및 기존 fold9 robustness 근거가 가장 강한 조합 후보로 유지한다. 이번 linear 결과는 이전 EMA 연구와 같은 조건의 재현이므로 새로운 독립 seed 근거로 중복 계산하지 않는다.
- **GELU residual 단독:** 작지만 방향이 일관적인 후보. 구간은 넓고 Fmax는 새 두 seed에서 낮았으므로 모든 지표의 우위로 부르지 않는다.
- **Affine residual 단독:** 더 혼합된 신호로 GELU보다 후순위에 보존한다. HYP 관련 관찰은 후속 오류 해석에 남긴다.
- **Residual + EMA:** 현재의 추가 가치는 작다. 다른 encoder/학습법에서 다시 조합할 가능성은 열어 두되, 같은 설정의 width/activation 탐색은 진행하지 않는다.

## 실행과 검증

Bundle `checkpoints/active/residual_ema/20261201T022631Z`, source `3dca57d`, RTX3090/torch2.14.1+cu130. 기존 seed42 bundle94개 파일은 hash로 보존했고 전체283개 다운로드 파일 SHA를 확인했다. 새6개 학습 경로의 합은 **1,308.98초(21.82분)**이며 EMA checkpoint나 재사용 seed42를 이 비용에 다시 더하지 않는다. 전체 bundle에는18개 checkpoint가 있으나 새로운 학습 weight는12개다.

공통 학습 파일14개를 seed42 source와 비교해 동결했다. CPU 재추론의 최대 확률 차이는 seed43에서9.59e-7, seed44에서7.71e-7 이하였고, seed42 감사는 동일 파일 hash를 확인해 재사용했다. 전체18개에 대한 [감사 기록](tables/repro_replay.json)의 최대치는1.49e-6 이하다. 새 seeds43/44의 linear control과 EMA weight는 [이전 decay 연구의 동일 seed와 정확히 일치](tables/repro_previous_controls.json)했다.

[보고 생성 코드](report_repro.py)는 source commit·파일 hash·실제 예측을 확인한 뒤 표와 그림을 보존한다. Encoder 후속의 정밀도 설정은 이 재현 결과에 소급 적용하지 않았다. 후속 공통 dispatch까지 포함한 전체167개 검증을 통과했다.
