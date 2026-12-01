# 조합 전 후보 확정 결과

2026-12-01. **후보 점검을 완료하고 첫 결합 단계의 범위를 원 A 기준, EMA 0.99, 같은정보 250 Hz 입력 경로, CNN–BiGRU dropout 0.2로 좁혔다.** Gaussian .02mV, 선형 추세 제거, GELU residual, 기저선 .02mV는 설정이 확정된 예비 후보다. 예비는 실패 또는 미완료가 아니라 첫 조합에서 사용하지 않을 우선순위다. 새 앙상블·후보 결합·fold9/10 평가는 수행하지 않았다.

신규21개 학습 궤적과 기존9개 checkpoint를 합쳐33개 단독 모델을 점검했다. Train folds1–7, development8의 **2,129 ECG / 1,854명**, seeds42/43/44다. 단독 seed별 지표의 평균이며 확률 평균의 성능이 아니다. 사전 적격 규칙과 실행법은 [README](README.md), 정확한 recipe·checkpoint 경로·SHA·역할은 [FROZEN_CANDIDATES.json](FROZEN_CANDIDATES.json)에 고정했다.

## 확정 목록과 단독 성능

| 역할 | 고정 후보 | Macro-AUROC 평균 ± seed SD | Macro-AP | Fmax | 결정 |
| --- | --- | ---: | ---: | ---: | --- |
| 기준 | A: 100 Hz, 0.8초 beat class-attention + JS1 | .942975 ± .000024 | .855512 | .828790 | 원형 보존 |
| 주 후보 | EMA .99 | .944811 ± .000270 | .860387 | .832074 | 가장 일관적인 단독 개선, A 계열의 우선 후보 |
| 주 후보 | 100→250 Hz 보간 입력 경로 | .944459 ± .002049 | .859542 | .834518 | 신호와 비용 조건 통과; EMA와 한 번의 제한된 조합 대조 대상으로 유지 |
| 이질적 주 후보 | 전체10초 CNN–BiGRU, dropout .2 | .939181 ± .000511 | .846867 | .823449 | A 대체가 아니라 상보성 검증용 구조 |
| 예비 1 | 기록 단위 Gaussian .02mV | .943256 ± .001096 | .857166 | .831740 | 세 seed 방향 양수, 낮은 추론 비용; 효과는 작고 미확정 |
| 예비 2 | 기록·lead별 선형 추세 제거 | .943636 ± .000864 | .857710 | .829479 | AP/MI 신호를 보존하지만 STTC tradeoff 때문에 기본 전처리로 채택하지 않음 |
| 예비 3 | GELU residual head | .943263 ± .000238 | .856752 | .830020 | 작은 이득; 과거 EMA 위 추가 이득도 작아 첫 조합에서 제외 |
| 예비 4 | 느린 기저선 peak .02mV | .943673 ± .000574 | .858404 | .831472 | 추가 두 seed의 clean 이득은 거의0; 합성 기저선 결과 보존 |
| 현재 버전 제외 | CNN–BiGRU dropout .4 | .937063 ± .000675 | .843182 | .821956 | .2보다 AUROC/AP가 세 seed 모두 하락, .2 유지 |

Fmax는 validation에서 threshold를 고른 sample-centric 지표이며 micro-F1이나 독립 test 성능이 아니다. Gaussian/wander의 절대값을 원 A와 빼서 증강 효과로 해석하면 안 된다. 각각 난수 소비를 맞춘 0진폭 대조의 AUROC/AP는 .942639/.855871, .943147/.857498이다.

6개 A 변형 모두 사전 방향·class guard를 통과했고, 250 Hz는 추가 비용 조건도 통과했다. **적격 판정을 사후 변경하지 않았다.** 통과한 후보 중 효과 크기·새 seed·비용·class 손실에 따라 주/예비를 나눈 것은 결과 확인 후의 연구 자원 배분이다. JSON의 `selected`는 적격 보존 목록, `priorities`는 첫 조합의 실제 우선순위다. 고정3-crop은 과거 근거에 따른 별도 예비 추론 정책이며 이 단계에서 재평가하지 않았다. BCE checkpoint 선택도 유지한다.

## Matched 비교와 불확실성

아래는 candidate−control의 세 seed 평균 차이와 **환자·seed 공동 paired bootstrap 95% 구간**이다. 1,000회 재표집하며 같은 환자의 ECG와 같은 seed의 두 모델을 함께 묶었다. 세 seed를 고정한 환자 구간도 [bootstrap.csv](tables/bootstrap.csv)에 별도 보존했다.

| 비교 | ΔAUROC [95% 구간] | ΔAP [95% 구간] | 양의 seed AUROC / AP |
| --- | --- | --- | --- |
| EMA−A | +.001837 [.000901, .002787] | +.004874 [.002700, .007054] | 3/3 · 3/3 |
| 250 Hz−A | +.001485 [−.000987, .004262] | +.004029 [−.002150, .010452] | 2/3 · 2/3 |
| Detrend−A | +.000661 [−.001376, .002567] | +.002198 [−.002550, .006479] | 2/3 · 3/3 |
| GELU−A | +.000288 [−.000710, .001278] | +.001240 [−.001088, .004229] | 3/3 · 3/3 |
| Gaussian−matched zero | +.000618 [−.000472, .001872] | +.001295 [−.001713, .004261] | 3/3 · 3/3 |
| Wander−matched zero | +.000527 [−.000271, .002007] | +.000906 [−.000672, .003758] | 3/3 · 3/3 |
| BiGRU .4−.2 | −.002118 [−.004286, −.000215] | −.003685 [−.008168, .000860] | 0/3 · 0/3 |
| BiGRU .2−A | −.003794 [−.006335, −.001276] | −.008645 [−.015105, −.002063] | 0/3 · 0/3 |

![단독 후보의 차이와 구간](figures/candidate_differences.png)

EMA의 두 구간은0보다 높지만 반복 이용한 fold8의 탐색적 근거다. 다중 비교를 보정하거나 새 cohort에서 확인한 결과가 아니며 논문의 test 성적이나 SOTA에 대한 우위를 뜻하지 않는다. 다른 A 변형의 구간은0을 포함하지만 동등성이나 효과 없음이 입증된 것은 아니다. 기존seed42 재사용이나 TF32 설정을 통일한 재실행을 추가 독립seed로 세지 않는다.

## 새 두 모델과 후보별 판단

**CNN–BiGRU:** head dropout .4는 같은 초기 weights, LR .001, WD .01, patience8, single-view BCE에서 비교했다. 변경은 dropout .2→.4 하나다. 세 seed 모두 AUROC/AP가 하락했고 CD 평균 AUROC는 −.005382였다. 더 높은 dropout grid를 열지 않고 **.2 버전을 확정**했다. 원형은 12×1000 파형 → CNN(32/64/128) → 양방향 GRU(hidden64) → mean/max pooling → 128 GELU/dropout .2 → 5 logits다. A와는 입력과 목적함수도 달라 이번 A 대비 차이를 순수 GRU 효과라고 부르지 않는다. 같은 CNN 앞단 대비 recurrent 기여는 [기존3-seed](../recurrent_replication/RESULTS.md)를 따른다.

A와 BiGRU의 class별 residual 상관 평균은 .898–.945다. 고정 threshold .5에서 BiGRU만 맞힌 ECG는 class별 평균28–76개이고 A만 맞힌 경우도33–77개다([오류표](tables/recurrent_error_overlap.csv)). 서로 다른 오류가 남아 있지만 구조 차이나 낮은 상관만으로 앙상블 개선을 보장하지 않는다. 다음 단계에서 같은 구조 다중seed와 직접 비교할 충분한 이유는 남는다.

**선형 추세 제거:** full10초 기록의 lead별 최소제곱 직선(기울기와 절편)을 crop/RMS 이전에 제거하고, 원 train 자료에서 계산한 공통 RMS는 유지한다. AUROC는 +.001570/−.000089/+.000501, AP는 세 seed 양수다. STTC AUROC는 −.004211/−.003950/+.000676, 평균 **−.002495**로 손실이 두 번 반복됐다. 사전 평균 −.003 guard에는 도달하지 않아 적격이나, MI 개선(+.002441)과 STTC 손실을 함께 보고 예비로 확정했다. STTC 환자 고정-seed 구간은 음수지만 seed까지 포함하면0을 포함한다. 이것만으로 어떤 생리적 신호가 제거됐다고 인과적으로 단정할 수 없다.

**250 Hz 경로:** AUROC .944593/.946439/.942346으로 seed44는 원 A보다 낮다. 세 seed를 고정하면 AUROC/AP 환자 구간은 양수지만 공동 구간은0을 포함해 학습 변동성이 주요 한계다. MI 평균 AUROC +.004425, STTC −.001196도 함께 남는다. 원100 Hz와 같은 정보를 보간하며 kernels/strides도 [7,5,5]/[1,2,2]에서 [17,13,5]/[1,5,2]로 달라지므로 추가 대역 또는 순수 격자 효과의 증명이 아니다. 큰 평균 신호를 이유로 주 후보에 남기되 많은 조합 grid 대신 **한 가지 EMA 조합 대조**만 다음 단계에 계획한다.

**작은 후보:** Gaussian의 새43/44 평균 ΔAUROC는 약+.000507이지만 ΔAP는 +.000265로 작아진다. Wander는 새 두 seed 평균 ΔAUROC 약+.000028/ΔAP +.000195로 seed42의 신호가 거의 유지되지 않았다. GELU의 AUROC/AP 방향은 세 seed 양수이나 STTC AUROC는 세 번 음수이고 기존 [EMA 위 residual](../residual_ema/REPRO_RESULTS.md)의 추가 이득도 작았다. 세 후보 모두 버리지 않고 고정 recipe의 예비로 두며 amplitude/head grid는 더 열지 않는다.

![클래스별 평균 AUROC 차이](figures/class_tradeoffs.png)

## Robustness와 비용

| 후보 | 5-offset 최악 AUROC 평균 | matched 중앙→최악 하락 | Gaussian .02mV 하락 | Wander .05mV 하락 | 평균 학습 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | .939666 | .003317 | .000185 | .000564 | 190† |
| EMA | .941757 | .003057 | .000198 | .000796 | 200† |
| 250 Hz | .941540 | .002933 | .000254 | .000711 | 553 |
| BiGRU .2 | 해당 없음 | 해당 없음 | .000135 | .000793 | 33 |
| Detrend | .940711 | .002981 | .000185 | .000938 | 260 |
| GELU | .940282 | .003000 | .000194 | .000325 | 186 |
| Gaussian | .940324 | .002884 | .000190 | .000238 | 238 |
| Gaussian zero | .939399 | .003244 | .000178 | .000458 | 220 |
| Wander | .940649 | .002971 | .000138 | .000331 | 241 |
| Wander zero | .940162 | .002947 | .000187 | .000962 | 248 |

†과거 동일 weights의 A 단독 학습시간 평균은190초다. 이번 online A와 EMA는 같은200초 궤적에서 얻었으므로 두 번 합산하지 않는다. EMA update와 추가validation도 포함한다. 신규21개 궤적의 기록 학습시간 합계는4,729초(약79분)이며 평가·전송·분석은 별도다. 서로 다른 early stopping과 실행 시점도 포함하므로 순수한 한 forward 속도 비교는 아니다. 250 Hz는235,685 parameters(A215,461보다 약9.4% 많음)이고 평균 학습시간은 과거 A 단독의 약2.91배였다.

위 robustness는 세 seed의 기술 통계이며 새 구간 검정을 추가하지 않았다. Offset은 동일한 ±40ms-safe token 집합에서 0/±20/±40ms를 비교했다. Synthetic noise는 ECG별 고정 오염을 raw 단계에 넣고 같은 clean QRS 위치를 사용했다. QRS 재검출을 포함한 end-to-end robustness나 실제 기관/센서 분포의 검증이 아니다. 전체 파형 BiGRU의 QRS-offset은 적용 대상이 없어 0하락/승리로 채우지 않았다.

EMA/250 Hz의 최악 위치 절대점수는 높지만 합성잡음 하락폭이 반드시 작지는 않다. Gaussian 학습의 Gaussian 하락폭도 대조보다 작지 않아 잡음 특이 개선으로 부르지 않는다. Wander의 합성기저선 하락폭 .000962→.000331은 보조 근거지만 clean 이득 축소와 별개다. Detrend도 합성wander 하락폭이 더 커서 기저선 robustness를 자동으로 주장하지 않는다.

## 구현·검증·보존

- Vast RTX3090 / Torch2.14.1+cu130, FP32·AMP/TF32 off. 학습 source `41c1293`, 통계 실행 `a8dad5f`. 역할 분류는 결과 후 별도로 추가했고 통계/선택 적격값은 바꾸지 않았다.
- 원격 exit0, 결과434개 파일의 SHA256 검증 후 회수. 저장 위치 `checkpoints/active/candidate_finalization/20261201T100216Z`.
- 33개 모델 전체 validation을 로컬 Torch1.12.1 CPU로 재추론. GPU CSV와 최대 확률 차이는 **3.31e−6**, 허용2e−5 이내. cohort/patient/label/RMS/cache/초기화/최소BCE checkpoint 및 저장 metric을 확인했다.
- 각 arm은 서로 다른 초기화3개다. 같은 seed 대조들의 초기 tensors를 확인했고, 새 online A는 과거 A의 weights와 **세 seed 모두 완전히 일치**했다. 과거 성능을 새 독립 관측으로 중복 계산하지 않았다.
- 관련 단위 검증을 통과했고 figure2개를 렌더링·확인했다. index는217개 checkpoint를 반영한다. 전송 중단 후 같은 archive의 prefix SHA가 맞을 때만 이어받도록 `tools/start_vast.py`도 수정·검증했다.
- 상세 근거: [seed별 지표](tables/per_seed.csv), [paired 차이](tables/mean_deltas.csv), [robustness](tables/robustness.csv), [검증 기록](tables/verification.json). 데이터와 checkpoint는 Git 제외, 집계표·그림·설정은 Git 보존이다.

## 다음 단계

독립 후보 확정은 종료했다. 다음은 [제한된 조합/앙상블 계획](../../../reports/NEXT_STUDY.md)이다. 먼저 고정 equal-weight 비교로 A+EMA의 같은 구조 다중seed와 A+EMA/BiGRU의 이질적 상보성을 비교한다. 별도로250 Hz×EMA의 상호작용만 세 seed 대조한다. 예비 네 요소를 한꺼번에 누적하거나 새 dropout/LR grid를 열지 않는다. Stacking은 patient-disjoint OOF가 있을 때만 고려한다.

이번 분석은 fold8을 반복 사용했으므로 외부 확증이 아니다. 최종2–3 recipe와 기준을 고정한 뒤 공식 train1–8/validation9/test10 절차로 넘어가고, 과거 test 열람 이력과 공정한 문헌 비교 조건은 [평가 절차](../../../reports/EVALUATION_PROTOCOL.md)에 남긴다. 이번 과제에서는 새 조합·앙상블·fold9/10을 실행하지 않았다.
