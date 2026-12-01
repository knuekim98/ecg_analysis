# 확정 후보로 진행할 제한된 결합 단계

**진행 중인 최신 계획:** 2026-12-01 사용자 승인으로 [최종 ensemble 선정](../experiments/active/ensemble_selection/README.md)을goal로실행한다. OOF1–8/분리된fold9 확인/고정후all1–9 최종학습을수행한다. 아래의250 Hz×EMA 구조조합계획은이번승인으로철회하며factorial도실행하지않는다. 단순평균·확률/logit·학습가중치·regularized stacking을비교해충분한근거가모이면최종확정한다. 직전후보목록은그대로보존하고예측분석의상보성신호로detrend가OOF대상에추가됐다.

2026-12-01. **독립 방향 평가와 후보 확정을 완료했다.** [최신 결과](../experiments/active/candidate_finalization/RESULTS.md)는 신규21개 학습 궤적/33개 모델, fold8/3-seed 분석이다. 아래는 다음 단계의 계획이며 이번 과제에서 새 앙상블·모델 조합·fold9/10은 실행하지 않았다. 과거 개별 실험과 제외 근거는 [연구 요약](RESEARCH_SUMMARY.md), [후보 장부](CANDIDATES.md), [연구 계획](RESEARCH_PLAN.md)에 보존했다.

## 고정한 입력 목록

| 용도 | 설정 | 이번 결정 |
| --- | --- | --- |
| 기준 | A: 100 Hz/0.8초 beat class-attention + two-view JS1 | 그대로 유지 |
| 주 단독 후보 | EMA decay .99 | 세 seed AUROC/AP 개선, 공동구간 양수 |
| 주 조합 요소 | 같은정보100→250 Hz 보간 경로 | 효과 크기 조건 통과, 비용·seed 변동 확인 필요 |
| 이질적 후보 | 전체10초 CNN–BiGRU, LR.001/dropout.2 | .4 규제는 세 seed 손실, .2 고정 |
| 예비 순서 | Gaussian.02 → 선형 추세 제거 → GELU residual → 기저선.02 | 설정과 증거 확정, 첫 조합에는 넣지 않음 |
| 예비 추론 정책 | 고정3-crop, offsets−20/0/+20ms | 과거 제한된 offset robustness 근거; 별도로 비용 보고 |

정확한 recipe, checkpoint SHA와 seeds42/43/44는 [FROZEN_CANDIDATES.json](../experiments/active/candidate_finalization/FROZEN_CANDIDATES.json)에 고정했다. `selected`는 적격 보존 목록, `priorities`는 사후 연구 자원 배분이다. 주 후보만 쓰는 것은 예비의 효과 없음이나 동등성 입증이 아니다. BCE checkpoint 선택, train-only RMS, FP32/AMP·TF32 off를 유지한다.

## 1. 추가 학습 없이 실제 상보성 비교

EMA 단독, 같은 구조의 서로 다른 seed 평균, EMA–BiGRU 평균을 비교한다. 먼저 **확률을 고정1:1로 평균**하고 fold8에서 class별 가중치나 stacking을 최적화하지 않는다. EMA의 두 seed를 쓰는 경우와 EMA/BiGRU를 하나씩 쓰는 경우는 모두2회 forward이나 구조별 실행 비용은 별도 측정한다.

세 seed의 모든 결과를 보존한다. 같은 구조 비교의 seed pairing은 사전에42→43→44→42 순환으로 고정하고, 이질적 비교는 같은 seed끼리 고정한다. 모델이 여러 쌍에서 재사용되므로 쌍3개를 새로운 독립 학습3회라고 취급하지 않는다. 고정 모델들의 평균 paired 차이에 환자 cluster bootstrap을 사용하고 seed/pair별 변화는 기술 통계로 함께 보고한다. 이질적 이득의 주 비교는 **EMA–BiGRU 평균 대 같은 구조2-seed 평균**이며 단독 대비 이득과 구별한다.

Macro-AUROC primary, macro-AP·class AUROC/AP·검증 Fmax·비용을 함께 본다. 상관이나 구조 차이로 이득을 추정하지 않고 실제 앙상블 예측을 평가한다. 모델별 cohort/label/class 순서를 먼저 확인한다. Robustness는 공통 raw 합성잡음으로 비교하고 A의 QRS-offset 실험에는 BiGRU 입력을 그대로 두었다는 점을 명시한다. BiGRU에 QRS-offset 하락0이라는 독립 성적을 부여하지 않는다.

세 seed 전체의 평균 모델이나 제한된 가중 평균을 추가할지는 첫 고정 비교 뒤 별도 결정한다. 추가 forward/모델 수를 늘린 성능은 비용을 맞춘 개선으로 부르지 않는다. Stacking은 train folds1–7 안에서 patient-disjoint OOF 예측을 만들 때만 고려하며 development8에 meta-model을 적합해 같은 fold의 성능을 확인하지 않는다.

## 2. 250 Hz × EMA 한 가지 조합 대조

세 seed에 원250 Hz recipe를 재학습하면서 online/EMA .99를 같은 궤적에서 저장한다. 새3개 궤적에서 두 버전을 얻고, online weights가 이번에 고정한250 Hz와 정확히 재현되는지 확인한다. 그 다음 **250 Hz+EMA 대100 Hz+EMA**를 primary로 삼고250 Hz online 대비 차이를 보조로 본다. 기존100 Hz online/EMA는 검증된 checkpoint를 재사용한다. 유효한 재현에 실패하면 precision/RNG 원인을 해결한 뒤 해석한다.

단독의 이득을 더해 조합 결과를 예상하지 않는다. Fold8/3-seed 평균 AUROC 양수, AP 평균 비음수, 두 지표 각각2/3 이상 양의 방향, 평균 class AUROC 손실 .003 이상이2seed 이상 반복되지 않는지를 기본 진행 조건으로 둔다. 고비용250 Hz가100 Hz+EMA보다 ΔAUROC .0005 또는 ΔAP .002의 신호도 보이지 않으면 단순한 EMA를 우선한다. 공동구간·robustness·실제 비용을 함께 보고 이 조건을 통과했다고 독립 확증으로 표현하지 않는다. 상세 실행 README는 학습 전에 고정한다.

## 3. 예비 사용은 병목이 남을 때만

첫 두 비교로 충분하면 여기서 후보를 더 늘리지 않는다. 추가 대조가 필요하면 Gaussian.02부터 검토한다. Gaussian×EMA는 **0진폭에서도 같은 난수를 소비하는 control+EMA**를 함께 실행해야 하므로3seed에6개 궤적이 필요하다. 기존 원 A+EMA를 증강의 matched control로 대체하지 않는다.

Detrend는 MI/AP와 STTC tradeoff를 이유로 예비이며 기본 처리에 자동 적용하지 않는다. GELU는 과거 EMA 위 이득이 작고 wander는 새 두 seed의 clean 이득이 거의0이므로 동일 head/amplitude grid를 반복하지 않는다. 3-crop은 모델 학습과 분리해3회 forward 및 검증된 이동 범위를 명시한다. 여러 예비를 동시에 누적하는 factorial 탐색은 계획하지 않는다.

## 4. 최종 recipe와 보고

제한된 결합 결과에서 최대2–3개 recipe와 원 기준을 고정한다. 공식 train1–8/validation9에서 학습·threshold를 정한 뒤 test10은 최종 평가 용도로만 사용한다. Fold9와test에 근거한 되돌아가는 튜닝을 최종 확인으로 부르지 않는다. 과거 test 열람 이력은 [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)에 명시한다.

반복fold8 탐색과3seed만으로 모든 학습 불확실성이 해결되지는 않는다. 이번 EMA의 양의구간을 논문test 우위로 해석하지 않으며, 문헌의 label mapping/split/데이터 버전/Fmax 정의를 [비교 조건](LITERATURE_COMPARISON.md)에 맞춘다.10-fold CV는 최종recipe를 고정한 뒤 필요한 예산과 목적을 별도 판단한다.

현재 단계의 결과 파일은 `checkpoints/active/candidate_finalization/20261201T100216Z`에 있고 aggregate tables/figures는 실험 폴더에 Git으로 보존했다. 단독 후보 확인은 종료했으므로 추가 독립 방향이나 미세grid를 계속 여는 대신 위 결합 검증으로 진행한다.
