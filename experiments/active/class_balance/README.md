# 5-superclass 조합별 학습 기여 균형

실행 완료: [결과와 결정](RESULTS.md). 사전 primary·STTC·최악 offset 기준에 미달해 가중 설정을 채택하지 않았다. 아래는 고정 설계와 재현 방법이다.

2026-12-01. 사전 설계에 따라 **uniform JS 대 bounded-combination BCE + JS**를 구현했다. 원래 [연구 구상](../../../reports/RESEARCH_PLAN.md)의 동시 superclass 균형 후보를 작은 통제 실험으로 좁힌다. 추가 subclass target이나 진단 코드는 사용하지 않는다. EMA 0.99는 사용자 결정에 따라 추후 다른 방향과 조합할 후보로 보존하며, 이번 대조에는 추가하지 않는다.

## 먼저 확인한 사실

기존 내부 3-seed 묶음 `checkpoints/active/weight_averaging/20261130T223142Z/seed42|seed43|seed44/`의 **online JS** 예측을 검증해 분석했다. Train folds 1–7, validation fold 8이다. 새 후보의 학습/평가로 보고하지 않는다. 각 seed의 지표를 계산한 뒤 평균했으며 예측 ensemble은 아니다.

| 5-label 조합 | Train 기록 수 | Validation 기록 수 | 평균 record BCE ± seed SD |
| --- | ---: | ---: | ---: |
| NORM 단독 | 6,354 | 889 | 0.117680 ± 0.012805 |
| HYP 단독 | 351 | 64 | 0.532973 ± 0.033386 |
| HYP+STTC | 578 | 72 | 0.320819 ± 0.022760 |
| CD+HYP | 204 | 31 | 0.457145 ± 0.028927 |

Train의 14,955 ECG에 21개 label 조합이 있었다. HYP+/STTC−는 775건, HYP+/STTC+는 1,076건이다. 위 BCE는 5개 출력의 평균이며, 서로 다른 양성 수·질환 중증도·표본 구성의 집단 간 인과 비교가 아니다. 큰 조합의 영향이나 작은 조합의 높은 오류가 재가중의 이득을 입증하지는 않는다.

Fold 8의 STTC− stratum은 1,615건 중 HYP+ 122건, STTC+ stratum은 514건 중 HYP+ 146건이다. HYP AUROC는 seed별 약 0.910 대 0.914–0.917로 큰 격차가 아니지만 양성 HYP BCE는 STTC−에서 더 높았다. **Conditional AP는 HYP prevalence 자체가 약 7.6% 대 28.4%로 다르므로 그 차이를 곧바로 ranking 능력 차이나 지름길 학습의 증거로 쓰지 않는다.** SD는 동일 환자 집합의 세 seed 변동이며 환자 불확실성 구간이 아니다.

## 학습에서 분리한 한 가지

가설은 일부 superclass 조합에 대한 학습 기여를 조절하면 기존 JS의 5-class 표현이 개선될 수 있다는 것이다. 구조·입력·EMA·LR을 함께 바꾸지 않는다. **Online JS + 균일 record BCE 대 Online JS + 조합별 제한 가중 BCE**의 두 조건을 비교한다.

- 동일 encoder/attention/초기화/shuffle/two-view crop, AdamW LR 3e-4 / weight decay .01 / batch 128, JS weight 1, 최대 40 epoch / unweighted validation BCE patience 5를 유지한다. Record sampling 순서를 바꾸지 않고 BCE에만 가중한다. JS는 현재처럼 균일 가중한다.
- 각 train subset의 5-label 전체 조합 빈도 `n_g`만 사용한다. `n_g≥30`에서는 `w_g=clip(c/sqrt(n_g),0.5,2)`로 두고, train record 평균 가중치가 1이 되도록 양의 상수 `c`를 정한다. `n_g<30`은 가중치 1로 고정해 극소수 조합을 과도하게 반복하지 않는다. 숫자는 첫 대조 전에 고정하며 grid를 돌리지 않는다.
- 가중치는 train에서만 적합하고 validation은 균일한 기존 정의로 평가한다. Label을 수정하거나 극소수 조합을 삭제하지 않는다. 출력은 그대로 5개다.
- 첫 범위는 folds 1–7/8, seed 42의 두 조건이다. 주 지표 macro-AUROC, 보조 macro-AP/클래스별 AUROC·AP 및 동일 crop robustness다. 환자 paired bootstrap 500회로 AUROC 구간 하한 >0, AP 점 차이 ≥0, 클래스별/최악 offset 구간 전체가 음수가 아닐 때 후속 seed 확인 후보로 삼는다.
- HYP 단독 BCE나 F1만 좋아지고 primary ranking 지표가 불확실하면 성공으로 바꾸어 보고하지 않는다. 가중 BCE는 확률·운영점에도 영향을 줄 수 있으며 AUROC 상승을 보장하지 않는다. Fold 9/10으로 바로 확대하지 않는다.

## 재현

```powershell
python tools/start_vast.py --study balance
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/class_balance/analyze.py --checkpoint-dir checkpoints/active/class_balance/RUN_ID

# 학습 전 분포 분석의 재현
python experiments/active/class_balance/inspect_groups.py --checkpoint-dir checkpoints/active/weight_averaging/20261130T223142Z
```

마지막 분포 분석 명령은 cache/weight를 바꾸지 않고 metadata와 기존 예측을 읽는다. 산출물은 `outputs/active/class_balance/`이며 사전 보고용 표는 [조합 요약](tables/combinations.csv), [seed별 조합 오류](tables/combination_seeds.csv), [HYP/STTC 조건부 지표](tables/hyp_sttc_strata.csv)다.

## 구현과 학습 전 확인

- `model.py`의 두 이름은 같은 215,461-parameter class-attention이다. 가중치는 loader를 추가 순회하지 않고 train dataset의 labels/ECG IDs에서 적합한다. Counts/계수/가중치/적합 기록 hash를 저장하고 평가 시 실제 folds 1–7 metadata와 다시 대조한다.
- 각 view의 `mean_records(w × mean_5_labels(BCE))`를 평균하고 기존 비가중 JS를 더한다. Batch 가중치 합으로 나누지 않는다. `train_bce`는 bounded 조건에서는 **가중 BCE**이므로 두 조건의 train loss 절대값을 일반화 성능처럼 비교하지 않는다. Validation BCE는 양쪽 모두 비가중이며 각자의 최소값으로 checkpoint를 선택한다.
- 가중치의 전체 record 평균은 1, 범위는 [0.5,2]다. 실제 train 14,955건/21조합에서 `c=39.858819332766345`, NORM 단독 0.500035, HYP 단독 2, HYP+STTC 1.657908이다. 30건 미만의 네 조합은 모두 1이다. 제한된 가중치라도 HYP 양성의 BCE 기여 비중은 12.38%→23.42%, NORM은 44.56%→25.25%로 상당히 바뀐다. 실제 유병률이 바뀌었다는 뜻이 아니며 확률·class별 tradeoff를 함께 확인한다.
- `run.py`는 fold 8/seed 42의 새 두 조건을 학습하고 원래 crop·matched 0/±20/±40 ms·환자 paired bootstrap 500회를 평가한다. `analyze.py`는 내려받은 두 checkpoint를 CPU에서 재추론하고 robustness 구간·조합별 오류·가중 기여·사전 진행 기준을 기록한다. 모델·캐시·이전 결과를 덮어쓰지 않는다.
- 138개 회귀 검증을 통과했다. 새 검증은 가중치 bounds/mean/rare-group, loss 식과 gradient, JS 불변, control 초기화·gradient 일치, 비가중 validation 선택, fold-9 실행 방지를 포함한다. 새 캐시나 외부 weight는 필요 없다.
