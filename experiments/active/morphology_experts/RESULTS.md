# 두 판별기 readout 결과

2026-12-01. **Maxout의 작지만 불확실한 양의 신호를 보존하되 후순위로 둔다.** Primary max−mean AUROC +.000155 [−.000318,+.000685], 원head 대비 +.000162 [−.000308,+.000696]이다. 여러 positive morphology를 안정적으로 나눠 학습했다는 근거는 부족하다. Expert 수·perturbation grid로 확대하지 않는다.

## 세 조건의 matched 비교

[설계](README.md): 원100 Hz/.8초/JS1, train1–7/validation8/seed42, 같은 encoder 초기 tensors/RNG와 BCE 선택. Mean/max는 전체 초기 tensors까지 동일하고 각각216,106 parameters다. 원head는215,461개다. 모두 best18/종료23epoch였다.

| Head | AUROC | Macro-AP | Fmax | 최악 offset AUROC | 학습 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 원 control | .943000 | .854637 | .827761 | .939758 | 175.7 |
| 두 affine 평균 | .943008 | .854658 | .827761 | .939757 | 174.4 |
| 두 affine max | .943163 | .855095 | .828617 | .939993 | 177.7 |

Max−mean AP +.000437 [−.000755,+.001713], 최악 offset AUROC +.000235 [−.000361,+.000807]. Max−control AP +.000458 [−.000730,+.001739], 최악 offset +.000235 [−.000360,+.000804]. 모든 class의 AUROC 구간도0을 포함한다. 환자 paired bootstrap500회는 고정된 단일seed의 표본 불확실성이며 반복 탐색/seed 변동을 해결하지 않는다.

Mean−control은 AUROC +.0000075/AP +.0000209로 매우 작았다. 함수상 선형인 평균head가 사실상 원head와 유사한 결과를 낸 것이며, 동일parameter 수만으로 max의 표현 용량까지 같다고 가정하지 않는다.

## Expert가 실제로 나뉘었는가

Max의 head weight cosine은 .851–.908로 초기 근접 방향에서 분화했다. 하지만 **positive 사례는 대체로 한 expert에 몰렸다**. 더 자주 선택된 expert의 양성 내 비율은 CD99.19%, HYP91.42%, MI99.44%, NORM99.89%, STTC99.22%다. Negative에서는 더 섞이는 양상이다. 두 head가 완전히 동일해진 것은 아니지만, 이 사용 비율만으로 superclass 내부 임상형태 두 종류를 발견했다고 주장할 수 없다.

Mean의 score 크기 비교는 실제 gating이 아닌 참고값이다. Mean에서는 두 gradient가 항상 함께 전달된다. [사용 비율과 score gap](tables/expert_usage.csv)에 그 차이를 남겼다. 현재 readout을 새로운 phenotype 모델로 명명하지 않는다.

## 판단과 검증

추가645 parameters/유사한 시간이라는 낮은 비용과 AUROC/AP의 양의 방향은 보존한다. 다만 효과가 작고 primary 구간이 넓으며 양성expert 사용이 편중돼, 현재는 추가가치가 작은 단일seed 후보로 둔다. 명백한 손실 후보와 구분하되 조합이나 추가seed를 지금 우선하지 않는다. 다음은 독립 표현 보간과 pooling 규제다.

Bundle `checkpoints/active/morphology_experts/20261201T060048Z`, source `b546d7b`, exit0, 52파일SHA검증. CPU 전체validation 재추론 최대오차 **7.60e-7**. 2,129 ECG/1,854명, fold9/10 미사용.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [재현](tables/replay.json).

![Crop와 학습 곡선](tables/audit.png)
