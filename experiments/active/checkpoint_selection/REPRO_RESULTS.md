# Online checkpoint 선택: 고정 3-seed 결과

2026-12-01. [사전 후속 설계](REPRO_PROTOCOL.md)의 seeds42/43/44를 완료했다. **선택 지표 변경은 작지만 방향이 일관적인 후보로 보존하고, 기존 BCE 정책은 유지한다.** AUROC 선택은 primary 그대로이며 AP 선택 결과로 primary를 바꾸지 않는다.

## 결과

Train folds1–6, 선택/종료fold7, checkpoint 고정 후 비교fold8이다. 원class-attention+JS1, online weights만 사용했다. 각 seed의 동일 학습 경로에서 세 selector를 비교한다. 아래는 seed별 모델 점수이며 ensemble이 아니다.

| Seed | BCE epoch / AUROC | AUROC선택 epoch / AUROC | AP선택 epoch / AUROC |
| --- | --- | --- | --- |
| 42 | 21 / .937061 | 16 / .938172 | 26 / .939296 |
| 43 | 10 / .937636 | 15 / .938744 | 15 / .938744 |
| 44 | 12 / .939246 | 16 / .939270 | 12 / .939246 |

| 차이 | Macro-AUROC [95% 구간] | Macro-AP [95% 구간] | 최악 offset AUROC [95% 구간] |
| --- | --- | --- | --- |
| AUROC−BCE (primary) | +.000748 [−.000765,+.002294] | +.001800 [−.001405,+.005081] | +.000828 [−.000729,+.002560] |
| AP−BCE (secondary) | +.001114 [−.000154,+.002818] | +.001945 [−.000717,+.005692] | +.001295 [−.000009,+.003302] |

같은 환자와 seed를 모든 arm/조건에 함께 재표집한 1,000회 구간이다. 각 seed의 지표 차이를 평균하며 예측을 평균하지 않는다. Seed42가 후속 선택에 영향을 주었고 세 seed도 적으므로 탐색적 구간이다. Fold8은 반복 사용한 개발 자료이며 최종 독립 검증으로 해석하지 않는다.

- AUROC 선택은 AUROC/AP/worst가3/3 양수다. 다만 seed44 AUROC는 +.000023으로 작다. 새 seeds43/44의 평균 AUROC 차이는 약+.000566이다.
- AP 선택은 두 seed에서 개선, seed44는 BCE와 같은 checkpoint다. 새 두 seed 평균 AUROC 차이는 약+.000554로 seed42보다 작다.
- Fmax는 AUROC 선택에서 seed42/44가 하락하고43에서 상승한다. 모든 지표의 일관적 개선은 아니다.
- 클래스별 차이도 균일하지 않다. Seed42에서 MI가 낮아졌고 seed43에서는 HYP, seed44 AUROC 선택에서는 MI/NORM이 낮아졌다. 클래스와 seed 상세는 [표](repro_tables/per_class.csv)를 따른다.
- 학습은26/15/17epoch, 약181.6/100.9/116.2초였다. 한 경로에서 checkpoint만 추가 저장하므로 selector별 재학습은 없다. AUROC/AP가 종료 경계에서 선택된 경우도 있지만, 이를 보고 예산을 늘리지 않았다.

## 판단과 검증

Primary의 확정적 우위 근거는 부족하다. 그렇다고 효과 없음으로 분류하지 않고 **작지만 일관적인 선택 정책 후보**로 보존한다. AP 선택은 **보조 후보**다. 추가 selector smoothing/grid 또는 새로운fold 평가로 확대하지 않으며, 다음 입력 대역/학습 목적 실험에도 BCE를 유지한다. EMA/residual/3-crop과 결합하지 않는다.

세 seed의 normalization/QRS/환자 분할/precision과 각 seed 내부 trajectory·종료예산을 검증했다. Fold8의2,129기록/1,854환자를 사용했고 환자 교집합이 없다. 아홉 checkpoint 모두 SHA와 CPU replay를 검사했다. 세 seed의 초기화는 서로 다르며 동점은 이른 epoch라는 규칙과 선택 extrema를 확인했다.

원 bundle: `checkpoints/active/checkpoint_selection/20261201T034825Z` (seed42, source`d77db0c`), `20261201T040413Z` (43/44, source`014b604`). 학습/평가 exit0과 전송 SHA 검증 완료. [환자·seed 구간](repro_tables/bootstrap.csv), [seed별 상세](repro_tables/per_seed.csv), [검증](repro_tables/verification.json), [재현 코드](repro.py)를 보존한다. Fold9/10은 사용하지 않았다.
