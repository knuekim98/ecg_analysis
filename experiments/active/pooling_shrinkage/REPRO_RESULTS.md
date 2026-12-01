# 고정 .5 pooling의 3-seed 결과

2026-12-01. **전체 성능 개선은 반복되지 않았다.** 평균 AUROC 차이 +.000005 [−.001823,+.001719], AP +.000974 [−.003362,+.005172]이며 두 지표 모두1/3seed만 양수다. 새43/44 평균은 AUROC−.000642/AP−.000674다. 단일seed의 유망도에서 후순위로 낮추되 MI AP 개선과 STTC AP 손실은 분리해 보존한다.

## 고정된 반복과 결과

[사전 설계](REPRO_PLAN.md)대로 seed42/43/44를 같은 source에서 각각 두조건씩 새로 학습했다. 총6fits, 순수 학습1,125.63초. 새42가 기존42의 전체tensors/history/예측bytes를 정확히 재현한 후 새seed로 진행했다. 기존42와 새42는 같은 한seed이며4-seed로 합산하지 않는다. 기존모델 ensemble/후보조합은 없다.

| Seed | Control AUROC | Half AUROC | ΔAUROC | ΔAP | Δ최악 offset |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42, 선정에 사용 | .943000 | .944299 | +.001299 | +.004269 | +.001817 |
| 43, 새seed | .942954 | .941876 | −.001077 | −.001154 | −.001154 |
| 44, 새seed | .942970 | .942762 | −.000207 | −.000194 | −.000326 |
| 평균 | .942975 | .942979 | +.000005 | +.000974 | +.000112 |

환자+seed bootstrap1000회 구간은 위 첫문단이며, seed를 고정한 환자구간도 AUROC[−.001131,+.001159]/AP[−.001466,+.003498]로0을 포함한다. 평균차이의 seed SD는 AUROC .001202/AP .002894다. Validation BCE는 세seed 모두 나빠져 평균+.000838이고 Fmax 차이는−.000022다. Fmax는 sample-centric validation-tuned 값이다.

## Class tradeoff와 판단

| Class | 평균 ΔAUROC | 양수seed | 평균 ΔAP | 양수seed | 새43/44 ΔAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| CD | −.000096 | 2/3 | +.001034 | 2/3 | −.000148 |
| HYP | +.000361 | 2/3 | +.002551 | 2/3 | −.000192 |
| MI | +.001743 | 1/3 | +.005288 | 3/3 | +.002345 |
| NORM | −.000461 | 1/3 | −.001163 | 1/3 | −.002610 |
| STTC | −.001522 | 1/3 | −.002839 | 0/3 | −.002762 |

MI AP는3/3 증가했으나 STTC AP는3/3 감소했다. 따라서 **모든 효과가 없다는 후보**와는 구분하지만,5-class 전체 성능을 높일 조합 요소로는 우선도가 낮다. 고정 .5를 원모델에 적용하거나 비율grid/추가fold9 확인으로 확대하지 않는다. 해당 class tradeoff를 재사용할 근거가 생길 때만 다시 검토한다. 세seed의 공동구간도 누적development 선택과 적은seed 수의 한계를 해결하지 못한다.

Bundle `checkpoints/active/pooling_shrinkage/20261201T064900Z`, source `6876931`, exit0, 110파일SHA 확인. Train1–7/development8, 같은2,129 ECG/1,854명. Seed42 연결은 [기록](tables/repro/reproduction.json), 상세집계는 [seed표](tables/repro/per_seed.csv)/[평균](tables/repro/delta_summary.csv)/[구간](tables/repro/bootstrap.csv)/[class](tables/repro/class_delta_summary.csv)에 보존했다. Fold9/10 미사용.

6개모델의 전체validation CPU 재추론은 모두 통과했고 최대확률오차 **8.37e-7 미만**이다. Seed별 동일token robustness 환자구간도 로컬에서 다시 계산했다: [42](tables/repro/seed42/replay.json), [43](tables/repro/seed43/replay.json), [44](tables/repro/seed44/replay.json).

![Seed별 차이](tables/repro/seed_differences.png)
