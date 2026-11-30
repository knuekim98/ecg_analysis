# B 4단계: raw 경로 복원과 유도 차분 대조 실험

Fold 9의 같은 2,146개 기록/1,917명 환자, seed 42다. 두 checkpoint를 validation 전체에서 다시 추론하고 exports를 검증했다. Fold 10은 평가하지 않았으며 로컬 학습도 실행하지 않았다.

## 결과

| 모델 | Macro-AUROC | Macro-AP | Fmax | STTC 비동반 HYP AUROC | Offset 최저 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| A mean-jitter | 0.931182 | 0.820768 | 0.806971 | **0.879768** | **0.916984** |
| A class-attention | 0.931701 | 0.821045 | 0.808491 | 0.876563 | 0.911224 |
| B4 neighbor contrast | 0.931214 | **0.823995** | 0.808557 | 0.874752 | 0.910796 |
| B4 scrambled contrast | **0.931972** | 0.823119 | 0.806123 | 0.877709 | 0.911691 |

두 모델 모두 best epoch=15, 실제 실행=20/최대60이었다. Fmax는 같은 validation에서 threshold를 탐색한 sample-centric 지표로 micro/macro-F1과 다르다. Macro-AP의 작은 점 추정 상승은 있으나 이웃 차분이 전반적으로 우세하지 않다.

환자 paired bootstrap 500회의 macro-AUROC 차이:

| 비교 | 차이 | 95% 구간 |
| --- | ---: | --- |
| Neighbor − scrambled | −0.000758 | [−0.002146, +0.000504] |
| Neighbor − A class-attention | −0.000487 | [−0.002135, +0.001008] |
| Scrambled − A class-attention | +0.000271 | [−0.001017, +0.001658] |

모든 구간이 0을 포함한다. Scrambled를 새 최고 모델로 교체하거나 해부학적 이웃 관계의 이득을 주장할 근거는 부족하다. 고정 가중치의 환자 표본 변동이며 학습 seed와 반복 탐색 선택 효과를 포함하지 않는다. 3-seed 확인은 계속 보류한다.

## Raw 경로를 유지한 효과와 한계

CD AUROC는 neighbor `0.934820`, scrambled `0.936509`로 B3 lead-wise encoder의 약 `0.9241`보다 높고 A 수준에 가깝다. CD 하위군 대 모든 CD 음성 1,651건의 CD score ranking도 회복됐다.

| 하위군 | n | A class-attention | B3 free lead attention | B4 neighbor | B4 scrambled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1AVB | 80 | 0.920147 | 0.893920 | 0.914499 | 0.918239 |
| IVCD | 78 | 0.824722 | 0.789910 | 0.824768 | 0.828100 |

겹치는 탐색적 양성 하위군의 ranking으로 별도 subclass 분류기 성능은 아니다. Raw CNN 경로 보존과 잘 맞는 관찰이지만, 그 경로만의 인과적 효과를 분리한 결과는 아니다. Geometry의 우위도 보이지 않는다.

같은 학습 가중치에서 보조 projection만 0으로 바꾸면 AUROC는 neighbor `0.931214→0.928178`, scrambled `0.931972→0.928379`로 내려간다. 보조 경로는 쓰이고 있다. 그러나 따로 학습한 원래 A보다 낫다는 뜻은 아니며, 전체 모델이 함께 학습하며 역할을 나눈 결과일 수 있다.

Offset ±40 ms의 최대 하락폭은 neighbor `0.020420`, scrambled `0.020254`다. A class-attention의 `0.020480`과 비슷하며 A mean의 `0.014077`보다 크다. 원래 위치는 24,483개 박동, offset 비교는 모든 조건에 공통인 24,246개 박동/2,146개 기록이다.

## 검증과 재현

- 전체 재추론의 최대 확률 오차: neighbor `6.94e-7`, scrambled `4.80e-7`.
- ID/라벨/source/박동 수, scaler, QRS manifest/hash, seed/학습 설정, checkpoint와 run metadata를 대조했다.
- 모든 비교 모델과 다섯 offset의 기록별 라벨/박동 수를 확인하고 예측에서 AUROC/AP를 다시 계산했다. 원래 위치 Fmax도 재계산했다.
- 실행: `python experiments/archive/lead_geometry/analyze_results.py --stage 4 --replay`.
- 산출물: 로컬 `outputs/archive/lead_geometry/stage4/`의 comparison/per_class/paired_deltas/cd_cohorts/history/alignment/summary, counterfactuals 및 그림. Summary에 checkpoint SHA256이 있다.

## 결정과 실행한 다음 작업

**현재 B의 구조/유도 순서/폭/LR 탐색을 종료한다.** 이 조건에서 geometry의 추가 이득을 확인하지 못한 것이며, 유도 관계 전반이 무의미하다는 결론은 아니다. A class-attention과 mean-jitter를 기존 대표로 유지하고 B1–B4 checkpoint는 실험 기록으로 보존한다.

다음은 모델을 더 붙이기 전에 **window/context가 유지하는 정보와 잃는 정보를 측정**하는 단계다. [Context audit](../../../reference/context_windows/README.md)를 구현하고 공개 ECGDeli 자동 fiducial을 이용해 실행했다. 특히 P 구간이 자기 박동 window 밖에 있는 것과, 모든 window를 합친 입력에서도 빠지는 것을 구분한다. 같은 기록의 다른 token에 존재하는 파형을 입력 소실로 오해하지 않기 위해서다. [측정 결과와 다음 계획](../../../reference/context_windows/FINDINGS.md).
