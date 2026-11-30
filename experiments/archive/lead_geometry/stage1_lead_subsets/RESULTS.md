# B 1단계: 입력 축소·재구성·유도 gate 검증

2026-11-29. 업로드된 checkpoint와 예측 파일을 직접 확인했다. Fold 9의 같은 2,146개 기록, 1,917명 환자, 5개 diagnostic superclass 다중 라벨을 비교한다. Fold 10은 사용하지 않았다. Seed 42 단일 학습 결과이며 3-seed 확인은 보류 중이다.

## 독립 검증

- 세 B checkpoint를 CPU에 불러와 **validation 전체를 다시 추론**했다. 업로드된 확률과의 최대 절대 차이는 각각 8lead `5.96e-7`, reconstruction `8.60e-7`, gate `6.88e-7`였다.
- ECG ID, 라벨, QRS source, 박동 수, train-only RMS, QRS manifest/hash, seed와 학습 설정을 대조했다. 같은 raw mV cache와 RMS `0.23222404730823704 mV`를 사용했다.
- 저장된 예측에서 AUROC/AP/Fmax를 다시 계산했다. 정렬 실험의 다섯 offset도 같은 2,146개 기록과 24,246개 박동인지 확인하고 지표를 다시 계산했다. 원래 위치 전체 박동은 24,483개로, shift 비교에는 공통 박동만 사용한다.
- 파라미터 수와 best epoch는 실제 checkpoint/model에서 확인했다. 계산 원본은 로컬 `outputs/archive/lead_geometry/stage1/`의 comparison/per_class/paired_deltas/provenance/checkpoint_replay 파일에 남겼다.

## 결과

| 모델 | 파라미터 | Best epoch | Macro-AUROC | Macro-AP | Fmax | STTC 비동반 HYP AUROC | Shift 최악 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A class-attention | 215,461 | 15 | 0.931701 | 0.821045 | 0.808491 | 0.876563 | 0.911224 |
| B 직접 8유도 | 214,565 | 15 | 0.930714 | 0.819702 | 0.804337 | 0.874926 | 0.908678 |
| B 고정 8→12 재구성 | 215,461 | 15 | 0.931710 | 0.821087 | 0.808617 | 0.876548 | 0.911231 |
| B 전압 통계 gate→재구성 | 215,869 | 12 | 0.930520 | 0.817939 | 0.803295 | 0.868218 | 0.911276 |

Fmax는 **sample-centric precision/recall로 구한 최대 F1**이다. Micro/macro-F1이 아니며, 같은 validation 확률에서 threshold를 탐색한 기술 지표다. Shift 최악값은 동일 token 집합의 0/±20/±40 ms 중 최솟값이다. 임상적 검출 정확도나 별도 test 성능으로 해석하지 않는다.

환자 단위 paired bootstrap 500회, seed 42의 macro-AUROC 차이:

| 비교 | 차이 | 95% 구간 |
| --- | ---: | --- |
| 직접 8유도 − A class-attention | −0.000987 | [−0.002128, −0.000024] |
| 재구성 − A class-attention | +0.000009 | [−0.000021, +0.000037] |
| Gate − 재구성 | −0.001190 | [−0.003433, +0.000829] |

이 구간은 **고정된 학습 가중치에 조건부인 환자 표본 변동**이며 학습 seed 변동을 포함하지 않는다. 작은 차이를 일반적인 우열로 확정하지 않는다.

## 무엇을 배웠는가

**고정 재구성은 원래 12유도와 사실상 같은 결과다.** 실제 train/validation 유도 식의 작은 잔차와 일치한다. 다만 이 결과만으로 모든 데이터에서 8유도가 엄밀하게 무손실이라고 주장하지 않는다. Validation에서 유도 식 잔차 RMS 중앙값은 약 0.00045–0.00052 mV였다.

**직접 8유도의 저하는 정보 소실의 증거가 아니다.** 재구성 행렬을 R이라 하면 첫 Conv의 유효 가중치는 `W8 = W12 R`이다. 두 모델은 같은 초기 함수를 계산하지만 학습 중 파라미터화와 AdamW/weight decay가 달라진다. 단순 SGD에서도 W12를 통해 움직이는 유효 W8의 gradient에는 `RᵀR`이 곱해진다. 사지유도 I/II 블록은 `[[3.5, -1.75], [-1.75, 3.5]]`, 흉부유도 블록은 항등행렬이다. 현재 실험으로 원인별 기여를 분리하지는 않았다. 전체 파라미터 절감은 **896개, 0.416%**로 33%가 아니다. 전체 추론 시간 절감은 측정하지 않았다.

**작은 RMS/peak gate는 사용되지만 최종 개선은 없다.** 학습된 gate만 1로 강제하고 같은 encoder를 유지해 재추론하면 AUROC가 `0.930520 → 0.925042`, Fmax가 `0.803295 → 0.791039`로 내려간다. Gate가 무시되었다는 뜻은 아니다. 반면 별도로 학습한 고정 재구성 모델보다 좋지는 않고, HYP AUROC/AP도 `0.901658/0.650877`로 A class-attention의 `0.908270/0.665225`보다 낮다. RMS/절댓값 peak는 파형 극성·시점·이웃 유도와의 형태 관계를 직접 표현하지 못한다. Gate 값 자체를 임상적 유도 중요도로 해석하지 않는다.

## 다음 결정

단순 8유도 축소와 전압 통계 gate의 미세 튜닝은 여기서 멈춘다. A mean-jitter와 class-attention, B 재구성을 참조로 보존한다. 다음은 유도 축을 특징 추출 후까지 유지하고 **평면별 이웃 연산과 기하학적 lead attention**을 대조한다. 문헌·첨부 자료 검증과 네 후보의 비교 설계는 [2단계 계획](../stage2_geometry/PLAN.md), 실행은 [Colab stage 2](../stage2_geometry/colab.ipynb)에 정리했다.
