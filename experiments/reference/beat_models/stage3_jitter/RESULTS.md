# 접근 A 3단계: jitter 효과와 성능 기준 재정의

## 결정

**Beat-Mean-Jitter를 접근 A의 대표 모델로 보존한다.** 원래 입력의 점수 상승은 작고 불확실하지만, 같은 파라미터 수에서 crop 위치 민감도를 크게 줄였다. 다음 실험은 [4단계 집계 개선](../stage4_pooling/PLAN.md)이다. XResNet은 문헌 참고로 두며 구축하지 않는다. Jitter 크기나 Transformer를 더 튜닝하지 않는다.

## 업로드 결과 확인

두 모델 모두 seed 42, 198,629개 파라미터, 같은 fold/라벨/QRS 캐시/train RMS 및 optimizer 설정이다. Jitter 모델의 best epoch는 15, 기존 모델은 10이며, 두 모델 모두 validation BCE로 선택했다. Validation은 jitter를 적용하지 않은 원래 위치다.

| 모델 | Macro-AUROC | Macro-AP | Sample-centric Fmax | HYP AUROC (STTC 없음) |
| --- | ---: | ---: | ---: | ---: |
| Beat-Mean | 0.92907 | 0.81695 | 0.80233 | 0.88119 |
| **Beat-Mean-Jitter** | **0.93118** | **0.82077** | **0.80697** | 0.87977 |

Validation 예측으로 지표를 재계산하고, QRS/모델 파일 hash와 위치별 예측의 ID·라벨·토큰 수를 확인했다. 새 checkpoint의 validation 8건을 CPU로 재추론했을 때 업로드된 GPU 예측과의 최대 확률 차이는 2.26e-7 미만이었다. 학습은 실행하지 않았다.

환자 단위 paired bootstrap 500회에서 jitter−원래 모델의 macro-AUROC 차이는 **+0.00211, 95% 구간 [−0.00013, +0.00444]**다. 원래 입력의 개선이 확정됐다고 표현하지 않는다. 같은 가중치에 대한 환자 표본 변동만 반영하며, 보류 중인 학습 seed 변동은 포함하지 않는다. 기존 Global CNN 대비 차이는 +0.01349 [ +0.01041, +0.01715 ]다.

클래스별로는 MI AUROC가 0.92456→0.93123으로 올라 전체 개선에 가장 크게 기여했다. HYP AUROC는 0.91127→0.91078이며, STTC 비동반 HYP도 개선되지 않았다. 전압/유도 관계에 관한 후속 질문은 여전히 남는다.

## 위치 안정성

아래는 모든 이동에서 같은 원래 토큰을 유지한 결과다. 두 모델 모두 2,146개 기록, 24,246개 토큰을 사용한다. 원래 전체 토큰을 사용한 위 표와 0 ms 점수가 조금 다르다.

| Crop offset | Beat-Mean AUROC | Jitter AUROC |
| --- | ---: | ---: |
| −40 ms | 0.81765 | **0.91698** |
| −20 ms | 0.84553 | **0.92606** |
| 0 ms | 0.92890 | **0.93106** |
| +20 ms | 0.87563 | **0.92808** |
| +40 ms | 0.82230 | **0.92239** |

최대 AUROC 감소는 **0.11125→0.01408**로 줄었다. 원래 입력 성능을 희생하지 않고, 실험한 범위의 정렬 민감도를 크게 완화한 결과로 해석한다. 이 범위는 학습 jitter 범위와 같으며, 범위 밖 이동·가짜/누락 검출·잡음·기기 변화에 대한 일반적 robustness를 입증하지 않는다. 서로 다른 crop 중심은 실제 검출기의 오차 분포를 측정한 것도 아니다.

## F1의 정의와 제안된 목표

AUROC 0.93, F1 0.8은 **더 나은 성능을 지향한다는 참고 수준**이며, 후보를 채택하거나 탈락시키는 고정 기준이 아니다. 전체 성능과 취약 클래스, 안정성, 효율을 함께 평가한다. 현재 코드의 Fmax와 micro/macro-F1은 별도로 구분해 보고한다.

| Jitter 모델의 validation threshold 정책 | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| 고정 0.5 | 0.77290 | 0.73473 |
| Sample-centric Fmax를 최대로 하는 공통 threshold | 0.77857 | 0.75033 |
| 클래스별 validation F1을 최대로 하는 threshold | 0.78581 | 0.75869 |

이 표의 마지막 두 행은 같은 validation의 정답으로 threshold를 맞추고 같은 validation에서 평가한 설명 지표다. 독립된 성능 추정치로 해석하지 않는다. Fmax 역시 validation에서 최댓값을 찾는다. 최종 고정 threshold의 micro/macro-F1은 별도 보존된 평가에서 확인해야 하며, 현재 fold 10을 열지는 않는다.

## 논문과 비교할 때의 기준

- [Strodthoff et al., 2020 benchmark](https://arxiv.org/pdf/2004.13701), Table II의 5-class super-diag에서 xresnet1d101은 **test macro-AUROC 0.928(06), Fmax 0.815(12)**다. 괄호는 bootstrap 구간의 최대 편차 표기다. 논문의 Fmax는 공통 threshold를 해당 평가 집합에서 최적화하는 sample-centric 지표로 현재 코드의 정의와 맞는다. 다만 우리는 fold 9 validation이며, 당시 dataset 버전과 학습 recipe도 다르므로 0.93118을 근거로 논문 모델을 능가했다고 주장할 수 없다. Fmax 0.80697도 문헌의 0.815보다 낮다.
- [Mert et al., 2026 preprint](https://arxiv.org/html/2609.12803v1), Table I은 **fold 10 test**에서 ECGFounder AUROC 0.930 / macro-F1 0.749 / micro-F1 0.787, stacking 0.936 / 0.763 / 0.795를 보고한다. 이는 validation에서 클래스별 threshold를 선택한 F1이다. ECGFounder는 외부 사전학습과 500 Hz 입력을 사용하므로 현재 100 Hz 지도학습 모델과 입력/사전학습 비용도 다르다. 이 논문은 단일 seed이며, 최신 모든 방법의 SOTA를 확정하는 기준으로 사용하지 않는다.

문헌 수치는 개선 방향을 가늠하는 참고로 사용한다. 현재 프로젝트의 기존 모델과 같은 데이터·전처리·평가 방식에서 비교하고, 파라미터/연산량, 정렬 안정성, HYP 등 취약 클래스의 개선도 함께 평가한다. 서로 다른 논문의 micro/macro-F1, Fmax를 한 열에 섞지 않는다. 외부 대조군의 재현을 다음 연구의 선행 조건으로 두지 않는다.

## 다음 연구 순서

1. 현재 A의 참조를 Beat-Mean-Jitter로 유지한다. 새 jitter 크기 탐색, Transformer 재확장, threshold를 통한 점수 추격은 하지 않는다.
2. **Shared/class-specific gated attention pooling**으로 고정 평균을 바꾸는 두 후보를 같은 조건에서 비교한다. [실험 계획](../stage4_pooling/PLAN.md). XResNet은 구축하지 않는다.
3. 집계 변경의 효과가 없다면 현재 모델을 출발점으로 B의 12유도/8유도/고정 재구성 및 lead projection/attention을 점검한다. 새로운 외부 대조군을 선행 조건으로 두지 않는다.
4. 개선과 오류 상보성이 확인된 구성만 결합한다. 정확도와 연산량·안정성을 함께 평가한다. 3-seed 확인은 보류한 상태를 유지한다.

## 재현

```bash
python experiments/reference/beat_models/analyze.py --stage 3
```

기존 지표·환자 bootstrap·클래스별 점수에 더해 `f1_definitions.csv`를 생성한다. 로컬 산출물은 `outputs/reference/beat_models/stage3/`, 업로드된 두 모델의 위치별 예측/그림은 `checkpoints/reference/beat_models/*_alignment/`에 있다. 이번 단계에서는 새 모델 학습이나 fold 10 평가를 수행하지 않았다.
