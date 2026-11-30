# 정량 특징 대 영벡터: 내부 검증과 확인 대조

2026-12-01. 사전 [설계](README.md)에 따라 RTX 3090에서 내부 대조와 확인 대조, 총 4회 학습을 완료했다. **정량 특징은 두 split에서 작은 양의 점 차이를 보였지만 fold-9 구간에 0이 포함됐다. 기존 JS를 유지하고 이번 보조 head는 채택하지 않는다.** 추가 정보가 전혀 없다는 결론은 아니며, 이 구현의 확정적인 개선을 확인하지 못한 결과다.

## 내부 fold 8

- 실행: `checkpoints/active/quantitative_features/20261130T175723Z`, source `26dd494`.
- Folds 1–7: 14,955 ECG/12,969명 학습. Fold 8: 2,129 ECG/1,854명. 공통 RMS=0.23306422 mV.
- 두 조건 모두 처음부터 seed 42로 학습, parameter 215,722개, 초기 state와 scaling 동일, best epoch 18 / early stop 23.
- 기존 SSH/cache를 재사용했고 종료 코드 0. 다운로드한 38개 파일의 SHA-256을 검증했다. CPU replay 최대 확률 오차는 control 6.82e-7 / real 5.98e-7이었다.

| 조건 | Macro-AUROC | Macro-AP | 최저 validation BCE | 최악 offset AUROC | 학습 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 영벡터 | 0.942992 | 0.854627 | 0.243258 | 0.939768 | 190.4초 |
| 실제 특징 | 0.943400 | 0.855002 | 0.242565 | 0.939975 | 198.9초 |

환자 paired bootstrap 500회, real−zero:

| 지표 | 차이 | 95% 구간 |
| --- | ---: | --- |
| Macro-AUROC | **+0.000409** | **[+0.000047, +0.000776]** |
| Macro-AP | +0.000375 | [−0.000705, +0.001418] |
| 최악 offset AUROC | +0.000207 | [−0.000184, +0.000619] |
| 평균 nonzero-offset AUROC | +0.000341 | [+0.000003, +0.000666] |
| Matched-zero→최악 offset 하락폭 | +0.000193 | [−0.000121, +0.000445] |

하락폭은 양수가 더 큰 하락을 의미한다. Macro-AUROC의 작은 상승은 확인됐으나 AP/최악 이동의 추가 이득은 확정적이지 않다. CD/HYP/MI/NORM/STTC AUROC 점 차이는 각각 +0.000472/+0.000333/+0.000123/+0.000602/+0.000514이며 개별 구간은 모두 0을 포함했다. 추가 효과는 작은 수준이고 고정 seed/weights의 환자 표본 불확실성에 대한 결과다.

사전에 정한 다음 단계 기준(AUROC 구간 >0, AP 점 추정 비감소)을 충족했다. 심한 클래스별/robustness 손실은 확인되지 않았다. **특징 조합이나 head를 바꾸지 않고** folds 1–8 학습 / fold 9의 matched 확인 대조로 진행했다. 내부 fold 8의 0.9434를 기존 fold 9의 0.9321보다 향상된 점수로 보고하지 않는다.

![내부 fold-8 학습 곡선과 이동 민감도](../../../reports/figures/quantitative_internal.png)

## Fold-9 확인

- 실행: `checkpoints/active/quantitative_features/20261130T181118Z`, source `b603b01`.
- Folds 1–8: 17,084 ECG/14,823명 학습. Fold 9: 2,146 ECG/1,917명. 공통 RMS=0.23222405 mV. Feature median/IQR도 folds 1–8만으로 다시 적합했다.
- 내부 checkpoint로 fine-tune하지 않고 두 조건 모두 처음부터 학습했다. Feature/head/optimizer/seed/최대 epoch/patience는 내부 대조와 같으며 두 조건 모두 best epoch 15 / stop 20이다.
- 종료 코드 0, 38개 다운로드 파일의 SHA-256 검증 완료. CPU replay 최대 오차는 control 6.87e-7 / real 5.94e-7이었다.

| 조건 | Macro-AUROC | Macro-AP | 최저 validation BCE | 최악 offset AUROC | 학습 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 영벡터 | 0.932093 | 0.826102 | 0.264784 | 0.928918 | 187.0초 |
| 실제 특징 | 0.932364 | 0.826836 | 0.264484 | 0.929101 | 195.0초 |

| 지표 | real−zero | 환자 bootstrap 95% 구간 |
| --- | ---: | --- |
| Macro-AUROC | +0.000271 | **[−0.000113, +0.000666]** |
| Macro-AP | +0.000734 | **[−0.000360, +0.001837]** |
| 최악 offset AUROC | +0.000183 | [−0.000209, +0.000638] |
| 평균 nonzero-offset AUROC | +0.000221 | [−0.000144, +0.000577] |
| Matched-zero→최악 offset 하락폭 | +0.000070 | [−0.000213, +0.000306] |

| 클래스 | 영벡터 AUROC | 실제 특징 AUROC | 차이 |
| --- | ---: | ---: | ---: |
| CD | 0.933089 | 0.933546 | +0.000458 |
| HYP | 0.908741 | 0.909081 | +0.000340 |
| MI | 0.932435 | 0.932178 | −0.000257 |
| NORM | 0.948025 | 0.948076 | +0.000051 |
| STTC | 0.938175 | 0.938939 | +0.000763 |

클래스별 AUROC 구간은 모두 0을 포함한다. HYP AP는 0.677605→0.680250으로 소폭 높지만 HYP가 STTC와 동반되지 않은 집단 AUROC는 0.877610→0.877873에 머문다. 기존 HYP 약점을 크게 해결했다는 근거는 없다. Fmax는 0.812414→0.811860이며 이 값은 sample-centric validation-tuned 지표로 micro-F1과 다르다.

원래 JS의 fold-9 AUROC 0.932091와 영벡터 0.932093은 사실상 유사하다. **정량 특징 효과의 추정치는 이번 matched 영벡터 대조와의 차이**다. 모델 수와 threshold 후보를 추가해 더 높은 수치를 고르지 않았다.

![확인 fold-9 학습 곡선과 이동 민감도](../../../reports/figures/quantitative_confirmation.png)

## 결정과 다음 우선순위

1. **기존 two-view JS를 기준으로 유지한다.** 이번 5-feature additive MLP는 작은 보완 신호는 있으나 채택할 만큼 명확한 이득이 확인되지 않았다.
2. 같은 데이터에서 특징 조합/보조 MLP width/가중치를 재탐색하지 않는다. Beat 제거, 자동 QRS/PR 입력, subclass head도 추가하지 않는다. 내부 및 확인 단계의 두 조건을 모두 보존한다.
3. 다음 후보는 기존 연구 계획의 **BCE + pairwise ranking loss 대조**다. 현재까지 입력·집계의 작은 변경에 따른 gain이 작았으므로, 같은 JS 표현에서 학습 목적의 영향을 분리하는 쪽을 우선한다. AUROC를 목표로 삼는다고 개선이 보장되지는 않으며 AP·확률 손실·클래스별 tradeoff를 함께 볼 필요가 있다. 이 후속 실험은 이번에 구현·실행하지 않았다.

4회 학습 시간 합계는 약 **771초(12.9분)**다. Feature 추출·평가·전송 시간은 제외했다. 실제 특징 조건은 같은 split의 영벡터보다 약 4.3–4.5% 오래 걸렸다. 두 조건의 parameter 수는 같으며 모두 215,722개다.

## 검증·한계·원본

- 전체 테스트 **107개 통과**. Fold 분리, train-only RMS/feature scaling, missing flags, 초기 logits/state 일치, 보조 head gradient, 동일 두-view BN update, 내부/확인 CLI 전환을 점검했다.
- 4개 checkpoint의 원본 export와 CPU replay를 확인했고 모든 파일을 기존 결과와 별도 경로에 보존했다. 새 cache는 작은 특징 CSV이며 기존 waveform/QRS cache는 변경하지 않았다.
- **3-seed 및 fold 10은 진행하지 않았다.** 신뢰구간은 고정 weights의 환자 표본 불확실성이며 seed 변동과 모델 선택 불확실성을 포함하지 않는다. Fold 8은 과거 모델의 train 자료였고 fold 9도 반복 개발에 사용됐으므로 어느 결과도 최종 독립 test 성능이 아니다.
- 정량 특징은 record 전체에서 추출하고 crop offset 동안 고정했다. 보고한 robustness는 CNN crop 위치 변화에 대한 검사이며 검출기나 정량 측정 자체의 오류 내성을 뜻하지 않는다.

집계: [내부 비교](tables/internal_comparison.csv), [내부 구간](tables/internal_paired_deltas.csv), [확인 비교](tables/confirmation_comparison.csv), [확인 구간](tables/confirmation_paired_deltas.csv), [확인 클래스별](tables/confirmation_per_class.csv), [확인 robustness](tables/confirmation_robustness.csv). 실행·재현 명령은 [README](README.md)를 따른다.
