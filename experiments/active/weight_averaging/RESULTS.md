# Online 대 EMA 0.99: 내부 fold-8 결과

후속: [고정 설정 3-seed 확인](REPRO_PROTOCOL.md)을 진행한다. 이 문서는 seed 42 단일 경로의 결과와 당시 결정을 보존한다.

2026-12-01. **같은 JS 학습 경로의 EMA에서 macro-AUROC와 AP가 함께 개선됐다.** EMA−online의 환자 bootstrap 95% 구간은 AUROC +0.001531 [0.000351,0.002602], AP +0.004820 [0.001973,0.007582]로 모두 0보다 높았다. Ranking 대조보다 유망한 후속 확인 후보지만, 아직 seed 42 내부 검증 한 번의 결과다. 기존 fold-9 기준 모델을 이 결과만으로 교체하지 않는다.

## 실행과 비교 조건

- [사전 설계](README.md), source `bcd0deea4af66dccdbb753d51ece5e882c25b9c0`.
- 결과: `checkpoints/active/weight_averaging/20261130T220335Z/`.
- Folds 1–7 학습 14,955 ECG/12,969명, fold 8 검증 2,129 ECG/1,854명. Raw mV 및 train-only 공통 RMS, 기존 QRS/0.8초 beat cache를 유지했다.
- **한 번의 seed-42 최적화 경로**에서 online과 EMA를 함께 생성했다. 모델당 215,461 parameters, LR 3e-4 / AdamW / weight decay .01 / batch 128 / two-view BCE + JS weight 1. Ranking 항은 없다.
- EMA는 매 optimizer step 직후 갱신하고 첫 step은 그대로 복사했다. 이후 parameter와 부동소수점 BN buffer에 decay .99를 적용했다. 정수 BN counter는 최신 값을 복사하고 shadow 검증은 eval mode에서 수행했다. BN 재적합이나 계수 탐색은 하지 않았다.
- RTX 3090 / PyTorch 2.14.1+cu130 / FP32 / CPU threads 4 / workers 2. Online의 validation BCE patience 5에 따라 **23 epoch에서 종료**했다. Online best는 18 epoch, EMA best는 23 epoch다.
- **공유 학습 시간 200.75초(3분 21초)**. 두 validation 순회까지 포함하며 최종 예측·offset 검사·bootstrap·전송은 제외한다. 두 checkpoint의 `training_seconds`는 같은 경로를 가리키므로 합산하지 않는다.

## 주 결과

| 지표 | Online JS | EMA 0.99 | EMA − online |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.943004 | 0.944535 | +0.001531 |
| Macro-AP | 0.854634 | 0.859454 | +0.004820 |
| Validation BCE | 0.243282 | 0.239770 | −0.003512 |
| 최악 offset AUROC | 0.939755 | 0.941976 | +0.002221 |
| Sample-centric Fmax | 0.827761 | 0.831522 | +0.003761 |
| STTC 비동반 HYP AUROC | 0.910539 | 0.908672 | −0.001867 |

동일 환자의 여러 ECG를 묶어 paired bootstrap 500회를 적용했다. Fmax는 validation에서 threshold를 고른 sample-centric 값이며 micro-F1이 아니다. BCE 감소는 관측한 확률 손실 개선이며, 별도 calibration 평가 없이 calibration 전체의 개선으로 주장하지 않는다.

| 클래스 | AUROC 차이 | 환자 bootstrap 95% 구간 | AP 차이 |
| --- | ---: | --- | ---: |
| CD | +0.002369 | [−0.000614,+0.005197] | +0.006000 |
| HYP | −0.000445 | [−0.003274,+0.001948] | +0.001401 |
| MI | +0.004105 | [0.001722,0.006654] | +0.008782 |
| NORM | +0.001859 | [0.000533,0.003219] | +0.002889 |
| STTC | −0.000234 | [−0.002211,+0.001743] | +0.005028 |

AP는 모든 클래스에서 높았고 MI/NORM AUROC의 상승이 두드러졌다. 그러나 모든 클래스의 AUROC가 좋아진 것은 아니다. HYP 전체와 STTC 비동반 HYP의 점수는 낮아져, 이전 오류 분석에서 확인한 HYP 약점이 해결됐다고 볼 수 없다. 클래스별 구간은 다중 비교 보정 없이 기술적으로 보고한다.

## 학습 경로와 해석

![Original/EMA 학습 곡선과 crop 이동 민감도](../../../reports/figures/weight_averaging_internal.png)

Matched-token 이동 평가에서도 EMA의 **이동 후 절대 AUROC**가 더 높았다.

| 지표의 차이 | EMA − online | 환자 bootstrap 95% 구간 |
| --- | ---: | --- |
| 최악 offset AUROC | +0.002221 | [0.000785,0.003192] |
| 평균 nonzero-offset AUROC | +0.001480 | [0.000389,0.002576] |
| Matched-zero → 최악 offset 하락폭 | −0.000728 | [−0.001399,+0.000401] |

하락폭 차이는 음수일수록 작은 하락이지만 그 구간은 0을 포함했다. 따라서 이동 후 점수 개선은 확인되지만 **원래 성능 상승과 별개인 위치 민감도 감소**까지 확정하지 않는다. 원래 crop와 matched-zero는 경계 token 구성이 다르며, 합성 이동 검사는 임상 잡음이나 실제 검출 실패율 전체를 평가하지 않는다. 그림의 train 곡선은 하나의 공유 online BCE이며 EMA 자체의 train loss는 별도로 계산하지 않았다.

EMA는 처음에는 online보다 높은 validation BCE를 보였고 이후 더 낮아졌다. 원 모델의 업데이트를 평균하는 지연 효과가 포함된 설정이다. **EMA의 best가 허용된 마지막 epoch 23에 도달했다.** 따라서 EMA의 최적 학습 길이를 찾았다고 해석할 수 없다. 이 결과를 보고 이번 실행의 epoch를 연장하거나 조기 종료 기준을 바꾸지는 않았다.

두 모델은 같은 epoch 집합에서 각각 BCE로 선택했다. 따라서 이 비교는 같은 epoch의 두 state만 비교한 결과가 아니라, 같은 학습 예산에서 사용할 checkpoint를 선택하는 두 방식의 비교다. Parameter와 BN buffer를 함께 평균했으므로 각각의 기여를 분리하지도 않았다. Online과 EMA를 평균한 prediction ensemble은 사용하지 않았다.

이번 fold-8 수치를 기존 fold-9 대표 JS AUROC 0.932091과 직접 비교하지 않는다. 환자 bootstrap은 고정한 seed/weights에 조건부이며 초기화 변동·누적 개발 선택·기관 분포 변화의 불확실성은 포함하지 않는다.

## 다음 결정

사전 기준인 AUROC 구간 하한 >0, AP 점 차이 ≥0, 클래스별/최악 offset AUROC 구간 전체가 음수가 아닐 조건을 모두 충족했다. [기준 판정](tables/internal_decision.json)에 원본 수치에서 계산한 결과를 남겼다.

EMA를 **다음 재현 확인 후보**로 둔다. 동일 계수 .99, BN 처리, online early stopping 예산을 고정한 채 seed 43/44에서 같은 경로 대조를 반복하는 것이 다음 우선순위다. 계수 grid나 모델 확장보다 이번 개선이 seed에 따라 반복되는지를 먼저 확인한다. 마지막 epoch에서 선택된 EMA의 학습 기간 문제는 그 후 별도 예산 대조로 분리할 수 있다.

이번 실행 범위는 seed 42 내부 fold 8로 마쳤다. 추가 seed와 fold 9/10 학습·평가는 수행하지 않았으며 baseline 대표 checkpoint도 덮어쓰지 않았다.

## 검증과 파일

원격 실행은 exit code 0으로 완료됐다. 다운로드 중 SSH 연결 종료로 한 번 재시도했으며 최종 **38개 파일 모두 원격 SHA-256과 일치**했다. 두 checkpoint의 초기 state·원 모델 최종 state hash, 정규화·token·학습 이력이 같은 경로를 가리키는지 확인했다. EMA update는 23×117=2,691회였다.

테스트 **124개 통과**. EMA 수식·BN 정수/실수 처리·복사 독립성, 추가 shadow update/평가가 online 가중치와 난수를 바꾸지 않음, 개별 BCE 선택 및 두 state export, 단일 학습 실행과 불완전 결과 보호를 확인했다. 로컬 CPU checkpoint replay의 최대 확률 오차는 online **1.01e-6**, EMA **7.73e-7**이며 labels/ECG ID/token 수가 원격 export와 일치했다. Audit과 robustness bootstrap이 정상 완료됐고 그림도 확인했다.

집계: [비교](tables/internal_comparison.csv), [paired 구간](tables/internal_paired_deltas.csv), [클래스별](tables/internal_per_class.csv), [offset별](tables/internal_alignment.csv), [robustness](tables/internal_robustness.csv). 전체 weight·예측·환경은 위 checkpoint 경로, CPU 감사는 `outputs/active/weight_averaging/20261130T220335Z/`에 보존한다. [checkpoint 목록](../../../reports/CHECKPOINTS.md)은 60개 파일로 갱신했다.
