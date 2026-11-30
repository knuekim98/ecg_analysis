# 두 crop 학습: 원래 위치 성능 유지, 이동 강건성 개선

2026-11-30. `checkpoints/reference/crop_consistency/`의 사용자 학습 결과를 검증했다. 공식 fold 9의 **2,146 ECG / 1,917명**, seed 42이며 fold 10은 평가하지 않았다. 기존 one-view는 A class-attention-jitter다.

| 모델 | 원래 위치 macro-AUROC | Macro-AP | Fmax | 이동 중 최저 AUROC | 0→최악 하락 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기존 one-view | 0.931701 | 0.821045 | 0.808491 | 0.911224 | 0.020480 |
| Two-view control (BCE) | 0.932104 | 0.825883 | 0.812501 | 0.927667 | 0.004413 |
| Two-view JS (λ=1) | 0.932091 | 0.826143 | 0.812495 | 0.928899 | 0.003139 |

Fmax는 validation에서 threshold를 탐색한 **sample-centric Fmax**이며 micro-F1이 아니다. 원래 위치는 전체 token, 이동 검사는 0/±20/±40 ms 모든 조건에 남는 동일한 24,246 token을 사용한다. 이동 하락은 이 matched-token 0 ms를 기준으로 계산했다. 모든 validation ECG를 유지했다.

## 어떤 효과가 확인되었나

같은 초기 가중치·두 view·두 BN update를 사용하는 **JS−control**의 환자 단위 paired bootstrap 500회 결과다. 모든 이동 조건에도 같은 환자 표본을 사용하고, 각 bootstrap 내에서 최저 이동 AUROC를 다시 계산했다.

| 지표 차이 | 점 추정 | 95% percentile 구간 |
| --- | ---: | ---: |
| 원래 위치 macro-AUROC | −0.000013 | [−0.000300, +0.000301] |
| 원래 위치 macro-AP | +0.000260 | [−0.000613, +0.001142] |
| 최악 이동 AUROC | +0.001232 | [+0.000549, +0.001783] |
| 비영점 네 이동의 평균 AUROC | +0.000687 | [+0.000434, +0.000956] |
| 0→최악 하락폭 | −0.001274 | [−0.001829, −0.000563] |

JS는 이번 seed의 **이동 강건성에 작은 추가 이득**을 보였다. 원래 위치 진단력의 추가 개선은 입증하지 못했다. 기존 one-view 대비 JS의 원래 위치 AUROC +0.000390 구간은 [−0.001137,+0.001879], AP +0.005099 구간은 [−0.000817,+0.011113]이다. 기존 대비 큰 이동 개선은 두 view, 기록 공통 offset, BN update 횟수와 연산량이 함께 바뀐 결과이므로 전부 JS의 효과로 해석할 수 없다.

이 구간은 환자 표본 불확실성을 보여주며 seed 변동·반복된 fold-9 모델 선택의 불확실성을 포함하지 않는다. 단일 seed의 합성 crop 이동 결과이며 실제 QRS 검출기 오류율이나 외부 데이터 일반화의 증거는 아니다.

## 클래스와 학습 곡선

| 클래스 | Control AUROC / AP | JS AUROC / AP |
| --- | ---: | ---: |
| CD | 0.933195 / 0.860492 | 0.933032 / 0.860094 |
| HYP | 0.908320 / 0.675411 | 0.908755 / 0.677784 |
| MI | 0.933013 / 0.845678 | 0.932460 / 0.844667 |
| NORM | 0.948050 / 0.933926 | 0.947985 / 0.934073 |
| STTC | 0.937942 / 0.813907 | 0.938221 / 0.814098 |

JS−control의 클래스별 AUROC 구간은 모두 0을 포함했다. HYP의 AP와 STTC 비동반 HYP AUROC(0.877649)는 여전히 낮아 형태 표현의 개선 여지가 남는다. 특정 클래스 가중치를 이 결과만으로 맞추지 않는다.

두 모델 모두 epoch 15가 최소 validation BCE이고 epoch 20에 종료했다. Control/JS의 최저 BCE는 0.264973/0.264814, 해당 train BCE는 0.230944/0.230653이다. 이후 train BCE는 더 낮아졌으나 validation은 개선되지 않았다. JS 항은 같은 epoch에서 0.001906→0.001436으로 감소했다. 따라서 더 긴 epoch나 λ 탐색보다 표현 구조를 한 번 바꾸는 것이 다음 질문에 적합하다. 이것만으로 현재 표현이 오류의 원인임을 확정할 수는 없다.

Tesla T4에서 기록된 학습 시간은 각 388.4/389.5초(약 6분 30초)다. 이 시간은 최종 validation 보고서·이동 검사·bootstrap을 제외한다. Python 3.13.16, PyTorch 2.14.1+cu130, worker 2, CPU thread 4, 학습 commit `7396be942f020ee9df63f70550cf1a8189c5a64e`였다.

## 결정: JS를 유지하고 박동 내부 readout을 비교

기존 `Flatten(64×20) → Linear(128)`는 모델 215,461개 중 163,968개(76.10%) 파라미터를 차지한다. 원래 위치 성능이 정체된 상황에서 이 위치별 projection을 줄이고 **5개 시간 구간의 평균·최댓값을 결합하는 readout**을 비교한다. 순서 정보는 유지하면서 각 구간 내 세부 위치 의존성과 용량을 줄여 보는 가설이다. 박동 간 class-attention은 유지한다.

두 arm에 동일한 two-view + JS(λ=1)를 적용한다. 후보는 133,541개 파라미터로 작아지므로 **readout과 용량이 함께 바뀌는 실험**이다. 효과가 있더라도 pooling만의 인과 효과나 새로운 SOTA를 주장하지 않는다. 아직 학습하지 않았다. 상세 조건과 Colab은 [READOUT.md](../../archive/coarse_readout/README.md)에 고정했다. 이 후보도 원래 위치 성능을 개선하지 못하면 bin/λ/width grid를 늘리기보다 기존 계획의 사전학습 방향을 검토한다.

## 재현과 검증

```bash
python experiments/reference/crop_consistency/audit.py
```

분석 CSV/그림/재현 기록은 `outputs/reference/crop_consistency/`에 생성한다. 업로드 파일은 수정하지 않는다. 두 checkpoint의 metadata/해시, QRS 캐시, fold-9 ID·label·token, 계산 지표와 초기 가중치 일치를 확인했다. CPU로 전체 validation을 재추론한 최대 확률 오차는 control **5.93e-7**, JS **5.35e-7**이었다. 모델 재학습이나 optimizer step은 실행하지 않았다.
