# Post-pooling 비선형 readout 결과

2026-12-01. [사전 설계](README.md)의 세 조건을 학습·평가했다. **GELU의 AUROC/BCE/Fmax 점수는 좋아졌지만, 사전 primary 기준과 비선형성 자체의 이득은 확인되지 않았다.** 선형 residual도 AP를 개선했으며 AP 점수는 GELU보다 높았다. 기존 JS를 유지하고 이번 head의 폭·activation grid나 추가 seed로 바로 확대하지 않는다.

## 고정한 비교와 검증

- Train folds 1–7의 14,955 ECG/12,969명, validation fold 8의 2,129 ECG/1,854명, seed 42. Raw mV/train-only RMS, 기존 100 Hz/0.8초 QRS window, uniform two-view BCE + JS 1을 유지했다.
- 기존 encoder·attention·linear head는 그대로 두고, 후보에만 클래스별 128→32→1 residual을 추가했다. Affine은 Identity, GELU는 비선형 activation이다. 마지막 층은 0으로 초기화해 세 조건의 최초 출력이 같고, 후보 둘의 초기 tensor/파라미터 수가 같다. 추가 초기화 후 RNG를 복원했다.
- AdamW LR 3e-4/wd .01/batch 128, FP32, 최대 40 epoch/비가중 validation BCE patience 5. **실제로도 세 조건 모두 best 18/종료 23 epoch**로 같은 학습 예산이었다.
- 기존 Vast RTX 3090, PyTorch 2.14.1+cu130, workers 2/CPU threads 4. Source `1918d18d06683045ddfcf6b458ee722c4e2246ca`, bundle `checkpoints/active/nonlinear_readout/20261201T010425Z/`.
- 다운로드 52개 파일의 SHA-256을 모두 검증했다. CPU 재추론 최대 확률 오차는 control 1.01e-6, affine 6.83e-7, GELU 5.40e-7로 허용치 2e-5 이내였다. 세 모델의 base 초기 SHA가 같으며, 새 control의 가중치·전체 학습 이력·validation 지표는 직전 uniform JS와 정확히 일치했다. 후보의 residual 최종 층이 실제로 학습된 것도 확인했다.
- 전체 144개 자동 검증 통과. 새 검증에는 초기 출력/RNG, 실제 gradient, affine 합성, padding/beat 순서, unweighted 선택, fold-8 고정, 사후 primary 교체 방지가 포함된다.

## 전체 성능과 비용

| 지표 | 기존 head | Affine residual | GELU residual |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.943004 | 0.943212 | 0.943496 |
| Macro-AP | 0.854634 | 0.857617 | 0.856589 |
| Validation BCE | 0.243282 | 0.242818 | 0.242031 |
| Sample-centric Fmax | 0.827761 | 0.831026 | 0.832716 |
| 최악 offset AUROC | 0.939755 | 0.940500 | 0.940194 |
| Matched-zero → 최악 offset 하락 | 0.003294 | 0.002729 | 0.003345 |
| 파라미터 | 215,461 | 236,266 | 236,266 |
| Best / 실행 epoch | 18 / 23 | 18 / 23 | 18 / 23 |
| 학습 시간 (초) | 185.78 | 208.88 | 205.47 |

새 학습 3회 합계 **600.12초, 약 10분**이다. Epoch 내 validation을 포함하고 사후 평가·bootstrap·전송은 제외한다. 후보 파라미터는 +9.66%, 같은 23 epoch의 소요 시간은 각각 약 +12.4%/+10.6%였다. 한 번의 측정이므로 두 후보의 미세한 속도 차이를 일반화하지 않는다. Fmax는 validation에서 threshold를 맞춘 sample-centric 지표로 micro-F1이나 별도 test 성능이 아니다.

## 사전 primary와 기전 대조

환자 전체 기록을 함께 resampling하는 paired bootstrap 500회다. 구간은 이 seed/선택된 checkpoint에 조건부이며, seed 변동이나 누적 모델 선택의 불확실성을 포함하지 않는다.

| 대조 | Δ macro-AUROC [95% 구간] | Δ macro-AP [95% 구간] |
| --- | --- | --- |
| **GELU − control (primary)** | +0.000492 [−0.000244, +0.001320] | +0.001956 [+0.000045, +0.003916] |
| Affine − control (보조) | +0.000208 [−0.000647, +0.001154] | +0.002984 [+0.000865, +0.005519] |
| GELU − affine (보조) | +0.000284 [−0.000242, +0.000889] | −0.001028 [−0.002438, +0.000429] |

GELU−control AUROC 구간에 0이 포함돼 사전에 정한 추가 seed 진행 기준을 통과하지 못했다. AP의 양의 구간은 개선 신호로 보존하지만 primary를 AP로 바꾸지 않는다. 특히 GELU AP 구간 하한은 0에 가깝고, 보조 구간에는 다중 비교 보정이 없다. GELU−affine AUROC 구간도 0을 포함하므로 **비선형성이 이득의 원인이라고 해석할 수 없다.** Affine도 pooled feature에 대한 함수 형태는 기존 linear head로 합칠 수 있지만, 학습 중 파라미터화·gradient·weight decay 효과는 달라진다. 이번 결과는 그 차이와 양립하며 특정 최적화 기전을 입증하지 않는다.

## 어느 클래스가 달라졌는가

| 클래스 | Affine Δ AUROC | GELU Δ AUROC | Affine Δ AP | GELU Δ AP |
| --- | ---: | ---: | ---: | ---: |
| CD | −0.000006 | +0.000608 | +0.000092 | +0.001078 |
| HYP | +0.001097 | +0.001341 | +0.014458 | +0.008237 |
| MI | +0.000032 | −0.000029 | +0.000359 | +0.000670 |
| NORM | +0.000514 | +0.000836 | +0.000534 | +0.000915 |
| STTC | −0.000596 | −0.000296 | −0.000523 | −0.001121 |

AP 상승의 상당 부분은 HYP에서 나왔다. HYP AP는 0.721457→0.735916/0.729695이며, STTC 비동반 HYP AUROC도 0.910539→0.912504/0.913751로 높아졌다. 그러나 HYP AUROC의 환자 구간은 두 조건 모두 0을 포함한다. Class별 AP 구간은 이번에 계산하지 않았으므로 HYP AP의 확정적 개선을 주장하지 않는다. GELU의 NORM AUROC 차이는 작은 양의 구간이지만 탐색적 class 결과다. 이전 가중 BCE와 달리 전체 구간이 음수인 class AUROC는 없었다.

## 이동 강건성과 판정

이동 강건성은 [그림](../../../reports/figures/nonlinear_readout.png)과 [환자 paired 구간](tables/robustness_paired_deltas.csv)에 기록했다. 최악 offset AUROC 차이는 affine +0.000745 [−0.000356,+0.001540], GELU +0.000439 [−0.000328,+0.001125]로 둘 다 불확실했다. Matched-zero에서 최악 offset으로의 하락폭은 affine에서 0.000565 줄었으나 구간에 0을 포함했고, GELU는 0.000051 늘어 사실상 비슷했다. 원래 위치의 작은 상승과 이동 민감도 자체의 감소를 혼동하지 않는다. 모든 조건·offset은 같은 23,994 token을 사용하며 원래 위치 평가의 24,223 token과 구별한다.

[판정 기록](tables/decision.json)에서 AP·class·robustness 보호 조건은 통과했지만 primary AUROC 조건은 실패했다. [재추론](tables/replay.json), [control·공유 초기값 검증](tables/control_verification.json), [전체 지표](tables/comparison.csv), [class별 지표](tables/per_class.csv), [원래 위치 구간](tables/paired_deltas.csv)을 함께 보존한다.

## 다음 결정

1. 기준은 uniform BCE + JS의 기존 head로 유지한다. AP 개선 신호와 affine 대조는 보고서에 남기되 head width/activation/regularization grid를 진행하지 않는다. EMA .99는 기존 결정대로 추후 조합 후보로 보존한다.
2. **다음 우선순위는 입력 문맥의 추가 정보 대조**다. 같은 1.2초 배열·R 위치·encoder 크기·기존 token ID에서 바깥 구간을 0으로 둔 대조와 실제 파형을 채운 조건을 비교한다. 원래 `R−300..R+500 ms` 밖의 앞/뒤 200 ms를 추가하며, 기록 경계의 관측 가능 mask와 같은 token 집합을 유지해야 한다. Uniform JS/선형 head를 유지해 새 정보의 영향을 분리한다. 필요하면 원 0.8초 조건을 구현 검증용 anchor로 둔다.
3. 이 후보는 [이전 입력 감사](../../reference/context_windows/FINDINGS.md)의 일부 P/T 누락에 근거한다. 누락 집단이 더 어렵다는 단순 관계는 없었고 전체 CNN/fusion의 과거 실패도 있으므로, 문맥 확대의 성공을 가정하지 않는다. 이번 turn에는 위 readout 3회만 학습했으며 다음 문맥 실험은 아직 실행하지 않았다.

Fold 8은 반복 사용하는 내부 개발 fold다. 이번 결과를 공식 fold-9 수치나 문헌 test 성능과 직접 순위화하지 않는다. 추가 seed, fold 9/10, EMA 조합은 수행하지 않았다.
