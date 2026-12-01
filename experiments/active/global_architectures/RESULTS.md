# 전체 ECG CNN–BiGRU와 STFT 2D CNN의 독립 평가

2026-12-01. **BiGRU는 같은 앞단 CNN보다 유망하지만 기존 A를 대체하지 못했다. 현재 STFT 2D CNN recipe는 후순위로 돌린다.** 구조 차이가 실제 성능 개선이나 앙상블 이득을 보장하지 않는다는 점을 확인했다. 이번에는 모델별 단독 예측만 평가했다.

## 단독 성능과 선택

네 구조에 동일한 두 LR을 적용한 8회 학습이다. Checkpoint와 구조별 LR은 minimum validation BCE로 선택했으며, 네 구조 모두 LR .001이 선택됐다. 원 A는 재학습하지 않은 같은 cohort의 참고 모델이다. A의 beat 입력·two-view JS·patience와 새 모델의 전체 파형·single-view BCE·patience가 달라 A 대비 차이를 순수 아키텍처 효과로 해석하지 않는다.

| 구조 | Parameters | LR | Macro-AUROC | Macro-AP | Fmax | Best/종료 epoch |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 전체 CNN | 162,021 | .0003 | .931946 | .833238 | .815714 | 9/17 |
| **전체 CNN** | 162,021 | **.001** | **.935335** | **.841160** | **.822092** | 8/16 |
| CNN–BiGRU | 162,373 | .0003 | .935097 | .838599 | .822980 | 14/22 |
| **CNN–BiGRU** | 162,373 | **.001** | **.939568** | **.847487** | **.821753** | 11/19 |
| STFT power 2D CNN | 353,029 | .0003 | .892370 | .748883 | .756186 | 3/11 |
| **STFT power 2D CNN** | 353,029 | **.001** | **.894716** | **.751883** | **.762416** | 3/11 |
| STFT complex 2D CNN | 356,485 | .0003 | .894546 | .752083 | .756599 | 3/11 |
| **STFT complex 2D CNN** | 356,485 | **.001** | **.900609** | **.769138** | **.774092** | 3/11 |
| 기존 beat A + JS 참고 | 215,461 | .0003 | .943000 | .854637 | .827761 | 18/23 |

Fmax는 validation에서 threshold를 탐색한 sample-centric 값이며 독립 threshold의 micro-F1이 아니다. CNN/BiGRU는 같은 stem/head 초기화와 거의 같은 parameter 수를 사용했다. 복소 STFT는 power와 입력 채널·압축함수도 다르므로 위상 보존만의 인과 대조가 아니다.

## 변화의 크기와 불확실성

같은 환자를 함께 재표집한 500회 paired bootstrap이다. 대괄호는 탐색적 95% 구간이며 seed42 고정, LR 선택과 평가가 같은 development fold, 여러 대조를 수행한 한계가 있다.

| 대조 | Δ AUROC [95% 구간] | Δ AP [95% 구간] |
| --- | --- | --- |
| BiGRU − 전체 CNN | **+.004233 [.001020, .007578]** | +.006327 [−.001166, .013871] |
| STFT power − 전체 CNN | −.040619 [−.046222, −.034386] | −.089277 (구간 음수) |
| STFT complex − 전체 CNN | −.034726 [−.040691, −.029063] | −.072022 (구간 음수) |
| STFT complex − power | +.005893 [.000205, .011267] | +.017255 [.004233, .029532] |
| BiGRU − 기존 A | **−.003433 [−.006521, −.000261]** | −.007150 [−.013495, .000121] |

고정 LR .0003에서도 BiGRU−CNN AUROC는 +.003151이지만 구간 [−.000975, .006937]은 0을 포함했다. 선택된 .001에서는 5개 class AUROC 점 변화가 모두 양수였다. HYP +.010481 [.000716, .018499]가 가장 컸으나 class별 탐색의 다중 비교를 보정한 확증 결과는 아니다.

STFT 두 표현은 두 LR 모두 epoch3에서 최저 validation BCE를 기록했다. LR .001 power의 train loss는 .3117→.1821로 낮아지는 동안 val .3245→.3765, complex는 train .2965→.0666, val .3223→.5259로 벌어졌다. 단순 epoch 연장이나 큰 모델로 해결할 근거는 없다. 위상 보존 계열의 상대적 개선은 있으나 시간축 CNN과의 격차가 여전히 크다. **고정 .64초 창·현재 pooling/규제의 결과이며 모든 STFT/CWT 또는 2D 모델의 한계로 일반화하지 않는다.**

## 오류, 합성 스트레스와 비용

A와의 class별 확률 잔차 상관은 CNN .8928–.9385, BiGRU .9060–.9525, power .7711–.9083, complex .8045–.9118이다. 이전 mean/class-attention보다 다른 오류를 내는 신호는 있지만 다른 실험 조건의 상관을 직접 순위화하지 않는다. 특히 STFT의 낮은 상관에는 큰 단독 오류가 섞여 있다. Threshold .5에서 complex만 맞힌 MI 기록은 69개지만 A만 맞힌 것은 192개였다. BiGRU의 CD는 자신만 맞힌 60개/A만 맞힌 49개로 국소적 상보성 가능성이 있다. 이는 calibration과 threshold에 의존하는 기술 통계이며 앙상블 점수를 계산하거나 이득을 추정하지 않았다.

| 선택 모델 | Clean AUROC | Gaussian .02mV | Baseline .05mV |
| --- | ---: | ---: | ---: |
| 전체 CNN | .935335 | .934979 | .934422 |
| CNN–BiGRU | .939568 | .939443 | .939063 |
| STFT power | .894716 | .894465 | .893867 |
| STFT complex | .900609 | .900539 | .899634 |

작은 합성 오염의 점 추정치이며 임상 robustness의 증거가 아니다. 전체 ECG 모델에는 QRS offset이 적용되지 않으므로 0 하락이나 QRS robustness 우위로 기입하지 않는다. 학습 시간은 선택 CNN 128.2초/BiGRU 36.2초/power 21.3초/complex 20.6초였다. 서로 다른 early stopping과 GPU kernel 비용을 포함하므로 구조의 보편적 속도 순위로 해석하지 않는다.

## 후속 결정과 검증

BiGRU−CNN의 양의 AUROC 구간을 근거로 **구조·LR .001을 고정한 seeds43/44의 4회 학습**을 사전 결정했다. [재현 설계](../recurrent_replication/README.md), [재현 결과](../recurrent_replication/RESULTS.md)에서 seed42 신호의 지속 여부를 별도 판단한다. 2D CNN은 독립 실패 사례와 위상 대조로 보존하고 FFT/창/폭/규제 grid를 추가하지 않는다. A·EMA·residual·3-crop과 새 구조를 결합하지 않았다.

Bundle `checkpoints/active/global_architectures/20261201T085639Z`, 학습 source `f0d7166`, exit0, 51파일 SHA 검증. Train1–7/development8, 2,129 ECG/1,854명, seed42. 전체 8개 checkpoint를 CPU에서 재추론해 지표와 확률을 검증했으며 최대 확률 차이 4.00e−6 미만이다. 같은 CNN/GRU 앞단·head 초기화, train-only RMS, 환자/label/ECG 순서를 검사했다. Fold9/10 및 새 ensemble 미실행.

새 구조6개·정규화5개·원격 launcher10개의 관련 unit test를 통과했다. 전체 로컬 발견 검사에서는243개 통과/3개 skip, 기존 `test_context_windows`는 `wfdb` 미설치로 import되지 않았다. 해당 모듈의5개 합성 검사는 의존성이 있는 원격 환경에서 별도로 모두 통과했다. 로컬 PyTorch1.12 CPU GRU gradient 검사에서 한 차례 비유한값이 관찰됐으나 이후10회 반복과 전체 검사에서는 재현되지 않았다. 실제 GPU의 strict-determinism/finite-gradient 검사와 학습, 저장 모델의 CPU 추론은 통과했다. 구형 로컬 환경까지 모든 backward 실행이 재현된다고 보장하지 않는다.

[전체 비교](tables/comparison.csv), [선택 모델](tables/selected_by_bce.csv), [paired 구간](tables/paired_deltas.csv), [고정 LR](tables/fixed_lr_deltas.csv), [class](tables/class_metrics.csv), [오류 겹침](tables/error_overlap_with_A.csv), [스트레스](tables/stress_metrics.csv), [검증](tables/verification.json).

![사전 지정 두 LR의 학습 곡선](tables/learning_curves.png)

그림 재생성: `python experiments/active/global_architectures/plot.py --checkpoint-dir checkpoints/active/global_architectures/20261201T085639Z`.
