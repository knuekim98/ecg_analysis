# Temporal-scale 결과와 다음 실험 결정

결론: **이번 dilation 1/2/4 분할은 채택하지 않고 기존 class-attention을 유지한다. 다음은 동일 기록의 crop 이동에 대한 예측 consistency 대조다.** 더 긴 학습이나 dilation grid를 추가하지 않는다. 이는 이번 동일 용량 구현에 대한 판단이며 multi-scale 방법 전체의 부정은 아니다.

## 검증 범위

입력은 `checkpoints/archive/temporal_scale/`. Fold 9의 2,146 ECG / 1,917 환자만 분석했다. 원래 위치 24,483 beats, 이동 대조는 모든 offset/모델에서 동일한 24,246 beats이며 기록은 전부 유지된다. Fold 10은 읽지 않았다.

- 동일 seed 42, 215,461 parameters, AdamW 3e-4, batch 128, weight decay .01, 최대 40 epoch/patience 5. 최소 원래 위치 validation BCE로 checkpoint 선택.
- 업로드 환경: Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.16, worker 2, CPU thread 4, commit `0431647`.
- 예측 CSV의 ID/label/token count 및 지표를 재계산했다. Checkpoint/run 설정, QRS hash, alignment checkpoint hash도 일치한다.
- 두 checkpoint를 CPU에서 validation 전체에 재추론했다. 저장 확률과 최대 오차는 control **7.75e-7**, multi **4.96e-7**.
- Control state는 보관된 A class-attention state와 tensor별로 정확히 같다. 기존 결과의 재현 확인이며 새로운 seed 증거는 아니다.
- 재현 명령: `C:/ProgramData/anaconda3/python.exe experiments/archive/temporal_scale/audit.py`. 분석 산출물은 `outputs/archive/temporal_scale/`; 업로드 폴더에는 쓰지 않는다.

## 원래 위치 성능

| 지표 | Control | Multi-scale | Multi−control |
| --- | ---: | ---: | ---: |
| Macro-AUROC | .931701 | .927254 | −.004448 |
| Macro-AP | .821045 | .812085 | −.008960 |
| Fmax | .808491 | .802770 | −.005721 |
| HYP AUROC, STTC 비동반 | .876563 | .859297 | −.017266 |
| 최소 validation BCE | .269914 | .274552 | +.004638 |
| Best / 종료 epoch | 15 / 20 | 12 / 17 | |
| 학습 시간 | 264.99초 | 228.03초 | |

Fmax는 이 프로젝트의 **sample-centric precision/recall 기반, validation에서 공통 threshold를 탐색한 지표**다. 과거 baseline의 micro-F1과 같지 않다. 이동별 Fmax도 각 조건에서 threshold가 다시 최적화되므로 고정 threshold 배포 성능으로 해석하지 않는다. 이동 비교의 주 지표는 threshold와 무관한 AUROC/AP다.

500회 환자 paired bootstrap의 95% 구간:

- Macro-AUROC 차이 **[−.006997, −.001781]**.
- Macro-AP 차이 **[−.015820, −.002607]**.

이번 고정 checkpoint 쌍에서는 multi의 clean 성능 저하가 비교적 명확하다. 이 구간은 환자 표본 불확실성만 반영하며 seed/학습 재실행 및 반복적인 validation 선택의 불확실성은 포함하지 않는다.

| Class AUROC | Control | Multi | 차이 |
| --- | ---: | ---: | ---: |
| CD | .935979 | .934541 | −.001438 |
| HYP | .908270 | .894966 | −.013304 |
| MI | .932261 | .928283 | −.003978 |
| NORM | .946252 | .944172 | −.002080 |
| STTC | .935743 | .934306 | −.001437 |

모든 클래스의 AUROC가 낮다. HYP가 macro-AUROC 감소의 약 60%를 차지하고, HYP AP도 .665225→.630082로 낮아진다. HYP AUROC 차이 구간은 [−.021931, −.005327]이고 나머지 개별 클래스 구간은 0을 포함한다. STTC AP는 .801063→.801724로 미세하게 올랐지만 전체 개선으로 이어지지 않았다. 클래스별 다중 비교를 보정한 확증적 결과로 보지 않는다.

Train BCE는 거의 비슷하게 감소하지만 multi의 validation BCE가 전반적으로 더 높다. Multi는 epoch 12 이후 개선 없이 epoch 17에서 종료됐다. 학습 시간이 짧은 이유는 조기 종료이며 epoch당 약 13.41초로 control의 13.25초보다 빠르지 않다. 현재 결과에는 epoch 연장의 근거가 없다.

## 위치 변화 robustness

아래 값은 **동일 token 집합** 기준이며 0 ms가 원래 전체 window 지표와 조금 다르다.

| 이동 | Control AUROC | Multi AUROC | 차이 |
| --- | ---: | ---: | ---: |
| −40 ms | .911224 | .908565 | −.002659 |
| −20 ms | .925063 | .923772 | −.001291 |
| 0 ms | .931704 | .927218 | −.004486 |
| +20 ms | .927606 | .924011 | −.003595 |
| +40 ms | .917796 | .916143 | −.001652 |
| 4개 비영점 이동 평균 | .920422 | .918123 | −.002299 |
| 0 ms→최악 이동 하락폭 | .020480 | .018653 | −.001828 |

Multi의 하락폭은 약간 작지만 **모든 offset에서 절대 AUROC/AP가 낮다**. 같은 환자 재표집을 모델과 offset 전체에 적용한 paired bootstrap 결과도 robustness 개선을 확정하지 못한다:

- 최악 offset AUROC 차이: [−.005824, +.000473].
- 비영점 이동 평균 AUROC 차이: [−.004509, +.000034].
- 하락폭 차이: [−.004352, +.001020]. 마지막 지표는 음수가 더 작은 하락폭을 뜻한다.

특히 control CD는 0 ms .935947→−40 ms .885830으로 **.050117** 하락한다. 이는 macro 하락의 약 절반이다. Multi CD도 같은 위치에서 .885528로 문제를 해결하지 못했다. 일부 클래스/방향(STTC ±40 ms 등)의 작은 이득은 있으나 전체 robustness 이득은 관찰되지 않는다. 이 검사는 일정한 crop offset에 대한 민감도이며 임상적 노이즈 전반이나 실제 QRS 검출 정확도를 평가한 것은 아니다.

## 원인 해석과 다음 실험

더 넓은 convolution 수용영역만으로 부족했다. Dilation 분할은 연속적으로 가까운 파형을 조합하는 filter 수를 64개에서 22개로 줄인다. HYP 저하가 국소 형태/전압 특징의 손실 때문일 수 있지만, 현재 결과로 원인을 확정할 수는 없다.

두 모델은 `Flatten(64×20)→Linear(128)`를 그대로 사용한다. 이 계층만 163,968개, 전체 parameter의 약 76%이고 시간 위치별로 다른 가중치를 둔다. 위치 의존성과 crop 경계 변화는 남아 있는 후보 원인이다. 총 stride는 4이며 ±40 ms는 100 Hz에서 정확히 4 samples다. 이 이동에서도 크게 하락하므로 downsampling phase/aliasing 하나만을 원인으로 단정해서는 안 된다.

기존 train jitter는 **박동별 독립** ±4 samples다. 현재 stress 검사는 **기록 내 모든 박동을 같은 offset**으로 이동시킨다. 여러 박동의 jitter가 평균화되는 학습 조건과 일관된 검출 편향 조건의 차이를 다음 실험에서 직접 다룬다.

### 결정: 기록 단위 두 crop + Bernoulli JS consistency, 두 arm

새 모델 구조를 늘리지 않고 원래 class-attention의 215,461개 parameter를 그대로 사용한다. 두 arm은 같은 초기 가중치/두 입력 view/최적화 예산을 공유하며 loss 항 하나만 다르게 한다.

| 항목 | Two-view control | Two-view consistency |
| --- | --- | --- |
| 기록별 입력 | 독립적으로 뽑은 두 공통 offset view | 동일 두 view |
| Offset | 각 view에서 기록 내 모든 beat/12 lead에 같은 정수 −4…+4 | 동일 |
| Supervision | 두 view의 BCE 평균 | 동일 |
| 추가 loss | 0 | 5개 Bernoulli 출력의 JS 평균, λ=1 고정 |
| Inference | 원래 crop 한 번 | 동일 |

`L = (BCE(z1,y)+BCE(z2,y))/2 + λ × mean_JS(Bern(sigmoid(z1)), Bern(sigmoid(z2)))`.

두 sigmoid 출력의 평균 분포를 JS 기준으로 하고 양쪽 view에 gradient를 전달한다. 다중 label이므로 5-class softmax KL을 쓰지 않는다. λ=1은 사전 지정한 시작값이며 validation grid로 최적화하지 않는다. 일반 이미지 consistency 아이디어를 ECG에 맞춘 제안이지 기존 논문의 결과 재현은 아니다. [AugMix 원논문](https://arxiv.org/abs/1912.02781), [저자 구현의 JS 항](https://github.com/google-research/augmix).

- 같은 optimizer step에 128개의 서로 다른 ECG와 각 두 view를 사용한다. 두 arm 모두 같은 방식으로 forward/BN을 처리해 추가 view 및 계산량 효과와 consistency 효과를 구분한다. 첫 비교는 기존 one-view checkpoint가 아니라 두 새 arm 사이에서 한다.
- ±4 samples에서 edge crop은 기존처럼 clip하며 모든 token/RR 정보를 유지한다. Time warp, amplitude 변경, 새로운 cache는 필요 없다.
- Seed 42, 공식 folds 1–8/9, batch 128, AdamW 3e-4/.01, 최대 40 epoch/patience 5를 유지한다. 최소 **원래 위치 validation BCE**만으로 checkpoint를 선택한다.
- Train의 supervised BCE와 JS를 따로 기록한다. 평가 시 원래 위치 AUROC/AP/Fmax, 동일-token ±20/±40 ms, CD/HYP 및 STTC 비동반 HYP를 함께 확인한다. Consistency 학습에는 validation waveform을 사용하지 않는다.
- 두 view 모두 같은 성능이면 consistency의 추가 이득은 없다고 판단한다. Clean AUROC/AP가 떨어지면서 shift 하락폭만 작아진 후보는 주 모델로 채택하지 않는다. 두 새 arm 간 개선이 있더라도 현재 one-view class-attention의 clean 성능을 잃은 후보는 대체 모델로 채택하지 않는다. Clean 이득이 불확실하면 미확정으로 남기고 λ grid로 추적하지 않는다.
- 비용은 두 arm 간 동일하며 기존보다 forward/backward 양이 증가한다. GPU 실측은 추후 필요하다. 3-seed 확인은 기존 요청대로 보류한다.

Anti-alias downsampling은 다음 후보로 남긴다. [Zhang 2019](https://proceedings.mlr.press/v97/zhang19a.html)는 영상에서의 근거이며 여기서 효과를 보장하지 않는다. 이번에는 HYP의 형태 정보 손실 위험과 ±40 ms에서의 잔여 위치 의존성을 고려해 consistency를 먼저 검증한다. 이 설계도 clean 개선이 없으면 더 넓은 dilation/λ 조합을 반복하지 않고 temporal readout 또는 사전학습 단계로 전환한다.

후속 구현: [consistency 실행 안내](../../reference/crop_consistency/README.md)와 [Colab notebook](../../reference/crop_consistency/colab.ipynb)을 준비했다. 설계 당시의 두 arm/조건을 유지하며, 모델 학습은 사용자가 Colab에서 실행한다.

## Colab 학습 진행 표시 수정

기존 cache tqdm은 notebook kernel 안에서 실행되지만 학습은 `subprocess.run`으로 생성한 별도 프로세스에서 출력했다. 이 출력이 notebook 셀 스트림으로 전달되지 않을 수 있는 경로를 수정했다.

- `notebook.run_live`가 stdout/stderr를 함께 받아 셀로 실시간 전달한다. `\r`을 유지하므로 학습 bar가 줄마다 누적되는 대신 갱신될 수 있다. 자식 프로세스 실패는 예외로 전달하고 Colab에서 셀을 중단하면 그 실행의 trainer/worker도 함께 종료한다.
- 학습 bar는 각 epoch의 train+validation batch 기준으로 초기화한다. Epoch/단계/진행률/ETA/loss를 표시하고 종료마다 train loss, val loss, LR, best epoch 한 줄을 남긴다.
- `colab_temporal_scale.ipynb`에 연결했으며 새 실험 notebook도 같은 helper를 사용할 수 있다. 기존 결과를 보기 위해 temporal-scale 학습을 다시 실행할 필요는 없다.
- 근거: [Python subprocess 출력 pipe](https://docs.python.org/3/library/subprocess.html), [tqdm 출력 스트림](https://tqdm.github.io/docs/tqdm/). 로컬에서 실시간 전달·stderr·한글/CR·tqdm·실패 전달을 확인했다. 실제 Colab UI에서의 렌더링은 아직 확인하지 않았다.
