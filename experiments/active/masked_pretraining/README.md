# Train-only masked waveform pretraining 대조

[Readout 결과](../../archive/coarse_readout/RESULTS.md)에 따라 원래 flatten beat encoder와 two-view + JS 분류 학습을 유지한다. 질문은 **박동 파형 복원을 먼저 학습한 초기 표현이 5-superclass 분류를 개선하는가**다. **Vast 학습과 결과 분석을 완료했으며 [결과](RESULTS.md)에서 이 초기화는 채택하지 않았다.** 아래에는 재현용 사전 설계와 Colab 실행 방법을 보존한다.

**[Colab에서 열기](https://colab.research.google.com/github/knuekim98/ecg_analysis/blob/main/experiments/active/masked_pretraining/colab.ipynb)** · [노트북 파일](colab.ipynb)

## 비교할 두 분류 모델

| 항목 | Random control | Masked-pretrained |
| --- | --- | --- |
| 모델 이름 | `beat-pretrain-control` | `beat-pretrain-masked` |
| Encoder | 기존 Conv 3개 + Flatten(64×20) → 128 | 동일 |
| Beat 집계 / 출력 | 기존 class-attention / CD,HYP,MI,NORM,STTC | 동일 |
| 추론 파라미터 | 215,461 | 215,461 |
| 초기화 | seed 42 random | encoder만 masked 복원 학습 weight 전이 |
| Attention/head 초기화 | 같은 seed의 random weight | control과 동일 |
| 분류 학습 | 두 view 평균 BCE + Bernoulli JS (λ=1) | 동일 |

Pretrained arm은 encoder의 Conv/BN affine/projection을 가져온다. Masked 입력으로 학습한 BN running mean/variance/counter는 초기화하고, 양쪽 모두 새로운 optimizer로 전체 층을 첫 epoch부터 학습한다. Decoder는 분류에 사용하지 않는다. 초기화 비교를 우선하기 위해 이번에는 frozen probe, head warmup, encoder 전용 LR을 동시에 추가하지 않는다.

## 사전학습 프로토콜

- 기존 분류 학습 cohort와 동일한 **공식 folds 1–8의 17,084 ECG**만 사용한다. 기존 5-class label이 있는 cohort를 유지하되 진단 label은 복원 loss에 전달하지 않는다. 정상/비정상 모두 포함한다.
- 기존 100 Hz, 12 lead, R−0.30/+0.50초 window, raw mV + train-only 공통 RMS를 그대로 사용한다. 새 캐시는 필요 없다. QRS offset augmentation은 사전학습에 추가하지 않는다.
- 80 samples를 길이 10의 연속 patch 8개로 나눈다. **각 유효 beat에서 무작위 4개(50%)를 zero-fill**하며 모든 lead에 동일한 시간 mask를 적용한다. 남은 사지유도에서 같은 시각 값을 선형 복원하는 우회 경로를 줄이기 위한 설계다. 구간 자체가 P/QRS/T를 뜻하지는 않는다.
- Encoder → 128 latent → Linear(128,64×20) → ConvTranspose1d 두 개로 12×80을 복원한다. Encoder+decoder는 **372,748 parameters**다. Masked 지점의 MSE만 사용하고, 유도/시간 → 기록 내 beat → nonempty ECG 순서로 평균하여 기록별 loss 가중치를 맞춘다. Padding은 encoder/BN/loss에서 제외한다. 검출 beat가 없는 기록은 사전학습 loss에서 제외하고 수를 기록하며, 분류에서는 기존 missing 표현으로 유지한다.
- AdamW LR **1e-3**, weight decay **.01**, batch **128 ECG**, seed **42**, **고정 20 epoch**. 마지막 epoch의 encoder를 저장한다. 사전학습에서 validation ECG를 iterate하거나 validation loss로 epoch를 선택하지 않는다.
- Source checkpoint에 정확한 train ID 해시·record 수, RMS, QRS manifest/해시, masking/epoch 조건을 저장한다. 분류로 전이할 때 일치를 검사한다.

Mask된 신호를 복원하여 ECG 표현을 학습하는 방향은 [ST-MEM (ICLR 2024)](https://arxiv.org/abs/2402.09450)을 참고했다. [MAE](https://arxiv.org/abs/2111.06377)는 masked reconstruction과 encoder/decoder 분리의 일반 근거다. 이번 구현은 기존 beat CNN에 zero-filled 파형을 넣는 작은 초기화 실험이다. ST-MEM의 lead/temporal Transformer나 MAE의 visible-token encoder를 재현한 것이 아니며, 해당 논문의 성능을 기대값으로 사용하지 않는다.

## 분류 학습과 평가

두 arm 모두 batch 128개의 ECG × 두 독립 record-shared crop(−4…+4 samples), 두 순차 forward/BN update, JS λ=1을 사용한다. AdamW LR 3e-4 고정, weight decay .01, 최대 40 epoch/patience 5, worker 2, CPU thread 4다. 최소 원래 위치 fold-9 BCE로 checkpoint를 선택한다. 재구성 오차를 진단 gate나 threshold로 쓰지 않는다.

원래 위치 macro-AUROC를 주 지표로 하고 macro-AP, 5-class AUROC/AP, sample-centric Fmax, STTC 비동반 HYP를 함께 본다. Fmax는 validation에서 탐색한 지표이며 micro-F1이 아니다. 같은 token의 0/±20/±40 ms 이동 최악/평균 AUROC와 matched 0→최악 하락을 확인한다. 차이는 환자 paired bootstrap으로 보고한다. Fold 10은 열지 않으며 3-seed는 계속 보류한다.

**분류 단계의 조건은 같지만 총 연산량은 같지 않다.** Masked arm에 20 epoch의 추가 사전학습이 있다. `comparison.csv`에 `pretraining_seconds`, 분류 `training_seconds`, 두 단계 합계 `total_training_seconds`를 나눠 저장한다. 좋아지더라도 처음에는 이 추가 예산을 쓴 initialization recipe의 효과로 해석하며, 순수한 목적 함수 효과를 확정하려면 추가 예산 대조가 필요하다.

이번에는 mask ratio/epoch/LR grid를 돌리지 않는다. 원래 위치 AUROC/AP와 클래스별 손실, robustness를 함께 보고 유지 여부를 정한다. 낮은 복원 MSE만으로 진단 표현이 좋아졌다고 판단하지 않는다. 효과가 없으면 학습 곡선과 전이 손실을 먼저 점검하며, 이 한 번의 실패로 모든 self-supervised 방법이 무효라고 일반화하지 않는다.

## 실행과 공유

1. Colab GPU 런타임에서 모든 셀을 실행한다. 코드는 `/content/ecg_analysis`에 clone/pull한다.
2. `MyDrive/ecg_data`의 metadata와 `MyDrive/ecg_data/cache`의 기존 packed raw/QRS 캐시를 사용한다. Packed 파일만 runtime 디스크에 복사한다.
3. **사전학습 20 epoch → random control 분류/평가 → pretrained 분류/평가 → 비교표/환자 bootstrap** 순서로 실행한다. 각 학습 단계에 tqdm/ETA·epoch loss가 나타난다. 마지막 셀에 비교표와 사전학습 loss 곡선을 표시한다.

결과 경로: **`MyDrive/ecg_checkpoints/active/masked_pretraining/`**

- `masked_beat_encoder_qrs-v1_seed42.pt`, `pretraining.json`
- `pretrain_beat-pretrain-control_qrs-v1_seed42.pt`
- `pretrain_beat-pretrain-masked_qrs-v1_seed42.pt`
- 각 분류 checkpoint의 `_validation/`, `_alignment/`
- `environment.json`, `comparison.csv`, `per_class.csv`, `paired_deltas.csv`, `alignment.csv`

폴더 전체를 **`checkpoints/active/masked_pretraining/`**에 공유한다. 완료된 단계는 같은 코드/환경에서 건너뛰고, 미완료 단계는 처음부터 재시작한다. Epoch 중간 optimizer/RNG resume는 구현하지 않았다. 코드/GPU/PyTorch/worker가 달라지면 새 `OUTPUT_DIR`에서 모든 단계를 실행한다. RTX 3090에서 사전학습 80초, control 분류 182초, pretrained 분류 193초였다.

```bash
python experiments/active/masked_pretraining/run.py --data-dir data/ptb-xl/1.0.3 --cache-dir data/cache --output-dir checkpoints/active/masked_pretraining --num-workers 2
```

## 검증 범위

Mask 비율/lead 공유/seed 재현, masked-only 기록별 loss와 빈 기록 처리, encoder/decoder gradient, control 추론 동등성, encoder 전이·BN 초기화·head/RNG 보존, 잘못된 데이터/source 거부, train-only 고정 epoch 실행, downstream checkpoint 선택, runner/summary/notebook 연결을 검증했다. 최초 구현 시 기존 59개와 신규 8개 테스트가 통과했다. 이후 Vast GPU 학습을 완료했고, 저장된 분류 weight의 fold-9 전체 CPU replay도 원본 export와 일치했다. 세부 한계는 [결과](RESULTS.md)에 기록했다.
