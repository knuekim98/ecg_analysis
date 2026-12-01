# Encoder 내부 residual: 시간축 대 채널축

2026-12-01, 결과를 보기 전 설계. 확장 문맥과 고정 low-pass는 현재 구현에서 성능이 낮아졌다. 입력 0.8초와 대역을 유지하고 **flatten 이전의 학습 가능한 국소 표현**을 바꾼다. 현재 convolution 수용영역은 19 samples(190 ms), 파라미터의 76.10%는 flatten 뒤 linear에 있다. Flatten 뒤 선형층은 이미 전체0.8초를 결합하므로 모델이190 ms만 본다는 뜻이 아니다. 이는 용량 배분 관찰이며 오류 원인의 입증은 아니다.

| Arm | 추가 경로 | 총 파라미터 | convolution 수용영역 |
| --- | --- | ---: | ---: |
| control | 없음, 원 class-attention + JS | 215,461 | 190 ms |
| pointwise | Conv1×1 64→192, GELU, Conv1×1 192→64 | 240,037 | 190 ms |
| temporal | Conv3 64→64, GELU, Conv3 64→64, padding1 | 240,037 | 350 ms |

마지막 기존 GELU 뒤/flatten 앞에 `x + branch(x)`를 넣는다. 두 branch 모두 bias/새 BN/dropout이 없고 마지막 conv를 0으로 초기화한다. 기존 weight와 RNG, 초기 logits를 일치시킨다. **추가 파라미터는 두 후보가 동일**하지만 hidden width는 다르므로 시간축 관계 대 채널축 용량 배분의 대조다. Kernel만 바뀐 순수 인과 대조라고 부르지 않는다. 기존 실패한 multi-scale 실험(마지막 conv의 dilation 분기) 및 post-pooling residual head와도 다른 개입이다.

Primary는 **temporal−pointwise macro-AUROC**, secondary는 temporal−control과 pointwise−control이다. AP/class/BCE/Fmax/±20·±40 ms robustness와 비용을 함께 보고한다. Temporal이 pointwise보다 좋아도 control보다 나쁘면 채택하지 않는다. 단일 seed의 불확실한 작은 신호는 후보로 보존하되 곧바로 확정 개선으로 부르지 않는다. 양의 방향과 AP/robustness가 합리적이면 고정 추가 seed/EMA 조합을 후속으로 고려한다. 손실이 뚜렷하면 width/kernel grid 없이 다음 정보 가설로 넘어간다.

Fold1–7/8, seed42, train-only RMS, 동일 QRS/beat token과 paired crop±4, BCE + JS1, AdamW3e-4/wd.01/batch128, max40/patience5, 각 최소 validation BCE 선택을 유지한다. 원 대조까지 새로 학습하는 총3회다. **이 독립 프로토콜부터 AMP off/float32/cuDNN TF32 off/matmul TF32 off를 명시한다.** 이전 TF32 허용 실험의 숫자/trajectory를 같은 것으로 취급하지 않는다. 이전 진행 중인 residual 3-seed는 별도 고정 source에서 끝낸다.

환자 bootstrap500 탐색 구간과 CPU checkpoint 재현을 수행한다. Test/fold9, 새 cache, EMA/post-pooling residual의 중첩 변경은 쓰지 않는다. [Residual learning 원 논문](https://arxiv.org/abs/1512.03385)은 구조의 출발점이며 이 ECG 설정의 이득을 보장하는 근거가 아니다.

```powershell
python tools/start_vast.py --study depth
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/encoder_depth/analyze.py --checkpoint-dir checkpoints/active/encoder_depth/RUN_ID
```
