# Downsampling 전 고정 저역통과 대조

2026-12-01 사전 설계. [누적 계획](../../../reports/RESEARCH_PLAN.md)의 anti-alias 후보를 원래 0.8초 JS 경로에서 검증한다. 두 번의 stride-2 convolution을 stride-1 convolution + 고정 depthwise filter/stride2로 표현하고, identity `[0,0,1,0,0]`와 binomial `[1,4,6,4,1]/16`만 비교한다.

- 두 조건의 학습 가능한 tensor·초기값·RNG·파라미터 수 215,461은 같다. 고정 kernel buffer만 다르며 checkpoint에서 검증한다. Identity는 수학적으로 원래 stride2 convolution과 같다. 실제 GPU 학습 궤적은 convolution algorithm/rounding 차이로 다를 수 있으므로 원래 JS를 정확히 재현했다고 가정하지 않는다.
- Filter는 conv 출력 뒤, 기존 BN/GELU 앞에 둔다. 두 조건 모두 reflect padding2와 같은 depthwise 연산을 사용한다. 원 논문의 모든 구성요소를 복제한 모델은 아니며, kernel/위치 grid를 하지 않는다.
- [Zhang, ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html)의 downsampling 전 저역통과를 근거로 한 ECG 가설이다. 해당 논문의 주 검증은 영상이며, ECG의 좁은 파형을 과도하게 평활화할 위험과 실제 계산 비용을 함께 평가한다.
- Fold1–7/8, seed42, 원 cache/train RMS, paired crop±4, BCE+JS1, AdamW3e-4/wd.01/batch128, FP32 CPU4/workers2, max40/patience5/각 최소 비가중 val BCE. EMA나 residual head를 동시에 바꾸지 않는다.
- Primary binomial−identity macro-AUROC, 보조 AP/class/BCE/Fmax 및 matched 0/±20/±40 ms robustness. 환자 bootstrap500. Original ranking이 비슷하더라도 안정성 개선을 별도 가치로 보존한다. CI 포함 0만으로 효과 없음이라고 하지 않으며, clean/robustness 손실과 비용이 불리하면 후순위로 둔다. Fold9/10 미사용.

```powershell
python tools/start_vast.py --study alias
python tools/start_vast.py --action fetch --sftp
python experiments/active/anti_alias/analyze.py --checkpoint-dir checkpoints/active/anti_alias/RUN_ID
```

실행 후 확인: 이 연산 경로는 cuDNN TF32에 민감해 CPU와 원 GPU export 차이가 일반 2e-5 기준을 넘었다. 같은 GPU에서 `precision.py --checkpoint-dir ... --data-dir ... --cache-dir ... --output-dir ...`를 실행하면 TF32 on/off의 전체 validation 예측과 해시를 저장한다. 이 폴더를 받은 뒤 `analyze.py --checkpoint-dir ... --precision-dir ...`로 **GPU-TF32 대 원 export**, **CPU 대 GPU-IEEE**의 두 검증을 수행한다. 각 허용치2e-5는 유지하며 다른 실험의 감사 기준을 완화하지 않는다. AMP 없이 float32 tensor를 사용했다는 것과 내부 IEEE-only 계산은 구별한다.
