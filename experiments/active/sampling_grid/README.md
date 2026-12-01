# 같은100 Hz 정보의 표본 격자 대조

2026-12-01, 학습 전 고정. [대역 실험](../input_resolution/RESULTS.md)에서는 low/high250이 원100보다 높은 점수를 보였지만 추가대역 이득은 없었다. [고정100 Hz의 source 교체](../../reference/input_source/RESULTS.md) 차이는 작았다. 따라서 source500이나 추가대역을 더하지 않고 **동일 공식100 Hz 정보**의 표현 경로를 비교한다.

- Control: 원100 Hz/.8초/JS1 class-attention, 215,461 parameters.
- Interpolated: 같은10초100 Hz 파형을 scipy polyphase(5/2, Kaiser5, line padding)로250 Hz 보간한 뒤 같은R·cropoffset·.8초 window를 취한다. 새50Hz 이상 원정보를 복원하는 것이 아니다. Filter kernels7/5/5→17/13/5, strides1/2/2→1/5/2로 바꿔 최종20개 위치와 약190–196ms 수용영역을 맞춘다.235,685 parameters로 약9.4% 증가한다.
- 첫두convolution 이외 모든 초기tensors는 동일하며 새convolution 초기화는 별도 RNG 범위에서 수행해 원훈련 RNG를 보존한다. 세번째conv는 두경로 모두 같은5tap/같은50Hz 입력격자라 원weight를 공유한다. 이전 대역실험의 초기화와는 구분한다.
- 같은 raw mV, train1–7 RMS, QRS IDs/beat수/중심±40ms two-view JS1. 보간은 기록 전체에서 수행하고 token을 잘라낸 뒤 개별 보간하지 않는다. 원신호파일을 변경하거나 새파형 캐시를 만들지 않는다. 모든validation기록 유지.

**Primary interpolated−control macro-AUROC**. AP/5-class/Fmax/같은token crop강건성/시간을 함께 확인한다. 표본격자와 필요한 필터계수 수가 함께 바뀌므로 순수 sampling rate 또는 용량 효과로 단정하지 않는다. 원100만으로 얻는 representation-path 대조다. Positive면 미세Hz grid가 아니라 재현 또는 용량효과 분리가 후속이다.

Train1–7/validation8/seed42, AdamW3e-4/wd.01/batch128/max40/patience5, unweighted validation BCE 선택, float32/AMP·TF32 off. 기존 residual/EMA/pooling.5/noise/3-crop/외부표현과 결합하지 않는다. 기준control은 기존원seed42 weights/history/예측과 별도로 확인한다. Fold9/10 미사용.

```powershell
python tools/start_vast.py --study grid
python tools/start_vast.py --action fetch
python experiments/active/sampling_grid/analyze.py --checkpoint-dir checkpoints/active/sampling_grid/<run-id>
```
