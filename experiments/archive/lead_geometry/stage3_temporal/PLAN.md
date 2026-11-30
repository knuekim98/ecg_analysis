# B 3단계: 시간 특징을 유지한 상태에서 유도 관계 계산

2026-11-30. [2단계 검증 결과](../stage2_geometry/RESULTS.md)에 따라 다음 네 실행을 정했다. Colab에서만 학습하며 새 cache는 만들지 않는다.

## 질문과 선택 근거

2단계 유도별 encoder는 시간축 특징 `16×20`을 유도별 32차원 벡터로 먼저 압축한 뒤 lead attention을 수행했다. MI/STTC 등의 향상과 CD의 저하, +40 ms crop 이동 취약성이 동시에 나타났다. 유도 attention은 실제 사용되지만 geometry bias만의 추가 기여는 작았다.

검증할 가설은 **시간 특징을 압축하기 전에 같은 시점의 유도들을 비교하면 유용한 파형 관계를 더 잘 유지할 수 있는가**다. 현재 결과가 이 원인을 증명하지는 않는다. 별도로 네 모델 모두 20/20 epoch에서 best였으므로 기존 구조도 더 긴 학습 상한의 대조군으로 둔다.

평면 Conv 두 모델은 현재 AUROC 우위가 없고 shift 최저값도 낮다. Cabrera의 Fmax 점 추정은 보존하지만, 다음 네 실행은 lead attention 계열에 집중한다. Width/dropout/LR grid, 3-seed, 외부 대조군은 추가하지 않는다.

## 2×2 후보

| 시간 압축 대비 attention 위치 | 자유 attention | 같은 geometry bias 추가 |
| --- | --- | --- |
| 압축 후: 2단계 구조 재사용 | `beat-lead-attention-jitter` / 83,861개 | `beat-lead-geometry-jitter` / 83,873개 |
| 압축 전: 새 구조 | `beat-time-lead-attention-jitter` / 83,861개 | `beat-time-lead-geometry-jitter` / 83,873개 |

같은 32차원/4-head attention, 동일 temporal CNN/유도 identity/fusion/beat class-attention/head를 사용한다. Geometry는 기존의 사지 방향 cosine, 흉부 순서, 같은 평면 여부를 그대로 쓴다. −aVR 부호 처리도 동일하다.

### 기존 압축 후 경로

```text
12×80 박동 → shared temporal CNN → lead마다 16×20 특징
 → flatten 320 → Linear 32/GELU → lead identity 추가
 → 12개 lead token attention → 12×32 → fusion 128
 → 기존 record-level beat class-attention
```

### 새 압축 전 경로

```text
12×80 박동 → 같은 shared temporal CNN → lead마다 16×20 특징
 → 인접한 두 feature 시점씩 묶기: 10시점 × 12유도 × 32특징
 → 각 시점에 lead identity 추가 → 12유도 attention (가중치 공유)
 → 원래 12×16×20 배열로 복원
 → 같은 flatten 320 → Linear 32/GELU → 12×32 → 같은 fusion 128
 → 기존 record-level beat class-attention
```

10개는 새로운 QRS/token이 아니라 **박동 내부 temporal feature 위치의 묶음**이다. 서로 다른 시점 간 attention을 추가하지 않는다. CNN의 receptive field가 겹치므로 이 묶음을 비중첩 raw waveform 구간으로 해석하지 않는다. 복원할 때 channel/time 순서를 유지한다.

Attention과 그 입력 lead identity의 삽입 위치가 함께 옮겨진다. 따라서 동일한 operator 하나의 교환 법칙만 검사하는 실험은 아니며, **압축 전후 유도 표현 방식의 대조**다. 파라미터 수, width, 새 신호 정보는 늘리지 않는다. Attention이 처리하는 lead 집합 수는 10배가 되므로 실제 시간/메모리는 Colab에서 측정해야 한다.

같은 seed의 네 모델은 mixer output projection=0, lead embedding=0으로 시작해 **동일한 초기 함수를 계산**한다. CNN 특징을 patching 후 그대로 복원하면 원래 출력과 같은지, 파라미터 수가 같은지, gradient가 새 mixer/prior까지 도달하는지 검사했다. 각 checkpoint는 모델 이름으로 압축 전/후 경로를 복원한다.

## 학습과 보존

- [Colab stage 3](colab.ipynb)에서 네 모델을 **처음부터** 학습한다. 이전 checkpoint의 가중치만 이어 학습하면 optimizer/RNG/DataLoader 상태를 복원할 수 없으므로 resume으로 부르지 않는다.
- Seed 42, train folds 1–8/validation fold 9, 기존 common RMS/QRS/window/±40 ms train jitter, batch 128, AdamW lr 3e-4/decay 0.01, patience 5/validation BCE best 선택을 유지한다. **상한만 20→60 epochs**로 늘린다. Early stopping을 적용하므로 60 epoch를 모두 수행한다는 뜻은 아니다. Scheduler나 다른 튜닝은 추가하지 않는다.
- 경로는 `MyDrive/ecg_data/cache`, 새 결과는 **`MyDrive/ecg_checkpoints/archive/lead_geometry/stage3_temporal/`**다. 기존 이름을 재사용하는 두 대조군도 이 하위 폴더에 저장하므로 이전 결과를 덮어쓰지 않는다.
- 기존 A 두 참조와 B2 Cabrera/post-attention 두 참조의 validation exports를 읽어 비교한다. Max epochs/실제 epochs/torch version을 표에 표시한다.
- 기존 두 post-attention 실행의 첫 20 epoch loss를 B2와 비교해 `trajectory_check_seed42.csv`로 남긴다. 다르면 20→60 결과 차이를 epoch 예산만의 효과로 설명하지 않는다. 특히 torch/hardware/비결정적 kernel 차이를 별도로 고려한다. 주 구조 대조는 같은 새 실행 환경의 B3 네 모델이다.
- 기존 tqdm를 재사용한다. `comparison_stage3_seed42.csv`, 모델별 `_validation/`, `_alignment/`, `alignment_stage3_seed42.csv/.png` 및 trajectory CSV를 저장한다. **stage3 폴더 전체**를 공유하면 된다.

## 평가와 다음 분기

1. **학습 예산:** B2 post-attention과 B3의 같은 모델을 비교한다. 첫 20 epoch trajectory가 맞는지 확인하고, best epoch가 실제로 20을 넘는지 본다. 단순 점수 상승만으로 구조 개선이라고 부르지 않는다.
2. **시간 특징 보존:** 같은 B3 예산에서 free끼리, geometry끼리 압축 전후를 비교한다. Macro-AUROC/AP와 CD, 특히 1AVB/IVCD 양성 하위군의 CD score ranking을 추적한다.
3. **Geometry:** 같은 attention 위치 안에서 on/off를 비교한다. 압축 전 구조의 이득을 geometry의 이득으로 혼동하지 않는다.
4. **안정성:** 기존 동일-token 0/±20/±40 ms 검사를 유지한다. +40 ms 최저점/최대 하락폭과 A mean-jitter 참조를 함께 확인한다. 원래 위치 전체 token과 matched-token 0 ms를 구분한다.
5. **불확실성:** 고정 validation 환자 paired bootstrap으로 유망 대비의 차이를 확인한다. 3-seed 확인은 계속 보류하고 fold 10은 평가하지 않는다. 작은 점 추정 차이는 확정하지 않는다.

긴 학습만 좋아지면 기존 구조의 예산 제한으로 기록한다. 압축 전 유도 연산이 CD/안정성을 회복하면 해당 경로를 유지한다. Geometry가 계속 기여하지 않으면 구조에 강제로 남기지 않는다. 모두 개선이 없으면 lead attention 폭 확대 대신 raw 경로를 보존한 signed 유도 차분 branch나 window/context별 오류를 다음 단일 실험으로 검토한다.
