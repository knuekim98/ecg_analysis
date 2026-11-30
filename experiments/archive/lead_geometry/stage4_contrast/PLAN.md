# B 4단계: 기존 raw 경로와 signed 유도 차분 보조 경로

2026-11-30. [3단계 결과](../stage3_temporal/RESULTS.md)에 따라 epoch/attention 위치/geometry bias 튜닝을 종료하고, 아래 한 쌍만 추가로 비교한다. Colab 학습용이며 새 cache는 필요 없다.

## 무엇을 바꾸는가

B2/B3는 기존 joint 12-lead CNN을 유도별 공유 CNN으로 교체했다. 다른 클래스의 일부 개선과 함께 CD 손실이 지속됐다. 이번에는 **A class-attention의 원래 12유도 CNN 경로를 그대로 유지**하고, 유도 간 signed voltage contrast를 처리하는 작은 비선형 보조 경로를 더한다. Raw 경로도 처음부터 함께 학습하므로 기존 성능을 고정하거나 보장하는 방식은 아니다.

```text
같은 12×80 박동 / 기존 common train RMS
 ├─ 원래 A joint 12-lead CNN ────────────────────── 128차원
 └─ 고정 signed 차분 10개 → 공유 1D CNN → 10×32 → Linear 128
                                      두 경로 합산 → 기존 beat class-attention → 5개 logit
```

보조 CNN은 각 차분을 독립적으로 처리한다: `1→8(k7), 8→16(k5,s2), 16→16(k5,s2), flatten→32`, BN/GELU. 차분별 비선형 처리 후 합치므로 차분 행렬을 원래 첫 Conv에 접어 넣는 단순 선형 재파라미터화와 다르다. 다만 기존 CNN도 차분을 학습할 수 있었고, 새 신호 정보가 생성되는 것은 아니다. 비교 대상은 전용 경로가 제공하는 귀납 편향이다.

## 같은 용량의 두 후보

| 모델 | 차분 순서 | 파라미터 |
| --- | --- | ---: |
| `beat-contrast-neighbor-jitter` | 사지: aVL,I,−aVR,II,aVF,III / 흉부: V1,V2,V3,V4,V5,V6 | 268,917 |
| `beat-contrast-scrambled-jitter` | 사지: I,III,−aVR,aVF,II,aVL / 흉부: V1,V4,V2,V6,V3,V5 | 268,917 |

각 열린 사슬에서 `오른쪽−왼쪽`의 부호 있는 차분을 다섯 개씩 계산한다. 두 평면을 가로지르거나 양 끝을 잇는 edge는 없다. −aVR 변환은 보조 경로에만 동일하게 적용하고, raw 경로는 원래 12유도와 부호를 유지한다. 절댓값 차분, 강제 R 증가 규칙, 새 유도별/기록별 입력 정규화는 쓰지 않는다.

Scrambled는 해부학적 이웃의 대조군이다. 두 행렬은 같은 크기·행별 norm·singular spectrum·row space를 가진다. 즉 보조 입력의 선형 정보 부분공간과 용량은 같으며, 어떤 차분에 먼저 비선형 연산을 적용하는지가 달라진다. 이 성질을 검사했다. 실제 차분의 데이터 분산까지 같다고 가정하지는 않는다.

사지 차분을 gain이 보정된 정확한 각도 미분으로, 흉부 차분을 실제 3D 전위장의 공간 미분으로 해석하지 않는다. 명목 이웃 관계에서 만든 signed voltage contrast다. 흉부 공통 성분 등 차분에 사라지는 값도 원래 raw 경로에 남는다.

보조 projection을 0으로 초기화한다. 두 모델은 seed 42에서 **원래 A 모델과 정확히 같은 초기 출력**을 내고 raw encoder/head/pooling 초기값도 유지한다. 실제 cache와 합성 입력에서 확인했다. Projection의 gradient는 첫 backward부터 연결되며 보조 CNN은 projection이 움직인 뒤 학습된다. 두 모델은 53,456개 파라미터를 추가하며, 새 branch의 효과와 geometry 효과는 구별한다.

## 실행과 기록

- **[Colab stage 4](colab.ipynb)**에서 새 두 모델만 처음부터 학습한다. 기존 학습 가중치를 이어받지 않는다.
- 기존 QRS cache, 100 Hz raw mV cache, train RMS, 12×80 window, ±40 ms train jitter, train folds 1–8/validation fold 9를 유지한다.
- Seed 42, batch 128, AdamW lr 3e-4/decay 0.01, 최대 60 epochs/patience 5, validation BCE best 선택. 기존 상한을 재사용하며 epoch 확대 실험을 추가하는 것은 아니다. 강제로 60 epoch를 수행하지 않는다. Tqdm도 기존 runner를 사용한다.
- 데이터: `MyDrive/ecg_data/cache`. 새 결과: **`MyDrive/ecg_checkpoints/archive/lead_geometry/stage4_contrast/`**. 이전 A/B 및 stage3 파일은 보존한다.
- A mean/class-attention, B2 Cabrera, B3 free attention을 참조로 비교한다. `comparison_stage4_seed42.csv`, 네 모델(A 두 개+새 두 개)의 alignment 비교 CSV/그림, 모델별 validation/alignment 폴더를 저장한다. 완료 후 **stage4 폴더 전체**를 공유한다.

## 판단과 중단 기준

1. 주 비교는 neighbor 대 scrambled다. 같은 용량에서 이 차이가 일관되어야 해부학적 이웃 관계의 이득을 주장할 근거가 된다. 둘 다 A보다 좋아지는 것만으로 geometry의 이득이라고 부르지 않는다.
2. Macro-AUROC/AP, Fmax, 클래스별 점수와 CD의 1AVB/IVCD 하위군을 본다. Raw 경로를 유지했어도 학습 중 CD 손실이 재발할 수 있으므로 직접 확인한다.
3. 같은 token의 0/±20/±40 ms 최저값/하락폭과 A mean 참조를 비교한다. 향후 학습 모델에서는 보조 projection만 0으로 바꾼 고정 가중치 검사로 경로 의존성을 확인할 수 있다.
4. 환자 paired bootstrap을 사용하고 단일 seed의 작은 차이를 확정하지 않는다. 3-seed는 계속 보류하며 fold 10은 평가하지 않는다.
5. 이 한 쌍에서도 의미 있는 개선이나 이웃 관계의 일관된 이득이 없으면, 현재 B 구조의 width/LR/edge 순서 grid를 더 돌리지 않는다. 기존 대표를 보존하고 window/context·검출 정렬·라벨 하위군 오류 분석으로 우선순위를 옮긴다. 1AVB/IVCD 손실의 원인이 window인지 encoder인지는 아직 분리되지 않았다.

구현은 `contrast.py`와 기존 `models.py` 연결뿐이다. Train/evaluate/alignment loop, cache, baseline은 변경하지 않는다. 로컬에서는 optimizer step 없이 gradient/초기 함수/행렬 관계/마스킹/roundtrip/기존 checkpoint 호환성을 검증한다. GPU 시간·메모리와 실제 학습 성능은 Colab에서 확인해야 한다.
