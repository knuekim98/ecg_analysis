# 다음 단계: A의 박동 집계 개선

이 실험은 완료했다. [결과와 해석](RESULTS.md), [다음 B 실험](../../../archive/lead_geometry/README.md)을 따른다. 아래 내용은 당시의 실험 설계다.

## 결정과 평가 방침

XResNet 대조군을 구축하거나 학습하지 않는다. 문헌 성능은 개선 방향을 가늠하는 참고로 사용하고, AUROC 0.93/F1 0.8을 고정 통과선으로 사용하지 않는다. 현재 확인된 모델과 비교해 실제 성능 개선이 있는지, 남은 오류와 정렬 안정성이 함께 좋아지는지를 판단한다.

이번에는 **A에서 mean pooling을 학습 가능한 박동 집계로 바꾸는 한 차례의 구조 실험**을 진행한다. Beat-Mean-Jitter를 참조로 보존하고, 다음 두 후보만 Colab에서 처음부터 학습한다. 현재 CNN encoder와 crop jitter, 학습/평가 조건은 그대로 사용한다.

| 모델 | 박동 집계 | 파라미터 |
| --- | --- | ---: |
| 기존 `beat-mean-jitter` | 모든 박동을 동일한 가중치로 평균 | 198,629 |
| `beat-attention-jitter` | 학습한 가중치 하나를 5개 진단이 공유 | 215,205 |
| `beat-class-attention-jitter` | 5개 진단이 각각 박동 가중치를 학습 | 215,461 |

두 후보 모두 Transformer나 RR embedding 없이 **집계 방식만** 바꾼다. 약 8%의 파라미터 증가로, 어떤 박동의 표현을 더 반영할지를 학습하는 가설을 직접 점검한다. 성능이 개선됐다고 미리 가정하지 않는다.

## 왜 이 부분을 먼저 바꾸는가?

Transformer 실험에서는 timing, 박동 간 문맥 학습, 모델 용량이 함께 바뀌었다. 반면 가장 좋은 현재 모델의 마지막 집계는 여전히 고정 평균이다. 따라서 그 결과만으로 **학습 가능한 박동 집계**까지 도움이 없다고 결론낼 수는 없다. 먼저 이 작은 변경의 효과를 분리할 가치가 있다.

저장된 jitter 모델로 validation 전체 2,146개 기록을 추가 학습 없이 분석했다. 같은 encoder와 classifier를 각 박동 표현에 적용하고, 박동별 logit 평균의 sigmoid가 원래 record 예측과 일치함을 확인했다. 업로드 CSV와의 최대 오차는 8.0e-7 미만이다.

| 클래스 | Record FN@0.5 | 일부 박동 점수가 0.5 이상인 FN | Record FP@0.5 | Max 박동 점수 사용 시 FP@0.5 |
| --- | ---: | ---: | ---: | ---: |
| CD | 145 | 80 | 86 | 355 |
| HYP | 136 | 58 | 55 | 227 |
| MI | 135 | 87 | 112 | 409 |
| NORM | 105 | 71 | 176 | 382 |
| STTC | 177 | 121 | 100 | 367 |

일부 오류 기록에서 박동별 점수가 다르지만, 단순히 max를 취하면 오탐이 크게 늘어난다. 클래스별 AUROC도 max 집계에서 모두 낮아졌다. 예를 들어 MI는 0.9312→0.9143, STTC는 0.9344→0.9070이다. 따라서 평균을 max로 바꾸는 방향은 택하지 않는다.

이 분석의 박동 점수는 **record label로만 학습한 모델의 내부 표현에 대한 진단용 readout**이다. Beat-level 정답 확률이 아니며, 놓친 정답 박동을 발견했다는 뜻도 아니다. 평균에 의한 정보 희석과 outlier/잡음 반응이 섞여 있을 수 있다. 어느 쪽이 중요한지 학습 가능한 가중치가 구분할 수 있다는 것은 다음 실험에서 확인할 가설이다. 상세 값은 `outputs/reference/beat_models/pooling_audit/`에 기록했다.

## 모델 구현

[Attention-based Deep MIL, Ilse et al. (ICML 2018)](https://proceedings.mlr.press/v80/ilse18a.html)의 gated attention을 응용한다. 원 논문은 ECG 성능을 입증하지 않으며, 5개 독립 진단별 가중치를 두는 후보는 이 프로젝트의 다중 라벨 문제에 맞춘 변형이다.

```text
같은 QRS crop + train-only jitter
  → 같은 shared beat CNN: [B,N,128]
  → tanh(Linear128→64) × sigmoid(Linear128→64)
  → Linear64→1 또는 5 → valid beat 축 softmax
  → 가중 평균 [B,1,128] 또는 [B,5,128]
  → 기존 클래스별 Linear128→5의 해당 weight/bias → 5 logits
```

- 마지막 attention score weight를 0으로 초기화해 첫 출력이 mean pooling과 같도록 한다. Encoder/classifier는 같은 seed에서 기존 참조 모델과 동일하게 초기화한다. 기존 checkpoint에서 시작하는 fine tuning은 하지 않는다.
- Shared 후보는 하나의 박동 가중치를 모든 클래스가 사용한다. Class-specific 후보는 같은 gating feature에서 클래스별 가중치를 출력한다. 두 후보로 학습 가능한 집계 자체의 효과와 클래스별 선택의 효과를 구분한다.
- Padding은 encoder/softmax/집계에서 제외한다. 모든 박동이 없는 record는 기존 learned missing representation을 사용한다.
- Loss는 최종 record의 5개 logit에만 적용한다. 각 박동에 record label을 복제하지 않는다.
- Attention weight는 모델 내부 가중치이며 진단 근거의 인과적 설명이나 전문가 beat annotation으로 취급하지 않는다.

## 실행 조건과 다음 결정

실행 노트북은 **`colab_stage4.ipynb`**다. 기존 `MyDrive/ecg_data/cache`의 raw/QRS 파일을 재사용하고 새 checkpoint/validation/alignment 결과는 `MyDrive/ecg_checkpoints/reference/beat_models/`에 저장한다. 새 캐시나 추가 데이터 업로드는 필요 없다.

Seed 42, batch 128, AdamW lr 3e-4/weight decay 0.01, 최대 20 epochs, patience 5, validation BCE로 checkpoint 선택을 유지한다. Train에만 ±4 samples/100 Hz crop jitter를 적용한다. tqdm 진행 표시도 유지한다. 3-seed 확인은 보류한 상태다.

두 후보의 원래 위치 validation macro-AUROC/AP, Fmax, 클래스별 AUROC/AP, HYP 및 STTC 비동반 HYP, 학습 이력과 위치 스트레스 곡선을 참조 모델과 비교한다. F1의 종류는 혼합하지 않는다. 특정 숫자를 살짝 넘었는지보다 개선의 크기·일관성·취약 클래스 및 안정성의 손익을 함께 본다. 추가 모델을 유리하게 보이게 하려고 threshold나 epoch 선택 기준을 바꾸지 않는다.

이 집계 변경에서도 이득이 보이지 않으면 A의 탐색을 마무리하고, 현재 encoder/jitter를 출발점으로 **B의 12유도·8유도·고정 8→12 재구성 및 유도 표현 학습**으로 넘어간다. 새 외부 모델 재현을 선행 조건으로 두지 않는다.

결과 공유 후 통계 재계산:

```bash
python experiments/reference/beat_models/analyze.py --stage 4
```

로컬에서는 저장 모델의 진단용 추론과 합성 검증만 수행했으며, 새 후보 모델은 학습하지 않았다. Fold 10은 사용하지 않는다.
