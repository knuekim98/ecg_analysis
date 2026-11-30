# 접근 A 1단계 결과와 다음 실험

## 확인한 결과

모든 결과는 PTB-XL fold 9의 동일한 2,146건 / 1,917명, seed 42다. 5개 superclass와 raw mV/train RMS/QRS 캐시를 맞춰 비교했다. 업로드된 예측에서 지표를 재계산했고 저장된 지표와 일치했다. 네 체크포인트에서 각각 8건을 CPU로 다시 추론한 확률도 업로드된 GPU 예측과 최대 절대 오차 4.3e-7 미만으로 일치했다.

| 모델 | 파라미터 | 최적 epoch | Macro-AUROC | Macro-AP | Fmax | HYP AUROC (STTC 없음) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global CNN | 38,821 | 19 | 0.9177 | 0.7902 | 0.7897 | 0.8595 |
| **Beat-Mean** | 198,629 | 10 | **0.9291** | **0.8170** | 0.8023 | **0.8812** |
| Fusion-Mean | 269,701 | 7 | 0.9275 | 0.8073 | **0.8047** | 0.8715 |
| Fusion-Uniform | 269,701 | 9 | 0.9192 | 0.7951 | 0.7977 | 0.8654 |

Fmax는 같은 validation에서 threshold를 최적화한 설명 지표다. 과거 논문의 test 지표와 직접 비교하거나 SOTA 도달로 해석하지 않는다.

## 무엇이 개선에 기여했는가?

환자를 묶어서 동일하게 재표집한 paired bootstrap 500회, seed 42의 macro-AUROC 차이:

| 비교 | 점 추정 | 95% 구간 |
| --- | ---: | ---: |
| Beat-Mean − Global CNN | +0.01138 | +0.00810 ~ +0.01549 |
| Fusion-Mean − Fusion-Uniform | +0.00836 | +0.00473 ~ +0.01212 |
| Fusion-Mean − Beat-Mean | −0.00152 | −0.00408 ~ +0.00079 |
| Fusion-Uniform − Global CNN | +0.00150 | −0.00139 ~ +0.00490 |

Beat-Mean은 모든 클래스의 AUROC와 AP가 Global CNN보다 높다. HYP AP도 0.6222→0.6757로 증가했다. 다만 Beat-Mean의 파라미터가 더 많으므로 그 비교 하나만으로 정렬의 효과를 모두 설명할 수는 없다.

Fusion-Mean/Uniform은 같은 구조·초기화 규칙·토큰 수를 사용한다. 이 비교에서 차이가 나타난 점은 QRS 정렬의 효과를 뒷받침한다. 균등 window를 추가한 것만으로는 Global CNN 대비 확실한 개선이 관찰되지 않았다.

Fusion-Mean은 Fmax가 조금 높지만, 주 지표인 AUROC와 AP는 Beat-Mean보다 낮다. 특히 HYP AP는 0.6235로 Beat-Mean의 0.6757보다 낮다. 현재 결과만으로 global branch 결합이 필수라고 판단하지 않는다. 위 신뢰구간은 **고정된 네 가중치의 환자 표본 불확실성**만 반영하며 학습 seed 변동은 포함하지 않는다.

## 학습 이력

Beat-Mean은 epoch 10의 validation BCE 0.2734가 최저이며, 이후 train loss는 감소하나 validation이 개선되지 않아 15에서 멈췄다. Fusion-Mean은 epoch 7에서 선택됐다. 따라서 이번에는 epoch 수를 늘리거나 많은 하이퍼파라미터를 바꾸지 않고, 박동 간 정보를 추가하는 구조적 비교를 진행한다.

## 다음 실행: stage 2

현재 최우수 ranking 모델인 **Beat-Mean을 참조**로 보존하고 다음 세 모델을 Colab에서 처음부터 학습한다.

| 모델 이름 | 비교 목적 |
| --- | --- |
| `beat-transformer` | 같은 beat CNN 뒤의 2-layer Transformer와 timing feature가 도움이 되는가? |
| `beat-transformer-no-rr` | 같은 파라미터 수·초기화에서 explicit RR 값/존재 flag의 기여는 무엇인가? |
| `fusion-transformer` | 박동 맥락을 학습한 뒤에는 global 결합이 도움이 되는가? |

No-RR 대조군은 timing의 이전/다음 RR 및 RR 존재 flag만 0으로 만들고 timestamp는 유지한다. Timestamp 차이로 간격을 추론할 수 있으므로 모든 리듬 정보를 제거한 실험이라고 해석하지 않는다. 이 대조군과 전체 timing 모델은 파라미터 수와 초기 가중치가 같다.

입력 캐시와 기본 학습 설정(lr 3e-4, AdamW, batch 128, 최대 20 epochs, patience 5, seed 42, validation BCE 선택)은 유지한다. 새 checkpoint 이름은 1단계와 다르다. 3-seed 확인은 사용자 요청대로 보류한다. 2단계가 개선되지 않으면 Beat-Mean을 접근 A의 대표 모델로 두고, 정렬 민감도나 접근 B로 진행할 수 있다.

실행: `experiments/reference/beat_models/stage2_transformers/colab.ipynb`. 기존 QRS/raw 캐시를 재사용하며 추가 업로드나 로컬 학습은 필요 없다. 결과 비교는 같은 fold 9, macro-AUROC를 주 지표로 하고 macro-AP/HYP 성능도 확인한다.

## 진행 표시와 재현

학습은 모델당 하나의 tqdm bar로 epoch, train/val 단계, 누적 loss, best validation loss/epoch, ETA를 갱신한다. Epoch별 별도 print와 겹치는 validation bar를 제거했고 전체 history는 `run.json`에 남는다. 출력 변경은 loss 계산·weight update·early stopping 규칙을 바꾸지 않는다.

1단계 통계 재생성:

```bash
python experiments/reference/beat_models/analyze.py
```

결과는 `outputs/reference/beat_models/stage1/`에 비교 CSV, paired CI, 학습 곡선 그림으로 저장된다. 2단계 학습은 이 분석 작업에서 실행하지 않았다.
