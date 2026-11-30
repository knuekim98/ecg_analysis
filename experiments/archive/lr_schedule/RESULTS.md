# 학습률 대조 결과와 다음 실험

업로드 위치: `checkpoints/archive/lr_schedule/`. 같은 fold 9의 2,146건/1,917명, seed 42, 40 epoch의 matched LR 비교다. 결과 분석과 추론 검증만 실행했고 새 모델은 학습하지 않았다.

## 결과

| 모델 | LR | Best epoch | AUROC | AP | Fmax | STTC 비동반 HYP AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mean | Constant | 15 | 0.931182 | 0.820768 | 0.806971 | 0.879768 |
| Mean | Cosine | 15 | 0.931270 | 0.821157 | 0.807106 | 0.880046 |
| Class-attention | Constant | 15 | 0.931701 | 0.821045 | 0.808491 | 0.876563 |
| Class-attention | Cosine | 15 | 0.931747 | 0.821212 | 0.808482 | 0.876841 |

환자 paired bootstrap 500회에서 cosine−constant의 macro-AUROC 차이는 mean **+0.000088**, 95% 구간 **[−0.000022,+0.000197]**, attention **+0.000046**, **[−0.000065,+0.000151]**이다. Mean의 AP +0.000389 구간은 [+0.000054,+0.000797]로 작은 양의 변화가 있지만, 큰 성능 향상이나 seed까지 재현되는 우위로 확대하지 않는다. Fmax는 같은 validation에서 탐색한 sample-centric 값이다.

처음 10 epoch loss 차이는 두 쌍 모두 정확히 0이고 초기 state hash도 같다. 네 모델은 모두 최소 validation BCE가 epoch 15였다. Constant 두 checkpoint는 과거 20-epoch A 모델과 **모든 state tensor가 정확히 같다**. 학습을 늘렸지만 선택된 가중치는 바뀌지 않은 것이다.

## 후기 과적합은 완화했으나 최적 시점은 바뀌지 않음

| 모델 | LR | Epoch 15 val BCE | Epoch 40 val BCE |
| --- | --- | ---: | ---: |
| Mean | Constant | 0.271350 | 0.297769 |
| Mean | Cosine | 0.270925 | 0.279737 |
| Class-attention | Constant | 0.269914 | 0.309518 |
| Class-attention | Cosine | 0.269866 | 0.286916 |

Cosine는 늦은 시점의 악화를 줄였다. 그러나 선택 시점(epoch 15)의 LR은 0.000280105로 초기 0.0003보다 약 6.6% 낮을 뿐이다. 더 이른/급격한 LR 감소의 가능성까지 배제한 결과는 아니다. 현재 비교는 **10 epoch 이후 완만한 감소가 기존 A의 선택된 성능을 의미 있게 높이지 못했다**는 결론이다. LR grid를 더 넓히기보다는 사전에 정한 표현 구조 가설을 시험한다.

정렬 스트레스 최저 AUROC도 mean 0.916984→0.916901, attention 0.911224→0.911125로 나아지지 않았다. 모든 offset에서 동일한 24,246개 token을 사용했으며 실제 QRS 검출 오류율을 측정한 것은 아니다.

## 검증과 한계

- Export의 지표를 다시 계산하고 ID/metadata label, QRS/scaler/augmentation, batch/LR/epochs/seed/PyTorch를 대조했다.
- Checkpoint metadata와 run.json 전체를 비교하고, 네 checkpoint를 fold 9 전체에서 CPU로 재추론했다. GPU 저장 확률 대비 최대 오차는 **8.60e-7 이하**였다.
- Offset 예측의 ID/label/token 수와 AUROC/AP를 다시 계산했다.
- 원본 업로드를 덮어쓰지 않고 `outputs/archive/lr_schedule/`에 comparison/paired_deltas/history/alignment/replay hash 및 학습 곡선을 저장했다.
- 재현 명령: `python experiments/archive/lr_schedule/audit.py`. 모델 fitting/optimizer step 없이 분석·추론만 실행한다.
- 단일 seed와 반복 확인한 validation의 탐색 결과다. 3-seed는 계속 보류하고 fold 10은 열지 않았다.

## 결정

기본 학습법은 constant LR 3e-4로 유지하고, 기존 A mean/class-attention과 B 기록을 보존한다. 새 구조 대조에서는 최대 40 epoch/patience 5를 양쪽에 동일하게 적용하여 조기 종료를 복원한다. LR 대조의 고정 40-epoch 규칙과 달리 실제 실행 epoch는 달라질 수 있다.

다음은 **같은 파라미터 수에서 마지막 temporal Conv의 시간 범위만 바꾸는 대조**다. 큰 residual encoder, 새로운 pooling, 증강/loss/정규화를 한꺼번에 붙이지 않는다. 로컬 CPU 환경으로 바뀌므로 control도 로컬에서 처음부터 학습해 같은 환경의 두 결과를 비교한다. [설계·로컬 실행·선택적 Colab](../temporal_scale/README.md).
