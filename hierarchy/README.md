# Diagnostic subclass 보조 supervision

[B4 결과](../approach_b/STAGE4_RESULTS.md)와 [입력·오류 감사](../context_analysis/FINDINGS.md)에 따라 모델 크기/유도 geometry 튜닝에서 **학습 목표의 세분화**로 이동한다. 관측 P가 포함돼도 1AVB/IVCD 단독 CD 기록에서 낮은 CD score가 지속됐다. 보조 supervision이 이를 개선할지는 아래 대조 실험으로 확인한다.

## 두 후보

| 모델 | 학습 loss | 파라미터 |
| --- | --- | ---: |
| `beat-subclass-control-jitter` | 기존 5-label BCE | 218,428 |
| `beat-subclass-aux-jitter` | 5-label BCE + **0.3 × 23-subclass BCE** | 218,428 |

둘 다 A class-attention의 joint 12-lead CNN, 5개 beat attention, 주 head를 그대로 사용하고 동일한 보조 head를 갖는다. 각 subclass는 해당 parent의 기존 128차원 pooled feature를 선형 분류한다. 새 CNN/attention은 없고 추가 파라미터는 23×129=2,967개다. 모든 backbone 가중치는 계속 학습한다. 초기 주 출력은 원래 A와 같으며 λ=0 대조군의 보조 head에는 gradient가 전달되지 않는다.

계층적 parent feature를 사용하되 child 확률≤parent 확률 같은 제약을 강제하지 않는다. 문헌 CTBN의 재현이나 새로운 데이터 정보의 추가가 아니라, 기존 세부 label을 사용한 학습 목표 대조다. 동일 용량 대조군이 있어 주 효과를 head 추가 자체와 구분한다.

## Target과 선택 규칙

- 실제 SCP 파일의 **44개 diagnostic code → 23개 diagnostic subclass**를 사용하고 순서/parent 관계를 코드 상수와 대조한다. 흔히 쓰는 빈도 필터 후 20개 분류 과제와 구분한다. 희소 클래스를 자동 삭제하지 않는다.
- 기존 공식 superclass와 동일하게 **코드 존재**를 positive로 처리한다. Likelihood=0은 불명확 값이므로 negative로 바꾸지 않는다. 자동 ECGDeli 주석은 target으로 쓰지 않는다.
- 보조 target dictionary는 **train folds 1–8만** 만든다. Parent OR로 기존 5-label target이 복원되는지 검사한다. Validation subclass label은 학습 loss나 checkpoint 선택에 쓰지 않는다.
- **Validation loss와 early stopping은 두 모델 모두 주 5-label BCE만 사용**한다. 학습 loss는 λ>0일 때 합산값이므로 대조군 train loss와 직접 비교하지 않는다.
- 추론·평가 API는 기존과 같은 5개 logit이다. 보조 head는 standalone primary 추론에서 계산하지 않는다. Macro-AUROC/AP, sample-centric Fmax, CD 하위군/동시 진단별 오류와 matched-token offset 안정성을 비교한다.

## 실행

**[Colab 노트북](colab_train.ipynb)**에서 새 두 모델을 처음부터 학습한다. 기존 metadata와 raw/QRS cache만 사용하므로 **새 데이터/cache/ECGDeli 파일 업로드가 필요 없다.**

- 데이터: `MyDrive/ecg_data`, cache: `MyDrive/ecg_data/cache`.
- 결과: **`MyDrive/ecg_checkpoints/approach_hierarchy/`**.
- Seed 42, batch 128, AdamW lr 3e-4/decay .01, 최대 60 epochs/patience 5, ±40 ms train jitter를 유지한다. Fold 9만 선택/평가에 쓰며 fold 10과 3-seed는 보류한다.
- Checkpoint: `hierarchy_<model>_qrs-v1_seed42.pt`, 모델별 `_validation/`, `_alignment/`.
- `comparison_seed42.csv`, `alignment_seed42.csv/.png`, `control_replay_seed42.json`을 저장한다. **approach_hierarchy 폴더 전체**를 공유한다.
- λ=0의 첫 loss trajectory를 기존 A와 비교한다. 같지 않으면 보조 loss의 주 비교는 새 환경에서 실행한 두 후보 사이로 한정하고, 기존 A와의 차이를 모두 보조 효과로 설명하지 않는다.

```bash
python hierarchy/train.py --model beat-subclass-aux-jitter --cache-dir data/cache
python hierarchy/evaluate.py --checkpoint checkpoints/approach_hierarchy/hierarchy_beat-subclass-aux-jitter_qrs-v1_seed42.pt
python hierarchy/check_alignment.py --checkpoint checkpoints/approach_hierarchy/hierarchy_beat-subclass-aux-jitter_qrs-v1_seed42.pt
python -m unittest hierarchy.test_system
```

기존 A/B train/evaluate/alignment runner를 재사용한다. 공유 코드에서는 class-attention feature 계산을 메서드로 분리하고, 학습 runner에 선택적인 batch-loss/setup 함수를 연결했다. 기존 호출·모델 state key·default loss는 유지한다. 별도 optimizer step이나 로컬 모델 학습은 실행하지 않는다.

## 결과 판단

주 비교는 보조 loss 0.3 대 0이다. 주 5-class 성능과 CD 하위군, 특히 **다른 CD 코드가 없는 1AVB/IVCD**에서 일관된 변화가 있어야 가설을 지지한다. 다른 클래스나 정렬 안정성 손실도 함께 본다. 유망 대비는 환자 bootstrap으로 확인하며 단일 seed의 작은 차이를 확정하지 않는다. 보조 효과가 없으면 λ grid부터 넓히지 않고 하위 label/표현/문맥에 대한 실패 사례를 다시 확인한다. Window나 class weighting은 이번 비교에서 바꾸지 않는다.
