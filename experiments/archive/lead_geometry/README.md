> **보관 실험**: 현재 후속 학습에는 채택하지 않았다. 아래는 당시 설계와 재현 기록이다. [현재 결정과 실험 장부](../../../reports/RESEARCH_SUMMARY.md)를 먼저 확인한다.

# B: 유도별 표현과 공간 관계

**B 1–4단계 분석 완료, 현재 B 튜닝 종료.** [4단계 결과](stage4_contrast/RESULTS.md): neighbor/scrambled AUROC는 0.931214/0.931972이며 A 대비 차이의 환자 구간이 0을 포함한다. Raw 경로로 CD 점수는 회복했지만 해부학적 이웃의 추가 이득은 미확인이다. 기존 A class-attention과 mean-jitter를 대표로 보존한다.

[입력 문맥·오류 감사](../../reference/context_windows/FINDINGS.md)는 보존하고, 미학습 상태의 subclass 보조 supervision 코드는 되돌렸다. 목표는 계속 5개 superclass 진단 성능 향상이다. [A의 오류·상보성 분석과 학습률 대조](../lr_schedule/README.md)를 준비했으며 새 학습은 Colab에서 수행한다. [다른 후속 후보](../../../reports/RESEARCH_PLAN.md)도 기록했다. `colab_stage4.ipynb`는 B4 재현용으로 남긴다.

기존 [1단계 결과](stage1_lead_subsets/RESULTS.md), [2단계 문헌·설계](stage2_geometry/PLAN.md), [3단계 설계](stage3_temporal/PLAN.md)와 각 노트북은 보존한다. 아래 네 모델 표는 2단계 기록이다.

| 2단계 모델 | 비교 조건 | 파라미터 |
| --- | --- | ---: |
| `beat-plane-native-jitter` | 평면별 lead-axis Conv, 사지 ID 순서 유지 | 85,845 |
| `beat-plane-cabrera-jitter` | 같은 Conv, Cabrera 이웃 순서 | 85,845 |
| `beat-lead-attention-jitter` | 유도별 특징에 자유로운 attention | 83,861 |
| `beat-lead-geometry-jitter` | 같은 attention + 전두면 방향/흉부 순서/평면 bias | 83,873 |

네 모델은 같은 초기 함수를 계산한다. −aVR 변환은 모두 동일하고, Cabrera 연산 후 원래 ID 순서로 복원해 readout을 통제한다. 흉부유도에는 V1–V6 순서만 부여한다. QRS/window/train RMS/beat class-attention과 학습·평가 규칙은 기존과 같다. 새 cache는 필요 없다. 네 새 checkpoint 이름으로 저장하며 기존 A/B 결과는 보존한다.

## 1단계 기록

## 결정과 비교 질문

[A 4단계](../../reference/beat_models/stage4_pooling/RESULTS.md)의 Class-Attention-Jitter를 유지하고 **유도 입력단만 변경**한다. 학습된 A checkpoint를 fine tuning하지 않고, 같은 초기화 규칙으로 처음부터 학습한다. 원래 입력에서 가장 좋은 A class-attention과 안정성/HYP가 좋은 A mean-jitter를 모두 비교표에 남긴다. XResNet은 구축하지 않는다.

| 모델 | 입력 처리 | 파라미터 |
| --- | --- | ---: |
| 기존 A class-attention | 원래 12유도 | 215,461 |
| `beat-8lead-jitter` | I·II·V1–V6 → 8채널 CNN | 214,565 |
| `beat-reconstructed-jitter` | 같은 8유도 → 고정 12유도 재구성 → 기존 CNN | 215,461 |
| `beat-lead-gated-jitter` | 같은 8유도 → 박동별 유도 gate → 고정 재구성 → 기존 CNN | 215,869 |

새 모델에서도 Class-Attention, QRS/token, train-only jitter, train RMS와 학습/평가 규칙은 같다. 첫 비교로 표현 차이를 보고, gate 후보는 고정 재구성보다 **408개 파라미터**만 추가해 입력에 따른 유도 가중치를 학습한다.

## 물리 관계와 해석 범위

재구성은 다음 고정식을 쓴다. Cache의 유도 순서는 기존 manifest로 검증한다.

```text
III = II - I
AVR = -(I + II) / 2
AVL = I - II / 2
AVF = II - I / 2
V1–V6, I, II는 그대로 유지
```

원 데이터가 정확히 이 식을 만족한다고 가정하지 않는다. 실제 labeled train 17,084건/validation 2,146건 전체에서 검사했다. Validation의 재구성 잔차 RMS 중앙값은 0.00045–0.00052 mV이며, 원 유도 SD 대비 중앙값은 0.00376–0.00532다. 작은 잔차가 있지만 독립된 새 진단 정보를 담지 않는다고 단정하지 않는다. 관련 산출물은 `outputs/archive/lead_geometry/stage1_audit/`에 있다.

직접 8채널 입력과 고정 재구성 12채널 입력의 첫 층은 선형적으로 연결된다. 직접 입력의 첫 Conv weight를 `W8[o,i,t] = sum_c W12[o,c,t] * R[c,i]`로 초기화해 **처음에는 같은 함수를 계산**하게 한다. 이후 파라미터화, gradient/weight decay와 학습 경로는 달라진다. 8유도로 바꾸는 것 자체가 새로운 정보를 만들거나 성능을 보장하지는 않는다.

## 작은 유도 gate

[Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507)의 입력별 channel weighting을 유도 입력에 응용한다. 각 0.8초 박동에서 8유도의 RMS와 절댓값 peak 16개를 계산하고, MLP `16→16→8` 및 `2*sigmoid`로 양의 gain을 얻는다. 각 유도에는 그 window 전체에서 같은 gain을 적용한다. 이후 고정식을 통해 12채널로 재구성한다.

마지막 gate layer를 0으로 초기화해 gain을 정확히 1로 시작한다. 초기 encoder/classifier/beat-attention 가중치도 동일하므로, 세 후보가 처음에는 같은 재구성 함수를 계산한다. 데이터 정규화를 새로 맞추지 않으며, gate 이후 값은 모델 내부 표현이다. 원 논문이 이 ECG 설계의 성능을 입증한 것은 아니고, RMS/peak 사용과 재구성 결합은 이번 실험의 설계다.

## 실행 경로와 1단계 재현

B4 재현은 **`experiments/archive/lead_geometry/stage4_contrast/colab.ipynb`**이며 기존 raw/QRS cache를 재사용한다. B4 결과는 `checkpoints/archive/lead_geometry/stage4_contrast/`에 저장한다. 새 A 학습률 대조는 **`experiments/archive/lr_schedule/colab.ipynb`**를 사용한다. 아래 세 후보와 루트 출력 경로 설명은 1단계 기록이다.

- 데이터: `MyDrive/ecg_data`, cache: `MyDrive/ecg_data/cache`.
- 새 결과: **`MyDrive/ecg_checkpoints/archive/lead_geometry/stage1_2/`**.
- 비교에 사용할 기존 두 A 모델: `MyDrive/ecg_checkpoints/reference/beat_models/`.
- 모델별 새 파일: `b_<model>_qrs-v1_seed42.pt`, sibling `_validation/`, `_alignment/`.
- 노트북이 세 후보만 학습하고 A 두 모델과 원래 입력 점수/정렬 민감도를 비교해 CSV/그림을 저장한다. 기존 A checkpoint는 덮어쓰지 않는다.

Seed 42, batch 128, AdamW lr 3e-4/weight decay 0.01, 최대 20 epochs, patience 5, validation BCE 선택을 유지한다. Train에만 ±40 ms crop jitter를 적용한다. 같은 12유도 train-only RMS scale을 모든 후보에 사용해 유도 선택과 scale 변화가 섞이지 않게 한다. Official train folds 1–8과 validation fold 9를 사용하고 fold 10은 평가하지 않는다. 3-seed 확인은 계속 보류한다. Tqdm은 기존 모델별 한 개의 진행 표시를 재사용한다.

```bash
python experiments/archive/lead_geometry/train.py --model beat-lead-gated-jitter --cache-dir data/cache
python experiments/archive/lead_geometry/evaluate.py --checkpoint checkpoints/archive/lead_geometry/stage1_2/b_beat-lead-gated-jitter_qrs-v1_seed42.pt
python experiments/archive/lead_geometry/check_alignment.py --checkpoint checkpoints/archive/lead_geometry/stage1_2/b_beat-lead-gated-jitter_qrs-v1_seed42.pt
```

## 코드와 검증

`models.py`는 기존 유도 처리와 backbone 연결, `geometry.py`는 유도별 encoder/공간 연산, `contrast.py`는 raw 경로와 차분 보조 경로를 정의한다. `train.py`, `evaluate.py`, `check_alignment.py`는 A의 기존 loop/metrics를 재사용하는 진입점이다. 전처리를 복제하거나 split/scaler를 다시 정의하지 않는다.

```powershell
& 'C:/ProgramData/anaconda3/python.exe' experiments/archive/lead_geometry/audit_leads.py
& 'C:/ProgramData/anaconda3/python.exe' -m unittest discover -s tests -p 'test_*.py'
```

유도 식, 2/3단계 공간/시간 연산, 4단계 signed 차분·대조군의 spectrum/row space·A 초기 함수 보존, 패딩/빈 입력, gradient와 roundtrip을 검증한다. B 16개와 A 18개 검사가 통과했다. Gradient 검증은 optimizer step 없이 수행한다. 기존 A/B 23개 checkpoint 로딩과 B4 validation 전체 재추론도 확인했다. 새 모델 학습과 GPU 실행은 Colab에서 확인해야 한다.

`analyze_results.py --stage 4 --replay`로 exports/환자 bootstrap/전체 재추론/counterfactual/CD 하위군 분석을 재현한다. `--stage 2`와 `--stage 3`도 지원한다. 출력은 `outputs/archive/lead_geometry/stage{2,3,4}/`이며 fold 9만 사용한다. 3단계는 B2/B3 가중치·이력·예측의 동일성 검사도 저장한다.

결과는 전체 macro-AUROC/AP와 클래스별 AUROC/AP, Fmax, 특히 HYP/STTC 비동반 HYP, 정렬 안정성을 함께 보고 판단한다. 특정 숫자를 고정 통과선으로 삼지 않는다. Gate의 값은 유도의 임상적 중요도나 인과적 설명으로 단정하지 않는다.
