# B: 유도별 표현과 공간 관계

**2단계 분석 완료, 3단계 Colab 학습 준비.** [새 checkpoint 재평가](STAGE2_RESULTS.md)에서 Cabrera/free attention/geometry attention은 AUROC 0.931100/0.931252/0.931292였다. Geometry의 추가 이득은 미확인이고 CD/정렬 안정성이 약해졌다. 네 후보 모두 best epoch=20/20이므로 다음은 더 긴 예산의 대조군과 시간 압축 전 lead attention을 비교한다.

다음 실행 파일은 **[`colab_stage3.ipynb`](colab_stage3.ipynb)**이며 [3단계 계획](STAGE3_PLAN.md)에 근거를 정리했다. Post/time-preserving attention × geometry off/on 네 모델을 최대 60 epochs/patience 5로 처음부터 학습한다. 두 새 time 모델의 파라미터 수는 기존 attention과 같은 83,861/83,873개이고 초기 함수도 같다. **새 결과는 `MyDrive/ecg_checkpoints/approach_b/stage3/`**에 저장한다. 새 cache는 필요 없다.

기존 [1단계 결과](STAGE1_RESULTS.md), [2단계 문헌·설계](STAGE2_PLAN.md), `colab_train.ipynb`/`colab_stage2.ipynb`는 그대로 보존한다. 아래 네 모델 표는 2단계 기록이다.

| 2단계 모델 | 비교 조건 | 파라미터 |
| --- | --- | ---: |
| `beat-plane-native-jitter` | 평면별 lead-axis Conv, 사지 ID 순서 유지 | 85,845 |
| `beat-plane-cabrera-jitter` | 같은 Conv, Cabrera 이웃 순서 | 85,845 |
| `beat-lead-attention-jitter` | 유도별 특징에 자유로운 attention | 83,861 |
| `beat-lead-geometry-jitter` | 같은 attention + 전두면 방향/흉부 순서/평면 bias | 83,873 |

네 모델은 같은 초기 함수를 계산한다. −aVR 변환은 모두 동일하고, Cabrera 연산 후 원래 ID 순서로 복원해 readout을 통제한다. 흉부유도에는 V1–V6 순서만 부여한다. QRS/window/train RMS/beat class-attention과 학습·평가 규칙은 기존과 같다. 새 cache는 필요 없다. 네 새 checkpoint 이름으로 저장하며 기존 A/B 결과는 보존한다.

## 1단계 기록

## 결정과 비교 질문

[A 4단계](../approach_a/STAGE4_RESULTS.md)의 Class-Attention-Jitter를 유지하고 **유도 입력단만 변경**한다. 학습된 A checkpoint를 fine tuning하지 않고, 같은 초기화 규칙으로 처음부터 학습한다. 원래 입력에서 가장 좋은 A class-attention과 안정성/HYP가 좋은 A mean-jitter를 모두 비교표에 남긴다. XResNet은 구축하지 않는다.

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

원 데이터가 정확히 이 식을 만족한다고 가정하지 않는다. 실제 labeled train 17,084건/validation 2,146건 전체에서 검사했다. Validation의 재구성 잔차 RMS 중앙값은 0.00045–0.00052 mV이며, 원 유도 SD 대비 중앙값은 0.00376–0.00532다. 작은 잔차가 있지만 독립된 새 진단 정보를 담지 않는다고 단정하지 않는다. 관련 산출물은 `research/approach_b_stage1_audit/`에 있다.

직접 8채널 입력과 고정 재구성 12채널 입력의 첫 층은 선형적으로 연결된다. 직접 입력의 첫 Conv weight를 `W8[o,i,t] = sum_c W12[o,c,t] * R[c,i]`로 초기화해 **처음에는 같은 함수를 계산**하게 한다. 이후 파라미터화, gradient/weight decay와 학습 경로는 달라진다. 8유도로 바꾸는 것 자체가 새로운 정보를 만들거나 성능을 보장하지는 않는다.

## 작은 유도 gate

[Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507)의 입력별 channel weighting을 유도 입력에 응용한다. 각 0.8초 박동에서 8유도의 RMS와 절댓값 peak 16개를 계산하고, MLP `16→16→8` 및 `2*sigmoid`로 양의 gain을 얻는다. 각 유도에는 그 window 전체에서 같은 gain을 적용한다. 이후 고정식을 통해 12채널로 재구성한다.

마지막 gate layer를 0으로 초기화해 gain을 정확히 1로 시작한다. 초기 encoder/classifier/beat-attention 가중치도 동일하므로, 세 후보가 처음에는 같은 재구성 함수를 계산한다. 데이터 정규화를 새로 맞추지 않으며, gate 이후 값은 모델 내부 표현이다. 원 논문이 이 ECG 설계의 성능을 입증한 것은 아니고, RMS/peak 사용과 재구성 결합은 이번 실험의 설계다.

## 실행 경로와 1단계 재현

현재 단계는 **`approach_b/colab_stage3.ipynb`**다. 1/2단계 재현 노트북은 보존한다. 기존 raw/QRS cache를 그대로 사용하며 새 waveform cache나 데이터 업로드는 필요 없다. 3단계는 `approach_b/stage3/`에 네 실행과 `comparison_stage3_seed42.csv`, `alignment_stage3_seed42.csv/.png`, `trajectory_check_seed42.csv`를 저장한다. 아래 세 후보와 루트 출력 경로 설명은 1단계 기록이다.

- 데이터: `MyDrive/ecg_data`, cache: `MyDrive/ecg_data/cache`.
- 새 결과: **`MyDrive/ecg_checkpoints/approach_b/`**.
- 비교에 사용할 기존 두 A 모델: `MyDrive/ecg_checkpoints/approach_a/`.
- 모델별 새 파일: `b_<model>_qrs-v1_seed42.pt`, sibling `_validation/`, `_alignment/`.
- 노트북이 세 후보만 학습하고 A 두 모델과 원래 입력 점수/정렬 민감도를 비교해 CSV/그림을 저장한다. 기존 A checkpoint는 덮어쓰지 않는다.

Seed 42, batch 128, AdamW lr 3e-4/weight decay 0.01, 최대 20 epochs, patience 5, validation BCE 선택을 유지한다. Train에만 ±40 ms crop jitter를 적용한다. 같은 12유도 train-only RMS scale을 모든 후보에 사용해 유도 선택과 scale 변화가 섞이지 않게 한다. Official train folds 1–8과 validation fold 9를 사용하고 fold 10은 평가하지 않는다. 3-seed 확인은 계속 보류한다. Tqdm은 기존 모델별 한 개의 진행 표시를 재사용한다.

```bash
python approach_b/train.py --model beat-lead-gated-jitter --cache-dir data/cache
python approach_b/evaluate.py --checkpoint checkpoints/approach_b/b_beat-lead-gated-jitter_qrs-v1_seed42.pt
python approach_b/check_alignment.py --checkpoint checkpoints/approach_b/b_beat-lead-gated-jitter_qrs-v1_seed42.pt
```

## 코드와 검증

`models.py`는 기존 유도 처리와 공통 backbone 연결, `geometry.py`는 새 유도별 encoder/공간 연산을 정의한다. `train.py`, `evaluate.py`, `check_alignment.py`는 A의 기존 loop/metrics를 재사용하는 진입점이다. 전처리를 복제하거나 split/scaler를 다시 정의하지 않는다.

```powershell
& 'C:/ProgramData/anaconda3/python.exe' approach_b/audit_leads.py
& 'C:/ProgramData/anaconda3/python.exe' -m unittest discover -s approach_b -p 'test_*.py'
```

1단계 유도 식, 2/3단계 방향·순서·열린 Cabrera 사슬/초기 함수, 시간 특징 복원·파라미터 예산, 패딩/빈 입력, gradient, 평가 파일/가중치 roundtrip을 검증한다. Einthoven 잔차로 일관된 팔 전극 반전을 식별할 수 없다는 반례도 포함한다. B 12개와 A 18개 검사가 통과했다. Gradient 검증은 optimizer step 없이 수행한다. 실제 cache의 새 모델 forward와 기존 A/B 17개 checkpoint 로딩도 확인했다. 새 모델 학습과 GPU 실행은 Colab에서 확인해야 한다.

`analyze_results.py --replay`는 2단계 exports/환자 bootstrap/전체 checkpoint 재추론/고정 가중치 counterfactual/CD 하위군 분석을 재현한다. 출력은 `research/approach_b_stage2/`이며 fold 9만 사용한다.

결과는 전체 macro-AUROC/AP와 클래스별 AUROC/AP, Fmax, 특히 HYP/STTC 비동반 HYP, 정렬 안정성을 함께 보고 판단한다. 특정 숫자를 고정 통과선으로 삼지 않는다. Gate의 값은 유도의 임상적 중요도나 인과적 설명으로 단정하지 않는다.
