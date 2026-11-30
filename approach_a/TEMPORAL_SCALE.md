# 다음 실험: 동일 용량의 박동 내부 시간 범위 대조

[LR 결과](LR_RESULTS.md)에 따라 학습률 튜닝을 종료하고, 기존 5-class attention 모델의 표현을 시험한다. **Colab 결과 분석이 완료되었으며 [결과와 다음 실험](TEMPORAL_SCALE_RESULTS.md)을 참고한다.** 아래는 당시의 실험 조건과 재현 방법이다.

## 가설과 통제

기존 encoder의 마지막 Conv는 각 위치에서 약 190 ms에 해당하는 원 입력 범위를 조합한다. 그 뒤 Flatten/Linear가 전체 800 ms window의 위치별 특징을 읽는다. 따라서 기존 모델이 190 ms 밖의 입력을 전혀 못 본다는 뜻은 아니다. 이번 가설은 **Conv 단계에서 더 넓은 시간 범위를 함께 조합하는 것이 도움이 되는가**다.

| 항목 | Control | Multi-scale |
| --- | --- | --- |
| 이름 | `beat-scale-control-jitter` | `beat-scale-multi-jitter` |
| 기반 | 원래 A class-attention | 같은 A class-attention |
| 마지막 Conv | 64→64, kernel 5, stride 2, dilation 1 | 64→22/21/21, kernel 5, stride 2, dilation 1/2/4 후 concat |
| Conv 단계 수용영역 | 19 samples ≈190 ms | 19/27/43 samples ≈190/270/430 ms |
| 파라미터 | **215,461** | **215,461** |
| 이후 BN/GELU/Flatten/128차원/집계/head | 원래 구조 | 동일 |

첫 두 Conv, 원 12유도 공동 처리, 100 Hz, 0.8초 window, train RMS, QRS cache, ±40 ms train jitter와 5개 label을 유지한다. 마지막 Conv의 출력 filter를 22/21/21개로 나눠 동일 초기 tensor를 복사한다. 나머지 가중치와 난수 상태는 같다. 모든 dilation을 1로 설정한 검사에서 원 Conv와 같은 출력을 확인했다. Padding 처리와 빈 기록 경로도 유지한다.

이는 넓은 범위의 파형 조합 가설 하나를 보는 작은 실험이다. Filter 폭/깊이/시간 정렬 pooling이나 window 문맥 자체를 늘리는 실험은 아니다. 학습 후 지표가 개선돼도 새로운 입력 정보나 해부학적 lead prior의 효과라고 해석하지 않는다.

## 학습·평가

- 두 모델을 같은 Colab GPU 환경에서 처음부터 순차 학습한다. 기존 로컬/Colab checkpoint를 이어 학습하거나 새 모델의 직접 대조군으로 사용하지 않는다.
- Seed 42, AdamW, LR 3e-4 고정, weight decay 0.01, batch 128, 최대 40 epoch, patience 5.
- 양쪽 모두 최소 원래 위치 validation BCE로 checkpoint 선택. **조기 종료를 복원**했으므로 서로 같은 step 수를 강제하지 않는다. 최대 예산/선택 규칙이 같은 비교다.
- 기존 공식 folds 1–8 학습/9 validation, fold 10 미사용, 3-seed 보류.
- 주 비교: multi−control macro-AUROC 및 환자 paired bootstrap. AP/Fmax/5개 클래스 지표와 STTC 비동반 HYP도 보고한다.
- `--alignment`로 동일 token의 0/±20/±40 ms 곡선을 추가한다. 모델 선택에는 사용하지 않는다.
- 개선 없이 작은 차이만 남으면 dilation 조합 grid를 추가하지 않고 다음 표현/consistency 가설을 재검토한다. 단일 seed 우위를 확정하지 않는다.

## Colab GPU에서 실행 (현재 권장 경로)

[colab_temporal_scale.ipynb](colab_temporal_scale.ipynb)를 열어 GPU 런타임을 선택하고 모든 셀을 실행한다. GPU 연결을 확인한 뒤 두 모델 학습 → validation 평가 → 정렬 검사 → 비교표/환자 bootstrap까지 실행한다. 학습 진행은 기존 tqdm으로 표시하고, 모델 1/2·2/2를 구분한다.

- `MyDrive/ecg_data`의 metadata/cache를 사용한다. Packed raw 파일 한 개와 작은 QRS JSON만 `/content/ptbxl_cache`로 복사하며 원본 ECG 파일을 개별 복사하지 않는다. 원본 cache/manifest도 그대로 재사용한다.
- DataLoader worker **2개**가 다음 배치를 미리 준비한다. 기존 `persistent_workers`, GPU용 `pin_memory`와 비동기 전송 설정을 활용한다. CPU thread 4, batch 128, seed 42, LR 3e-4와 기존 정밀도 설정을 유지한다. 이번 대조에는 AMP/TF32 설정 변경을 추가하지 않는다.
- 결과는 **`MyDrive/ecg_checkpoints/approach_a/temporal_scale_colab/`**에 저장한다. 두 `.pt`, 각 `_validation/`·`_alignment/`, `environment.json`과 비교 CSV를 포함한 폴더 전체를 공유한다.
- 기존 로컬 control과 GPU candidate를 섞지 않는다. Worker 수 변경은 crop jitter 난수열에 영향을 주므로 **두 GPU 실험의 `NUM_WORKERS`를 같게 유지**한다. 예전 GPU 결과가 이 폴더에 있다면 새 `OUTPUT_DIR`에서 두 모델 모두 학습한다.
- Colab 기본 PyTorch를 그대로 사용한다. GPU/PyTorch/worker 수 등 환경이 달라진 상태에서 기존 결과를 재사용하려 하면 실행기가 중단해 실험 혼합을 막는다. 로컬과 GPU의 수치가 동일하다고 가정하지 않는다.

별도 프로세스에서 배치를 준비하는 방법은 [PyTorch 성능 가이드](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#enable-asynchronous-data-loading-and-augmentation)를 따른다. Worker 2는 Colab용 시작 설정이며, 실제 GPU 처리량이나 학습 시간은 아직 측정하지 않았다.

## 현재 PC에서 실행 (대체 경로)

확인된 그래픽 장치는 **Intel Iris Xe**, 실행 가능한 학습 환경은 `C:/ProgramData/anaconda3/python.exe`의 **PyTorch 1.12.1 CPU**다. 이 환경의 `torch.cuda.is_available()`은 False였다. CUDA 설치나 새 패키지 설치 없이 현재 환경을 그대로 사용할 수 있도록 검증했다. 프로젝트 `.venv`는 Torch가 없는 데이터 준비용 환경이므로 아래 명령은 Anaconda Python을 명시한다.

PowerShell에서 다음을 실행한다. 이 명령을 실행해야 실제 학습이 시작된다.

```powershell
Set-Location 'C:/Users/knuek/project/ecg_analysis'
& 'C:/ProgramData/anaconda3/python.exe' -u approach_a/run_temporal_scale.py --alignment
```

두 모델 학습, validation 평가, 정렬 검사, 비교표/환자 bootstrap까지 순서대로 실행한다. CPU thread 4, DataLoader worker 0으로 고정해 Windows의 worker 생성·메모리 부담을 줄인다. 기존 로컬 `data/ptb-xl/1.0.3` metadata와 `data/cache` packed raw/QRS 파일을 바로 읽으며 Drive 복사나 재캐싱은 하지 않는다.

실제 CPU 학습 시간은 아직 측정하지 않았다. 이미 수행한 재추론 시간을 학습 시간으로 환산하지 않는다. 첫 epoch 이후 tqdm의 처리 속도/ETA로 판단한다. ETA는 최대 예산 기준이고 early stopping 시 빨리 끝날 수 있다.

출력은 **`checkpoints/approach_a/temporal_scale_local/`**다. 두 파일은:

- `scale_beat-scale-control-jitter_qrs-v1_seed42.pt`
- `scale_beat-scale-multi-jitter_qrs-v1_seed42.pt`

각 `_validation/`, `_alignment/`, `environment.json`, `comparison.csv`, `per_class.csv`, `paired_deltas.csv`를 포함한 **폴더 전체**를 공유한다. 이전 baseline/A/B/LR checkpoint는 덮어쓰지 않는다.

완료한 모델은 동일 환경·설정이면 건너뛴다. 실행 도중 중단된 모델의 optimizer/RNG state는 저장하지 않으므로 그 모델은 처음부터 다시 시작한다. 코드나 환경을 바꿨다면 `--output-dir checkpoints/approach_a/temporal_scale_local_v2`처럼 새 폴더를 지정하고 두 모델 모두 실행한다.

학습 후 결과만 다시 비교하려면:

```powershell
& 'C:/ProgramData/anaconda3/python.exe' approach_a/summarize_temporal_scale.py
```

## 구현 및 확인 범위

`temporal_scale.py`는 모델, `train_temporal_scale.py`는 기존 학습 loop 진입점, `run_temporal_scale.py`는 로컬/Colab 공용 실행 순서, `check_temporal_scale.py`와 `summarize_temporal_scale.py`는 고정 checkpoint 평가/비교다.

학습 준비 당시 동일 용량·초기 filter·난수 보존·원 A control 함수, dilation=1 복원, padding/빈 입력, gradient 연결, state roundtrip과 실행 명령을 검사했다. 실제 validation 8개로 두 초기 모델의 CPU 추론 shape/유한값도 확인했다. Synthetic backward는 optimizer step 없이 수행했다. 이후 사용자가 Colab에서 학습한 두 checkpoint와 결과는 별도 결과 문서에서 검증했다.

Colab 전환 시 temporal-scale 검사 7개를 통과했다. 두 persistent worker로 synthetic 데이터를 2 epoch 읽었을 때 재실행 간 shuffle/jitter가 동일함을 확인했다. Worker 설정 전달·저장·불일치 checkpoint 차단과 notebook 코드 문법도 검사했다. 모델 학습은 실행하지 않았다.
