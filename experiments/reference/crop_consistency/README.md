# 기록 단위 crop consistency 대조

후속: [업로드 결과 분석](RESULTS.md)을 완료했다. 원래 위치 성능은 비슷하고 JS가 이동 강건성을 추가 개선했다. 다음 실행은 [readout 대조/Colab](../../archive/coarse_readout/README.md)이며 아래는 완료된 consistency 실험의 재현 안내다.

[Temporal-scale 분석에서 결정한 실험](../../archive/temporal_scale/RESULTS.md)을 구현했다. 아래 노트북에서 두 arm을 같은 Colab GPU 환경에서 새로 학습한다.

**[Colab에서 열기](https://colab.research.google.com/github/knuekim98/ecg_analysis/blob/main/experiments/reference/crop_consistency/colab.ipynb)** · [노트북 파일](colab.ipynb)

## 실행

1. GPU 런타임을 선택하고 모든 셀을 실행한다. 첫 셀에서 Drive 연결을 허용한다. 코드는 `/content/ecg_analysis`에 clone/pull한다.
2. `MyDrive/ecg_data`의 metadata, `MyDrive/ecg_data/cache`의 raw `.npy`/`.json` 및 QRS JSON을 그대로 사용한다. Packed cache만 runtime 디스크로 복사하며 추가 캐싱은 필요 없다.
3. Control 학습/평가 → JS 학습/평가 → 비교표/환자 bootstrap 순서로 자동 진행한다. 각 모델은 원래 crop validation 및 동일-token 0/±20/±40 ms 평가를 수행한다.

학습 중 셀에 epoch별 tqdm/ETA와 train total·BCE·JS, validation BCE, best epoch를 표시한다. Val loss는 consistency 항이 없는 원래 crop BCE다. 업로드된 T4 학습 시간은 각 약 6분 30초이며 최종 보고서/이동 평가/bootstrap 시간은 별도다.

## 고정 비교 조건

| 항목 | Control | JS |
| --- | --- | --- |
| 모델 이름 | `beat-two-view-control` | `beat-two-view-js` |
| 구조 / parameter | 기존 class-attention / 215,461 | 동일 |
| 입력 | ECG마다 두 독립 view, view별 기록 공통 offset −4…+4 samples | 동일 |
| Loss | 두 view BCE 평균 | BCE 평균 + Bernoulli JS 평균 (λ=1) |
| Forward / BN | view 1 다음 view 2, step당 BN 두 번 | 동일 |
| 평가 | 원래 위치 한 view | 동일 |

- Batch는 서로 다른 ECG **128개**, 각각 두 view다. Optimizer step은 한 번이며 두 view loss의 평균을 사용한다. 각 view의 offset은 모든 박동·12 lead에 공통으로 적용하고 edge는 기존처럼 clip한다. Timing/label/token count는 유지한다. 독립 beat jitter를 추가로 겹치지 않는다.
- JS는 5개의 **독립 Bernoulli 출력**에 대해 계산하며 두 view 모두 gradient를 받는다. 두 arm 모두 JS를 계산·기록하지만 control의 loss 가중치는 0이다.
- Seed 42, AdamW LR 3e-4 고정/weight decay .01, batch 128, 최대 40 epoch/patience 5, worker 2, CPU thread 4. AMP 등 정밀도 설정은 추가 변경하지 않는다.
- 공식 folds 1–8/9만 사용하며 최소 원래 위치 validation BCE로 선택한다. Fold 10/하위 진단/3-seed는 이번 실험에 포함하지 않는다.
- 두 새 arm 사이에서 consistency 효과를 비교한 뒤 기존 one-view class-attention 수준도 유지하는지 판단한다. Clean AUROC/AP가 떨어진 모델을 shift 하락폭만으로 채택하지 않는다.

## 저장 및 공유

Drive의 **`MyDrive/ecg_checkpoints/reference/crop_consistency/`**에 저장한다.

- `consistency_beat-two-view-control_qrs-v1_seed42.pt`
- `consistency_beat-two-view-js_qrs-v1_seed42.pt`
- 각 `_validation/`: 예측 CSV, 지표, epoch별 total/BCE/JS/val loss와 선택 설정.
- 각 `_alignment/`: 이동별 예측·지표·그림.
- `environment.json`, `comparison.csv`, `per_class.csv`, `paired_deltas.csv`, `alignment.csv`.

폴더 전체를 로컬 **`checkpoints/reference/crop_consistency/`**에 공유한다. 기존 baseline/A/B/temporal-scale 파일과 이름·경로가 다르다.

완료한 arm은 같은 코드/환경/설정이면 건너뛴다. 중단한 epoch의 optimizer/RNG 상태를 이어 학습하는 기능은 없으므로 미완료 arm은 처음부터 시작한다. 코드·GPU·PyTorch·worker 설정을 바꾸었으면 새 `OUTPUT_DIR`에서 두 arm 모두 실행한다.

## 구현 및 검증

`consistency.py`는 기존 모델과 Bernoulli JS를 연결한다. `preprocessing.py`와 `train.py`의 paired 경로는 이번 family에만 켜진다. `run_consistency.py`가 두 학습/평가를 실행하고 `summarize_consistency.py`가 초기 가중치·설정·loss 구성·평가 기록을 확인한다. 독립 평가 진입점은 `check.py`다.

합성 데이터로 기존 모델과 같은 초기화/추론, 양쪽 gradient, JS의 대칭성·극단값, 공통 이동/edge clipping/빈 기록, 2-worker·2-epoch 재현성, checkpoint 선택, 실행 명령과 notebook을 검증했다. 실제 캐시에서도 train 17,084 / validation 2,146 기록 분리 및 4개 샘플의 paired 입력과 단일-view 추론을 확인했다. 에이전트는 optimizer step이나 실제 모델 학습을 실행하지 않았다. 후속 사용자 GPU 학습 결과와 전체 fold-9 재추론 검증은 [분석 보고서](RESULTS.md)에 기록했다.
