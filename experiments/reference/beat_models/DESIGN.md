# 접근 A: QRS 중심 토큰과 global context

## 이번 결정과 범위

3-seed 전처리 재현 확인은 사용자 요청으로 보류한다. 현재 전압 보존 전처리를 공통 입력으로 두고, **QRS-centred fixed-time window → shared beat CNN → record-level aggregation → 필요시 global CNN fusion**을 실험한다.

QRS 검출/토큰 추출, 전체 train/val peak cache 생성기, 데이터 로더, 후보 모델, 학습·평가 runner와 Colab 노트북을 구현했다. 학습은 Colab에서 진행하며 로컬에서는 데이터 캐시·검증·저장 모델 추론만 수행한다. [4단계 결과](stage4_pooling/RESULTS.md): Class-Attention의 원래 위치 점수가 가장 높고, Mean-Jitter의 HYP/정렬 안정성이 더 좋다. 두 모델을 보존하고 A의 추가 튜닝은 멈춘다. 다음 [B 실험](../../archive/lead_geometry/README.md)은 class-attention backbone을 유지하고 유도 입력단만 바꾼다. XResNet 구축이나 고정 숫자 통과선은 사용하지 않는다.

## 1. QRS 검출

| 항목 | 선택 |
| --- | --- |
| 원 신호 | 500 Hz, II·V2·V5 세 유도 |
| 검출기 | WFDB XQRS, 기본 설정, 버전 기록 |
| 검출 전처리 | 검출 유도별 z-score, 검출기에만 적용 |
| 공통 후보 | 50 ms 이내 cluster에서 최소 2개 유도가 지지한 위치의 중앙값 |
| fallback | 완전한 consensus window가 3개 미만이고 Lead II에 3개 이상이면 II 후보 사용 |
| 후보가 매우 적거나 없음 | 레코드를 버리지 않고 상태 기록, 가능한 window만 사용; fusion 모델은 global 경로 유지 |
| 모델 신호 | 기존 100 Hz 원 전압 캐시 / train-only 공통 RMS |

II·V2·V5는 초기 검출용 고정 선택이다. 이 선택은 진단 특징의 learned lead attention을 추가하는 접근 B와 다르다. 심박 간격을 규칙적으로 만들거나, 특정 클래스라는 이유로 peak를 제거하지 않는다. XQRS 자체의 refractory rule은 유지한다.

검출기는 QRS fiducial을 제안한다. 모든 유도에서 양의 R-wave 최대점과 정확히 같다는 가정은 하지 않는다. 진단 입력에는 검출기의 bandpass 결과나 유도별 z-score를 전달하지 않는다.

**재점검 결과:** 이전 100/500 Hz pilot에는 검출 scaling 차이라는 혼입이 있었다. 같은 z-score 전처리로 맞춘 뒤에도 100/500 Hz 위치 일치도 중앙값은 train 0.710, validation 0.667이었다. 따라서 100 Hz 직접 검출을 기본으로 삼기에는 불확실성이 있다. 500 Hz 다중 유도 검출을 우선 사용하되, 더 높은 정확도가 입증됐다는 뜻은 아니다.

Train 128 / validation 64건에서 모두 consensus 경로로 3개 이상의 완전한 window를 확보했다. 모델 학습이나 fold 10 사용은 없다. 전문가 peak 정답을 사용하지 않았으므로 이는 정확도가 아닌 coverage/consistency 점검이다. [결과·그림](../../../outputs/reference/data_audit/qrs_pilot/REPORT.md).

## 2. Window와 token 정의

주 실험은 **[QRS−0.30 s, QRS+0.50 s)**, 100 Hz에서 **12×80**의 고정 시간 window다. 500 Hz 위치를 100 Hz에 반올림해서 매핑하고, 12개 유도 모두 같은 경계를 사용한다.

- Record-wise 또는 beat-wise 재정규화를 하지 않는다. 전압은 기존 train RMS 하나로만 나눈다.
- 시간축 resampling/warping을 하지 않아 원래 파형의 시간 길이를 보존한다.
- 이는 고정 시간의 QRS 주변 맥락이며, 모든 심박에서 P–QRS–T 전체가 들어간다는 보장은 없다. 심박이 빠르면 인접 박동이 포함되거나 window가 겹칠 수 있다. 이를 이유로 해당 심박을 삭제하지 않는다.
- 처음·끝의 불완전 window는 주 실험에서 제외한다. 남은 토큰 개수는 가변이다. Pilot에서는 기존 0.70초 경계의 2,218개 대비 0.80초 경계에서 2,192개 window를 확보했다.
- RR은 경계 window를 제거하기 **전** 전체 선택 QRS에서 계산한다. 처음/마지막에 없는 RR은 값 0과 별도의 present flag로 표시한다.
- 입력은 `beats[N,12,80]`, `timing[N,5]`다. Timing은 이전 RR(초), 다음 RR(초), 기록 내 시간/10, 이전 RR 존재 여부, 다음 RR 존재 여부다.
- Mini-batch에서만 토큰 축을 padding한다: `[B,Nmax,12,80]`, `beat_mask[B,Nmax]`. 신호 안에 가짜 박동을 삽입하지 않는다. Encoder는 valid beat에만 적용하고 pooling/attention에서도 padding을 제외한다.
- N=0인 레코드도 평가에 포함한다. Beat-only는 learned missing representation, fusion은 local vector 0과 missing flag를 사용하도록 후속 모델에서 구현한다. Transformer에는 all-masked row를 직접 전달하지 않는다.

**왜 RR→고정 길이 resampling을 기본으로 쓰지 않는가?** 참고 논문은 consecutive-RR resampling을 다루지만, 이번에는 전처리 실험에서 중요하게 드러난 전압과 실제 시간 길이를 유지하는 효과부터 분리한다. RR-adaptive 경계를 같은 길이로 resample하는 방식은 별도 후속 ablation으로 남긴다. 0.8초가 생리학적으로 최적이라는 주장은 하지 않는다.

## 3. 후보 모델

모든 모델은 ECG 레코드 하나당 5개 logit을 출력하고 BCEWithLogitsLoss를 사용한다. **각 beat에 레코드 질환 라벨을 붙여 독립적인 정답처럼 학습하지 않는다.** 전체 bag/record의 출력에만 loss를 준다.

공통 beat CNN의 초기 설계는 Conv1d `12→32(k7,s1)→64(k5,s2)→64(k5,s2)`, BatchNorm+GELU, feature map `64×20`을 flatten한 뒤 Linear→128이다. 마지막 시간축을 평균 하나로만 축약하지 않고, 고정 window 내 형태 정보를 projection까지 유지한다. Valid beat만 CNN에 넣어 padding이 BatchNorm 통계에 섞이지 않게 한다.

| ID | 모델 | 묻는 질문 |
| --- | --- | --- |
| G | 기존 global ECGCNN, 입력 `[B,12,1000]` | 비교 기준 |
| B-Mean | Shared beat CNN → masked mean → Linear(128,5) | 박동 주변 형태만으로 얻는 정보는 무엇인가? |
| B-TF | 같은 beat CNN → timing embedding + Transformer → masked mean → Linear | 박동 간 맥락과 RR이 도움이 되는가? |
| F-Mean | Global CNN feature 128 + B-Mean feature 128 + missing flag → MLP | 단순 local/global 결합이 도움이 되는가? |
| F-TF | Global CNN feature 128 + B-TF feature 128 + missing flag → MLP | 두 시간 규모와 박동 맥락의 결합이 도움이 되는가? |

Transformer의 첫 설정은 `d_model=128`, 2 layers, 4 heads, FFN 256, dropout 0.2다. Timing 5차원을 작은 MLP로 128차원에 투영해 beat embedding에 더한다. 개수 제한을 둔 learned position table 대신 실제 timestamp를 쓴다. Fusion은 처음에는 concatenation과 작은 MLP(257→128→5)로 둔다. Cross-attention이나 복잡한 gate는 단순 결합의 효과를 확인한 뒤 검토한다.

```mermaid
flowchart LR
    X[100 Hz ECG / common train RMS] --> G[Global CNN: 128]
    H[500 Hz II/V2/V5] --> Q[XQRS + consensus]
    Q --> W[QRS-centred 12 x 80 windows]
    X --> W
    W --> C[Shared beat CNN: N x 128]
    C --> L[Masked mean or beat Transformer]
    Q --> R[RR and timestamp]
    R --> L
    G --> F[Concatenation + MLP]
    L --> F
    F --> Y[5 diagnostic logits]
```

## 4. 비교 순서와 대조군

1. **B-Mean, F-Mean부터 학습**하고 G와 비교한다. 각기 독립적인 새 모델이며, 같은 레코드 단위 split을 쓴다.
2. **F-Mean의 uniform-window 대조군**을 반드시 함께 비교한다. 각 ECG에서 실제 beat와 같은 개수 N개의 0.8초 window를 균등 배치하고, 같은 beat CNN/fusion head를 사용한다. 이 비교에는 RR/timestamp embedding을 쓰지 않는다. 추가 파라미터/branch 자체의 효과와 QRS alignment 효과를 구분하기 위한 대조군이다.
3. **B-TF와 F-TF**로 확장해 B-Mean/F-Mean 대비 박동 간 attention의 효과를 본다.
4. F-TF가 유망하면 explicit RR 제거(시간 위치는 유지), global branch 제거, 검출 위치 ±20/±40 ms 교란으로 각각 RR 정보·fusion·정렬 오차 민감도를 점검한다. RR을 빼도 timestamp에서 박동 간격을 추론할 수 있으므로 이를 모든 리듬 정보 제거라고 해석하지 않는다.

첫 학습은 seed 42, AdamW lr=3e-4, weight_decay=0.01, batch 128, 최대 20 epochs, patience 5, validation BCE 기준 early stopping을 사용한다. 후보는 처음부터 학습하며, 이번에는 MixUp을 사용하지 않는다. 서로 다른 ECG를 섞으면 원 QRS/window 대응이 바뀌므로 별도 설계가 필요하다. 기본 CNN도 augmentation이 없으므로 첫 비교 조건을 맞출 수 있다.

주 지표는 fold 9 macro-AUROC, 보조는 macro-AP/Fmax, HYP 및 STTC 비동반 HYP ranking이다. 모든 레코드를 포함한 지표와 검출 상태별 지표를 같이 보고하며, 파라미터 수·학습 시간·토큰 수를 기록한다. 유망 모델의 3-seed 확인은 이후 다시 진행한다.

## 5. 코드 상태와 실행

- `tokenization.py`: 검출·consensus·fallback·window·timing·uniform control 구현.
- `audit.py`: 같은 192건에서 검출 조건을 맞춘 비교와 window 예시를 생성.
- `test_tokenization.py`: consensus, 불규칙 RR 유지, 경계 제거 후 RR, 전압, 빈 입력 검사.
- `cache.py` / `prepare_cache.py` / `check_cache.py`: 전체 train/val QRS 인덱스, 재시작 및 레코드 검증, 전체 window 점검.
- `preprocessing.py`: record 단위 split, train RMS, variable-token batching.
- `models.py`: G, B-Mean/B-TF, F-Mean/F-TF, F-Mean uniform 대조군.
- `train.py` / `evaluate.py`: validation BCE 기준 선택, 저장된 scale/cache로 재평가.
- `colab_train.ipynb`: 우선 네 모델(G/B-Mean/F-Mean/F-Uniform)을 같은 runner로 비교. [실행 안내](README.md).

```powershell
.venv\Scripts\python.exe tests/test_beat_tokenization.py
.venv\Scripts\python.exe experiments/reference/data_audit/audit_qrs.py
```

Cache에는 원 ECG를 중복 저장하지 않고 ECG ID, 500 Hz 위치, source, support, detector/version/config, record-order hash를 저장한다. Colab은 기존 raw mV `.npy`와 작은 peak cache만 받아 window를 만든다. 전체 500 Hz WFDB 파일을 Drive에서 반복 읽지 않는다. 검출 정확도는 아직 expert peak annotation으로 검증하지 않았으므로 전체 레코드 평가와 검출 상태별 평가를 유지한다.

## 참고와 해석

- [WFDB XQRS](https://wfdb.readthedocs.io/en/latest/processing.html#qrs-detectors): signal-level learning, filtering과 QRS 후보 검출. Detection 전처리와 classification 전처리를 구분한다.
- [Beat-Synchronous Tokenization (2026)](https://arxiv.org/html/2608.30367v1): 고정 patch와 beat tokenizer를 비교하며 RR·masking과 tokenizer 설계의 중요성을 다룬다. 외부 사전학습 조건이 있으므로 이번 지도학습 실험을 해당 성능의 재현으로 부르지 않는다.
- [Attention-based MIL (2018)](https://proceedings.mlr.press/v80/ilse18a.html): instance 집합에서 record/bag label을 학습하는 관점. 이번의 masked mean은 가장 단순한 bag-level 기준이며, learned attention pooling은 후속 선택지다.
