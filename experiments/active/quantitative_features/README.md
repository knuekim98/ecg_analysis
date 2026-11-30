# 정량 특징의 추가 정보: 내부 대조와 fold-9 확인

실행 완료: [RESULTS.md](RESULTS.md). 내부 대조에서 다음 단계 기준을 통과했지만 fold-9 확인에서는 AUROC/AP 구간에 0이 포함돼 기존 JS를 유지했다. 아래는 결과를 보기 전에 정한 각 단계의 설계다.

2026-12-01 사전 설계. [고정 JS 오류 분석](../../reference/quality_morphology/RESULTS.md)에서 residual과 오류의 연관은 있었으나 추가 보정 후 불확실했고, residual이 큰 beat를 제거하면 성능이 낮아졌다. 모든 beat를 보존하고 5개 정량 특징의 **추가 예측 가치**만 확인한다. 해당 연관이 성능 개선을 보장한다는 가정은 하지 않는다.

## 고정한 비교

| 조건 | 기존 분류 경로 | 보조 입력 | 출력 |
| --- | --- | --- | --- |
| `beat-quant-zero` | two-view JS + class attention | 10차원 영벡터 | 기존 logits + MLP logits |
| `beat-quant-real` | 동일 | 5개 특징 + 5개 결측 flag | 동일 |

두 모델은 215,722 parameters, 초기 state, 데이터 순서 및 두 crop jitter 난수 흐름이 같다. 보조 MLP는 `10→16→GELU→5`, 마지막 linear의 weight/bias를 0으로 초기화해 초기 출력은 원래 JS와 같다. Dropout/새 BN은 추가하지 않는다. 영벡터 대조도 같은 head를 계산·학습하므로 상수 class bias 보정은 가능하다. 명목상 parameter 수와 구조는 같지만, 데이터에 따라 활용 가능한 함수가 같다는 뜻은 아니다.

특징은 순서대로 **median RR, RR CV, beat residual, 흉부 QRS peak-to-peak 전압, 저주파 power 비율**이다. [측정 정의](../../reference/quality_morphology/features.py)를 재사용한다. 원래 100 Hz raw mV와 QRS500 peak에서 추출하며 원본/cache를 바꾸지 않는다. Age/sex/device/진단문/자동 QRS·PR 간격/하위 진단 label은 입력에서 제외한다.

## 데이터와 학습

- **처음부터 folds 1–7 학습, fold 8 내부 검증**. Fold 9·10 ECG는 특징 추출/학습/평가에 포함하지 않는다. QRS cache manifest의 무결성 확인을 위해 기존 전체 metadata와 peak index는 읽는다.
- 학습 14,955 ECG/12,969명, 내부 검증 2,129 ECG/1,854명. 사전 로컬 데이터 점검에서 train RMS=0.23306422 mV와 두 집단의 환자 분리를 확인했다. 이 점검은 특징 추출·loader 확인이며 모델 학습이 아니다.
- 현재 fold 8을 학습한 checkpoint를 초기화에 사용하지 않는다. Seed 42, 별도 프로세스에서 두 조건을 동일하게 초기화한다.
- Raw mV 공통 RMS, 특징 median/IQR 및 결측 대체값은 **folds 1–7만**으로 적합한다. 특징은 `(x−median)/IQR`을 ±5로 clip하고 결측은 train median으로 대체한다. IQR이 0이면 1을 사용한다. 추론은 checkpoint의 scaling을 사용한다.
- 배치 128, AdamW LR 3e-4/weight decay .01, 최대 40 epoch, patience 5. 원래 crop의 **fold-8 BCE 최소 epoch**를 선택한다. 두 crop의 BCE 평균 + Bernoulli JS(weight 1), 두 번의 BN update를 유지한다.
- 정량 특징은 기록 단위이며 두 jitter view 및 평가 offset에서 고정한다. 이는 CNN crop 변화에 대한 스트레스이고 feature 측정/peak 검출 자체의 오류에 대한 robustness는 아니다.
- 학습 및 validation batch 진행률은 tqdm으로 표시한다. GPU 기본 FP32, CPU threads 4, workers 2. 3-seed는 보류한다.

## 평가와 결정

Fold 8 전체 macro-AUROC가 주 지표, macro-AP·클래스별 AUROC/AP·고정 BCE·계산 비용이 보조다. Fmax는 기존 exporter의 sample-centric validation-tuned 값으로만 보존하고 주 결정 기준으로 사용하지 않는다. 원래 crop과 같은 token 집합의 0/±20/±40 ms stress를 구별한다. 환자 paired bootstrap 500회로 AUROC/AP 차이와 최악 offset 차이를 계산한다.

**Fold-9 확인으로 넘어갈 근거**는 real−zero macro-AUROC의 95% 환자 구간이 0보다 높고 macro-AP 점 추정도 낮아지지 않는 경우로 정한다. 클래스별/robustness 손실이 있으면 함께 보고하고 승격을 재검토한다. 구간에 0이 포함되면 이번 대비의 이득은 미확정으로 남기며 같은 fold에서 특징 조합이나 width를 반복 탐색하지 않는다. Fold 8은 과거 연구에서 사용된 train 자료이므로 완전히 새로운 독립 test는 아니며, 이번에 새로 학습하는 두 모델의 내부 검증이다. 이 점수를 기존 fold-9 0.93209와 직접 비교하지 않는다.

## 실행

```powershell
# 기존 Vast SSH / packed cache를 재사용한다. 새 UTC 결과 폴더에 저장한다.
python tools/start_vast.py --study quant
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
```

서버에서 직접 재현:

```bash
python experiments/active/quantitative_features/run.py --data-dir /workspace/ecg_data/20261130T154857Z/ptb-xl/1.0.3 --cache-dir /workspace/ecg_data/20261130T154857Z/cache --output-dir /workspace/ecg_checkpoints/active/quantitative_features/NEW_RUN --num-workers 2
```

작은 정량 CSV/cache manifest는 해당 `cache-dir` 아래에 새로 생성한다. 기존 수천 개 raw 파일을 복사하거나 새 waveform cache를 만들지 않는다. 다운로드 후 `python ecg/beat/audit_study.py --study quant --checkpoint-dir checkpoints/active/quantitative_features/RUN_ID`로 CPU replay와 paired robustness를 확인한다. 결과는 `RESULTS.md`에 기록한다.

## 내부 결과에 따른 fold-9 확인 (2026-12-01)

내부 대조는 real−zero AUROC +0.000409 [0.000047,0.000776], AP 점 추정 +0.000375로 위 진입 기준을 충족했다. 클래스별 AUROC 점 추정은 모두 양수이고 최악 offset 차이는 +0.000207 [−0.000184,0.000619]로 확정적 손실이 없었다. 두 모델 모두 best epoch 18/stop 23이었다. [실행 기록](RESULTS.md)을 남기고 **동일 특징·head·학습 recipe 그대로** folds 1–8에서 두 조건을 새로 학습해 fold 9에서 확인한다.

```powershell
python tools/start_vast.py --study quant --validation-fold 9
```

확인 단계는 train RMS와 feature median/IQR만 folds 1–8에서 다시 적합한다. 초기화에 내부 checkpoint를 쓰지 않으며, 최대 40 epoch/patience 5/최저 validation BCE 선택을 유지한다. 내부 0.9434와 fold-9 점수를 직접 비교하지 않는다. Fold 9도 누적 탐색에 사용된 개발 자료이므로 독립 test라고 부르지 않는다. 실제 특징의 우위는 같은 단계의 영벡터 대조 대비 AUROC 구간과 AP·클래스별·robustness 결과로 판단한다. Fold 10 및 seed 추가는 진행하지 않는다.
