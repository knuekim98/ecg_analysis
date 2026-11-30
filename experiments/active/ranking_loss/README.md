# BCE + pairwise logistic ranking: 사전 대조 설계

후속 연구 완료: [계수 0.1 고정 3-seed 결과](REPRO_RESULTS.md). 평균 AUROC +0.000234/AP +0.000664이나 구간에 0을 포함했고 기존 JS를 유지한다. [후속 사전 설계](REPRO_PROTOCOL.md)와 아래 단일 seed의 사전 기준·결과는 보존한다.

실행 완료: [결과](RESULTS.md). 내부 AUROC 차이 +0.000175의 95% 구간에 0이 포함돼 아래 진행 기준을 통과하지 못했다. Fold-9 확인은 실행하지 않았고 기존 JS를 유지했다. 아래는 결과를 보기 전에 고정한 설계다.

2026-12-01. [정량 특징 대조](../quantitative_features/RESULTS.md)의 fold-9 이득이 불확실해 기존 two-view JS를 유지한다. 입력·모델은 고정하고 학습 목적의 추가 효과를 점검한다.

## 고정한 두 조건

| 조건 | 학습 loss | 모델 / 입력 |
| --- | --- | --- |
| `beat-rank-control` | mean two-view BCE + JS + 0 × rank | 기존 class-attention, 215,461 parameters |
| `beat-rank-logistic` | mean two-view BCE + JS + 0.1 × rank | 동일 |

두 모델 모두 같은 seed 42의 초기 state, batch 순서, 두 crop jitter와 2회 BN update를 사용한다. 영벡터/정량 head는 추가하지 않는다. Control도 ranking 항을 계산해 계산 경로를 맞춘다. 가중치 0.1은 결과를 보기 전 고정한 완만한 보조 강도다. Scalar loss 비율이 gradient 기여 비율을 보장하지는 않으며 가중치 grid는 탐색하지 않는다.

각 클래스 c에서 batch 내 양성 i / 음성 j의 모든 기록 쌍에 `softplus(z[j,c] − z[i,c])`를 적용한다. 클래스 내 pair 평균 → 고정 5-class 평균 → 두 view 평균 순이다. 양성 또는 음성이 없는 클래스는 그 batch에서 0을 기여하고 class 분모는 5로 유지한다. Record의 여러 label을 서로 경쟁시키지 않는다. Pair 표집·hard-negative mining·환자 재가중은 없다. Batch는 ECG 단위이며 같은 환자의 서로 다른 ECG가 함께 포함될 수 있다. Epoch ranking 값은 batch loss의 record 수 가중 평균이며 전체 dataset의 모든 pair loss가 아니다.

AUROC 최적화의 관련 문헌은 [Yuan et al., ICCV 2021](https://arxiv.org/abs/2012.03173)이다. 해당 논문의 margin/min-max 알고리즘을 재현하는 실험이 아니라, 기존 BCE에 단순 batch-local logistic surrogate를 더하는 별도 대조다. 순위 개선, AP 및 확률 보정 개선을 보장하지 않는다.

## 분할·학습·평가

- 내부: **folds 1–7 학습 / fold 8 검증**, 처음부터 새 모델 2개 학습. 원 raw mV/QRS cache를 재사용하고 RMS는 folds 1–7만으로 적합한다. Fold 9/10 waveform은 학습·평가에 쓰지 않는다. 전체 metadata/peak manifest는 무결성 확인에 사용한다.
- Batch 128, AdamW LR 3e-4 / weight decay .01, 최대 40 epoch, patience 5, ±4 samples(100 Hz) two-view jitter. JS weight 1. GPU FP32 / CPU threads 4 / workers 2. 새 cache가 필요 없다.
- **원래 crop의 validation BCE가 최소인 epoch를 선택**한다. AUROC나 ranking loss로 사후 checkpoint를 바꾸지 않는다. Train BCE/JS/rank/total과 validation BCE를 분리 저장하고 tqdm에 표시한다.
- 주 지표 macro-AUROC, 보조 macro-AP, BCE, 클래스별 AUROC/AP, 학습 시간. 동일 token의 0/±20/±40 ms offset 검사를 함께 한다. Fmax는 기존 sample-centric validation-tuned 수치이며 micro-F1과 다르다.
- 환자 paired bootstrap 500회로 candidate−control 차이의 95% 구간을 계산한다. 이는 고정 weight의 표본 불확실성이며 seed 변동이나 누적 선택 편향을 포함하지 않는다.

## 진행·중단 기준

내부 fold-8 **AUROC 차이 구간의 하한 >0, macro-AP 점 추정 비감소**를 충족할 때만 fold-9 확인으로 진행한다. 클래스별 AUROC 또는 최악 offset AUROC 차이의 구간 전체가 음수이면 진행하지 않는다. BCE 손실과 비용도 보고하되, selection 기준은 바꾸지 않는다. 기준 미달이면 이번 계수/목적 조합은 여기서 종료하고 fold 9를 확인하지 않는다.

진행할 경우 설정은 그대로 유지하고 folds 1–8에서 처음부터 두 모델을 새로 학습한다. RMS만 해당 train subset으로 다시 적합하고 fold 9에서 비교한다. 내부 checkpoint로 fine-tune하지 않는다. 두 단계 점수를 직접 비교하지 않는다. Fold 8은 과거 train 자료, fold 9는 반복 개발 자료이므로 둘 다 새로운 독립 test라고 부르지 않는다. **Fold 10과 3-seed는 보류**한다.

## 실행 및 재현

```powershell
python tools/start_vast.py --study rank
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
# 내부 기준을 통과한 경우만 실행
python tools/start_vast.py --study rank --validation-fold 9
```

기존 Vast SSH와 packed cache를 재사용한다. 실행마다 `checkpoints/active/ranking_loss/<UTC run>/`에 source commit·환경·weight·예측·비교표를 따로 보존한다. 다운로드 시 SHA-256 검증 후 다음 명령으로 로컬 replay/robustness를 점검한다.

```powershell
python ecg/beat/audit_study.py --study rank --checkpoint-dir checkpoints/active/ranking_loss/RUN_ID
```
