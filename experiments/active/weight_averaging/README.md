# 같은 JS 학습 경로의 online 대 EMA

최신 후속 완료: [fold-9 확인 및 decay 결과](FOLLOWUP_RESULTS.md). 내부에서는 0.99가 세 seed 모두 AUROC/AP가 가장 높았지만, 고정 0.99의 fold-9 AUROC 차이 구간은 0을 포함했다. JS를 유지하고 EMA 단독 decay 탐색은 정리한다. 이후 [5-superclass 조합 가중 대조](../class_balance/RESULTS.md)도 완료했으며 채택 기준에 미달했다. 아래는 최초 설계와 단계별 결정을 보존한다.

사용자 후속 결정: **EMA 0.99는 부분적 성능·robustness 이득을 근거로 향후 다른 방향과 조합할 후보로 보존한다.** 단독 decay 탐색을 마친 것이 조합 가능성까지 배제한다는 뜻은 아니다. 현재 class-balance 대조에는 EMA를 넣지 않아 학습 기여 변화의 효과를 분리한다.

이전 후속 완료: [EMA 0.99 고정 3-seed 결과](REPRO_RESULTS.md). 모든 seed에서 AUROC·AP·최악 offset 점수가 상승했고 사전 기준을 통과해 고정 설정의 fold-9 확인으로 진행했다.

실행 완료: [결과](RESULTS.md). EMA−online AUROC +0.001531/AP +0.004820의 환자 구간이 모두 0보다 높았다. Seed 42 내부 대조의 후속 확인 기준을 통과했으며, 다음 우선순위는 같은 설정의 추가 seed다. 아래는 실행 전에 고정한 설계다.

2026-12-01 사전 설계. [Ranking 3-seed](../ranking_loss/REPRO_RESULTS.md)는 작은 AP 상승 가능성을 남겼지만 AUROC·robustness 개선 방향이 seed에 따라 달랐다. 기존 JS와 입력을 유지하고 이번에는 **가중치의 시간 평균화**를 검증한다. Ranking·새 loss·학습률 decay·새 encoder를 동시에 추가하지 않는다.

## 가설과 선택

[Morales-Brotons et al., TMLR 2024](https://arxiv.org/abs/2411.18704)는 EMA 자체의 학습 동역학·일반화 효과를 분석한다. 본 실험은 그 결과가 현재 AdamW/beat ECG 모델에도 적용되는지 보는 별도 가설이다. SWA는 균등 평균이며 EMA와 동일하지 않다. 이번에는 기존 일정한 LR을 유지하고 저비용 shadow 모델 하나만 추가할 수 있는 EMA를 선택했다.

EMA decay는 **0.99 하나로 고정**한다. 약 100 update 규모(지수 감쇠의 반감기 약 69 step, 현재 117 batch/epoch)의 짧은 평균으로 기존 조기 종료 예산 안에서 먼저 검증한다. 문헌의 최적 계수나 ECG에 검증된 값이라는 뜻은 아니다. 계수 sweep과 별도 warmup은 하지 않는다.

## 같은 경로에서 비교하는 두 checkpoint

| 출력 | 학습 / 평가 |
| --- | --- |
| `beat-avg-online` | 기존 two-view BCE + JS로 업데이트되는 원 모델 |
| `beat-avg-ema` | 같은 원 모델을 매 optimizer step 직후 EMA한 shadow; 학습 loss에 피드백하지 않음 |

- **Seed 42, 학습 경로 1개**. 같은 초기화·optimizer·shuffle·두 crop·dropout을 공유한다. 두 개의 독립 학습이나 probability ensemble이 아니다. 추론 모델당 용량은 기존과 같은 215,461 parameters다.
- 첫 optimizer update 직후의 state를 그대로 복사한다. 두 번째부터 `avg = 0.99 × avg + 0.01 × online`이다. 초기 random state를 장기간 평균에 포함하지 않는다.
- PyTorch `AveragedModel(avg_fn=..., use_buffers=True)`를 사용한다. 부동소수점 parameter와 BN running mean/variance에 같은 EMA를 적용하고 정수 `num_batches_tracked`는 최신 값을 복사한다. Shadow는 optimizer에 포함되지 않는다. 검증 시 eval mode로 BN 통계를 고정한다.
- [PyTorch 안내](https://docs.pytorch.org/docs/2.15/generated/torch.optim.swa_utils.AveragedModel.html)의 buffer 평균 방식을 사용하며, 이번에는 별도의 BN 재적합을 하지 않는다. 따라서 결과는 **weight와 BN buffer를 함께 평균한 설정**의 효과다. BN 처리 방식 전체에 대한 비교는 아니다. 런타임 PyTorch는 기존 설치 버전을 유지한다.
- Online validation 후 EMA validation만 `torch.random.fork_rng`로 감싸 추가 loader 순회가 online 학습의 CPU/CUDA 난수 흐름을 바꾸지 않도록 한다. Validation은 augmentation이 없다. Train loader/worker에는 추가 순회가 없다.

## 데이터와 학습 예산

- Folds 1–7 학습 / fold 8 검증. 각각 14,955 ECG/12,969명, 2,129 ECG/1,854명. Raw 100 Hz mV + train-only 공통 RMS, 기존 QRS consensus/0.8초 beat cache를 그대로 쓴다. 새로운 cache는 없다.
- AdamW LR 3e-4, weight decay .01, batch 128, two-view JS weight 1, record crop jitter ±4 samples. GPU FP32, CPU threads 4, workers 2.
- 최대 40 epoch, **online validation BCE의 patience 5로 전체 학습 종료**. EMA가 학습 기간을 연장하지 않는다. 두 출력은 이 동일한 epoch 집합 안에서 각자의 최소 original-window validation BCE로 선택한다. EMA의 별도 최적 학습 길이를 탐색하는 실험은 아니다.
- Both-best의 선택 epoch가 다르면 이를 명시한다. 이 비교는 같은 고정 epoch의 weights만 비교하는 실험과는 다르다. AUROC로 checkpoint를 다시 고르지 않는다.
- 각 파일의 `training_seconds`는 **하나의 공유 학습 시간**이다. 두 파일 시간을 합쳐 2회 학습 비용으로 계산하지 않는다. Original/EMA validation 비용도 포함한다. EMA가 online 최적 epoch를 늦출 수 없는 예산의 한계도 보고한다.

## 평가와 이번 실행 범위

주 지표 macro-AUROC, 보조 macro-AP/BCE/클래스별 AUROC·AP, matched-token 0/±20/±40 ms robustness를 비교한다. Fmax는 기존 sample-centric validation-tuned 지표이며 micro-F1과 다르다. 환자 단위 paired bootstrap 500회로 EMA−online 차이의 95% 구간을 산출한다. 이는 이 seed/weights에 조건부다.

후속 확인 후보로 볼 사전 기준은 **AUROC 차이 구간 하한 >0, macro-AP 점 차이 ≥0**, 클래스별 또는 최악 offset AUROC 차이의 구간 전체가 음수가 아닐 것이다. Mean 점수만 상승하면 미확정으로 남긴다. 이번에 실행하는 범위는 내부 fold 8 한 경로와 검증까지이며, 기준을 통과하더라도 후속 seed/fold-9 여부는 결과를 보고 별도로 정리한다. Fold 10은 쓰지 않는다.

이 검증은 반복 사용한 내부 개발 자료다. 임상 robustness, 독립 test, 또는 문헌의 test AUROC 대비 우위를 주장하지 않는다. EMA 계수·BN 정책을 사후 변경해 같은 실험인 것처럼 보고하지 않는다.

## 실행

```powershell
python tools/start_vast.py --study ema
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python ecg/beat/audit_study.py --study ema --checkpoint-dir checkpoints/active/weight_averaging/RUN_ID
```

한 번의 `train.py` 실행이 두 checkpoint를 만든다. 중간에 한 파일만 저장된 경우 새 output 폴더에서 다시 시작하며 다른 조건을 따로 학습해 이어 붙이지 않는다. GPU 실행·다운로드는 기존 SSH/packed cache/해시 검증 절차를 사용한다. 결과·환경·source commit은 `checkpoints/active/weight_averaging/<UTC run>/`에 별도로 보존한다.
