# EMA: fold-9 확인과 decay 민감도

실행 완료: [결과와 다음 주제](FOLLOWUP_RESULTS.md). 아래는 실행 전에 고정한 설계다.

2026-12-01 사전 설계. 사용자가 [고정 3-seed 결과](REPRO_RESULTS.md)를 확인한 뒤 fold-9 검증과 decay 수준 분석을 요청했다. 두 목적을 분리하며, 이 비교를 마치면 EMA 미세 탐색을 정리하고 다른 연구 주제로 이동한다.

## 실행 범위

1. **확인:** folds 1–8 학습 / fold 9 검증, seed 42. 한 경로의 online 대 기존 EMA **0.99**만 비교한다. 같은 215,461-parameter beat class-attention, raw mV/train-only RMS, QRS/0.8초 cache, AdamW LR 3e-4/weight decay .01/batch 128, two-view BCE+JS 1, jitter ±4 samples를 유지한다.
2. **Decay 민감도:** folds 1–7 학습 / fold 8 검증, seeds **42·43·44**. 각 seed의 한 최적화 경로에서 online과 **0.9·0.99·0.999** EMA를 함께 만든다. 과거 seed 42 결과를 새 decay로 변환할 수 없으므로 세 경로 모두 새로 학습한다. 별도 단일-decay 재학습끼리 비교하지 않는다.
3. 합계 **새 최적화 경로 4개 / checkpoint 14개**. 이전 결과를 덮어쓰지 않고 `confirmation/`, `decay/seed42|43|44/`로 보존한다. 기존 Vast GPU/환경/packed cache를 재사용한다. Fold 10은 사용하지 않는다.

## 고정한 평균화·선택 규칙

- 첫 optimizer step은 복사, 이후 매 step `avg = decay × avg + (1−decay) × online` 갱신. Float BN buffer도 평균, 정수 counter는 최신 값, BN 재적합 없음. 각 EMA는 optimizer/loss에 피드백하지 않는다.
- 각 shadow 검증은 별도의 RNG fork 안에서 수행해 online의 dropout·shuffle 흐름을 보존한다. 추가 shadow를 넣어도 online 및 0.99 결과가 바뀌지 않는지 단위 검증한다.
- Online validation BCE patience 5 / 최대 40 epoch가 공유 종료 기준이다. 각 출력은 이 범위에서 자신의 최소 validation BCE를 선택한다. AUROC로 checkpoint를 다시 고르거나 느린 decay를 위해 epoch를 연장하지 않는다.
- Decay 0.9/0.99/0.999의 평균 시간 규모 `1/(1−d)`는 10/100/1,000 update, 반감기 `log(.5)/log(d)`는 약 6.58/68.97/692.80 update다. 이는 동일 가중치의 유한 window나 유효 독립 표본 수가 아니다. Epoch당 update 수와 best epoch에서 첫 step이 남긴 비중 `d^(updates−1)`도 보고한다.
- 모든 출력의 `training_seconds`는 한 경로의 공유 시간이다. 한 번씩만 합산하고, 추가 shadow update/validation 비용이 포함됨을 명시한다.

## 평가와 판정

주 지표 macro-AUROC, 보조 macro-AP/BCE/5-class 지표, matched-token 0/±20/±40 ms AUROC. Fmax는 sample-centric validation-tuned 지표다. Original과 matched-zero crop을 구분하며 이동 후 절대 성능과 원래 위치 대비 하락폭을 분리한다.

Fold-9 확인은 환자 paired bootstrap 500회로 EMA−online을 평가한다. 기존 단일 대조와 같이 **AUROC 95% 구간 하한 >0, AP 점 차이 ≥0, 클래스별 및 최악 offset AUROC 구간 전체가 음수가 아닐 것**을 개선 지지 기준으로 고정한다. Fold 9 역시 과거 개발에 사용한 검증 fold이며 독립 test로 부르지 않는다. 이 기준은 임상 비열등성 한계가 아니다.

Decay 비교는 각 seed의 지표 평균/표본 SD(ddof=1), **0.9−0.99 및 0.999−0.99**의 paired 차이, 개선 seed 수, 환자+seed bootstrap 1,000회 구간을 보고한다. 환자-only 구간도 함께 보존한다. Seed별 macro/class 구간 및 robustness는 환자 bootstrap 500회다. Robustness의 별도 구간은 0.99−online과 두 decay−0.99에 계산한다. 평균은 예측 ensemble 점수가 아니다.

Decay 비교의 구간은 다중 비교 보정 없는 탐색적 민감도 분석이며, 새로운 최적 decay의 확정 검정으로 쓰지 않는다. **Fold 9에서 decay를 탐색·선택하지 않는다.** 다른 값이 fold 8에서 높더라도 이번에 추가 fold-9 후보를 학습하지 않고 결과를 보존한다. Slow EMA의 last-epoch 선택이나 큰 첫 update 잔여 비중은 이 예산의 제약으로 해석하며 방법 전체의 실패로 일반화하지 않는다. 세 seed·누적 fold-8 개발에 따른 선택 불확실성도 유지한다.

## 실행과 검증

```powershell
python tools/start_vast.py --study ema-followup
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python experiments/active/weight_averaging/followup.py --output-dir checkpoints/active/weight_averaging/RUN_ID --replay
```

원격에서 확인 대조 → 내부 decay 3-seed → 집계를 순서대로 실행한다. 로컬 `--replay`는 모든 checkpoint와 export의 CPU 재현만 확인하고 원격 통계를 덮어쓰지 않는다. `--analyze-only`는 저장된 결과의 집계 재생성이다. 전체 파일 hash, source commit, 초기/최종 online state, 공유 이력, train RMS, ECG ID/label/token을 검증한다. 과거 고정 source 재현 명령은 당시 commit에서 실행해야 하며, 새 fold/decay 확장으로 이전 source hash 검사를 우회하지 않는다.
