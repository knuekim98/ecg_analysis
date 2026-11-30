# EMA 0.99: 고정 설정의 3-seed 확인

실행 완료: [결과](REPRO_RESULTS.md). Source `528fa3fde40c3a1595191c1eb0e63282a938fd31`, 묶음 `20261130T223142Z`. 아래의 사전 범위·판정 기준은 변경하지 않았다.

2026-12-01 사전 설계. 사용자가 [seed 42 결과](RESULTS.md)를 확인한 뒤 추가 3-seed 평가를 요청했다. 처음 관측한 AUROC +0.001531/AP +0.004820이 학습 seed를 바꾸어도 반복되는지 확인한다.

## 고정한 범위

- Seeds **42, 43, 44**. Seed 42의 `20261130T220335Z` 원본 묶음을 검증해 재사용하고, seed 43/44에서 각각 **online + EMA를 함께 만드는 학습 1회씩**, 총 2회 새로 실행한다.
- EMA decay .99, 첫 step 복사, 이후 매 step 갱신, float BN buffer EMA/정수 counter 최신 복사, BN 재적합 없음. Online BCE patience 5 / 최대 40 epoch로 공유 예산을 정하고 각 arm의 최소 validation BCE checkpoint를 고른다.
- 같은 모델·two-view BCE+JS·LR 3e-4·AdamW·weight decay .01·batch 128·jitter ±4 samples를 유지한다. Seed 42에서 EMA best가 마지막 epoch였지만 이번에는 학습 기간을 변경하지 않는다.
- Folds 1–7 학습 / fold 8 검증, 해당 train-only 공통 RMS, 기존 raw mV/QRS cache. 새 cache는 만들지 않는다. 이번 범위는 **내부 3-seed 평가까지**이며 fold 9/10은 실행하지 않는다.
- 동일 GPU/Python/PyTorch/CUDA, workers 2, CPU threads 4를 확인한다. Seed 42의 source `bcd0deea4af66dccdbb753d51ece5e882c25b9c0`와 현재 학습 관련 12개 파일의 내용이 같은지 검사한다. 학습 구현은 수정하지 않고 seed 전달·실행·집계만 확장한다.
- 복사한 seed 42의 모든 파일 hash와 provenance를 보존하고 원본을 덮어쓰지 않는다. 각 seed 내 online/EMA의 초기값·최종 online state·train/validation 이력이 한 경로를 공유하는지, 서로 다른 seed의 초기 state가 다른지 검사한다.

## 분석과 다음 단계 기준

기존 ranking 3-seed 분석을 공통 코드로 옮겨 같은 정의로 집계한다. 예측 ensemble 대신 **각 seed에서 계산한 지표의 평균**을 보고한다. Macro-AUROC/AP/BCE/최악 offset/Fmax의 평균, 표본 SD(ddof=1), EMA−online paired 차이, 양의 차이를 보인 seed 수, **신규 seed 43/44만의 평균 차이**를 함께 남긴다. 클래스별 손익도 확인한다. Fmax는 sample-centric validation-tuned 지표다.

각 seed의 환자 paired bootstrap 500회에 더해, 세 seed의 평균 AUROC/AP 차이에 대해 공통 환자 재표집 1,000회와 환자+seed 재표집 1,000회를 계산한다. 환자는 모든 조건·seed에 공통으로 뽑고 seed는 online/EMA pair 단위로 복원추출한다. Robustness는 seed별 환자 구간과 seed 평균/SD를 보고하며 원래 위치 대비 하락폭과 이동 후 절대 성능을 구분한다.

다음 고정 설정 확인의 후보로 진행할 기준은 이전 ranking 재현 확인과 같이 정한다.

1. 세 seed 모두 AUROC 차이 >0, 환자+seed AUROC 구간 하한 >0.
2. 평균 AP 차이 ≥0, 2/3 이상 seed에서 AP 차이 ≥0.
3. 평균 최악 offset 차이 ≥0, 2/3 이상 seed에서 해당 차이 ≥0.

기준 충족은 최종 모델 채택이나 독립 test 우위를 뜻하지 않는다. 클래스별 손실, HYP 약점, EMA best의 학습 예산 경계 도달 여부도 함께 판단한다. 기준 미달이면 좋은 seed만 고르거나 계수·epoch를 즉시 바꿔 같은 실험의 성공으로 보고하지 않는다.

Seed가 세 개뿐이고 seed 42의 개선이 이번 선택의 근거였으므로 SD/bootstrap은 탐색적이다. 재표집 횟수를 늘려도 선택 편향·누적 fold-8 개발·새 기관 분포의 불확실성을 없애지 못한다. EMA/online 두 파일에 적힌 `training_seconds`는 **공유 시간 1회**로 세고 신규 43/44 비용과 재사용 42의 원래 비용을 분리한다.

## 실행과 보존

```powershell
python tools/start_vast.py --study ema-repro --reference-dir /workspace/ecg_checkpoints/active/weight_averaging/20261130T220335Z
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python experiments/active/weight_averaging/repro.py --checkpoint-dir checkpoints/active/weight_averaging/NEW_RUN --replay
```

새 UTC 폴더 아래 seed별 checkpoint·예측을 보존하고 root에는 `reproduction.json`, `per_seed.csv`, `model_summary.csv`, `delta_summary.csv`, `bootstrap.csv`, `decision.json`, `seed_comparison.png`를 저장한다. `--replay`는 로컬 CPU 재평가와 seed별 robustness만 수행하며 원격 집계 원본을 덮어쓰지 않는다. 기존 ranking 단일·3-seed 명령도 보존한다.
