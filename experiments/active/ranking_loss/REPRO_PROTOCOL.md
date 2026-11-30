# Ranking 0.1의 3-seed 재현 확인

실행 완료: [3-seed 결과](REPRO_RESULTS.md). 아래는 실행 전에 고정한 설계이며 결과를 보고 진행 기준을 변경하지 않았다.

2026-12-01 사전 설계. 사용자는 직전 양의 점 차이에 대해 계수 탐색이나 3-seed 확인을 포함한 후속 연구를 허용했다. [Seed 42 결과](RESULTS.md)는 AUROC +0.000175/AP +0.000282/최악 offset +0.000256이었지만 구간에 0을 포함했다. 기존 중단 기록은 보존하고 **계수는 고정한 채 seed 변동을 확인하는 별도 후속 실험**을 수행한다.

## 선택 이유와 고정 범위

- 계수 sweep은 동일 validation에서 선택하는 후보 수를 늘린다. 현재는 작은 양의 차이가 초기화·shuffle·jitter seed에 따라 반복되는지가 미지수다. 3-seed paired 대조를 먼저 확인한다.
- EMA·ASL·긴 문맥 등의 다른 후보는 이번에 함께 적용하지 않는다. 성능이 더 나아질 것을 가정하기보다 ranking 후속 투자의 근거를 얻는 실험이다.
- **Seeds 42, 43, 44**, 각 seed의 control 대 ranking 0.1. Seed 42는 `20261130T205120Z`의 기존 두 모델을 그대로 재사용하고 새 seed 43/44의 두 조건씩 **4회 새 학습**을 한다. 좋은 seed만 선택하거나 seed별 계수를 바꾸지 않는다.
- 모델, BCE/JS/ranking 식, batch 128, LR 3e-4, AdamW/weight decay .01, 최대 40 epoch, patience 5, validation BCE checkpoint 선택, worker 2/CPU threads 4/FP32를 모두 유지한다. 각 seed 내 초기 state와 데이터 순서/두 crop 난수 흐름을 맞춘다.
- **Folds 1–7 train / fold 8 validation**. Train-only RMS를 매번 적합하고 동일 값을 확인한다. 새 cache나 정량 head는 없다. 이번 범위는 내부 3-seed 확인까지이며 fold 9/10 학습·평가를 실행하지 않는다.

## 재사용 검증

Seed 42 원본의 종료 코드·protocol·환경을 확인한다. 학습 계산에 관련된 13개 source file을 원본 source commit `2487e8d`와 비교해 변경되지 않았는지 검사한다. 학습 수식/loader는 변경하지 않고 실행·평가 코드에 seed 전달만 추가한다. Seed 42 bundle은 새 실행의 `seed42/`로 복사하되 모든 SHA-256을 검사하고 기존 파일을 덮어쓰지 않는다. 두 새 seed는 같은 PyTorch/CUDA/Python/GPU·worker 설정으로 학습한다.

원본 source commit과 파일별 hash, 새 실행 commit·환경·seed별 checkpoint/지표를 각각 보존한다. [PyTorch 재현성 안내](https://docs.pytorch.org/docs/2.15/notes/randomness.html)처럼 환경 간 완전한 수치 일치를 전제하지 않으며, 이번에는 기존 환경을 고정하고 저장된 예측과 CPU replay를 비교한다. 런타임 PyTorch는 기존 2.14.1을 유지한다.

## 분석과 의사결정

1. Seed별 AUROC/AP/BCE/최악 offset, 그 **paired 차이**, 3-seed 평균·표본 SD(ddof=1), 신규 seeds 43/44만의 평균 차이를 함께 보고한다. 원래 seed 42의 관측이 이번 선택의 근거였음을 명시한다.
2. Seed별 기존 환자 bootstrap 500회를 유지한다. 추가로 전체 3-seed의 **평균 지표 차이**에 대해 공통 환자 재표집 1,000회와 환자+seed 이중 재표집 1,000회 구간을 계산한다(동일 반복 내 환자는 모든 seed/조건에 공통, seed는 paired control/ranking 단위로 3개 복원추출). 서로 다른 seed 예측을 평균한 ensemble 성능은 계산하지 않는다.
3. 다음 확인을 제안할 기준은 세 seed 모두 AUROC 차이 >0, 평균 AP 비감소 및 2/3 이상 seed에서 AP 비감소, 환자+seed AUROC 구간 하한 >0, 평균 최악 offset 비감소 및 2/3 이상 seed에서 해당 지표 비감소다. BCE/클래스별 손실과 시간도 함께 보고한다. 조건 미달이면 기존 JS를 유지하고 즉시 계수 grid로 이어가지 않는다. 조건 충족도 최종 우위나 SOTA를 뜻하지 않으며 다음 fold-9 확인 후보로만 본다.
4. Seed가 3개뿐이므로 SD/이중 bootstrap은 탐색적이다. Seed 42 선택 편향, 누적 fold-8 개발, 새로운 환자·기관 분포의 불확실성을 제거하지 못한다. 이번 결과만으로 새로운 환자 집단에 대한 일반화를 확정하지 않는다.

## 실행

이 3-seed 실험의 실행 source는 `b0f40a9f64d1a0fa27291eab82d16b864ed5ae40`다. 이후 EMA 지원으로 공통 학습 파일이 바뀌었으므로 원 실험을 재실행할 때는 해당 commit의 checkout을 사용한다. 최신 코드에서 학습 source hash 검사가 거부하는 것은 기존 조건의 무심코 바뀐 재사용을 막기 위한 동작이다.

```powershell
python tools/start_vast.py --study rank-repro --reference-dir /workspace/ecg_checkpoints/active/ranking_loss/20261130T205120Z
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python experiments/active/ranking_loss/repro.py --checkpoint-dir checkpoints/active/ranking_loss/NEW_RUN --replay
```

결과는 새 UTC 폴더의 `seed42/seed43/seed44`와 root의 `per_seed.csv`, `model_summary.csv`, `delta_summary.csv`, `bootstrap.csv`, `decision.json`, `seed_comparison.png`에 보존한다. `--replay`는 CPU 재평가와 seed별 robustness만 수행하고 원격 집계를 덮어쓰지 않는다. 기존 단일 seed 실행은 변경 없이 재현 가능하다.
