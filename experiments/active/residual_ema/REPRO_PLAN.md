# Residual 단독 / EMA 위의 이득: 고정 3-seed 확인

2026-12-01, seed43/44 실행 전 결정. Seed42에서 residual 단독 AP는 양의 구간이었으나 EMA 위의 추가 AUROC는 affine +.000049/GELU +.000069로 작았고 AP도 +.000931/+.000720의 불확실한 신호였다. Affine AP 상호작용은 음수였다. **즉시 채택하거나 효과 없음으로 폐기하는 대신, 단독 신호의 seed 재현성과 EMA와의 중복 정도를 먼저 확인한다.** 새 폭·activation·decay grid보다 근거 강도를 높이는 확인에 예산을 배정한다.

- 기존 factorial seed42 bundle `20261201T020031Z`의 모든 파일을 SHA 검증해 재사용한다. Seed43/44에서 3개 head 경로씩 새 학습6회, 총18 checkpoint(재사용6개 포함). 이 수를 서로 다른 가설18개로 세지 않는다.
- 모델·학습 코드는 seed42 source `4250ace`와 비교하여 동결한다. Epoch budget, online patience, 각 최소 BCE 선택, RMS·QRS·fold1–7/8·EMA .99/BN 정책은 그대로다. 각 seed의 head 초기값/RNG를 대응시키고 모든 조건을 끝낸 뒤 판정한다.
- 주요 비교는 **affine−linear, GELU−linear**의 online 차이와 **affine+EMA−EMA, GELU+EMA−EMA**다. AUROC/AP 평균 차이, 3개 seed 각각의 방향, BCE/Fmax/class/offset 점수와 비용을 함께 보고한다. 평균은 확률 ensemble의 점수가 아니다.
- 환자와 seed를 함께 재표집하는 bootstrap1,000회 및 seed 고정 환자 bootstrap을 기록한다. 동일 환자 표본을 모든 seed/arm에 공유한다. Seed3개는 population seed variability를 정밀 추정하기에 부족하고, seed42가 후속 선택을 유도했으므로 독립 confirmatory test라고 부르지 않는다. 새 seeds43/44의 방향도 따로 본다.
- 판정은 (1) 양의 방향과 AP/robustness가 반복되는 유망 조합, (2) 단독 신호는 있으나 EMA 위 추가 가치는 작은 후보, (3) 불확실/상충하는 후보, (4) 손실이 반복되는 구현을 구별한다. 여러 탐색 CI를 family-wise 유의성으로 읽지 않는다. CI가 0을 포함한다고 동등성을 입증했다고 하지 않는다.
- Fold9/10은 사용하지 않는다. 3-crop 평균은 별도의 추론 실험으로 유지하고 여기의 checkpoint 선택/결론을 바꾸지 않는다. 전체 baseline 3-seed 재학습도 아니다.

```powershell
python tools/start_vast.py --study combo-repro --reference-dir /workspace/ecg_checkpoints/active/residual_ema/20261201T020031Z
python tools/start_vast.py --action fetch --sftp
```

이번 실행의 source는 `3dca57d`다. 후속 encoder 실험이 공통 dispatch를 확장했으므로 이 동결 재현을 다시 실행할 때는 해당 commit의 worktree를 사용한다. 현재 main에서 source 일치 검사가 실패한다고 검사를 제거하지 않는다. 집계/보고는 bundle의 source commit에서 학습 파일 hash를 확인하도록 작성했다.
