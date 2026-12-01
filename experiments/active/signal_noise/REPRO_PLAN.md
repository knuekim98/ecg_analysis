# Gaussian .02 mV 고정 3-seed 확인

상태: **구현만 준비, 미실행**. 더 큰 AP 신호를 보인 고정 .5 pooling 반복을 먼저 진행한다. 아래 계획은 향후 우선순위가 돌아왔을 때의 고정 설계이며 완료 결과가 아니다.

2026-12-01, 새seed 결과 전 고정. 여러 독립 방향(주석 가중/추가대역/expert/표현보간/pooling/외부 표현)을 점검한 뒤 남은 시간에 이 작은 augmentation 후보의 반복성을 확인한다. **Residual/EMA/3-crop 또는 다른 개선을 결합하지 않는다.** 계수·분포·원 JS/BCE 선택은 단일seed 실험과 동일하다.

Seed42의 AUROC+.000840/AP+.003357 신호가 동기이며 독립적인 확인 표본처럼 다루지 않는다. Seeds42/43/44의 같은 두조건을 현재 고정 source에서 모두 다시 학습한다(총6 fits). 새42는 기존42의 weights·history·예측이 정확히 같은지 확인하는 기술적 연결용이다. 별도의 네 번째 seed나 새로운 통계적 반복으로 세지 않는다. 연결이 실패하면43/44를 진행하기 전에 원인을 확인한다.

Primary는 세seed의 paired macro-AUROC 차이 평균이다. Macro-AP/Fmax/클래스/최악 offset·시간과 함께 보고하며 기존1000회 환자+seed bootstrap을 사용한다. 새두seed 평균도 별도로 기록한다. 같은 환자를 모든seed/arm에서 함께 재표집하며 모델확률을 평균하지 않는다.

AUROC/AP 평균이 양수이고 각각2/3 이상 양수면 작은 후보의 일관성이 높아진 것으로 본다. 공동AUROC 구간이0보다 높고 세seed 모두 양수라면 더 강한 근거로 구분한다. 그렇지 않더라도 바로 효과 없음으로 단정하지 않는다. 손실이 일관되거나 class tradeoff가 커지면 후순위로 낮춘다. 이 판단으로 fold9/10이나 조합을 자동 실행하지 않는다.

학습: train1–7/validation8, 각seed train-only RMS, 40epoch상한/patience5, AdamW3e-4/wd.01/batch128, float32/AMP·TF32 off. 모든단계 tqdm. 원seed42의 기록 및 결과는 보존한다.

```powershell
python tools/start_vast.py --study noise-repro --reference-dir /workspace/ecg_checkpoints/active/signal_noise/20261201T044201Z
python tools/start_vast.py --action fetch
python experiments/active/signal_noise/repro.py --checkpoint-dir checkpoints/active/signal_noise/<run-id> --replay
```
