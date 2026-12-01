# 동일 beat VICReg 초기화 결과

2026-12-01. **현재 latent 초기화는 random 초기화보다 clean·이동 성능이 낮았다.** 분류 이전 목적은 감소했지만 진단 성능으로 이어지지 않았다. 현재 recipe의 epoch/projector/계수 grid는 중단하고 독립적인 입력 증강·대역 및 학습법을 점검한다.

## 비교

[사전 설계](README.md): train folds1–7만으로20epoch, 기록당 동일 beat의 두 crop을 VICReg25/25/1로 학습했다. Control/candidate는 같은 class-attention·head 초기화와 BN reset, downstream RNG를 사용하며 encoder 전체를 fine-tune했다. 분류는 원100Hz/.8초, two-view JS1, seed42, AdamW3e-4, fold8 최소BCE 선택이다. Fold8의2,129기록/1,854환자에서 비교했다.

| 초기화 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 분류 / 총 학습시간 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Random control | .943000 | .854637 | .827761 | .939758 | 18/23 | 175.3 / 175.3초 |
| VICReg | .938142 | .842557 | .818620 | .934942 | 18/23 | 188.4 / 327.8초 |

Primary ΔAUROC **−.004858 [−.007930,−.002154]**, ΔAP **−.012080 [−.019064,−.005641]**, 최악 offset **−.004816 [−.008138,−.002252]**. 환자 대응500회 탐색 bootstrap이며 seed 변동·다중실험 선택 보정은 포함하지 않는다. MI/NORM/STTC의 AUROC 구간도 음수이며 CD/HYP 차이는 불확실하다. Zero→worst 하락폭 차이−.000091의 구간은0을 포함해 낮은 clean 점수를 robustness 개선으로 해석하지 않는다.

## 목적 감소와 진단 성능을 구별

사전학습 loss12.2467→3.0431, invariance .01929→.00867, variance .32927→.01877, covariance3.53277→2.35709였다. 평균 projector feature 표준편차는 .67074→1.01324다. 모든epoch에서14,955개의 유효 기록을 사용했고 empty/singleton skip은0이었다. 이 평균만으로 모든 latent dimension이 충분한 정보를 가진다거나 완전한 비붕괴를 입증하지 않는다.

현재 목적은 동일 beat의 ±40ms crop 일치를 먼저 학습하고 projector를 제거하는 초기화다. 이미 downstream JS가 있는 작은 encoder에 이 초기화가 더 유용하다는 증거는 없었다. 파형 복원과 다른 목적에서도 손실이 관찰됐지만, 이를 모든 ECG self-supervised pretraining이나 외부 대형 encoder의 실패로 일반화하지 않는다. 현재 추가139.4초와 총1.87배 비용에 비해 채택 근거가 없다.

## 검증·보존

Bundle `checkpoints/active/latent_pretraining/20261201T042903Z`, source`510952c`, exit0. 40파일을SHA 확인했고 CPU 재추론 최대 확률 차이는1.24e-6 미만이다. Train-only RMS/사전학습ID/QRS/token 대응과 최소BCE 선택을 검증했다. Fold9/10 미사용. [비교](tables/comparison.csv), [클래스](tables/per_class.csv), [paired](tables/paired_deltas.csv), [robustness](tables/robustness_paired_deltas.csv), [CPU 재현](tables/replay.json), [사전학습 곡선](tables/pretraining_curve.csv)을 보존한다.

![분류와 이동 민감도](tables/audit.png)

![사전학습 목적과 분산](tables/pretraining.png)
