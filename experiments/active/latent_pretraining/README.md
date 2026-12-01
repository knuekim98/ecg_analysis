# Same-beat latent 사전학습 대조

2026-12-01 학습 전 고정. 원 파형 MSE 복원은 진단 성능이 낮아졌으므로 같은 loss/epoch grid를 반복하지 않는다. 이번 질문은 **동일 beat의 crop 간 표현 일치와 붕괴 방지로 얻은 초기화가 분류를 개선하는가**다. 다른 beat들을 서로 같게 만들지 않는다.

- [VICReg 원논문](https://arxiv.org/abs/2105.04906)과 [공식 구현](https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py)의 invariance/variance/covariance 목적을 참고한다. 계수25/25/1, 표준편차 하한1과 epsilon1e-4, unbiased sample covariance를 사용한다. 원 논문의 이미지 설정/encoder/대형 projector/LARS를 재현하는 것이 아닌 작은 ECG 적용이다.
- Train folds1–7의 기존 labeled cohort에서 **label을 loss에 사용하지 않는다**. RMS와 QRS cache는 분류와 동일. Fold8/9/10을 사전학습 epoch 선택에 사용하지 않는다.
- 기록당 유효 beat 하나를 매 iteration 균일 추출한다. 양쪽은 같은 token의 기존 독립 ±40ms crop이다. 다른 beat 간 형태를 강제로 일치시키거나 심박수가 높은 기록에 더 큰 가중치를 주지 않는다. 빈 기록은 사전학습에서 제외하고 분류에는 유지한다. Batch에 유효 기록이1개 이하이면 variance 추정에서 제외하고 수를 기록한다.
- 원 BeatEncoder128 + Linear128→256/BN/ReLU→Linear256→128 projector. Projector는 분류 전에 제거한다. AdamW1e-3/wd.01/batch128, seed42, 고정20epoch 마지막 encoder 사용. Loss의 각 항과 표준편차를 기록해 loss 감소와 붕괴를 구분한다.
- Control은 원 random 초기화, candidate는 encoder Conv/BN affine/projection만 전이. 두 arm 모두 BN running buffers를 새로 시작하며 attention/head 초기화와 downstream RNG를 맞춘다. Encoder를 포함한 전체 층을 처음부터 fine-tune한다.
- Downstream은 원100Hz/0.8초/class-attention + two-view JS1, 215,461 parameters, AdamW3e-4/wd.01/batch128/max40/patience5, fold8 최소BCE 선택. Float32/AMP·TF32 off. EMA/residual/3-crop/ASL/고해상도/새 selector를 결합하지 않는다.
- Primary vicreg−control fold8 macro-AUROC. Macro-AP, superclass별AUROC/AP, Fmax, matched-token 이동 robustness, 환자paired bootstrap500회와 총 비용을 보고한다. 추가20epoch 때문에 총 연산량은 같지 않다. 유망한 경우에도 초기화 recipe 효과로 해석하며 pure objective 효과나 새 SOTA를 주장하지 않는다.
- 유망 신호와 확정 우위를 구별한다. 효과가 작거나 불리하면 projector/epoch/계수 grid로 곧바로 확대하지 않고 다음 미탐색 방향을 검토한다. Test는 계속 보류한다.

```powershell
python tools/start_vast.py --study ssl
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/latent_pretraining/analyze.py --checkpoint-dir checkpoints/active/latent_pretraining/<run-id>
```
