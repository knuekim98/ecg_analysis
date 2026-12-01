# SAM 단독 학습법 대조

2026-12-01 학습 전 고정. 기존 계획의 optimizer 가설을 점검한다. **동일 architecture·입력·LR에서 weight 주변 손실을 고려한 update가 일반화를 개선하는가?** [SAM 논문/저자 구현](https://github.com/google-research/sam)은 일반 영상에서의 근거이며 이 ECG에서의 개선을 보장하지 않는다. 저자 예제의rho .05를 한 번 사용하고 반경/LR grid는 하지 않는다.

- 원100Hz/.8초/12lead/class-attention,215,461parameters, same initialization, two-view BCE+JS1. 기존 residual/EMA/3-crop/noise/사전학습을 결합하지 않는다.
- Train folds1–7 / validation8, seed42, AdamW3e-4/wd.01/batch128/max40/patience5, 원위치 최소BCE로 선택. Float32/AMP·TF32 off. 새 fold9/10 평가는 하지 않는다.
- 같은 batch의 같은 두 crop으로 첫 gradient g를 구하고, candidate는 전체 학습 parameter에 epsilon=.05*g/(||g||2+1e-12)를 더한 상태에서 다시 gradient를 계산한다. 원 parameter를 정확히 복원한 뒤 AdamW를 한 번 갱신한다. Decoupled weight decay는 원 위치에서 한 번 적용한다. 이 구현은 AdamW 기반 SAM 적용이며 저자의 전체 학습 recipe 재현은 아니다.
- Control도 두 gradient pass를 실행하지만rho=0이다. 두 번째 pass 후 BN running mean/variance/counter는 첫 pass 뒤 상태로 복원한다. 두 pass 모두 train batch statistics를 쓰고, persistent BN update는 원 two-view와 같은2회다. 기존 모델에 dropout이 없어 추가forward의 RNG 소비가 없다. Unit test에서rho0의 weight·BN·optimizer step을 일반 AdamW와 대조한다.
- First-pass BCE/JS/total, second-pass total, perturbation norm을 기록한다. Training gap은 그 batch의 국소 진단이며 validation sharpness나 임상 robustness의 증거가 아니다.
- Primary SAM−control fold8 macro-AUROC, 보조 macro-AP·class별 지표·Fmax·동일token ±20/40ms·환자paired bootstrap500회. 한 seed/반복개발 fold의 한계를 유지한다. Iteration 수는 같지만 각iteration의 gradient pass가2배이며 두 arm 모두 같은 비용을 부담한다. 기존1-pass 학습 대비 비용도 명시한다.
- 개선 신호/손실·비용을 종합해 후보를 분류하고, 불리하면rho sweep보다 남은 학습 데이터 양/표현 가설을 우선한다.

```powershell
python tools/start_vast.py --study sam
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python experiments/active/sharpness/analyze.py --checkpoint-dir checkpoints/active/sharpness/<run-id>
```
