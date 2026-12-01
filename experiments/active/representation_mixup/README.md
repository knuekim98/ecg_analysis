# Post-pooling 표현 보간 규제

2026-12-01 학습 전 고정. 데이터 양 대조에서 새로운 환자 다양성의 이득이 남았다. 합성 보간을 실제 새 환자로 간주하지 않고, 기존 연구 구상의 feature-space mixup이 제한된 train set에서 규제로 작동하는지 독립적으로 확인한다.

원 class-attention+JS1 두 조건만 비교한다. Control은 원 BCE다. Candidate는 **.5×원 BCE + .5×보간 BCE**, JS 계수는1로 유지한다. 같은 mini-batch의 record 순서를 한 번 섞고, Beta(.4,.4)에서 뽑은 λ를 max(λ,1−λ)로 바꾼다. 두 crop view에 같은 λ와 permutation을 사용한다. 각 class의 pooled feature와 5-class multi-label target을 같은 비율로 보간한다.

현재 class별 head가 affine이므로 pooled feature 보간 후 head 출력은 **logit 보간과 수학적으로 동일**하다. 구현은 이 동등성을 이용하며 waveform·R 위치·lead·attention 자체를 섞지 않는다. 다른 hidden layer까지 섞는 일반적인 manifold mixup 전체 구현도 아니다. [Manifold Mixup, ICML2019](https://proceedings.mlr.press/v97/verma19a.html)의 hidden representation interpolation 원리를 제한적으로 적용한 가설이다. 생리적으로 가능한 새 ECG 생성이나 임상 soft-label 확률을 주장하지 않는다.

원 architecture/215,461parameters, initialization, crop RNG, batch order를 유지한다. 보간은 독립 NumPy generator(seed+8101)로 뽑고 control도 같은 draw를 소비한다. 원 두 forward만 필요하므로 BN update는 기존2회, inference 추가 비용은 없다. JS는 원 기록의 두 view에만 계산한다. Plain BCE와 혼합 supervised loss를 별도로 기록하며 validation은 원 입력·unweighted BCE를 쓴다.

Train1–7/val8, seed42, train-only RMS, AdamW3e-4/wd.01/batch128/max40/patience5, float32/AMP·TF32 off. 다른 새 noise, SAM, expert, EMA, residual, 3-crop 등을 결합하지 않는다. Folds9/10 미사용.

**Primary candidate−control macro-AUROC**, AP·5-class·Fmax·같은 token crop robustness·환자 bootstrap500회·비용을 함께 보고한다. 고정 α/.5 이득이 없으면 coefficient sweep을 하지 않는다. 개선되어도 원인이 단순 soft-target regularization인지까지 입증한 것은 아니며, 이후 필요한 대조를 별도로 판단한다.

```powershell
python tools/start_vast.py --study mix
python tools/start_vast.py --action fetch
python experiments/active/representation_mixup/analyze.py --checkpoint-dir checkpoints/active/representation_mixup/<run-id>
```
