# 균등 가중치 쪽으로 attention 축소

2026-12-01 학습 전 고정. 기존 연구 구상의 mean/class-attention 사이 절충을 **단일 encoder의 pooling 규제**로 검증한다. 이미 학습한 두 모델의 ensemble이나 residual/EMA/3-crop의 조합이 아니다. 원 100 Hz/.8초 class-attention+JS1에서 pooling 한 항목만 바꾼다.

- Control: 원 class-attention.
- Half: 같은 beat feature에서 `.5 × attention + .5 × valid-beat mean`. 같은 식으로 유효 beat별 weight에 균등 가중치의 절반을 더한다. 추가 gate/parameter가 없다.
- 둘 다 215,461 parameters, 같은 전체 초기 tensors/RNG. 기존 score가 0으로 초기화되어 초기 출력은 부동소수 오차 내 동일하다. 학습 중 attention gradient 크기도 달라지는 규제이므로 pooling 표현만의 순수 인과 효과라고 해석하지 않는다.
- Padding은 mean/attention에서 제외하고 beat가 없는 기록은 기존 missing feature를 사용한다. 모든 validation 기록을 유지한다.

**Primary half−control macro-AUROC**, 보조 AP/5-class/Fmax/동일 token 이동·환자 paired bootstrap500회·비용. 학습된 weight의 effective beat fraction과 uniform 대비 차이도 확인해 attention이 실제로 달라졌는지 본다. 원 attention이 이미 거의 균등하면 큰 이득을 예상할 근거는 약하다. 결과가 불분명하다고 gate 비율 grid로 확대하지 않는다.

Train1–7/validation8, seed42, train-only RMS, AdamW3e-4/wd.01/batch128/max40/patience5, two-view JS1, unweighted validation BCE 선택, float32/AMP·TF32 off. Fold9/10 미사용. 다른 개선 후보는 추가하지 않는다.

학습 가능한 MIL pooling의 일반 근거는 [Ilse et al., ICML2018](https://proceedings.mlr.press/v80/ilse18a.html)이다. 고정 .5 축소의 ECG 성능은 본 실험에서 검증할 가설이며 논문 결과를 전용한 주장이 아니다.

```powershell
python tools/start_vast.py --study pool
python tools/start_vast.py --action fetch
python experiments/active/pooling_shrinkage/analyze.py --checkpoint-dir checkpoints/active/pooling_shrinkage/<run-id>
```
