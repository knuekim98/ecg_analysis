# Superclass별 두 판별기 대조

2026-12-01 학습 전 고정. 기존 연구 구상의 class별 잠재 형태 expert 후보를 작은 readout 실험으로 검증한다. 같은 superclass 안의 서로 다른 형태를 하나의 선형 판별기로 충분히 읽는지 질문한다. 임상 하위 진단 라벨, 외부 자료, 다른 개선 후보는 추가하지 않는다.

세 조건 모두 원 100 Hz / .8초 / class-attention + JS1이다.

1. **Control:** 원 class별 선형 score 하나, 215,461 parameters.
2. **Mean:** 같은 pooled feature에서 class별 affine score 두 개를 평균, 216,106 parameters.
3. **Max:** Mean과 완전히 같은 초기 tensors와 parameter 수에서 두 score의 최댓값, 216,106 parameters.

두 expert는 원 head weight ± 고정 난수 방향(L2 .05), 같은 bias로 시작한다. 별도 generator seed2026으로 공통 encoder 초기화와 학습 RNG를 보존한다. Mean의 초기 출력은 원 head와 부동소수 오차 내 같지만 Max에는 작은 양의 초기 offset이 있다. Mean은 함수상 선형이고 AdamW의 중복 parameterization까지 원 head와 같다고 가정하지 않는다. 그래서 원 head anchor를 함께 학습한다. 같은 nominal parameter 수가 같은 유효 함수 용량을 뜻하지는 않는다.

**Primary Max−Mean macro-AUROC**, 필수 보조 Max−Control과 Mean−Control. Max가 Mean만 이기고 원 head보다 나쁘면 개선안으로 채택하지 않는다. Macro-AP/Fmax/5-class 지표/동일 token 위치 이동/환자 paired bootstrap500회/비용을 함께 보고한다. Expert 선택 비율, positive/negative별 선택, score gap, weight cosine으로 모드 붕괴를 확인한다. 이를 임상 phenotype 발견이나 설명 가능한 prototype이라고 부르지 않는다.

Train folds1–7/validation8, seed42, train-only RMS, AdamW3e-4/wd.01/batch128/max40/patience5, unweighted validation BCE 선택. Float32/AMP·TF32 off. No extra residual, EMA, 3-crop, noise, SAM, confidence weighting, selector change. Folds9/10 미사용. 한 설정의 결과로 expert 수·초기 perturbation grid를 시작하지 않는다.

두 affine 값의 max는 [Maxout Networks, ICML2013](https://proceedings.mlr.press/v28/goodfellow13.html)의 기본 연산이다. 원 논문의 dropout recipe나 영상 성능을 재현하는 실험은 아니며 ECG superclass readout 적용은 여기서 검증할 가설이다.

```powershell
python tools/start_vast.py --study experts
python tools/start_vast.py --action fetch
python experiments/active/morphology_experts/analyze.py --checkpoint-dir checkpoints/active/morphology_experts/<run-id>
```
