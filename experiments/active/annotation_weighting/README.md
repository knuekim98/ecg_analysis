# 주석 확신도에 따른 제한 가중 대조

2026-12-01 학습 전 고정. [고정 모델의 주석 분석](../../reference/annotation_audit/RESULTS.md)에서 낮은 명시적 likelihood와 오류의 연관이 남았다. 이것이 오류 라벨이라는 뜻은 아니므로 **기존 5-superclass 정답과 모든 기록을 유지하고**, 학습 loss의 기여만 제한적으로 변경한다.

1. **Control:** 원 BCE+JS1. 모든 supervised element weight=1.
2. **Class-mean:** 각 class의 positive에는 train에서 계산한 아래 confidence weight의 평균을 적용한다. Negative는1이다.
3. **Confidence:** 해당 superclass의 최대 명시 likelihood가1–79인 positive element만 weight.5, 그 외는1이다. Likelihood0은unknown이므로1로 유지한다. 같은 class에80이상 코드가 함께 있으면 감쇠하지 않는다.

Class-mean/confidence는 동일한 전체 train raw weight 평균으로 나누어 평균weight를1로 만든다. 두 조건의 class·target별 총 가중치가 같아서 단순한 positive/negative 또는 class 기여 변화와 개별 주석 정보의 효과를 구분한다. Mini-batch별 총합까지 같지는 않다. JS는 모든 기록에 동일1로 유지하며 plain BCE와 weighted supervised loss를 별도 기록한다.

- Train folds1–7에서만 weight 통계를 계산한다. Validation8은 항상 unweighted BCE로 checkpoint를 선택하고 기존 전체5-class 지표로 평가한다. 주석/진단문/likelihood를 inference 입력에 넣지 않는다.
- 원100Hz/.8초/class-attention215,461parameters, 같은 초기화·sampler·crop RNG, seed42, AdamW3e-4/wd.01/batch128/max40/patience5, float32/AMP·TF32 off. SAM·추가noise·EMA·residual·3-crop·새selector를 결합하지 않는다.
- **Primary confidence−class-mean macro-AUROC**, 필수보조 confidence−control 및class-mean−control. AP/class별 지표/Fmax/동일token 이동·환자paired bootstrap500회와 시간을 보고한다. Class-mean보다 좋아도 원BCE보다 낮으면 개선안으로 채택하지 않는다.
- 각 class에서 low/unknown/high confidence positive와 공통negative의 AUROC를 별도로 계산해 어려운 positive를 희생했는지 점검한다. Validation group을 제거한 점수를 headline으로 사용하지 않는다. Small support는 명시한다.
- Weight.5와80경계는 한 번 고정한 완만한 적용이며 calibrated annotation probability를 가정하지 않는다. 한seed/반복개발 fold의 결과로 계수grid를 시작하지 않는다. 불리하면 이 가중방법을 중단한다.

```powershell
python tools/start_vast.py --study confidence
python tools/start_vast.py --action fetch
python experiments/active/annotation_weighting/analyze.py --checkpoint-dir checkpoints/active/annotation_weighting/<run-id>
```
