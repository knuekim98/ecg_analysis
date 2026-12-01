# 고정 .5 pooling의 3-seed 확인

2026-12-01, 새seed 학습 전 고정. [단일seed](RESULTS.md)의 AUROC+.001299/AP+.004269/worst+.001817 신호를 확인한다. MI 개선/STTC 손실도 중요한 판단 항목이다. Gaussian 반복보다 이 후보를 먼저 확인한다. **Residual/EMA/3-crop/noise 등 다른 개선을 결합하지 않는다.** 비율은 .5로 유지한다.

Seeds42/43/44에서 원attention과 Half를 현재 고정 source로 모두 새로 학습한다(총6 fits). 먼저 새42의 weights·history·예측을 원42와 정확히 대조한다. 실패하면43/44 전에 원인을 확인한다. 이 기술적 재현42는 기존42와 합쳐 한seed로만 세며, 새 독립적인 네 번째 반복으로 취급하지 않는다.

Primary는 세seed paired macro-AUROC 차이의 평균. AP/Fmax/5-class/최악 offset·시간을 함께 보고한다. 새43/44 평균도 별도 보고한다. 같은 환자를 모든seed/arm에서 함께 재표집하는 기존 환자+seed bootstrap1000회를 사용하며 모델확률 ensemble은 하지 않는다. 세seed 추론의 불확실성과 후보선택에42를 사용한 사실을 명시한다.

AUROC/AP 평균이 양수이고 각각2/3 이상 양수면 작은 후보의 일관성이 높아진 것으로 본다. 공동AUROC 구간이0보다 높고 세seed 모두 양수라면 더 강한 근거로 구분한다. 일관된 손실이나 커진 class tradeoff는 후순위 근거다. 구간0 포함을 효과 없음으로 단정하지 않는다. 이 결과로 fold9/10이나 조합을 자동 실행하지 않는다.

원 recipe 유지: train1–7/validation8, train-only RMS, AdamW3e-4/wd.01/batch128/max40/patience5, unweighted validation BCE 선택, two-view JS1, float32/AMP·TF32 off. 모든 학습·평가 진행은 tqdm으로 표시한다.

```powershell
python tools/start_vast.py --study pool-repro --reference-dir /workspace/ecg_checkpoints/active/pooling_shrinkage/20261201T062423Z
python tools/start_vast.py --action fetch
python experiments/active/pooling_shrinkage/repro.py --checkpoint-dir checkpoints/active/pooling_shrinkage/<run-id> --replay
```
