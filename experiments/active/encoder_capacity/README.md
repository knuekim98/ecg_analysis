# 원100 Hz의 용량 대조

2026-12-01. [사전 계획](../sampling_grid/CAPACITY_PLAN.md)을 구현하고 학습·검증을 완료했다. [결과](RESULTS.md)는 현재폭증가의이득을지지하지않았다. 아래는사전설계를보존한다. 원100 Hz control 대 channel48/88/64의235,485parameter를 비교한다. 250 Hz 경로의235,685개와 가까운 용량을 가지되 원100 Hz 정보·약190ms receptive field·.8초·20개출력위치·projection/pooling/head는 유지한다. 폭은 성능 grid가 아니라 parameter 예산에서 정했다.

Primary matched−control macro-AUROC; AP/5-class/Fmax/같은token crop robustness/시간을 함께 본다. Train1–7/development8/seed42, JS1/AdamW3e-4/wd.01/batch128/max40/pat5/unweightedBCE선택/float32·AMP/TF32 off. 새층 초기화 RNG를 분리하고 변경된conv/BN 이외 초기tensors를 공유한다. 원control의 전체weights/history/예측을 기존원control과 확인한다.

새RMS/cache/QRS 없이 원데이터를 사용한다. 증강·EMA·residual·pooling shrinkage·3-crop을 넣지 않는다. 같은parameter 수가 같은 function class나 최적화 난도를 보장하지 않으며 단일seed·반복development의 한계를 유지한다. 완료250 Hz와의 비교는 동일환경·control재현 확인 후 보조 해석이다. 이 width 대조의 실패가 모든capacity효과를 배제하지 않는다. Fold9/10 미사용.

```powershell
python tools/start_vast.py --study width
python tools/start_vast.py --action fetch
python experiments/active/encoder_capacity/analyze.py --checkpoint-dir checkpoints/active/encoder_capacity/<run-id>
```
