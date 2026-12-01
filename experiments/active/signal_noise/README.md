# 작은 record 단위 잡음 증강 대조

2026-12-01 학습 전 고정. [연구 구상](../../../reports/RESEARCH_PLAN.md)의 미탐색 증강 방향이다. 기존 품질flag의 보정 연관은 뚜렷하지 않았으므로 성공을 가정하지 않는다. 가설은 **작은 입력 잡음이 같은 모델의 일반화를 돕는가**다.

- 원100Hz/0.8초/12-lead class-attention+two-view JS1,215,461parameters. Control0 대 Gaussian 표준편차 **.02mV**. Record/lead amplitude normalization, time warp, lead flip 또는 masking을 추가하지 않는다.
- 10초 raw mV에 lead/sample별 독립 Gaussian 한 개를 더한 뒤 동일 QRS cache와 RMS로 두 crop을 만든다. 같은 기록의 모든 beat와 두 view가 하나의 잡음을 공유한다. 추가잡음으로 R을 다시 검출하지 않는다. 저장cache는 수정하지 않는다.
- Train folds1–7만 증강한다. Train RMS는 증강 전 원자료로 적합한다. Control도 같은 난수를 뽑고0을 곱해 crop offset/데이터 순서가 matched하도록 한다. 따라서 이번 control의 RNG 경로는 과거 control과 달라지며 반드시 새로 학습한다.
- Seed42, AdamW3e-4/wd.01/batch128/max40/patience5, fold8 최소BCE 선택, float32/AMP·TF32 off. ASL/latent초기화/고해상도/새selector/EMA/residual/3-crop과 결합하지 않는다.
- Primary gaussian−control **원래 입력의 macro-AUROC**. Macro-AP, superclass, Fmax, matched crop±40ms와 비용을 보고한다. 환자paired bootstrap500회. 잡음값/확률 grid는 사후 추가하지 않는다.
- 별도 고정 Gaussian stress(.02/.05mV, ecg_id별seed1701)를 두 checkpoint에 똑같이 적용한다. 원R 위치와 record 집합을 유지하며 seed 반복이나crop평균을 하지 않는다. 이는 해당 합성잡음에 대한 민감도이며 실제 임상 잡음·검출오류 robustness의 증거로 부르지 않는다.
- .02mV는 작은 절대 신호 교란을 시험하려는 본 실험의 선택이며 문헌의 최적값을 옮긴 것이 아니다. [PTB-XL 증강 연구](https://arxiv.org/abs/2206.07656)는 contrastive learning에서 증강 강도에 따라 결과가 달라졌다는 방법 근거로만 참고한다. 원연구의 normalization·목적·평가와 현재의 supervised5class/물리단위를 혼동하지 않는다. IID lead 잡음도 실제 전극 잡음의 완전한 생성모형이 아니다.

```powershell
python tools/start_vast.py --study noise
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
python experiments/active/signal_noise/analyze.py --checkpoint-dir checkpoints/active/signal_noise/<run-id>
python experiments/active/signal_noise/stress.py --checkpoint-dir checkpoints/active/signal_noise/<run-id>
```
