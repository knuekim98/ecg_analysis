# 느린 기저선 증강 대조

2026-12-01, 학습 전 고정. 기존 연구 계획의 작은 기저선 변동 증강을 독립적으로 확인한다. 백색 Gaussian 잡음 실험과 달리 기록 전체의 느린 변동이며, Gaussian·residual·EMA·pooling .5·3-crop·250 Hz·외부 표현과 결합하지 않는다.

두 조건 모두 원100 Hz/.8초/class-attention/two-view JS1, 같은 전체 초기 tensors, 동일한 무작위 수 소비와 crop 순서다. Train1–7/development8/seed42, AdamW3e-4/wd.01/batch128/max40/patience5, clean unweighted validation BCE 선택, AMP/TF32 off. 원 train RMS·QRS·모든 validation 기록을 유지한다.

- Control: 진폭0이지만 같은 frequency/phase draw를 소비한다. 따라서 이전 실험의 RNG 경로와 동일할 필요는 없으며 이번 paired control과 비교한다.
- Sine: 10초 원신호에 기록당 하나의 U(.1,.5)Hz 주파수, I/II/V1–V6의 독립 U(0,2π) phase를 가진 **peak .02mV** 변동을 더한다. III/aVR/aVL/aVF의 변동은 I/II에서 유도해 추가 perturbation의 사지유도 관계를 유지한다. 파생유도의 최대 진폭은 .02보다 클 수 있으며 .02는 전체12lead RMS가 아니다.
- 같은 변동 기록에서 두 jitter view를 자른다. Disk cache·QRS 재검출·RMS 재적합은 없고 validation 입력은 깨끗하다. 이 합성 사인파는 실제 측정 artifact 전체의 생리학적 모형이라는 주장이 아니다.

Primary sine−control macro-AUROC. AP/5-class/Fmax/같은 token crop robustness/시간을 함께 기록한다. 환자 paired bootstrap500, 단일seed·반복development의 한계 유지. 이 clean/crop 비교만으로 기저선 잡음 자체에 대한 robustness를 주장하지 않는다. 손실이면 진폭 grid를 확장하지 않고, 작은 일관 신호면 고정 recipe 반복을 별도 결정한다. Fold9/10은 사용하지 않는다.

학습 결과 확인 전 보조 stress를 peak0/.02/.05mV로 고정한다. Seed1701+ECG ID에서 같은 변동을 재생해 두 고정checkpoint에 적용하며 새학습/선택은 없다. QRS는 고정돼 검출기의 robustness를 평가하지 않는다. 같은 오염에서의 절대점수 우위와 clean 대비 하락폭 감소는 다른 결론이다.

```powershell
python tools/start_vast.py --study wander
python tools/start_vast.py --action fetch
python experiments/active/baseline_wander/analyze.py --checkpoint-dir checkpoints/active/baseline_wander/<run-id>
python experiments/active/baseline_wander/stress.py --checkpoint-dir checkpoints/active/baseline_wander/<run-id>
```
