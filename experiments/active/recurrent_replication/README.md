# 전체ECG CNN–BiGRU의 고정3-seed 확인

실행 완료: [결과와 CPU 검증](RESULTS.md). 아래는 새 seeds43/44를 학습하기 전에 고정한 설계다.

2026-12-01. 초기8fit의CPU재추론과환자paired분석후결정한후속이다. Seed42에서선택된LR.001의BiGRU−같은앞단CNN AUROC+.004233 [.001020,.007578], AP+.006327 [−.001166,.013871]. A_JS대비AUROC−.003433 [−.006521,−.000261]이므로A대체를주장하지않는다. 구조적으로다르다는이유만으로앙상블유망성을확정하지않는다.

**구조·LR.001·WD.01·patience8·max40·단일viewBCE·모든전처리/precision을고정하고seeds43/44의CNN/BiGRU 4fit만추가**한다. Seed42는원bundle에서SHA검증후재사용하며새학습으로세지않는다. Seeds43/44에서새LR선택을하지않는다. 모든결과를보고하고좋은seed만남기지않는다. NativeA/EMA/residual/augmentation/3-crop을새구조에결합하지않는다. 신규fold9/10도없다.

원source는 `f0d7166`, bundle `global_architectures/20261201T085639Z`다. CPU검증호환성수정과seed인자일반화는입력/모델/학습연산을바꾸지않는다. 동일GPU/PyTorch/전처리/cohort/공통stem-head 초기화검사,checkpoint SHA/전체CPU재추론을수행한다. 학습환경과기존seed42 참조를결과에저장한다.

Primary: 세seed별BiGRU−CNN macro-AUROC차이의평균. AP/class별/고정Gaussian.02mV·baseline.05mV와비용은보조다. 기존함수로공통환자와seed를paired resample(1,000회)하며fixed-seed환자구간과patient+seed구간을함께보고한다. **확률을평균하지않고각seed의지표/차이를평균**한다. 선택에쓰이지않은새두seed의평균변화도별도명시한다. 선택편향/3개seed라는한계를유지한다.

AUROC/AP방향이새두seed에서지속되면상대적으로유망한별도계열로보존하되A보다좋다고단정하지않는다. 재현되지않으면단일seed신호로등급을낮추고GRU폭/층/LRgrid를확장하지않는다. 독립단계종료시후속조합검증의후보여부만기록하며새ensemble/stacking점수는계산하지않는다.

```powershell
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --study recurrent --reference-dir /workspace/ecg_checkpoints/active/global_architectures/20261201T085639Z
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action fetch
C:/ProgramData/anaconda3/python.exe experiments/active/recurrent_replication/analyze.py --checkpoint-dir checkpoints/active/recurrent_replication/RUN_ID
```
