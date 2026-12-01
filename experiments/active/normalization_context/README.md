# 기록별 BN 기여와 기저선 직선 추세: 독립 대조

실행 완료: [4조건 결과와 CPU 검증](RESULTS.md). 아래는 학습 전에 고정한 설계다.

2026-12-01. 학습 전 고정 설계. 기존 계획의 두 조건부 질문을 작은 별도 대조로 마무리한다. 새로운 전체ECG 구조의 결과와 무관하게 결정했으며 유망 후보를 조합하지 않는다.

Train folds1–7의14,955기록에서 유효beat 수의 min/5%/median/95%/max는4/8/11/16/32다. 기록 기준 superclass 비율 CD/HYP/MI/NORM/STTC는 .22835/.12377/.25684/.44560/.24554이고 beat 수로 가중하면 .23669/.12884/.26472/.42416/.26193이다. 이는 BN에 들어가는 표본 구성 차이의 기술통계이며, supervised BCE가 beat 수로 가중된다는 뜻이나 성능 저하의 원인이라는 증거가 아니다. 이전 품질 분석의 noise/저주파 관련성도 불확실하므로 강한 필터를 기본 도입하지 않는다.

## 네 조건, 두 독립 질문

| 조건 | BN | 입력 | 역할 |
| --- | --- | --- | --- |
| native | 원래 BatchNorm1d | 원100 Hz/mV | 기존 A+JS 기준 재현 |
| uniform | 명시적 weighted moments, 모든beat 같은weight | 원입력 | BN 구현 산술 차이 대조 |
| record | 같은 weighted moments, beat당1/해당기록beat수 | 원입력 | 각 nonempty기록이 BN 통계에 같은 질량으로 기여 |
| detrend | 원래 BatchNorm1d | 기록/lead별 최소제곱 직선 추세 제거 | 느린 기저선 처리의 별도 독립 후보 |

Record−uniform macro-AUROC가 BN 질문의 primary이며 uniform−native로 구현 민감도를 함께 공개한다. Running variance는 가중 population variance에 `1/(1−sum(w_beat²)/T)` 보정을 사용한다. Equal beat weights일 때 native의N*T/(N*T−1)과 일치한다. 전압을 기록별 표준편차로 나누거나 beat를 제거하지 않고, train batch만으로 통계를 갱신한다. Eval은 저장된 running moments를 사용한다. 모든조건 초기tensor와parameter215,461개는 동일하다.

Detrend−native가 기저선 질문의 primary다. SciPy의 record-local linear detrend를 전체10초 raw파형에서 실행한 뒤 기존 QRS로crop하고 기존 train-only RMS로 나눈다. Cutoffgrid·재검출·record z-score·진폭증강은 없다. 선형변환이라 lead 선형관계를 보존하지만 모든 진단 파형을 보존한다는 보장은 없고 STTC/MI 손실을 확인한다. 큰 sinusoidal 기저선의 완전 제거를 기대하지 않는다. **Record-BN+detrend 조합은 없다.**

## 동일 학습·평가

Train1–7/development8/seed42, 원class-attention, .8초/100 Hz/two-viewjitter±40ms/JS1, AdamW3e-4/wd.01/batch128/max40/patience5, unweighted validationBCE 선택, float32/AMP·TF32 off. 원훈련함수epoch_loss를 재사용한다. Native control의초기값/history/weights/predictions를 기존동일환경A와 대조한다. Uniform 산술의미세차이가 SGD경로를 바꿀 수 있어 record를native만과 비교해 가중효과로 주장하지 않는다.

Primary AUROC, AP/5class/Fmax/clean·crop-offset·Gaussian .02mV·baseline .05mV/비용을 보고한다. 합성오염은 기존seed2026+ECG ID의고정변환, correction보다앞에적용한다. Offset평가도 실제corrected파형을crop하며 원cache를변경하지않는다. 환자pairedbootstrap500회; 두질문과여러보조검정의탐색적구간이며 seed/반복development선택을해결하지않는다. 각질문의명백한손실·불확실한작은신호를분리하고 이번에는BN/필터grid·조합·fold9/10을실행하지않는다.

```powershell
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --study norm
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action fetch
C:/ProgramData/anaconda3/python.exe experiments/active/normalization_context/analyze.py --checkpoint-dir checkpoints/active/normalization_context/RUN_ID
```
