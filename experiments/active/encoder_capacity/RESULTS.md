# 원100 Hz 용량 대조 결과

2026-12-01. **현재 width 확대는 후속 후보로 채택하지 않는다.** 같은정보250 Hz 경로와 가까운 parameter 수로 원100 Hz encoder의폭만늘렸지만 clean AUROC/AP와crop 점수가낮아졌다. 전체AUROC구간은0을포함하므로 모든용량확대가무효라고결론내리지는않는다.

| 조건 | Parameters | AUROC | Macro-AP | Fmax | 최악offset AUROC | Best/종료 | 학습초 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 원32/64/64 | 215,461 | .943000 | .854637 | .827761 | .939758 | 18/23 | 189.2 |
| 폭48/88/64 | 235,485 | .940699 | .852518 | .829133 | .937191 | 13/18 | 144.9 |

Primary matched−control AUROC **−.002302 [−.004672,.000171]**, AP−.002119 [−.008109,.003659]. 다섯class AUROC 점변화모두음수이며 NORM−.003613 [−.006098,−.001266]의탐색적구간이음수다. CD/HYP AP는조금높고MI/NORM/STTC AP는낮다. Fmax소폭상승만으로우위라하지않는다. STTC비동반HYP AUROC는.910506→.906125다.

최악offset−.002567 [−.004980,−.000451], nonzero offset평균−.002312 [−.004463,−.000134]. Zero→worst하락폭차이는+.000240 [−.001095,.001738]로위치민감도변화자체는불확실하다. 학습시간차이는early stopping 차이를포함하며폭을넓힌모델이계산상더저렴하다는뜻이아니다.

## 250 Hz 경로와의 보조 비교

양쪽원control의history/weights/예측이기존anchor와정확히일치한뒤, 이미완료한100→250 Hz 보간모델(235,685parameters)과width100을같은환자에서비교했다. 보간−width AUROC **+.003894 [.001676,.006536]**, AP **+.008068 [.002873,.014060]**다. 이추가대조는width결과를본뒤수행한보조분석이며새학습은없다.

따라서 현재관측된250 Hz 신호를 **이특정100 Hz 폭증가만으로재현하지못했다.** 이는순수격자효과의증명도, 용량설명전반의배제도아니다. Kernel/stride/표현경로가여전히다르고단일seed다. 보간후보는기존근거대로보존하며width/kernel grid를확장하지않는다.

## 검증

Train1–7/development8/seed42,2,129 ECG/1,854명,patient pairedbootstrap500. Bundle `checkpoints/active/encoder_capacity/20261201T084748Z`, source `38fae5c`, exit0. 38파일SHA검증;원control의전체history/tensor/예측CSV가anchor와일치했다. CPU전체재추론최대확률차이control6.00e-7/matched7.15e-7미만. Fold9/10·새앙상블·조합미실행. 단일seed,반복development,여러보조검정의한계를유지한다.

[비교](tables/comparison.csv), [paired](tables/paired_deltas.csv), [class](tables/per_class.csv), [crop](tables/robustness_paired_deltas.csv), [보조250Hz대조](tables/secondary_grid_comparison.csv), [anchor](tables/anchor.json), [CPU](tables/replay.json).

![학습과crop](tables/audit.png)
