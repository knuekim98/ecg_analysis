# SAM 학습법 대조 결과

2026-12-01. **SAM .05는 AUROC/AP/Fmax에 작은 양의 신호가 있으나 확정 우위는 아니다.** 비용과 STTC tradeoff를 함께 기록하고 보조 후보로 보존한다. Radius/LR grid나 다른 개선안과의 결합은 시작하지 않는다.

## 비교

[설계](README.md): 원 class-attention+JS1/215,461parameters, train1–7/val8, seed42, 같은 초기화와 AdamW3e-4. 두 arm 모두 같은 crop의 gradient pass를2회 계산하고 BN persistent update는2회로 유지했다. Rho0 대 .05만 다르다. Fold8 2,129기록/1,854환자에서 비교했다.

| 모델 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 학습시간 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Rho0 control | .943000 | .854637 | .827761 | .939758 | 18/23 | 234.3초 |
| SAM .05 | .943666 | .858475 | .833087 | .940120 | 29/34 | 351.7초 |

Primary ΔAUROC **+.000666 [−.001672,+.002749]**, ΔAP **+.003838 [−.001394,+.008699]**, worst offset **+.000362 [−.001832,+.002834]**. 환자 대응500회 탐색 구간은 모두0을 포함한다. HYP AUROC+.001987/MI+.001731의 양의 방향과 STTC−.001438의 반대 방향이 있지만 각class 구간도0을 포함한다. STTC 비동반 HYP는 .910506→.911851이다.

Zero→worst 하락폭은 .003290→.003546으로 약간 커졌으며 차이구간도0을 포함한다. SAM을 이동 robustness 개선으로 채택하지 않는다. ValidationBCE는 .24328→.24062로 낮아졌고Fmax도 높았지만 validation에서 정한Fmax는 독립적인 threshold 성능이 아니다.

## 구현·비용 해석

새rho0 control의 **전체 model state와 첫 pass의 epoch history가 기존1-pass IEEE control과 정확히 같았다.** [대조 검증](tables/control_bridge.json)으로 두 번째 forward 때문에 BN 통계나기준모델경로가 바뀌지 않았음을 확인했다. 양쪽 모두원위치에서AdamW/weightdecay를한번적용하며두번째gradient이후원parameter를정확히복원했다.

SAM은best29/종료34로control18/23보다늦었다. 동일최대예산·patience의recipe대조이며실제update수까지같은비교는아니다. “평탄한해때문에개선됐다”는인과설명이나같은walltime에서의우위를주장하지않는다. 두-pass control 대비1.50배, 이전1-pass175.3초 대비약2.01배시간이었다. 실행시점의공유CPU/다운로드상태차이도있어벽시계비율은정밀benchmark가아니다. 더많은gradient계산과느린수렴에비해확인된이득은작다.

현재분류는**작은성능후보·비용상후순위**다. 기존noise/EMA/residual등에누적하지않고환자수및입력대역실험을우선한다. 이한반경/seed실험이모든SAM/optimizer접근을부정하지는않는다.

## 보존

Bundle `checkpoints/active/sharpness/20261201T050517Z`, source`c3148d5`, exit0.38파일SHA확인, CPU확률재현최대6.68e-7. [비교](tables/comparison.csv), [paired](tables/paired_deltas.csv), [class](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [재현](tables/replay.json)을보존했다. Fold9/10미사용.

![학습과 이동 민감도](tables/audit.png)
