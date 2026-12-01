# 개선 후보의 근거와 조합 우선순위

2026-12-01 갱신. 사용자의 연구 방향에 따라 **통계적으로 확정되지 않았다는 이유만으로 효과 없음으로 분류하지 않는다.** 개별 실험의 사전 primary 판정은 보존하고, 종합 모델의 후보 여부는 별도로 관리한다. 구간이 0을 포함하는 것과 동등성 입증은 다르다. 다음 분류는 순위·비용·robustness·seed 일관성을 함께 보는 연구 우선순위이며 새 유의성 검정이 아니다.

| 구분 | 후보 | 현재 근거 / 다음 사용 |
| --- | --- | --- |
| 기준으로 채택 | 전압 보존 RMS, beat CNN + mean/class-attention, two-view JS | 기존 실험의 성능 또는 crop robustness 근거. 현재 JS를 모든 새 대조의 기준으로 유지 |
| 유망한 조합 후보 | EMA .99 | 내부 3-seed AUROC/AP 이득과 fold-9 robustness 이득. Fold-9 clean AUROC/AP는 불확실. 다른 유망한 변경과 같은 학습 경로에서 재검증 |
| 유망하나 반복 확인 중 | Affine / GELU residual head | 단독 AP +.002984/+.001956. EMA 위 추가 AUROC는 +.000049/+.000069로 매우 작고 불확실하며 단독 이득이 상당 부분 겹침. **둘 다 보존**, 단독/EMA 조합의 고정3-seed 확인 중 |
| Robustness 후보 | 고정 3-crop probability average | Linear EMA clean ΔAUROC −.000038/ΔAP −.000611, 미확정. 중심±20 ms 포함 worst +.000844의 양의 구간. Forward3회 비용과 제한된 이동 범위를 명시하고 clean 개선과 구분 |
| 작은 신호, 후순위 | Ranking loss .1, 정량 특징 MLP | Ranking 3-seed AP 방향은 일관적이나 AUROC·robustness 미확정. 정량 특징은 내부 개선 후 fold-9 차이 불확실. 즉시 grid하지 않되 보조 후보로 보존 |
| 현재 구현의 추가 가치 작음 | 평균/중앙값 파형 보조 | AUROC 차이 거의 0, AP/robustness 불확실, 비용 증가. 모든 template 방법이 무효라는 뜻은 아님 |
| 현재 구현에서 손실 확인 | Temporal multi-scale, coarse readout, masked waveform 초기화, 조합 가중 BCE | 특정 class 또는 전체/offset 성능 손실, 이득 대비 비용·tradeoff 불리. 구조/목적을 바꾸는 새 근거 없이 그대로 조합하지 않음 |
| 현재 구현에서 손실 확인 | 실제 1.2초 확장 문맥 | 같은 용량 padded보다 AUROC −.003009, 최악 offset −.002459이고 두 구간 모두 음수. 원래 0.8초보다도 낮음. 길이 grid 보류. Padded−anchor의 작은 양의 신호는 미확정 |
| 현재 구현에서 손실 확인 | Binomial anti-alias | Identity보다 AUROC −.001967/worst −.001949, 두 구간 음수. TF32 정밀도 차이를 분리 검증한 뒤에도 방향 유지. Kernel grid 보류 |

근거: [연구 요약](RESEARCH_SUMMARY.md), [EMA](../experiments/active/weight_averaging/FOLLOWUP_RESULTS.md), [residual](../experiments/active/nonlinear_readout/RESULTS.md). 후보 채택을 위해 항상 AUROC 구간 하한 >0만 요구하는 이진 선별은 사용하지 않는다. 확정 주장에는 강한 근거가 필요하지만, 조합 탐색에는 효과 방향·구간·AP·안정성·비용이 합리적인 유망 후보도 포함한다.

## 남은 10–20개 실험을 사용하는 방식

실험은 한 가설의 matched comparison으로 센다. Arm/seed 수와 실제 학습 횟수는 별도 기록한다. 무작위 grid보다 새로운 입력 정보 → 규제/학습법 → 유망 요소의 작은 factorial 조합 → 고정 recipe 재현의 순서를 따른다. 각 결과를 보고 다음 대조를 정하며 사전 설계와 사후 선택을 구별한다.

확장 문맥, residual×EMA, anti-alias, 고정3-crop 대조를 완료했다. 현재는 residual 단독/조합을3-seed로 확인하고 있다. 이후 고정 recipe의 fold-9 확인과 새로운 표현 학습 후보 중 근거가 높은 쪽을 정한다. 단독 개선량을 더해 조합 성능을 예상하지 않는다. Test를 본 뒤 recipe를 바꾸는 과정은 최종 평가로 부르지 않는다.
