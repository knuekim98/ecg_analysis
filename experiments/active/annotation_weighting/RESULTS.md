# 주석 확신도 가중 결과

2026-12-01. **낮은 확신도의 양성 기여를 절반으로 줄이는 현재 설정은 중단한다.** 원 BCE보다 AUROC/AP와 최악 offset이 낮았고, class별 총 기여를 맞춘 대조에서도 개별 확신도 정보의 이득은 없었다. 주석 확신도와 오류의 연관이 곧 downweighting의 유효성을 뜻하지 않았다.

## 3조건 비교

[설계](README.md): 원 class-attention+JS1/215,461parameters, seed42, train1–7/val8, 같은 초기화·crop·batch, float32/TF32 off. Label은 변경하지 않았다. Class-mean과 confidence의 class×target 총 가중치를 맞추고, validation은 항상 unweighted BCE로 선택했다. Fold8 2,129 ECG/1,854명 전체에서 비교했다.

| 학습 가중 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 시간 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 원 BCE | .943000 | .854637 | .827761 | .939758 | 18/23 | 176.8초 |
| Class-mean | .941553 | .852590 | .828526 | .938247 | 16/21 | 160.6초 |
| 개별 confidence | .940129 | .848747 | .826160 | .937171 | 13/18 | 142.9초 |

Primary **confidence−class-mean ΔAUROC −.001425 [−.003088,+.000219]**, ΔAP −.003844 [−.008059,+.000238]. 구간은 0을 포함하므로 개별 주석 정보가 반드시 해롭다고 확정하지는 않지만, 채택할 양의 방향은 없다.

필수 원 BCE 대비는 **ΔAUROC −.002872 [−.004406,−.001348]**, **ΔAP −.005890 [−.009957,−.001789]**, **최악 offset −.002587 [−.004162,−.000871]**로 손실이 확인됐다. Class-mean−control은 AUROC −.001447 [−.003181,+.000017], AP −.002047 [−.005573,+.001032]였다. 모두 500회 환자 paired 탐색 구간이다.

## HYP와 낮은 확신도 사례

Confidence−control의 HYP AUROC는 **−.008838 [−.013806,−.003109]**였다. Confidence−class-mean에서도 HYP −.005694 [−.010561,−.000382]였다. STTC 비동반 HYP는 .910506→.902331→.891400으로 악화됐다. 다른 class의 control 대비 AUROC 점 변화도 모두 음수지만 각 구간은0을 포함했다. Secondary class 구간은 다중 비교 보정하지 않았다.

각 confidence 양성 집단을 공통 전체 negative와 비교한 기술 통계:

| 양성 집단 | 양성 수 | Control AUROC | Class-mean AUROC | Confidence AUROC |
| --- | ---: | ---: | ---: | ---: |
| HYP 낮음 | 107 | .900686 | .901837 | .882829 |
| HYP 높음 | 161 | .943916 | .937918 | .941072 |
| MI 낮음 | 209 | .896063 | .900072 | .893907 |
| MI 높음 | 329 | .974383 | .974498 | .974597 |

특히 낮은 확신도 HYP의 순위 성능이 떨어졌다. 이 하위집단 표는 별도 CI 없는 탐색적 기술 통계이며 집단 간 prevalence가 다르므로 AP를 단순 순위화하지 않는다. CD 낮은 확신도 양성9건, STTC unknown10건 등 작은 support는 [원표](tables/confidence_slices.csv)에 표시했다.

이 결과가 낮은 확신도 라벨이 더 정확하다는 증거는 아니다. 어려운 실제 형태까지 함께 약화했을 가능성이 있지만 라벨의 인과적 정확도를 측정한 실험이 아니다. 확신도를 모델 입력으로 넣거나 높은 확신도 validation만 골라 headline 점수를 계산하지 않았다.

## 결정과 검증

현재 .5/80 recipe의 계수 grid·추가 seed·조합을 중단한다. 원 BCE와 전체 train cohort를 유지한다. [주석 감사](../../reference/annotation_audit/RESULTS.md)의 관찰 연관과 이번 학습 개입의 손실을 함께 보고한다. 모든 noise-aware 학습법의 무효를 뜻하지 않는다.

Bundle `checkpoints/active/annotation_weighting/20261201T053735Z`, source `5f8479a`, exit0. 52파일 SHA 확인, CPU 확률 재현 최대 **6.55e-7**. Train 메타데이터에서 weight 배열·정규화·class×target 통계를 재계산해 저장 설정과 일치함을 확인했다. Control의 score와 best epoch는 기존 IEEE control을 재현했다. Fold9/10 미사용.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [CPU 재현](tables/replay.json).

![학습과 이동 민감도](tables/audit.png)
