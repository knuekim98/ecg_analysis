# BCE + ranking loss: 내부 fold-8 대조 결과

후속 완료: 사용자가 허용한 [3-seed 확인 결과](REPRO_RESULTS.md)는 평균 AUROC +0.000234/AP +0.000664이나 구간에 0을 포함했다. 이 문서는 seed 42 한 쌍의 결과와 당시 결정을 보존한다.

2026-12-01. [사전 설계](README.md)에 따라 두 조건을 Vast RTX 3090에서 학습했다. **Macro-AUROC/AP 점 추정은 소폭 높아졌지만 차이의 구간에 0이 포함돼 진행 기준을 통과하지 못했다. Fold-9 확인 학습은 하지 않으며 기존 two-view JS를 유지한다.**

## 실행과 비교 조건

- 결과: `checkpoints/active/ranking_loss/20261130T205120Z`, source `2487e8d5f8b788699067391e31c351c4c98d44c2`.
- Folds 1–7: 14,955 ECG / 12,969명 학습. Fold 8: 2,129 ECG / 1,854명 검증. 공통 RMS 0.23306422 mV는 folds 1–7에만 적합했다.
- 같은 JS 모델, 215,461 parameters, 초기 state SHA-256 일치. Seed 42 / batch 128 / LR 3e-4 / AdamW / two-view JS weight 1. 추가 ranking weight만 0 대 0.1이다. 새 waveform cache·추가 head·정량 특징은 사용하지 않았다.
- 두 조건 모두 **best epoch 18 / early stop 23**. 원래 crop의 validation BCE로 선택했고 결과 확인 후 checkpoint 선택 기준이나 계수를 변경하지 않았다.
- PyTorch 2.14.1+cu130, FP32, workers 2, CPU threads 4. 원격 종료 코드 0, 38개 다운로드 파일의 SHA-256 검증 완료.

## 주 결과

| 지표 | JS 대조군 | JS + ranking 0.1 | 차이 |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.943006 | 0.943181 | +0.000175 |
| Macro-AP | 0.854651 | 0.854933 | +0.000282 |
| Validation BCE | 0.243279 | 0.243570 | +0.000291 |
| 최악 offset AUROC | 0.939753 | 0.940009 | +0.000256 |
| Sample-centric Fmax | 0.827717 | 0.830830 | +0.003112 |
| 학습 시간 | 186.45초 | 190.33초 | +3.88초 |

환자 paired bootstrap 500회, ranking−control:

| 지표 | 차이 | 95% 구간 |
| --- | ---: | --- |
| Macro-AUROC | +0.000175 | **[−0.000450, +0.000809]** |
| Macro-AP | +0.000282 | **[−0.001169, +0.001948]** |
| 최악 offset AUROC | +0.000256 | [−0.000491, +0.000951] |
| 평균 nonzero-offset AUROC | +0.000280 | [−0.000253, +0.000801] |
| Matched-zero→최악 offset 하락폭 | −0.000093 | [−0.000634, +0.000368] |

AUROC 구간 하한 >0 및 AP 점 추정 비감소를 요구한 사전 기준 중 AUROC 조건을 충족하지 못했다. BCE는 낮을수록 좋은데 약간 높아졌다. Fmax는 각각 validation에서 threshold를 선택한 sample-centric 지표로 **micro-F1이 아니다**. Fmax 상승만으로 이번 모델을 채택하지 않는다. 이 내부 fold-8 수치를 기존 fold-9 0.932091보다 높은 성능으로 비교해서는 안 된다.

하락폭 차이는 음수가 작은 하락을 의미하지만 구간에 0이 포함됐다. 이번 crop 이동 평가에서도 확정적 개선은 없다. 원래 crop와 matched-zero crop은 token 집합이 달라 수치를 구별한다. 합성 crop 이동 결과가 실제 QRS 검출 실패나 임상 robustness 전체를 측정하는 것은 아니다.

![내부 fold-8 학습 곡선과 crop 이동 성능](../../../reports/figures/ranking_internal.png)

## 클래스별 관찰과 학습

| 클래스 | 대조군 AUROC | Ranking AUROC | 차이 | AP 차이 |
| --- | ---: | ---: | ---: | ---: |
| CD | 0.940355 | 0.941175 | +0.000819 | +0.000352 |
| HYP | 0.926668 | 0.927521 | +0.000852 | +0.001545 |
| MI | 0.943959 | 0.943877 | −0.000082 | −0.000697 |
| NORM | 0.957741 | 0.957387 | −0.000354 | −0.000312 |
| STTC | 0.946306 | 0.945945 | −0.000361 | +0.000523 |

클래스별 AUROC 차이의 구간은 모두 0을 포함한다. CD/HYP의 작은 양의 점 차이와 MI/NORM/STTC의 음의 점 차이가 섞여 있으며 HYP 약점 해결이나 일관된 순위 개선을 주장할 수 없다.

Best epoch 18에서 train ranking 항은 0.121909→0.119593, train BCE는 0.224509→0.223090이었다. 두 train 구성 항은 낮아졌지만 validation BCE는 개선되지 않았다. 두 조건 모두 같은 epoch에서 최적 checkpoint가 선택돼 이번 차이를 학습 기간 차이로 설명할 근거도 없다. 총 학습 시간은 약 **376.8초(6.3분)**이며 평가·전송은 제외했다. Ranking 조건은 이번 실행에서 약 2.1% 더 오래 걸렸고 parameter 수는 같다.

## 결정과 범위

1. **이번 ranking weight 0.1 조합은 채택하지 않는다.** 기존 JS 기준 모델을 유지하며 사전 기준에 따라 fold-9 학습을 생략했다.
2. 같은 validation에서 계수 sweep이나 AUROC-best checkpoint 재선택으로 결과를 구제하지 않는다. 다른 surrogate나 가중치 전체가 무효라는 뜻은 아니지만 이번 결과만으로 더 넓은 loss 탐색을 정당화하지 않는다.
3. Seed 변동은 아직 측정하지 않았다. 환자 bootstrap 구간은 고정 weights에 조건부이며 누적 모델 선택 불확실성을 포함하지 않는다. Fold 8은 과거 연구에서 train 자료로 사용됐으므로 새로운 독립 test도 아니다. **Fold 9/10 평가 및 3-seed는 이번에 하지 않았다.**

전체 테스트 **114개가 통과**했다. Gradient 방향, 클래스/pair 평균, 결측 pair 처리, 안정적인 extreme logits, 두-view BN update, 동일 초기화, BCE 선택·split export·Vast dispatch를 확인했다. 로컬 CPU에서 두 checkpoint를 다시 평가한 최대 확률 오차는 control **8.68e-7**, ranking **9.34e-7**이다. Fold-8 2,129 ECG / 1,854명, labels, token 수, 원본 export와 checkpoint metadata 일치를 확인했다. 감사 원본은 `outputs/active/ranking_loss/20261130T205120Z/`의 `replay.json`과 `robustness_paired_deltas.csv`다.

집계: [비교](tables/internal_comparison.csv), [환자 paired 차이](tables/internal_paired_deltas.csv), [클래스별](tables/internal_per_class.csv), [robustness](tables/internal_robustness.csv). 재현 명령과 손실 정의는 [사전 설계](README.md)를 따른다.
