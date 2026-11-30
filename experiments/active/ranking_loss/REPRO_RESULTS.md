# Ranking weight 0.1: 3-seed 후속 결과

2026-12-01. **AP는 세 seed 모두 높았지만 AUROC·crop robustness의 개선 방향은 일치하지 않았다. 평균 차이의 구간도 0을 포함하므로 기존 two-view JS를 유지한다.** 작은 양의 신호를 보존하되, 이번 결과로 계수 grid나 fold-9 확인 학습을 시작하지 않는다.

## 왜 이 실험을 했는가

[첫 seed 결과](RESULTS.md)는 AUROC/AP/최악 offset의 점 추정이 모두 조금 높았다. 계수를 탐색하기 전에 같은 효과가 초기화·shuffle·jitter seed를 바꾸어도 반복되는지 확인했다. 사용자가 허용한 후속 범위에서 [사전 설계](REPRO_PROTOCOL.md)를 기록하고 **weight 0.1을 고정한 paired 3-seed 대조**를 수행했다. 원래 seed 42 두 모델을 재사용하고 seed 43/44의 control·ranking을 새로 학습했다.

## 비교 조건과 실행

- 결과 묶음: `checkpoints/active/ranking_loss/20261130T212057Z/seed42|seed43|seed44`.
- 새 실행 source: `b0f40a9f64d1a0fa27291eab82d16b864ed5ae40`. Seed 42 원본은 `20261130T205120Z`, source `2487e8d5f8b788699067391e31c351c4c98d44c2`다. 학습 관련 13개 파일이 원본과 같은지 검사하고 원본 묶음의 파일 hash를 보존했다.
- Folds 1–7 학습: 14,955 ECG / 12,969명. Fold 8 검증: 2,129 ECG / 1,854명. 공통 RMS 0.23306422 mV는 해당 train subset에만 적합했다.
- 같은 215,461-parameter class-attention, two-view BCE + JS에 ranking weight만 0 대 0.1. 각 seed 내 초기 state hash 일치, seed 간 초기 state는 서로 다르다. 모델·입력·cache·분할·BCE checkpoint 선택은 변경하지 않았다.
- Batch 128, AdamW LR 3e-4 / weight decay .01, JS weight 1, 최대 40 epoch / patience 5, jitter ±4 samples. RTX 3090, PyTorch 2.14.1+cu130, FP32, workers 2 / CPU threads 4를 유지했다.
- 새 학습은 **4회, 합계 763.1초(12.7분)**였다. 평가·전송은 제외한 시간이다. Seed 42 학습까지 포함한 6개 모델의 원래 학습 시간 합계는 1,139.9초지만 이번에 seed 42를 다시 학습하지 않았다.

## Seed별 결과

모든 차이는 ranking − control이다. 아래는 개별 seed의 지표이며 예측을 평균한 ensemble 결과가 아니다.

| Seed | Control AUROC | Ranking AUROC | Δ AUROC | Δ AP | Δ 최악 offset AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 (재사용) | 0.943006 | 0.943181 | +0.000175 | +0.000282 | +0.000256 |
| 43 | 0.942953 | 0.942797 | −0.000156 | +0.000126 | −0.000540 |
| 44 | 0.942969 | 0.943652 | +0.000683 | +0.001584 | +0.000939 |
| 평균 | **0.942976** | **0.943210** | **+0.000234** | **+0.000664** | **+0.000218** |

신규 seed 43/44만의 평균 차이는 AUROC +0.000263, AP +0.000855다. 첫 seed를 빼도 평균 부호는 양수지만 두 seed의 AUROC·robustness 부호는 다르다. Seed 44에서 가장 큰 상승이 있었고, 이를 다른 seed에도 반복되는 개선으로 해석하지 않는다.

| 지표 | Control 평균 ± seed SD | Ranking 평균 ± seed SD | 평균 paired 차이 ± SD |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.942976 ± 0.000027 | 0.943210 ± 0.000428 | +0.000234 ± 0.000423 |
| Macro-AP | 0.855514 ± 0.001107 | 0.856178 ± 0.001884 | +0.000664 ± 0.000801 |
| Validation BCE | 0.243042 ± 0.000217 | 0.242858 ± 0.000882 | −0.000184 ± 0.000696 |
| 최악 offset AUROC | 0.939663 ± 0.000400 | 0.939881 ± 0.000364 | +0.000218 ± 0.000740 |
| Sample-centric Fmax | 0.828713 ± 0.002297 | 0.830940 ± 0.000567 | +0.002227 ± 0.001748 |

SD는 3개 seed의 표본 표준편차(ddof=1)이며 신뢰구간이 아니다. Control AUROC의 작은 SD를 일반적인 안정성으로 확정할 수 없다. Fmax는 각 validation에서 threshold를 고른 sample-centric 값이며 micro-F1이 아니다. 평균 BCE 하락은 seed 44의 개선이 주도했고 seed 42/43에서는 BCE가 조금 높아졌다.

클래스별 평균 차이는 다음과 같다. CD/HYP의 AP는 세 seed 모두 높았지만 MI/STTC의 AUROC는 세 seed 모두 낮았다. 전체 macro 상승 안에서도 클래스별 손익이 섞여 있다. 아래는 기술 통계이며 클래스별 평균 효과가 확정됐다는 뜻은 아니다.

| 클래스 | 평균 Δ AUROC | 평균 Δ AP |
| --- | ---: | ---: |
| CD | +0.001399 | +0.001293 |
| HYP | +0.000693 | +0.002774 |
| MI | −0.000359 | +0.001089 |
| NORM | −0.000387 | −0.000620 |
| STTC | −0.000177 | −0.001217 |

## 불확실성과 해석

같은 환자를 두 조건·모든 seed에 공통으로 재표집했다. 이중 재표집에서는 seed도 paired 모델 단위로 3개 복원추출했다. 각 구간은 1,000회 bootstrap의 percentile 95% 구간이다.

| 평균 차이 | 점 추정 | 환자 재표집, 세 seed 고정 | 환자 + seed 재표집 |
| --- | ---: | --- | --- |
| Macro-AUROC | +0.000234 | [−0.000458, +0.000960] | **[−0.000748, +0.001488]** |
| Macro-AP | +0.000664 | [−0.000982, +0.002491] | **[−0.001375, +0.003548]** |

![Seed별 차이와 평균 차이의 구간](../../../reports/figures/ranking_repro.png)

그림의 개별 seed 구간은 환자 bootstrap 500회, 평균 구간은 환자+seed bootstrap 1,000회다. **세 seed 모두 AP가 높았다는 것은 유효한 관찰이지만 동일 환자 집합의 반복이므로 세 개의 독립적인 환자 검증이 아니다.** 작은 AP 이득을 배제하지도, 일반화된 우위를 입증했다고 보지도 않는다.

Best epoch / 종료 epoch는 seed 42에서 두 조건 모두 18/23, seed 43에서 모두 20/25였다. Seed 44는 control 18/23, ranking 16/21로 서로 달랐다. 항상 원래 crop의 validation BCE로 선택했다. AUROC 상승을 순수한 loss 항의 고정-epoch 효과로 분해한 실험은 아니다.

최악 offset은 같은 token을 유지한 0/±20/±40 ms AUROC의 최솟값이다. 세 seed 중 두 개에서 높았으나 seed 43에서는 낮았다. 원래 crop와 matched-zero crop의 token 집합은 다를 수 있으며, 이 합성 위치 이동 검사로 실제 검출 실패나 임상 robustness 전체를 설명하지 않는다.

## 결정

사전 기준 중 **모든 seed의 AUROC 차이 >0**, **환자+seed AUROC 구간 하한 >0**를 충족하지 못했다. AP 및 최악 offset의 평균 비감소/2-seed 비감소 조건은 통과했지만 전체 조건은 미달이다.

1. 기존 JS를 기준 모델로 유지한다. Ranking 0.1은 작은 AP 개선 가능성이 있는 탐색 결과로 보존한다.
2. 즉시 계수 grid, best-AUROC checkpoint 재선택, fold-9 확인으로 확대하지 않는다. 이번 고정 설정의 후속 확인은 여기서 마친다. 모든 ranking surrogate가 무효라는 뜻은 아니다.
3. 다음 후보는 학습 경로 평균화(EMA/SWA 등)처럼 입력·구조와 독립적인 축을 검토할 수 있지만 아직 구현·실행한 실험은 아니다. 현재 결과만으로 우위를 예상하지 않는다.

이번 실험은 내부 fold 8만 사용했으며 **fold 9/10 학습·평가는 실행하지 않았다**. Fold-8 평균을 기존 fold-9 0.932091과 직접 비교하지 않는다. Seed 42 관측이 후속 선택에 쓰였고 fold 8도 누적 개발 자료다. 세 seed의 탐색적 SD/bootstrap은 이런 선택 편향이나 새로운 기관의 분포 차이를 제거하지 못한다. Baseline 전체의 3-seed 재현 확인은 별도로 보류 상태다.

## 검증과 결과 파일

원격 종료 코드 0. 다운로드한 **118개 파일의 SHA-256**을 원격 원본과 대조했고, 재사용 seed 42의 **38개 파일**은 이전 로컬 원본과도 모두 일치했다. 전체 테스트 **119개 통과**: seed 전달, 재사용 파일 보호, 학습 source 고정 검사, seed+환자 paired 집계, 원격 실행 연결을 포함한다.

여섯 checkpoint를 로컬 CPU에서 다시 평가했다. 모든 seed의 split/ECG ID/label/token 수와 checkpoint·export metadata가 일치했고 최대 확률 오차는 **9.34e-7**이었다. 각 seed의 crop robustness 환자 bootstrap 500회도 완료했다. 원본 감사는 `outputs/active/ranking_loss/20261130T212057Z/seed42|seed43|seed44/`에 남겼다. 평균·SD를 원본 seed별 표에서 다시 계산하고 그림·문서 링크를 확인했다. Checkpoint 목록은 58개 파일이며 중복 보존한 seed 42 두 파일은 새 학습으로 세지 않는다.

집계: [seed별](tables/repro_per_seed.csv), [모델 평균](tables/repro_model_summary.csv), [paired 평균 차이](tables/repro_delta_summary.csv), [bootstrap](tables/repro_bootstrap.csv), [클래스별](tables/repro_per_class.csv), [seed별 paired 구간](tables/repro_paired_deltas.csv), [seed별 robustness](tables/repro_robustness.csv), [진행 기준](tables/repro_decision.json). 원본 weight·record별 예측·환경·hash는 위 checkpoint 묶음에 보존한다.
