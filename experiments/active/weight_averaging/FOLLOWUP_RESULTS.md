# EMA 후속: fold-9 확인과 decay 민감도

2026-12-01. [사전 설계](FOLLOWUP_PROTOCOL.md)에 따라 기존 **EMA 0.99를 fold 9에서 먼저 확인**하고, **0.9·0.99·0.999 민감도는 내부 fold 8의 세 seed**에서 별도로 비교했다. Fold 9의 결과로 decay를 선택하지 않았다.

## Fold-9 확인

Folds 1–8의 17,084 ECG로 학습하고 fold 9의 2,146 ECG/1,917명에서 검증했다. 한 seed-42 JS 최적화 경로에서 online과 EMA 0.99를 생성했다. 모델·입력·optimizer·JS·BN 정책·checkpoint 선택 규칙은 이전 고정 대조와 같다. Train-only RMS는 folds 1–8에 맞춰 적합했다.

| 지표 | Online JS | EMA 0.99 | EMA − online |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.932089 | 0.933316 | +0.001228 |
| Macro-AP | 0.826145 | 0.826186 | +0.000041 |
| Validation BCE | 0.264817 | 0.265564 | +0.000747 |
| 최악 offset AUROC | 0.928893 | 0.930837 | +0.001944 |
| Sample-centric Fmax | 0.812495 | 0.813791 | +0.001297 |
| STTC 비동반 HYP AUROC | 0.877649 | 0.881380 | +0.003731 |

환자 paired bootstrap 500회에서 AUROC 차이의 95% 구간은 **[−0.000082,0.002712]**, AP는 **[−0.003894,0.003665]**였다. AUROC 점수는 높았지만 사전 조건인 구간 하한 >0을 충족하지 못했다. Fold-8의 반복된 AP 개선도 이 확인 fold에서는 거의 없어졌다. BCE는 조금 높았다. 따라서 내부 결과를 fold 9에 그대로 일반화하거나 공식 기준 모델을 EMA로 교체하지 않는다. 작은 이득이 없다는 등가성 결론도 아니다.

**Crop robustness에는 별도 이득이 남았다.** EMA−online의 최악 offset AUROC는 +0.001944 [0.000619,0.004089], 비영 offset 평균은 +0.001900 [0.000548,0.003252]였다. Matched-zero에서 최악 offset까지의 하락폭도 0.003145→0.002430으로 줄었고, 하락폭 차이는 −0.000715 [−0.001897,−0.000017]이었다. 이 500회 구간의 상한은 0에 매우 가까우며 한 seed에 조건부다. Original crop 성능과 matched-token 하락폭을 구분한다. Robustness의 양성 결과를 보존하되 primary AUROC 기준 실패를 사후 다른 기준으로 덮지 않는다. 이는 합성 crop 이동 검사이지 임상 robustness 평가가 아니다.

| 클래스 | Δ AUROC | AUROC 차이 95% 구간 | Δ AP |
| --- | ---: | --- | ---: |
| CD | +0.000652 | [−0.001969,0.003344] | +0.001833 |
| HYP | +0.000642 | [−0.004215,0.005670] | −0.008396 |
| MI | +0.002249 | [−0.000433,0.004806] | −0.000127 |
| NORM | +0.000948 | [−0.000782,0.002782] | +0.001177 |
| STTC | +0.001648 | [−0.000296,0.003784] | +0.005719 |

모든 클래스의 AUROC 점 차이는 양수지만 구간은 모두 0을 포함한다. CD/NORM/STTC의 AP 상승이 HYP/MI의 하락과 상쇄됐다. HYP AP는 0.677753→0.669357로 낮아졌으므로 HYP 약점이 해결됐다고 보지 않는다. 클래스별 구간은 다중 비교 보정 없는 기술적 분석이다.

공유 학습은 **20 epoch/202.09초**였고 online best 15, EMA best 20이었다. EMA는 다시 허용 예산의 마지막 epoch에서 선택됐다. 이번에는 이를 보고 학습 기간을 연장하지 않았다. 서로 다른 epoch의 각 BCE-best를 비교했으며, AP나 AUROC로 사후 checkpoint를 바꾸지 않았다. 기존 fold-9 JS AUROC 0.932091과 이번 online 0.932089는 매우 가깝지만 공식 대조는 이번 동일 경로의 online이다.

## 내부 fold-8 decay 민감도

Folds 1–7의 14,955 ECG로 학습하고 fold 8의 2,129 ECG/1,854명에서 평가했다. Seeds 42/43/44 각각의 한 경로에서 online과 세 EMA를 동시에 만들었다. 아래는 **seed별 지표의 평균 ± 표본 SD**이며 예측 ensemble이 아니다. SD는 환자 불확실성 구간과 다르다.

| 출력 | Macro-AUROC | Macro-AP | 최악 offset AUROC | Fmax | BCE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online JS | 0.942974 ± 0.000027 | 0.855512 ± 0.001113 | 0.939664 ± 0.000402 | 0.828727 | 0.243040 |
| EMA 0.9 | 0.944197 ± 0.000417 | 0.858962 ± 0.000562 | 0.940923 ± 0.000810 | **0.832585** | 0.239724 |
| EMA 0.99 | **0.944812 ± 0.000270** | **0.860391 ± 0.001035** | **0.941756 ± 0.000368** | 0.832054 | **0.239265** |
| EMA 0.999 | 0.938571 ± 0.002224 | 0.843481 ± 0.006211 | 0.935419 ± 0.002215 | 0.815896 | 0.273027 |

0.99는 세 seed 모두 0.9보다 AUROC/AP/최악 offset 점수가 높았다. 0.9도 online보다 세 지표가 모두 높았고 가까운 대안이었다. Fmax는 오히려 0.9가 평균 +0.000531 높았으며 seed 42/43에서 높았다. Fmax의 작은 차이로 primary ranking 지표의 결론을 바꾸지 않는다. 0.999는 세 seed 모두 online보다 낮았다. 이 내부 평균을 fold-9 수치와 직접 비교하지 않는다.

| 비교 | Δ AUROC (환자+seed 95% 구간) | Δ AP (환자+seed 95% 구간) |
| --- | --- | --- |
| 0.9 − 0.99 | −0.000615 [−0.001419,0.000218] | −0.001429 [−0.003798,0.000756] |
| 0.999 − 0.99 | −0.006241 [−0.008959,−0.003886] | −0.016910 [−0.023543,−0.010792] |

동일 환자와 paired seed를 함께 재표집한 1,000회 구간이다. **0.9와 0.99의 우열은 평균 차이만으로 확정할 수 없다.** Seed를 고정한 환자-only 분석에서는 0.9−0.99 AP 구간이 [−0.002707,−0.000104]였지만 seed 변동을 추가하면 0을 포함한다. 0.999−0.99는 두 지표의 구간 모두 음수였다. 다중 비교 보정 없는 민감도 분석이며 세 seed만으로 seed 분포를 충분히 추정한 것도 아니다.

0.99−online의 최악 offset 차이는 seed 42/43/44에서 +0.002221/+0.001947/+0.002107로 각 환자 구간 모두 양수였다. 그러나 **matched-zero 대비 하락폭 감소 구간은 세 seed 모두 0을 포함**하고 seed 43에서는 하락폭이 조금 커졌다. 0.9−0.99 최악 offset 차이는 모두 음수였지만 구간 전체가 음수인 것은 seed 44뿐이었다. 0.999−0.99의 최악 offset 차이는 모든 seed에서 구간 전체가 음수였으나, 하락폭 차이는 모두 0을 포함했다. 낮은 이동 후 절대 점수를 큰 위치 민감도 자체와 혼동하지 않는다.

클래스별 평균에서 0.9의 MI AUROC는 0.99보다 +0.000013으로 거의 같고 나머지 네 클래스는 낮았다. 0.999는 다섯 클래스 모두 0.99보다 낮았으며 HYP 평균 AUROC/AP는 0.927741/0.729409→0.915692/0.685636으로 가장 큰 하락이었다. 이는 내부 fold-8 결과다. Fold 9에서 EMA의 HYP AP가 낮아진 사실까지 고려하면 HYP 약점을 해결한 방법으로 보고할 수 없다.

![내부 fold-8의 seed별 EMA decay 민감도](../../../reports/figures/ema_decay.png)

### 시간 규모와 선택 epoch

| Decay | 반감기 (step / epoch) | Best epoch (42 / 43 / 44) | 마지막 허용 epoch 선택 | Best에서 첫 update 비중 |
| --- | --- | --- | ---: | --- |
| 0.9 | 6.58 / 0.056 | 22 / 25 / 18 | 1/3 | 사실상 0 |
| 0.99 | 68.97 / 0.589 | 23 / 21 / 23 | 2/3 | 약 10⁻¹²–10⁻¹¹ |
| 0.999 | 692.80 / 5.921 | 23 / 25 / 23 | 3/3 | 6.78% / 5.36% / 6.78% |

각 epoch는 117 optimizer step이고 공유 종료는 23/25/23 epoch, online best는 18/20/18이었다. 0.999에서는 첫 optimizer update 직후 복사한 state의 계수 `d^(updates−1)`가 끝까지 상당히 남았다. 초기 random state 자체를 복사한 것은 아니다. 현재의 시작 시점·online patience 예산·BN buffer 평균을 함께 적용한 느린 EMA가 지연됐다는 해석과 맞지만, **이 계수가 낮은 성능의 원인임을 분리해 입증한 것은 아니다.** 더 긴 학습이나 BN 재적합을 비교하지 않았으므로 모든 0.999 EMA가 나쁘다는 결론도 아니다.

0.99도 예산 경계에서 선택된 seed가 있지만 추가 epoch나 decay를 이번 결과에 맞춰 탐색하지 않는다. Weight와 floating BN buffer를 같은 계수로 평균했기 때문에 weight 평균만의 효과와 BN 효과도 분리할 수 없다.

## 검증·비용·보존

- 원격 실행은 exit 0으로 끝났다. 새 공유 경로는 **4개/14 checkpoint**, 합계 **952.87초(15분 53초)**다. Fold-9 202.09초와 decay seed 42/43/44의 238.16/267.18/245.44초를 한 번씩 더했다. Shadow update와 매 epoch 검증은 포함하며 후처리·bootstrap·전송은 제외한다.
- Source는 `3facb2cafd32aabc77d320d1ee02b16b1edfe366`, 결과는 `checkpoints/active/weight_averaging/20261130T231605Z/`다. UTC run 이름과 보고일의 한국 시간 날짜는 구분한다. Python 3.12.16/PyTorch 2.14.1+cu130/RTX 3090/FP32/workers 2/CPU threads 4를 유지했다. Cache를 새로 만들지 않았다.
- SFTP 압축 묶음 전송 후 **231개 파일**을 원격 SHA-256과 대조했다. 기존 known-host 확인과 경로·덮어쓰기 검사를 유지했다. 재현용 도구에 `--action fetch --sftp`를 추가해 느리거나 끊기는 Windows SSH 스트리밍의 대안을 제공한다.
- 새 decay의 **online·0.99 여섯 checkpoint**를 이전 `20261130T223142Z`와 비교했다. 초기/최종 online state hash, 공통 학습 이력, 선택된 tensor와 export 예측이 정확히 같았다. 추가 shadow 검증이 원래 경로를 바꾸지 않았다. 같은 세 seed의 재실행이므로 이전 결과와 합쳐 6-seed라고 보고하지 않는다.
- 공통 검증 **133개 통과**. 실제 데이터에서 split/정규화/ECG ID/label/token/protocol, seed별 공유 이력·업데이트 수, 요약 평균/SD와 공유 시간 합계도 확인했다. **14개 checkpoint 모두 로컬 CPU에서 재추론했고 GPU export 대비 최대 확률 오차는 1.012×10⁻⁶**이었다(허용 2×10⁻⁵). [검증 기록](tables/followup_verification.json)에 보존한다.

보고용 원본은 [fold-9 지표](tables/confirmation_comparison.csv), [환자 구간](tables/confirmation_paired_deltas.csv), [fold-9 robustness](tables/confirmation_robustness.csv), [decay seed별](tables/decay_per_seed.csv), [평균/SD](tables/decay_model_summary.csv), [환자·seed 구간](tables/decay_bootstrap.csv), [decay robustness](tables/decay_robustness.csv), [클래스별](tables/decay_per_class.csv), [사전 조건 판정](tables/followup_decision.json)이다. 판정 JSON의 `selected_decay=.99`는 확인 전에 고른 값이라는 뜻이며 최종 채택을 의미하지 않는다.

## 결정과 다음 주제

**JS를 공식 기준으로 유지하고 EMA 추가 탐색은 마무리한다.** 0.99의 내부 반복 이득과 fold-9 crop robustness 개선은 보고할 결과다. 다만 fold-9 원래 위치 AUROC는 확정되지 않았고 AP는 거의 같으므로 성능 향상 모델로 전면 교체할 근거는 부족하다. Fold 9도 이미 개발에 사용한 자료이며 독립 test로 부르지 않는다. Fold 10은 열지 않았다.

다음은 기존 계획의 **5-superclass 조합별 제한 가중 BCE 대조**다. [분포·오류 분석 및 설계](../class_balance/README.md)를 작성했다. Train NORM 단독 6,354건/HYP 단독 351건, HYP 단독의 높은 검증 BCE를 출발점으로 삼되, 조합 간 난이도·prevalence 차이가 있어 불균형의 인과 효과나 재가중의 성공을 단정하지 않는다. 기존 online JS와 입력을 유지하고 BCE에만 train-only bounded weight를 주는 두 조건을 내부 fold 8에서 먼저 비교할 계획이다. 이번에는 사전 분석과 설계까지 진행했으며 새 재가중 모델은 아직 구현·학습하지 않았다.
