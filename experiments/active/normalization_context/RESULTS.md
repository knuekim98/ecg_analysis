# 기록별 BN과 선형 추세 제거 결과

2026-12-01. **기록별 BN 기여 조정은 현재 추가 가치가 작다. 선형 추세 제거는 AP·최악 offset의 개선 신호가 있으나 STTC 손실을 동반한 단일 seed 후보로 보존한다.** 원래 전처리를 교체하거나 두 변경을 결합하지 않는다.

| 조건 | Macro-AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 학습초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 원 A / native BN | .943000 | .854637 | .827761 | .939758 | 18/23 | 183.1 |
| Uniform weighted-moment BN | .943002 | .854639 | .827761 | .939757 | 18/23 | 190.3 |
| Record-balanced BN | .942978 | .854417 | .827478 | .939730 | 18/23 | 188.7 |
| 선형 추세 제거 / native BN | .944570 | .859150 | .829053 | .941920 | 22/27 | 292.9 |

모든 조건의 초기 tensor와 215,461개 parameter가 같다. Train1–7/development8, seed42, 기존 two-view JS와 validation BCE 선택을 유지했다. 아래 95% 구간은 환자 paired bootstrap500회이며 seed 변동·반복 development 사용·다중 비교를 해결하지 않는 탐색적 구간이다.

## BN 질문: 보류

Primary record−uniform AUROC **−.000023 [−.000259, .000194]**, AP **−.000222 [−.000911, .000453]**다. 최악 offset도 −.000027 [−.000291, .000219]로 변화가 작다. Uniform−native AUROC +.000001 [−.000006, .000008]로 구현 산술 차이는 이번 실행에서 매우 작았다.

Train의 beat 수에 따른 BN 표본 구성 차이는 존재했지만 이를 균등화해서 개선된다는 근거는 얻지 못했다. 사전에 동등성 한계를 정하지 않았으므로 동등성 입증이라고 부르지 않는다. Record-BN을 채택하거나 다른 normalization/weight grid로 확장하지 않는다.

## 추세 제거 질문: 개선 신호와 class 손실을 함께 보존

Detrend−native primary AUROC **+.001570 [−.000244, .003539]**, AP **+.004513 [.000347, .009249]**다. Fmax +.001292이며 이 값은 validation에서 threshold를 탐색한 sample-centric 지표다.

| Class | Δ AUROC [95% 구간] | Δ AP 점 추정 |
| --- | --- | ---: |
| CD | +.002617 [−.000913, .006210] | +.003722 |
| HYP | +.001901 [−.003429, .006731] | +.013112 |
| MI | **+.006734 [.002559, .011132]** | +.011281 |
| NORM | +.000808 [−.001691, .003183] | +.001012 |
| STTC | **−.004211 [−.007558, −.000645]** | −.006563 |

즉 평균 점수가 높아도 모든 superclass가 좋아지는 것은 아니다. 변화가 직접적인 기저선 제거 효과인지 학습 경로·일반화 차이인지 이 대조만으로 분리할 수 없다. Record-local 선형 변환이 lead 선형관계를 보존한다고 해서 진단 정보까지 완전히 보존한다고 주장하지 않는다. 학습 시간은 총 1.60배였으며 preprocessing과 early stopping 차이를 포함한다. 추론 parameter 증가는 없다.

최악 offset AUROC 차이는 **+.002161 [.000040, .003664]**지만 nonzero 평균 +.001446 [−.000310, .003263], matched-zero→worst 하락폭 차이 −.000590 [−.001530, .000834]는 불확실하다. 하한이 작은 500회 탐색 구간을 확정적 robustness 개선으로 과장하지 않는다. Offset0은 모든 이동에 공통으로 사용 가능한 token을 쓰므로 전체 clean과 점수가 조금 다르다.

| 동일 합성 스트레스 | 원 A AUROC | 추세 제거 AUROC | Δ AUROC [95% 구간] |
| --- | ---: | ---: | --- |
| Gaussian .02mV | .942719 | .944254 | +.001535 [−.000326, .003501] |
| Baseline .05mV | .942214 | .943451 | +.001236 [−.000903, .003247] |

오염 상태의 절대 점수는 높지만 clean 대비 하락폭은 오히려 Gaussian에서 +.000035, baseline에서 +.000333 커졌으며 두 구간 모두 0을 포함했다. 따라서 **기저선 스트레스에 특이적으로 강해졌다는 근거는 없다.** 기존 느린 기저선 증강과 이 전처리는 서로 다른 단독 후보이며 조합하지 않았다.

## 후속 우선순위와 검증

BN은 종료/후순위다. 추세 제거는 MI/HYP·AP 신호와 STTC 손실을 함께 보존하며 자동 채택하지 않는다. 후보를 더 좁힐 때는 같은 설정의 추가 seed로 STTC 손실이 반복되는지 먼저 확인할 수 있다. 현 단계에서 cutoff·다항 차수·필터 grid 또는 다른 유망 요소와의 조합은 수행하지 않는다. Clean 전체 AUROC가 미확정인 사실을 AP의 양의 구간으로 바꾸어 보고하지 않는다.

Bundle `checkpoints/active/normalization_context/20261201T090607Z`, 학습 source `e66d302`, exit0. 50파일 SHA 검증, 4개 모델의 전체 validation CPU 재추론 최대 확률 차이 1.88e−6 미만. Native 대조는 기존 A의 **전체 history·모든 weight tensor·예측과 정확히 일치**했다. QRS cache hash, 같은 초기화·RMS·환자/ECG/label 순서, corrected waveform의 offset 적용을 검사했다. Raw cache는 수정하지 않았다. 새 fold9/10·앙상블·조합 미실행.

[설계](README.md), [비교](tables/comparison.csv), [class](tables/class_metrics.csv), [paired](tables/paired_deltas.csv), [offset](tables/robustness_paired_deltas.csv), [스트레스와 하락폭](tables/stress_paired_deltas.csv), [검증](tables/verification.json).
