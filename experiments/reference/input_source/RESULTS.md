# 고정 모델의 100 Hz 입력 교체 결과

2026-12-01. 직접500→100 Hz로 바꿨을 때 **AUROC +.000120 [−.000114,+.000358], AP +.000389 [−.000156,+.000884]**로 작은 불확실한 차이였다. 현재 분석만으로250 Hz 모델과 기존100 Hz 모델 사이 점수 차이를 입력 소스의 효과라고 설명할 수 없다. 새로운 입력으로 재학습했을 때의 효과를 배제하는 결과도 아니다.

| 고정 원100 Hz 모델의 입력 | AUROC | Macro-AP | Fmax | STTC 비동반 HYP AUROC |
| --- | ---: | ---: | ---: | ---: |
| 공식100 Hz | .943000 | .854637 | .827761 | .910506 |
| 원500→100 Hz | .943121 | .855026 | .827222 | .911165 |

Class AUROC 차이는 CD−.000051/HYP+.000253/MI+.000372/NORM+.000120/STTC−.000093이며 모든 환자 paired 구간이0을 포함했다. Fmax는 sample-centric validation-tuned 지표다. 500회 bootstrap은 고정 weights의 환자 표본 불확실성이며 새로운 학습seed나 누적선택 변동을 포함하지 않는다.

[설계](README.md)대로 원control checkpoint와 train1–7 RMS, QRS, beat 수를 유지했다. Fold8 전체2,129 ECG/1,854명에서 실행했으며 원예측 CPU 오차 최대5.99e-7이다. 새100 Hz를250 Hz로 다시 올린 배열이 기존 low250 캐시와 **모든 validation record에서 bit-identical**임을 검증했다. 원자료·train 캐시를 바꾸지 않았고 학습/조합/새fold9·10 평가는 하지 않았다.

따라서 source 변환만을 새 기본 전처리로 채택하지 않는다. 250 Hz 경로의 초기 점수 신호는 encoder/표본 격자·학습 초기화가 남은 설명 후보이며, 추가 검증 없이 높은 숫자를 baseline 개선으로 발표하지 않는다. 외부 표현과 사전 고정한 pooling 탐색을 우선한다.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [검증](tables/verification.json). 전체 예측과 약102MB 파생 배열은 `outputs/reference/input_source`에 보존했다. 이는 탐색적 input sensitivity 검사이며 full retraining ablation과 구분한다.
