# 최종 문헌 비교를 위한 대조표 초안

2026-12-01 원문 확인. 현재 연구의 fold-8/9 validation 수치를 아래 test 수치와 순위화하지 않는다. 완결된 SOTA 조사나 동일 코드 재현 결과도 아니다. 최종 후보 확정 뒤 [평가 절차](EVALUATION_PROTOCOL.md)에 따라 우리 fold-10 결과와 비용을 채워 넣는다.

| 원문 / 비교 단위 | 공개 지표 | 비교 조건과 남은 확인 |
| --- | --- | --- |
| [Strodthoff 등, 2021 benchmark의 공개 원문](https://arxiv.org/pdf/2004.13701), xresnet1d101 | Super-diag AUROC .928, sample-centric Fmax .815 | 100 Hz, 공식 1–8/9/10. 원문 버전과 출판본 표를 최종 대조. Fmax는 고정 validation threshold의 F1과 다름 |
| [IMLE-Net, SMC2021 / arXiv2022](https://arxiv.org/html/2204.05116v1), 단일 모델 | AUROC .9216, F1(Max) .8057 | 5-superclass, 100 Hz, 1–8/9/10. 이전 데이터 판본 21,430 diagnostic records. 0.5초 비중첩 sliding segment를 사용하므로 R-peak 정렬 beat와 구별. F1 구현과 normalization 범위는 코드 확인 필요 |
| [Mert 등, arXiv 2609.12803v1](https://arxiv.org/html/2609.12803v1), ECGFounder fine-tuning | AUROC .930, AUPRC .823, macro-F1 .749, micro-F1 .787 | PTB-XL1.0.3, 21,388 diagnostic records, 5-superclass multi-label, 공식 1–8/9/10. 외부 사전학습과 500 Hz 입력을 사용하므로 scratch 100 Hz 모델과 비용/정보 조건을 분리 |
| 같은 원문의 stacking 5-model ensemble | AUROC .936, AUPRC .836, macro-F1 .763, micro-F1 .795 | Validation 예측으로 meta-classifier 및 클래스별 threshold를 적합한 별도 모델군. Seed42, AP 기반 checkpoint 선택. 단일 모델/EMA weight average와 추론 비용이 다름 |

위 2026 원문은 사용자가 제시한 논문이다. 표의 AUPRC가 우리 `average_precision_score`와 같은 적분 정의인지는 최종 코드 확인 전 확정하지 않는다. Fmax, micro-F1, macro-F1을 하나의 “F1” 열로 섞지 않는다. IMLE의 Resnet101 재현 수치 역시 benchmark의 xresnet1d101 숫자와 다른 행이다.

우리 모델의 최종 보고에는 dataset/cache/label 버전, 환자별 분리, 사용 학습 데이터, 입력 Hz·길이·lead 수, QRS 전처리, 파라미터 수, seed별/평균 점수, inference 횟수, GPU·시간을 붙인다. 공개 예측 없이 논문 점수만 비교할 때는 paired significance를 주장하지 않는다. 현재 확보한 양의 신호는 높은 내부 AUROC보다 **간결한 beat 모델, 전압 보존, crop 일관성, 유망 요소 조합의 검증**에 연구 가치가 있으며, 실제 test에서의 우위는 아직 미확인이다.
