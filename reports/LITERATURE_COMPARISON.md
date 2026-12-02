# 최종 문헌 비교를 위한 대조표 초안

2026-12-02 출판본과 프리프린트를 대조했다. 2021 출판본 Table I의 super-diag. macro-AUROC와 프리프린트 Table II의 Fmax를 구분해 인용한다. 우리 모델의 공식 split 결과는 [fold 10 1차 보고서](FOLD10_BENCHMARK.md)에 정리한다.

| 원문 / 비교 단위 | 공개 지표 | 비교 조건과 남은 확인 |
| --- | --- | --- |
| Strodthoff 등, xresnet1d101 | Super-diag AUROC .928 ± .005 | 100 Hz, 공식 1–8/9/10. [2021 출판본 Table I](https://smaeland.github.io/reference-manager/pdfs/Deep_Learning_for_ECG_Analysis_Benchmarks_and_Insights_from_PTB-XL.pdf) |
| Strodthoff 등, benchmark ensemble | Super-diag AUROC .934 ± .005 | 같은 출판본 Table I. 공개 프리프린트 Table II의 Fmax는 xresnet1d101 .815, benchmark ensemble .825. [프리프린트](https://arxiv.org/pdf/2004.13701) |
| [IMLE-Net, SMC2021 / arXiv2022](https://arxiv.org/html/2204.05116v1), 단일 모델 | AUROC .9216, F1(Max) .8057 | 5-superclass, 100 Hz, 1–8/9/10. 이전 데이터 판본 21,430 diagnostic records. 0.5초 비중첩 sliding segment를 사용하므로 R-peak 정렬 beat와 구별. F1 구현과 normalization 범위는 코드 확인 필요 |
| [Mert 등, arXiv 2609.12803v1](https://arxiv.org/html/2609.12803v1), ECGFounder fine-tuning | AUROC .930, AUPRC .823, macro-F1 .749, micro-F1 .787 | PTB-XL1.0.3, 21,388 diagnostic records, 5-superclass multi-label, 공식 1–8/9/10. 외부 사전학습과 500 Hz 입력을 사용하므로 scratch 100 Hz 모델과 비용/정보 조건을 분리 |
| 같은 원문의 stacking 5-model ensemble | AUROC .936, AUPRC .836, macro-F1 .763, micro-F1 .795 | Validation 예측으로 meta-classifier 및 클래스별 threshold를 적합한 별도 모델군. Seed42, AP 기반 checkpoint 선택. 단일 모델/EMA weight average와 추론 비용이 다름 |

위 2026 원문은 사용자가 제시한 논문이다. 표의 AUPRC가 우리 `average_precision_score`와 같은 적분 정의인지는 최종 코드 확인 전 확정하지 않는다. Fmax, micro-F1, macro-F1을 하나의 “F1” 열로 섞지 않는다. IMLE의 Resnet101 재현 수치 역시 benchmark의 xresnet1d101 숫자와 다른 행이다.

문헌과 비교할 때는 데이터 버전, 입력과 QRS 전처리, ensemble에 포함된 모델 수 및 bootstrap 단위를 함께 표시한다. 문헌 수치는 공개 점 추정치와 비교하며 paired 구간은 같은 환자에 대해 예측한 우리 두 후보 사이에 적용한다.
