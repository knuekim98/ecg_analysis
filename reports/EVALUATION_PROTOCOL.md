# 최종 비교와 평가 순서

2026-12-02 사용자 승인으로 1차 보고용 fold 10 평가를 우선한다. 비교 대상은 EMA·BiGRU·grid 동일 확률 평균과 EMA 단독 계열이다. 둘 다 이미 고정한 train 1–8 가중치의 seed 42/43/44를 사용하며, 두 후보의 EMA 가중치는 동일하다. 각 계열의 고정 epoch는 EMA 23, BiGRU 9, grid 19다. Fold 9에서 각 후보의 class별 F1 최대 threshold를 고정한다. Fold 10에서는 macro-AUROC, macro-AP, 원문 정의의 sample-centric Fmax 및 fold 9 threshold의 micro/macro F1을 계산한다.

[기존 ensemble 연구](../experiments/active/ensemble_selection/README.md)의 folds 1–9 개발 및 재학습은 별도 경로이며, 이번 8/1/1 문헌 비교는 train 1–8 가중치에 한정된다.

과거 baseline 개발 대화에서는 test 지표를 이미 참고한 이력이 있다. 이후 사용자의 결정에 따라 후속 연구를 validation 중심으로 전환했다. 따라서 최종 결과는 **고정한 recipe의 사전 지정 fold-10 평가**로 표현하고, 전체 프로젝트에서 한 번도 보지 않은 완전한 blind holdout이라고 과장하지 않는다. 외부 데이터 평가가 가능하면 일반화 근거를 별도로 보강한다.

## 문헌과 같은 비교의 기준

2021 **Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL**의 [공식 구현](https://github.com/helme/ecg_ptbxl_benchmarking)은 folds 1–8 학습, 9 validation, 10 test를 사용하며 test 점수로 튜닝하지 않도록 명시한다. [PTB-XL 1.0.3 공식 설명](https://physionet.org/content/ptb-xl/1.0.3/)도 환자별 10개 stratified fold를 제공하되 같은 8/1/1 사용을 권장한다. **10개 fold의 존재와 실제 10회 순환 CV 결과는 구별한다.**

논문의 버전별 table/학습 반복/CI 산출법은 최종 문헌 비교 때 원문과 대응해야 한다. 여러 논문의 숫자를 dataset version, label aggregation, split, pretraining, 입력 sampling rate, 평가 정의 확인 없이 순위로 합치지 않는다. 본 연구는 CD/HYP/MI/NORM/STTC 5-superclass multi-label이며 23/44/71-label 과제나 single-label accuracy와 구별한다.

[공개 원문](https://arxiv.org/pdf/2004.13701)의 Section II-C/Appendix I도 확인했다. Fmax는 각 평가 set에서 단일 threshold를 최대화한 sample-centric 지표이며, 표의 괄호는 test bootstrap 1,000회의 구간에서 나온 최대 절대 편차다. 10-fold CV 표준편차로 해석하면 안 된다. 이 원문의 xresnet1d101 super-diag 수치는 100 Hz에서 AUROC .928/Fmax .815이고, 2.5초 sliding window와 test-time aggregation 등 우리 beat 구조와 입력·추론 조건도 다르다. 여기서는 비교 기준을 정리한 것이며 현재 fold-8 결과가 이 test 수치를 넘었다는 성능 주장은 하지 않는다. 최종 보고 시 출판본/코드 버전을 고정한다.

## 제안 절차

1. Folds 1–7/8에서 남은 독립 가설을 개발한다. Checkpoint 선택 대조처럼 필요하면 train1–6/selection7/assessment8을 별도로 명시한다. 이미 반복 사용한 내부 fold이므로 여기의 bootstrap 구간은 누적 선택 편향을 해결하지 않는다. AP/각 class/robustness/비용을 함께 기록한다.
2. 사용자 지시에 따라 추가 조합 검증을 보류하고 새로운 입력 정보·학습법·표현의 독립 대조를 우선한다. 주요 방향을 충분히 탐색하고 상보적인 후보와 근거가 모인 뒤 조합 단계 전환을 결정한다. 한 번의 작은 양의 점수로 확정 우위라 하지 않되, CI가 0을 포함한다고 후보를 모두 폐기하지 않는다.
3. 최종 2–3개 recipe와 기준 모델을 선정해 seed를 고정하고 반복 확인한다. 비교 대상·primary·모델 선택·threshold 결정 규칙을 test 이전에 문서로 고정한다.
4. 설정을 고정한 folds 1–8 재학습, fold 9 checkpoint 선택·threshold 결정, fold 10 최종 평가를 우선한다. Primary macro-AUROC, macro-AP, 클래스별 결과와 validation에서 정한 threshold의 F1을 보고한다. 문헌의 test-tuned Fmax를 별도로 계산할 경우 이름과 성격을 명시하고 고정 threshold F1과 구별한다.
5. 10-fold CV는 추가 비용이 크고 현재 개발 과정에서 다른 fold도 학습/선택에 쓰였으므로 새 독립 test의 대체물이 아니다. 필요하면 **recipe를 완전히 고정한 뒤**, 환자 fold별 train/validation/test 역할과 train-only 전처리를 회전하는 별도 평가로 수행한다. 각 test fold의 예측을 고정해 out-of-fold 결과와 fold 변동을 보고하고, 동일 split 재현과 CV 결과를 따로 표기한다. CV 결과를 보고 다시 튜닝하면 외부/중첩 평가 없이는 선택 편향을 제거할 수 없다.

현재 우선 권고는 공식 고정 split 최종 비교 + 소수 seed 재현이다. CV는 연구 질문과 남은 예산에 맞춰 보조 평가로 결정한다. 기존 사용자 지시에 따라 xresnet 대조군을 지금 새로 학습하지 않는다. 최종 문헌 비교는 공개 수치의 조건과 차이를 명시하고, 여건이 되면 공개 동일-cohort 예측을 활용한다.

CV를 선택한다면 test fold `k=1…10`, validation은 바로 앞 fold(1의 앞은10), train은 나머지8개로 고정할 수 있다. 각 회차에서 RMS 등 학습 통계, checkpoint 선택과 class threshold를 해당 train/validation만으로 새로 적합한다. 동일 환자가 train과 evaluation에 겹치지 않는지 검사하고 각 test 예측은 한 번만 저장한다. **Fold별 macro-AUROC 평균/변동과 pooled OOF macro-AUROC는 다른 estimand**다. 후자는 서로 다른 모델의 점수를 교차 비교하므로 둘을 같은 수치로 대체하지 않는다. 고정된 seed별 결과와 환자 단위 불확실성을 함께 보고한다.

예산은 가설 수와 fit 수로 나누어 계산한다. 최종3개 후보+기준을3-seed 공식 split으로 비교하면12회, 기준+최종1개를3-seed×10-fold로 비교하면60회 학습이다. 현재 작은 모델의 회당 수 분은 대략적인 계획 자료이며 새로운 구조·해상도와 전체 folds1–8 학습 비용은 별도로 측정한다. 따라서 남은10–20개 탐색을 전부 소진하기보다 새 정보/표현 대조를 먼저 수행하고, 마지막 재현·최종 평가에 예산을 남긴다.

원문을 직접 확인한 수치·입력·평가 단위는 [문헌 비교 초안](LITERATURE_COMPARISON.md)에 정리했다. 이 표는 최종 test 공개 전 조건을 맞추기 위한 자료이며 SOTA 달성 주장이 아니다.

## 계산 정밀도 기록

현재 실험의 FP32는 float32 tensor와 AMP 미사용을 뜻하며, 모든 CUDA convolution이 IEEE FP32였다는 뜻은 아니다. Anti-alias 감사에서 cuDNN TF32 허용에 따른 CPU 확률 차이를 확인했다. [PyTorch 2.14 문서](https://docs.pytorch.org/docs/2.14/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)의 cuDNN 기본 허용 설정과 일치한다. 해당 결과는 같은 GPU/TF32로 전체 validation을 재현하고, TF32-off GPU와 CPU를 별도로 검증한다. 두 검증의 기존 2e-5 허용치는 유지한다.

Residual3-seed는 당시 precision 정책 그대로 완료했다. 이후 독립 [encoder 프로토콜](../experiments/active/encoder_depth/README.md)부터 dtype/AMP뿐 아니라 cuDNN 및 matmul precision을 명시적으로 고정·기록했다. IEEE-only로 바꾸면서 matched control부터 재학습했고 이전 checkpoint 결과를 대체하지 않았다. Seed 고정만으로 다른 hardware/PyTorch에서 bitwise 동일함을 보장한다고 쓰지 않는다.
