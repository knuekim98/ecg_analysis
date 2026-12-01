# 5-superclass 성능 향상을 위한 연구 구상

## 현재 goal: 최종 recipe / ensemble 확정

2026-12-01 사용자 승인으로 [앙상블 선정 설계](../experiments/active/ensemble_selection/README.md)를 시작했다. Fold1–9 개발 범위에서 결합 방식·상보성·비용을 충분히 확인하고 최종weights/추론/보고서를 고정한다. **Factorial 및250 Hz×EMA의추가구조결합은진행하지않는다.** 검증된fold8 예측을넓게검토한뒤 EMA/BiGRU/grid/detrend를선정했다. 8-fold OOF1–8의32fit과holdout9 확인용12fit을고정epoch로실행한다. Holdout9는checkpoint나meta가중치선택전에보지않고, 최종설정고정후all1–9 학습본을별도로만든다. Test10은미사용이다. 아래는직전단독후보확정기록이다.

## 완료한 단독 후보 확정

2026-12-01 [후보 확정](../experiments/active/candidate_finalization/RESULTS.md)을 완료했다. 신규21개 궤적,33개 checkpoint를 동일 FP32/3-seed에서 점검하고 원격 종료·파일SHA·CPU 전체 재추론·통계를 확인했다. 원 A 기준을 보존하고 **EMA .99, 100→250 Hz 입력 경로, CNN–BiGRU dropout .2**를 첫 결합 단계의 주 후보로 확정했다. Gaussian .02mV, 선형 추세 제거, GELU residual, 기저선 .02mV는 설정을 고정한 예비 후보다. BiGRU .4는 세 seed 손실로 제외했다. 선형 추세 제거의 평균 STTC 손실 −.002495는 사전 −.003 guard를 넘지 않지만 tradeoff 때문에 예비로 분류했다. 적격 판정과 사후 자원 우선순위를 구분한다.

EMA의 fold8 평균 ΔAUROC +.001837/ΔAP +.004874는 환자·seed 공동구간이 모두 양수다. 다른 적격 변형의 공동구간은0을 포함하며, 반복fold8 탐색의 선택 편향은 그대로다. 같은 구조 다중seed 대 A/EMA–BiGRU의 고정 평균, 별도의250 Hz×EMA 대조를 [다음 계획](NEXT_STUDY.md)에 남겼다. **이번에는 새 조합·앙상블·fold9/10을 실행하지 않았다.** 정확한 recipe·증거 파일·역할은 [고정 목록](../experiments/active/candidate_finalization/FROZEN_CANDIDATES.json)을 따른다. 아래는 직전 독립 방향 탐색의 완료 기록이다.

2026-12-01 갱신. **17:45 KST에 시작한 독립 방향성 연구의 핵심 범위를 마감(2026-12-02 00:00 KST) 전에 완료했다.** 기존 A 내부 개선뿐 아니라 전체 ECG 기반 CNN–BiGRU와 시간–주파수 2D CNN으로 범위를 넓혀 원격 학습18회·결과 회수·validation 분석·CPU 재추론 검증을 마쳤다. 새 앙상블·stacking·후보 조합과 fold9/10 평가는 수행하지 않았다. Residual/EMA/3-crop 등의 결과는 미래 후보로 보존한다. 결과와 후속 우선순위는 [NEXT_STUDY](NEXT_STUDY.md), 근거별 후보는 [CANDIDATES](CANDIDATES.md), 최종 평가 경계는 [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)을 따른다.

## 이번 독립 탐색의 범위와 완료 기준

앞서 남은 탐색이 적다고 판단한 범위는 A 중심의 기존 계획이었다. A의 공통 기준은 R 정렬 0.8초 beat → 공유 1D CNN → class-attention pooling → 5-superclass다. Jitter/JS는 입력·학습 절차이며 residual/EMA 등 모든 변형이 누적된 구조가 아니다. 이전에는 전체 ECG CNN, global/beat Transformer와 fusion, lead geometry, ST-MEM 전이학습까지 수행했고, 이번에 직접 학습한 RNN과 시간–주파수 2D CNN을 추가했다. 아래 표는 결과 전에 고정한 핵심 질문이다.

| 순서 | 독립 질문 | 사전 지정 평가와 범위 |
| --- | --- | --- |
| 1 | 같은정보 250 Hz 신호는 단순 용량 증가로 설명되는가 | 준비된 100 Hz 원폭 대 parameter-matched 폭 대조. 기존 JS 기준, 다른 후보 미결합 |
| 2 | Beat 분할 없이 기록 전체의 순서를 처리하면 다른 진단 표현을 얻는가 | 10초 원파형의 같은 CNN 앞단 + pooling 대 CNN + 양방향 GRU. Train-only 공통 RMS, 5 outputs. CNN 대조로 입력 경로 효과와 recurrent 기여를 구분 |
| 3 | 시간–주파수 표현은 시간축 beat 표현과 다른 단독 성능/오류 특성을 갖는가 | 같은 공식100 Hz에서 고정 STFT → 작은 2D CNN. Lead는 채널, 시간·주파수는 공간축. 파워 표현의 위상/부호 손실을 명시하고 필요하면 복소 STFT 표현을 별도 단독 대조 |
| 4 | 기존 조건부 방향에 실행 근거가 남아 있는가 | Train-only beat수/BN 표본 구성을 확인해 [기록별 BN 기여와 직선 추세 제거](../experiments/active/normalization_context/README.md)의4조건을 결정. Record−uniform BN 및detrend−native를 별도단독대조하며 결합하지 않음 |

기존 mean/class-attention의 잔차 상관은 .9824–.9893이고 고정1:1 평균 이득은 작았다. 그러나 구조 차이는 상보성의 충분조건이 아니며, 같은 구조의 다른 seed도 후보가 될 수 있다. 이번에는 단독 예측·환자 ID·class별 오류를 보존하여 **후속 단계**에서 같은 구조 다중seed 대 이질적 앙상블, 그 다음 제한된 가중 평균/OOF stacking을 비교할 수 있게 한다. 지금 앙상블 점수로 독립 방향을 선택하지 않는다.

새 구조는 한 학습률의 실패만으로 계열 전체를 폐기하지 않는다. 결과를 보기 전에 실험별 README에서 작은 동일 예산 LR 대조, 최대 epoch/patience, checkpoint 선택, 재현 확인 진입 조건을 고정한다. 전체 waveform 모델은 QRS-offset 스트레스를 적용할 대상이 없으므로 이를 0점 하락/robustness 승리로 기록하지 않는다. 공통 합성 신호 스트레스와 clean 5-class 지표를 따로 비교한다. 새로운 구조에 A의 JS/EMA/residual을 자동 이식하지 않는다.

모든 신규 fit은 train folds1–7/development8, train-only 전처리와 환자 분리를 사용한다. Macro-AUROC primary, macro-AP·class별 AUROC/AP·validation-tuned Fmax·비용을 보조로 기록한다. 환자 paired bootstrap은 고정 seed의 표본 불확실성이며 학습 seed 및 반복 development 선택 편향을 제거하지 않는다. 신규 fold9/10 평가·최종 threshold·test 수치에 의한 선택은 하지 않는다.

완료는 사전 지정 핵심 방향의 구현/검사/원격 학습/결과 회수/validation 분석과 후보 장부 갱신까지다. 유의한 이득·작은 유망 신호·현 recipe 손실·미확인을 구분하고 실패를 해당 계열 전체의 불가능성으로 일반화하지 않는다. 남은 시간에 따라 선택적 후속을 줄이고 결과 해석/파일 검증 시간을 먼저 확보한다. 미완료 학습이 있으면 그대로 명시하며 마감 도달만으로 연구 완료를 선언하지 않는다. 이후 별도 단계에서 후보 재현 → 제한된 조합/앙상블 → recipe 고정 → fold9/10 최종 평가와 보고로 넘어간다.

## 이번 단계의 결과와 종료 범위

| 완료 질문 | 학습 횟수 | 판단과 근거 |
| --- | ---: | --- |
| 100 Hz 용량 설명 | 2 | [폭 대조](../experiments/active/encoder_capacity/RESULTS.md): AUROC −.002302, worst −.002567. 특정 폭 확대가250 Hz 보간 신호를 재현하지 못함. 순수 격자 효과의 증명은 아님 |
| 전체 시퀀스·시간–주파수 구조 | 8 | [네 구조×두 LR](../experiments/active/global_architectures/RESULTS.md): BiGRU−CNN seed42 AUROC +.004233의 양의 환자 구간. STFT power/complex는 현재 recipe의 뚜렷한 손실 |
| 기록별 BN·선형 추세 | 4 | [서로 결합하지 않은 대조](../experiments/active/normalization_context/RESULTS.md): BN 추가 가치 작음. Detrend는 AP·offset 신호와 STTC 손실이 함께 남는 단일seed 후보 |
| BiGRU 신호의 고정 재현 | 4 | [LR .001 고정 seeds43/44](../experiments/active/recurrent_replication/RESULTS.md): CNN 대비 AUROC3/3 양수, AP2/3 양수이나 공동 구간0 포함. A 대비 AUROC/AP 공동 구간은 음수. Seed42 재사용은 새 학습으로 세지 않음 |

총18 fits이며 가설 수와 seed/arm 수를 혼동하지 않는다. 기존 raw mV/QRS cache를 재사용했고 STFT는 batch에서 계산했다. 결과 회수 시 SHA 검증, 전체 validation CPU 재추론, 환자/label/RMS/초기화 검사를 수행했다. 단독 예측을 보존했으며 확률 평균·stacking이나 새 test 점수는 계산하지 않았다.

**종료 범위는 이번에 합의한 핵심 독립 질문의 평가다. 모든 가능한 모델이나 모든 후보의 확증을 끝냈다는 뜻은 아니다.** 기존 계획의 선택 정책, loss, 표본 구성, 문맥·readout·lead 구조, 증강, 사전학습, 입력 대역/격자에 더해 새 시퀀스/2D 계열과 조건부 정규화 질문까지 검토했다. 현재 성능 신호 없이 LSTM/GRU 층수, STFT 창/CWT, BN 종류, filter cutoff 등의 미세 grid를 늘리지 않는다. 다른 표현을 시험할 구체적 근거가 생기면 별도 연구로 설계한다.

다음 준비의 우선순위는 (1) 후보와 class 손실을 고정해 보고용 목록을 좁히기, (2) 선형 추세 제거의 STTC 손실이나 기존 기저선 증강·250 Hz 경로처럼 채택 판단을 바꿀 불확실성에 한해 고정 seed 재현, (3) 이후 별도로 결정된 단계에서 단순 평균 앙상블과 제한된 후보 조합을 비교하기다. 새 구조를 선택할 때는 단독 성능과 실제 오류 상보성을 함께 보며, 구조가 다르다는 이유만으로 STFT 모델을 포함하지 않는다. 이 후속 단계들은 이번 실행에 포함하지 않는다.

완료한 후속은 [선택 기준3-seed](../experiments/active/checkpoint_selection/REPRO_RESULTS.md), [ASL](../experiments/active/asymmetric_loss/RESULTS.md), [VICReg](../experiments/active/latent_pretraining/RESULTS.md), [신호 잡음](../experiments/active/signal_noise/RESULTS.md), [SAM](../experiments/active/sharpness/RESULTS.md), [환자 수 곡선](../experiments/active/data_scaling/RESULTS.md), [주석 감사](../experiments/reference/annotation_audit/RESULTS.md)다. ASL/VICReg의 현재 recipe 손실과 noise/SAM의 작은 신호를 구분한다. 50→100% 환자에서 AUROC +.009754의 이득이 남았으므로 독립 정보 활용 가능성도 계속 검토한다.

[주석 확신도 가중](../experiments/active/annotation_weighting/RESULTS.md)은 원BCE 대비 손실, [추가 대역](../experiments/active/input_resolution/RESULTS.md)은 이득 미확인이다. [두 형태 판별기](../experiments/active/morphology_experts/RESULTS.md)의 작은신호와 [표현 보간](../experiments/active/representation_mixup/RESULTS.md)의 HYP손실을 구분해 보존했다. [Pooling 축소3-seed](../experiments/active/pooling_shrinkage/REPRO_RESULTS.md)는 전체이득이 재현되지 않아 우선도를 낮췄다. [외부동결 표현](../experiments/active/external_pretraining/RESULTS.md)의 기초효과는 컸지만 현A에 못미쳤고 [마지막block 적응](../experiments/active/external_adaptation/RESULTS.md)도 현재recipe의 이득은 없었다. [표본격자](../experiments/active/sampling_grid/README.md)는 같은공식100 Hz 정보만 사용한다. 기존후보에 누적하지 않는다.

앞선 후속: [마지막block 적응](../experiments/active/external_adaptation/RESULTS.md)은 두조건 모두 epoch0가 선택돼 현recipe 이득이 없었다. [표본격자 결과](../experiments/active/sampling_grid/RESULTS.md)와 [느린 기저선 결과](../experiments/active/baseline_wander/RESULTS.md)의 작은 신호는 후보로 보존했다. 그 뒤 수행한 [100 Hz 용량 대조](../experiments/active/encoder_capacity/RESULTS.md)는 이득이 없었으며, 현재 완료 상태는 위 표와 연결된 결과를 따른다.

아래는 누적 구상과 단계별 당시 판단이다. 과거의 “다음/미실행” 표현은 현재 진행 상태가 아니며 해당 실험 RESULTS와 위 최신 계획을 우선한다. 최초 후보 목록의 모든 항목을 의무적으로 실행하거나 미세 grid로 늘리지 않는다.

## 단계별 당시 결정

아래는 각 실험 종료 시점의 결정 기록이다. “다음”, “미실행” 등의 표현은 당시 상태이며, 이후 완료 여부는 맨 위 최신 후속과 해당 실험의 RESULTS 문서를 따른다.

최신 실행 후 결정: **원 head / affine residual / GELU residual**의 fold-8 seed-42 대조를 완료했다. [결과](../experiments/active/nonlinear_readout/RESULTS.md)에서 primary GELU−control AUROC +0.000492 [−0.000244,+0.001320], GELU−affine +0.000284 [−0.000242,+0.000889]로 사전 기준에 미달했다. 두 residual의 AP 개선 신호는 보존하지만 primary를 바꾸거나 width/activation grid로 확대하지 않는다. 같은 초기 출력·base state·후보 파라미터 수를 맞췄고 실제 학습도 모두 best 18/종료 23 epoch였다. 다음 우선순위는 기존 후보의 **1.2초 zero-padded control 대 실제 확장 문맥**이다. 같은 R 위치·encoder 크기·token ID를 유지하며 바깥 앞/뒤 200 ms의 추가 정보만 비교하도록 설계한다. [입력 감사](../experiments/reference/context_windows/FINDINGS.md)에서 일부 P/T 누락은 있었지만 오류와의 단순 관계는 없었으므로 성공을 가정하지 않는다. 이번에는 readout만 3회 실행했고 문맥 대조는 아직 미구현·미실행이다. EMA .99는 향후 조합 후보로 보존한다.

이전 실행 후 결정: **5-superclass 조합별 제한 가중 BCE 대조를 완료했다.** [결과](../experiments/active/class_balance/RESULTS.md)는 fold-8 seed-42 ΔAUROC −0.001880 [−0.004260,0.000464], ΔAP +0.000599 [−0.005270,0.007053]였다. HYP 단독 record BCE와 조건부 AP는 좋아졌지만 STTC AUROC와 최악 offset 차이 구간이 음수여서 사전 기준에 미달했다. Uniform JS를 유지하고 이 가중 방식의 coefficient sweep·추가 seed·fold-9 확인으로 확대하지 않는다. HYP는 STTC strata 내부/어려운 cross-stratum 쌍이 좋아진 대신 큰 반대 방향 cross-stratum 쌍의 순위가 낮아진 tradeoff를 기록했다. 향후 가설은 support 증가 자체와 전체 진단 순위 개선을 구분해야 한다. 사용자가 요청한 **EMA .99의 추후 조합 후보 지위는 유지**하며 이번 가중 설정에 바로 결합하지 않았다. Fold 10은 계속 보류한다.

이전 실행 후 결정: **EMA .99의 fold-9 확인과 내부 0.9/.99/.999 세 seed 대조를 완료했다.** [결과](../experiments/active/weight_averaging/FOLLOWUP_RESULTS.md)에서 fold-9 AUROC 차이는 +0.001228 [−0.000082,0.002712], AP 차이는 +0.000041 [−0.003894,0.003665]였다. 사전 AUROC 기준을 통과하지 못해 JS를 유지했다. 내부 decay 대조에서는 .99의 AUROC/AP가 세 seed 모두 가장 높았고 .999는 같은 예산에서 뒤처졌다. 단독 계수·epoch·BN 탐색은 정리하고 동시 superclass 조합의 제한 가중 BCE로 진행했다. 부분적 성능·robustness 이득을 근거로 .99의 미래 조합 가능성은 보존한다.

이전 실행 후 결정: **EMA .99 고정 3-seed 확인을 완료했다.** [결과](../experiments/active/weight_averaging/REPRO_RESULTS.md)는 평균 AUROC +0.001837 [0.000899,0.002787], AP +0.004879 [0.002738,0.007050]였다(환자+seed 구간). AUROC·AP·최악 offset이 3/3 seed에서 높아 사전 기준을 모두 통과해 동일 계수·BN 정책·JS·LR·online patience의 fold-9 확인으로 진행했다. EMA best가 2/3 seed에서 예산 경계였지만 학습 기간을 늘리지 않았으며, 후속 완료 상태는 위 기록을 따른다.

이전 실행 후 결정: **동일 JS 학습 경로의 online 대 EMA 0.99 대조를 완료했다.** [결과](../experiments/active/weight_averaging/RESULTS.md)는 내부 fold-8 AUROC +0.001531 [0.000351,0.002602], AP +0.004820 [0.001973,0.007582], 최악 offset +0.002221 [0.000785,0.003192]였다. 사전 후속 기준을 통과했다. 하락폭 감소 자체의 구간은 0을 포함하고 HYP 약점도 남았다. 원 모델 best 18/EMA best 23, 공유 학습은 23 epoch에서 종료됐다. 이에 같은 계수·BN 정책·online early stopping 예산의 seeds 43/44 대조를 우선했고 완료 상태는 위 기록을 따른다.

이전 실행 후 결정: **Ranking weight 0.1 고정 3-seed 대조를 완료했다.** 사용자가 계수 탐색/추가 seed 확인을 허용한 뒤, 작은 효과의 seed 변동을 먼저 확인하기로 사전 설계했다. 기존 seed 42를 보존하고 43/44 두 조건씩 4회 추가 학습했다. [결과](../experiments/active/ranking_loss/REPRO_RESULTS.md)는 평균 AUROC +0.000234 [−0.000748,+0.001488], AP +0.000664 [−0.001375,+0.003548]였다(환자+seed 구간). AP는 세 seed 모두 높았지만 AUROC·robustness는 seed 43에서 낮았다. 사전 기준 미달로 JS를 유지하고 계수 grid·fold-9 확인으로 확대하지 않았다. 이후 EMA 대조의 실행 상태는 위 최신 기록을 따른다. Baseline 전체의 3-seed 확인과 fold 10은 계속 보류한다.

이전 실행 후 결정: **BCE + pairwise ranking loss 단일 seed 내부 대조를 완료했다.** [결과](../experiments/active/ranking_loss/RESULTS.md)는 AUROC +0.000175 [−0.000450,+0.000809], AP +0.000282 [−0.001169,+0.001948]이며 최악 crop 이동 차이도 불확실했다. 사전 AUROC 기준 미달로 fold-9 확인은 하지 않았다. 이후 사용자가 허용한 별도 후속의 설계·결과는 위 최신 기록을 따른다. 원래 단일 seed 결과와 중단 결정은 보존한다.

이전 실행 후 결정: **정량 특징 대 영벡터 대조 4회 학습을 완료했다.** [결과](../experiments/active/quantitative_features/RESULTS.md)에서 내부 folds 1–7/8 AUROC 차이 +0.000409 [0.000047,0.000776]로 사전 기준을 통과했다. 특징/head를 고정한 folds 1–8/9 확인에서는 +0.000271 [−0.000113,+0.000666]이며 AP/robustness 차이도 불확실했다. 보조 MLP는 채택하지 않고 기존 JS를 유지했다. 입력이나 미세 구조 재탐색보다 같은 JS 표현에서 학습 목적의 영향을 분리하기 위해 원래 계획의 BCE + pairwise ranking loss 대조를 선택했고, 완료 상태는 위 기록을 따른다.

이전 분석 후 결정: [고정 JS의 품질·정량 형태 분석](../experiments/reference/quality_morphology/RESULTS.md)을 완료했다. 품질 주석 자체의 보정 연관은 뚜렷하지 않았다. Beat residual은 주 보정에서 BH q=0.0278이었으나 RR·beat 수·전압·저주파 power 추가 보정 시 BCE 효과 +0.02471 [−0.00698,+0.05641]로 불확실했다. 큰 residual beat 제거는 AUROC 0.932091→0.930718로 낮아져 채택하지 않았다. 모든 beat와 JS를 유지하고, **RR/변동/전압 등 5개 정량 특징의 추가 정보 대 영벡터 용량 대조**를 다음 후보로 정했다. 자동 QRS/PR은 분포와 outlier의 측정 검증이 부족해 제외했다. Train 내부 folds 1–7/8에서 처음부터 학습·비교하고 해당 학습 subset에 맞춰 RMS/특징 scaling을 새로 적합했다. 완료 결과는 위 기록을 따른다.

최신 후속: [Masked 결과](../experiments/active/masked_pretraining/RESULTS.md)는 AUROC 0.932089→0.929759, AP 0.826145→0.817199, 최악 offset AUROC 0.928893→0.925061로 모두 낮아졌다. 복원 MSE는 감소했지만 진단 표현 이득은 확인되지 않았다. Random two-view JS를 유지한다. 다음은 기존 계획의 대표 형태 정보를 검증하는 **control / 평균 파형 보조 / 중앙값 파형 보조** 세 조건이다. 개별 beat 경로는 보존하고 같은 encoder·초기 출력·학습 조건을 맞춘다. [사전 설계](../experiments/active/template_morphology/README.md)를 기록한 뒤 기존 Vast 인스턴스에서 실행한다. 새 입력 캐시나 fold 10은 쓰지 않는다.

이전 실행 후 결정: [대표 파형 결과](../experiments/active/template_morphology/RESULTS.md)에서 mean/median−control AUROC는 +0.000015/−0.000023이었고 AP 대비도 환자 bootstrap 구간에 0을 포함했다. Crop robustness는 유사했으며 학습 시간은 약 16–17% 늘었다. 이 보조 경로는 채택하지 않고 JS를 유지한다. 현재 공유 encoder/0.8초 입력 위에 보조 경로를 더하는 미세 구조 탐색은 여기서 멈춘다. 신호 품질·정량 형태 오류 분석을 우선했고, 완료 결과와 다음 후보는 위 최신 기록을 따른다.

이전 후속: [Readout 결과](../experiments/archive/coarse_readout/RESULTS.md)에서 coarse는 macro-AP와 MI AUROC가 낮아지고 강건성 우위도 확정적이지 않아 기존 flatten encoder를 유지했다. 이에 따라 [Train-only masked reconstruction 대조](../experiments/active/masked_pretraining/README.md)를 준비하고 Vast에서 학습을 마쳤다. 학습 fold 1–8에서 고정 20 epoch 사전학습 후, random/pretrained 초기화만 달리하여 같은 two-view + JS 분류를 비교했다. 외부 weight/새 cache/fold 10을 사용하지 않았으며 추가 사전학습 예산을 결과에 명시했다.

이전 단계: [Consistency 결과](../experiments/reference/crop_consistency/RESULTS.md)는 원래 위치 AUROC가 비슷한 가운데 JS의 이동 강건성 추가 이득을 보였다. 이를 바탕으로 [5-bin mean/max readout 대조](../experiments/archive/coarse_readout/README.md)를 구현했고 사용자 학습 결과까지 분석했다. 앞선 temporal-scale 후보는 원래 위치·이동 성능 모두 저하되어 중단했다. 아래 수치·후보 목록은 최초 설계 시점의 근거를 보존한 것이다.

후속 상태: [5-class 오류·상보성 분석과 LR 대조](../experiments/archive/lr_schedule/README.md)를 완료/준비했다. 고정 평균의 이득은 작고 공통 오류가 많아 기존 두 구조의 constant/cosine 4회 대조를 Colab용으로 구현했다. 학습은 실행하지 않았다. 아래 다른 후보들은 계속 제안 단계다.

추가 상태: 사용자가 학습한 [LR 결과](../experiments/archive/lr_schedule/RESULTS.md)는 작은 불확실한 AUROC 변화만 보였다. [동일 용량의 temporal-scale 대조](../experiments/archive/temporal_scale/README.md)를 로컬 CPU 중심으로 준비했다. 이 새 모델의 학습은 아직 실행하지 않았다.

목표는 같은 CD/HYP/MI/NORM/STTC multi-label 진단의 성능 향상이다. 23-subclass 보조 학습은 필수가 아닌 선택지였으며, 필요성을 입증할 결과가 없어 미학습 코드와 Colab을 되돌렸다. 하위 코드는 오류를 해석하는 데만 사용할 수 있고 새로운 예측 과제로 삼지 않는다. 데이터/오류 감사와 기존 A/B checkpoint는 보존한다.

## 현재 증거와 남아 있는 질문

같은 fold 9의 2,146건/1,917명, seed 42다. 아래 Fmax는 validation에서 탐색한 sample-centric 지표이며 micro/macro-F1과 다르다.

| 모델 | Macro-AUROC | Macro-AP | Fmax | HYP AUROC | ±40 ms 최저 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| A mean-jitter | 0.931182 | 0.820768 | 0.806971 | 0.910780 | 0.916984 |
| A class-attention | 0.931701 | 0.821045 | 0.808491 | 0.908270 | 0.911224 |
| B4 neighbor | 0.931214 | 0.823995 | 0.808557 | 0.907887 | 0.910796 |
| B4 scrambled | 0.931972 | 0.823119 | 0.806123 | 0.908348 | 0.911691 |

- A의 beat 방식은 기존 global CNN 0.91769보다 좋은 결과를 냈다. Class-attention과 mean 사이의 +0.000519 차이는 환자 bootstrap 95% 구간 [-0.000778,+0.001884]으로 아직 확정적 우위가 아니다.
- B4 scrambled의 A class 대비 +0.000271도 구간 [-0.001017,+0.001658]이다. 이 조건에서 유도 geometry의 추가 이득은 입증되지 않았다. B 튜닝은 중단하고 A 두 모델을 기준으로 삼는다.
- A class의 HYP는 0.90827/AP 0.66523, STTC 비동반 HYP는 0.87656으로 개선 여지가 있다. HYP만 AUROC가 0.01 상승하고 나머지가 같다면 macro는 산술적으로 0.002 상승한다. 이는 기대 성능 예측이 아니다.
- 박동 encoder는 Conv 3개와 `Flatten(64×20) → 128`이다. Flatten 뒤 Linear는 163,968개, class 모델 전체 215,461개의 **76.10%**다. Conv 부분 각 위치의 수용영역은 19 samples(190 ms), 두 stride-2 후에 위치별 특징을 Linear로 결합한다. 시간 위치에 특화된 용량이 많다는 관찰이며, 그것이 오류 원인이라는 인과적 결론은 아니다.
- 원래 위치 AUROC 대비 ±40 ms 최대 하락은 mean 약 0.0141, class 약 0.0205다. Jitter로 크게 완화했지만 아직 위치 민감도가 남아 있다. 이는 합성 스트레스 결과이고 실제 검출 오류율이 아니다.
- [입력 감사](../experiments/reference/context_windows/FINDINGS.md)에서 일부 P/T 문맥 누락을 확인했으나 누락 집단이 더 어려운 단순 관계는 없었다. 모든 관측 QRS 구간은 현재 window 안에 있었다. Window 확대나 검출기 교체를 첫 해결책으로 단정하지 않는다.
- 현재 A 학습은 AdamW, 고정 LR 3e-4, weight decay 0.01, BCE, validation BCE 선택이다. A/B의 동일 학습법에서 epoch를 늘린 결과는 더 이상 개선되지 않았지만, LR decay나 다른 학습 목적까지 부정하는 실험은 아니다.

0.93을 다시 넘기는 것보다 현재 A 대비 재현되는 개선이 중요하다. Fold 9 점수를 다른 논문의 fold 10 점수와 직접 순위화하지 않는다. 특정 수치를 새 합격선으로 두거나 0.94/0.95 달성을 보장하지 않는다.

## 데이터 처리·통계에서 시작할 후보

| 후보 | 구체적 점검/실험 | 효과를 기대하는 이유와 한계 | 우선도 |
| --- | --- | --- | --- |
| 5-class 오류 지도 | 클래스·동시 superclass·전압·심박/박동 수·QRS confidence·노이즈·age/sex/device별 표본 수와 AUROC/AP, 오류 비교 | HYP가 STTC에 의존하는지, 신호 품질이나 특정 장치/집단에 실패가 몰리는지 분리. 작은 subgroup은 불확실성도 보고하며 인과로 해석하지 않음 | 높음 |
| 중복·분포·라벨 감사 | 환자 분리 유지, 원/근접 중복과 장치·시기 분포, label likelihood/검토 여부를 점검. 어려운 사례와 무작위 사례를 함께 검토 | 쉬운 사례만 남기는 방식은 과제 변경. `likelihood=0`은 부정이 아닌 미지정이므로 0 label로 변환하지 않음. 자동 주석만으로 재라벨하지 않음 | 높음 |
| 학습 데이터 양 곡선 | train 환자의 중첩 부분집합 25/50/100%, 같은 검증군·업데이트 예산 정의로 비교 | 데이터가 부족한지 현재 표현/학습법이 한계인지 구분. 5-class rare support를 유지. 여러 재학습이 필요하므로 다른 저비용 분석 다음 | 중간 |
| 전압 보존 전처리 | 현재 raw mV + train-only 공통 RMS를 유지. 품질별 실패 근거가 있을 때만 완만한 baseline 보정 또는 raw+보정 잔차를 비교 | 기록/유도별 정규화로 HYP 관련 전압 정보를 지우지 않음. 강한 high-pass/노치가 무조건 이득이라는 가정 금지 | 조건부 |
| 입력 해상도 | 100 대 250 Hz를 먼저 비교하되 동일 시간 길이·수용영역·비슷한 용량 유지. 250은 원본 500에서 anti-alias resampling | 100 Hz를 보간해도 새 정보가 생기지 않음. 미세 파형 정보가 후보지만 저장/전송/연산 비용 증가. 원 benchmark에서도 500 Hz가 일관되게 우월하지 않음 [1] | 중간 |
| 긴 문맥 | 기존 0.8초 외에 앞/뒤 0.2초를 별도로 추가. 동일 1.2초 배열·R 위치·token 집합의 zero-padded control와 비교 | 앞/뒤 문맥 효과와 입력 차원 증가를 분리. 기록 경계에는 mask 적용. 현재 감사만으로 성능 향상을 기대 확정할 수 없음 | 중간 |
| 품질에 따른 집계 | 신호 품질을 기록 삭제가 아닌 작은 보정 feature/완만한 가중치로 사용 | 노이즈 박동의 지배를 줄일 수 있지만 병적 morphology를 낮은 품질로 오인할 수 있음. 원 raw 경로와 모든 validation 기록 유지 | 조건부 |

데이터 품질 보고서는 학습에 사용하지 않은 예측 또는 train 내부 out-of-fold(OOF) 예측을 이용한다. 학습셋 자체의 낮은 loss를 label 정확도의 증거로 쓰지 않는다. Age/sex는 우선 오류 해석에만 사용하고, 예측 입력으로 넣는다면 ECG-only와 별도 실험으로 표기한다. 의사의 진단문/report나 자동 진단 코드를 입력에 넣어 목표 label을 사실상 제공하지 않는다.

**평가 설계도 성능 연구의 일부다.** Fold 9를 이미 반복 확인했으므로 추가 후보마다 작은 차이를 최고 성능으로 발표하면 선택 편향이 커진다 [2]. 공식 train 1–8/validation 9는 최종 기존 실험과의 비교에 유지한다. 새 조정안을 선별할 때는 train 내부에서 예를 들어 folds 1–7로 학습하고 8에서 비교한 뒤, 선정한 설정만 folds 1–8로 재학습하여 9에서 확인할 수 있다. 정규화·샘플링·통계는 매번 해당 학습 부분에서만 맞춘다. Fold 8은 과거 모델 학습에 쓰였으므로 새 독립 test가 아니며, 현재 제안에 대한 내부 검증 역할이다. 아직 split을 바꾸지는 않았다.

주 지표는 macro-AUROC, 보조는 macro-AP/5-class별 AUROC·AP다. Fmax와 고정 threshold F1은 구분하고, threshold는 별도 개발 예측에서 결정한다. 동일 환자를 함께 재표집한 paired bootstrap으로 차이를 보고, 환자 가중치를 동일하게 준 민감도 분석도 가능하다. 기존 500회는 탐색용이고 확정 후보에서 2,000회 이상으로 수치 안정성을 확인할 수 있다. 횟수만 늘려도 seed 변동이나 선택 편향을 해결하지는 못한다. Ranking 후속만 사용자 허용에 따라 3-seed와 환자+seed 1,000회 구간을 추가했다. Baseline 전체의 3-seed 확인은 보류하며 fold 10은 계속 열지 않는다.

## 모델 구조 후보 — A의 장점을 유지하면서 바꿀 곳

**1. 박동 내부의 여러 시간 범위를 읽는 residual CNN: 주 구조 후보.**

현재 12유도 공동 CNN, QRS 정렬, 전압 단위와 mean/class readout을 유지한다. BeatEncoder에 짧은/중간/긴 temporal kernel 또는 dilation을 둔 작은 residual block을 사용하여 한 위치에서 여러 시간 범위의 형태를 읽는다. InceptionTime은 여러 시간 규모의 convolution을 결합하는 근거다 [3]. 이를 현재 beat 입력에 적용하는 것은 본 프로젝트의 가설이며 원 논문의 성능을 그대로 기대하지 않는다.

첫 비교는 기존 약 0.2M 규모에 가깝게 맞춘 단일 encoder 대 기존 encoder다. 유망할 때만 0.5–1M 정도로 확장하며 같은 크기의 단순 width 증가 대조를 둔다. 초기 단계부터 5–10M Transformer를 붙이지 않는다. 기존 full-record CNN/fusion과 beat Transformer가 실패한 사실을 반영하되, 모든 전역 문맥/시퀀스 모델이 무효라고 일반화하지 않는다.

**2. Downsampling과 위치 민감도 개선: 별도 구조 대조.**

Stride-2 직전에 짧은 고정 저역통과 필터를 두거나 downsampling을 늦춰 위상 민감도를 줄인다. 영상에서의 anti-aliased CNN 결과 [4]를 ECG에 시험하는 제안이며, ECG에서 확인된 개선이 아니다. R 기준 coarse temporal bins를 유지하면서 Flatten projection을 줄이는 readout도 후속 후보다. 전체 시간 평균으로 바꾸면 파형의 순서/지속시간을 잃을 수 있어 그대로 대체하지 않는다. Blur와 readout 변경은 처음부터 동시에 적용하지 않는다.

**3. Mean과 class-attention의 결합: 근거가 있는 저비용 후보.**

같은 beat feature `h_i`에서 `z_c = (1−g_c) mean(h) + g_c attention_c(h)`를 구성한다. 먼저 모든 클래스에 고정 g=0.5를 두어 trainable gate 증가 없이 비교하고, 그 뒤 필요할 때만 5개 class별 gate를 학습한다. HYP만 mean으로 강제 고정하는 규칙은 fold 9를 보고 맞춘 규칙이므로 피한다. Attention의 entropy 하한/mean 쪽 shrinkage도 후보지만 기존 effective beat fraction이 이미 높아 최우선은 아니다.

이미 따로 학습된 mean/class 모델의 확률을 1:1 평균하는 **두 모델 ensemble**과, 위의 **단일 encoder 혼합 pooling**은 다른 실험이다. 앞의 개선이 뒤를 보장하지 않는다. 두 모델의 오류 상관, 서로만 맞히는 기록, 클래스별 변화로 실제 상보성이 있는지 먼저 본다.

**4. Median morphology + 개별 beat 변동: 연구 가치가 있는 다음 후보.**

같은 기록의 R 정렬 beat에서 robust median template를 만들고 원래 beat와 병렬로 표현한다. Median은 반복 형태/전압을, 원 beat 경로는 이상 박동/변동을 보존하도록 설계한다. 기존 global CNN을 붙이는 것과 다른 가설이다. 정렬 오차로 median이 파형을 흐리게 만들 수 있어 template만으로 원 입력을 대체하지 않고, 동일 용량 원 beat 대조를 둔다. PTB-XL+의 median beats와 정량 특징은 자료·측정 근거로 참고할 수 있다 [5].

**5. 파형 측정값을 보완 입력으로 사용.**

원 ECG에서 얻은 PR/QRS/QT 구간, 전압/축 등의 정량값을 작은 MLP로 추가하거나 기존 embedding+정량값 위에 규제된 선형 모델/트리 모델을 비교한다. 출력은 항상 5개다. 신경망이 놓친 측정 정보를 보완하는지 보는 실험이지 하위 진단 학습이 아니다. PTB-XL+를 쓴다면 정량 waveform feature만 허용하고 12SL 자동 진단 statement/확률은 제외한다. 자동 측정 오차, 결측 indicator, train-only imputation과 추론 시 같은 추출기의 필요성을 기록한다 [5].

**6. Class당 소수 prototype 또는 잠재 혼합 전문가.**

추가 진단 label 없이 클래스당 2개 정도의 morphology prototype/readout을 학습해 CD/HYP 내부의 이질적인 파형을 표현한다. Head diversity를 확인하고 단순 head 수 증가와 비교한다. 단일 positive superclass 안에 여러 형태가 있다는 가설이지만 모드 붕괴·과적합 위험이 있어 후순위다. 새 임상 subclass나 novel method라고 단정하지 않는다.

## 학습 목적·증강·최적화 후보

| 후보 | 제안하는 통제 비교 | 기대와 주의점 | 우선도 |
| --- | --- | --- | --- |
| LR schedule | 같은 A/초기화/데이터 순서/업데이트 상한에서 고정 LR 대 decay 한 가지 | 현재 고정 LR의 plateau와 최적화 한계를 구분. 단순 epoch 연장과 다름. Scheduler가 작동하기 전에 patience가 종료되지 않도록 대조군에도 같은 규칙 적용 | 높음·저비용 |
| EMA 또는 SWA | 같은 훈련 궤적에서 원 가중치 대 평균 가중치, 평균 시작/계수를 사전 고정 | 노이즈가 큰 마지막 가중치/좁은 해의 영향을 완화할 후보. SWA와 EMA는 다른 방법. BN 통계 처리는 train만 사용 [6] | 중간 |
| Crop consistency | 같은 기록을 두 crop jitter로 관측, 두 BCE에 5-class 예측 일치 loss 추가 | 서로 다른 crop을 보아도 같은 진단이어야 한다는 현재 문제에 직접 대응. 대조도 두 view를 사용하고 consistency 계수만 0 대 양수로 비교. Clean 성능과 offset 안정성을 함께 확인 [7] | 높음 |
| BCE + pairwise ranking | 클래스별 양성/음성 logit 쌍의 ranking 항을 BCE에 추가, mean over 5 classes | AUROC는 양성/음성 순위이므로 목적에 더 직접적. Label 노이즈/불균형 pair에 민감, 확률 보정/AP와 tradeoff. 본 제안은 DAM 원 알고리즘의 재현이 아님 [8] | 중간 |
| ASL/완만한 class weighting | BCE 대 loss 한 가지만 변경. Train prevalence로 정한 제한된 가중치 | HYP 등의 낮은 support를 보완할 후보. Positive weight가 AUROC를 반드시 올리지는 않음. ASL의 주 증거는 다수 label 이미지 데이터이며 현재 5-class에 그대로 적용할 수 없음 [9] | 중간 |
| 동시 superclass 균형 | HYP+/STTC− 등 train의 5-class 조합에 bounded weighting/표집 | 동시 질환에 의존하는 지름길을 줄일 후보. 희소한 조합을 과도하게 반복하지 않고 클래스 prevalence 변화도 확인. Subclass label 불필요 | 조건부 |
| 증강 | 현재 jitter를 기본으로 작은 잡음/완만한 baseline 변화, feature-space mixup을 한 개씩 | 진단에 영향을 주는 전압과 간격을 보존해야 함. 큰 amplitude scaling, lead polarity flip, time warp는 기본 사용하지 않음. 원 waveform mixup은 생리적 두 ECG의 중첩이라 낮은 우선도 [10] | 중간 |
| SAM | 먼저 scheduler를 고정한 뒤 optimizer만 비교 | 날카로운 해를 피하는 regularization 후보. 보통 step당 두 gradient 계산과 BN 관리 필요, ECG 성능 보장 없음 [11] | 후순위 |

BatchNorm은 현재 유효한 모든 beat를 한꺼번에 보므로 beat가 많은 기록이 통계에 더 기여한다. Record BCE 가중치는 이미 동일하다. 박동 수/심박에 따른 오류 편향이 발견된다면 기록당 균형 beat 표집 또는 normalization 대조를 검토한다. GroupNorm으로 기계적으로 바꾸면 내부 전압 정보 처리도 달라지므로 개선을 가정하지 않는다.

Checkpoint 선택은 현재 validation BCE를 기본으로 보존한다. 향후 macro-AUROC 선택을 비교하려면 같은 학습 궤적에서 두 지표를 기록하고 사전에 기준을 정한다. Fold 9에서 결과가 가장 좋아 보이는 epoch·loss·seed를 사후 선택하지 않는다. 변경한 recipe를 처음부터 재학습하는 실험과 기존 best checkpoint에서 작은 LR로 추가 fine-tuning하는 실험은 분리한다.

## 더 큰 변화를 위한 사전학습과 통계적 결합

**Self-supervised pretraining은 다음 큰 축이다.** 입력 일부를 가리고 waveform 또는 latent feature를 예측한 뒤, 동일한 5-class loss로 fine-tune한다. ST-MEM은 시간·유도 masking, ECG-JEPA는 latent prediction의 근거다 [12,13]. 이는 과거 정상 AE의 reconstruction error로 gate를 만들던 방식과 다르며, 재구성 오차를 진단 threshold로 쓰지 않는다.

먼저 PTB-XL train folds 1–8 안에서만 pretrain하는 작은 실험과 random initialization의 동일 encoder를 비교한다. 외부 데이터/공개 pretrained weights는 더 큰 표현 학습의 가능성이 있지만, 해당 checkpoint의 pretraining 데이터에 PTB-XL fold 9/10 또는 중복 ECG가 포함됐는지 확인해야 한다. Label을 쓰지 않았어도 평가 ECG를 미리 본 모델은 지금의 엄격한 inductive 비교와 다르다. 출처가 검증되지 않은 weight를 바로 도입하지 않는다. 입력 길이/Hz/lead 순서/정규화도 checkpoint 규격에 맞춰야 한다.

Frozen encoder + 5-class linear probe → head를 먼저 적응 → 낮은 encoder LR로 전체 fine-tuning 순으로 가능성을 본다. 외부 사전학습이 성공하면 A를 student로 하는 distillation도 가능하지만 teacher의 gain을 먼저 확인한다. 단일 record의 모든 beat를 무조건 positive pair로 묶으면 예외 박동을 지울 수 있으므로 beat-level contrastive 목표는 신중히 설계한다.

**Ensemble/stacking은 점수 개선 가능성과 연구 기여를 구분한다.** 기존 mean/class의 고정 1:1 probability average는 비용이 가장 낮은 후보다. 유망하면 학습 환자의 OOF 예측으로만 규제된 logistic stacking이나 비음수 가중치를 맞추고 별도 validation에서 평가한다. Fold 9에 stacker를 fit한 점수를 다시 fold 9에서 성능으로 보고하지 않는다. 2026년 비교 preprint는 다른 모델들의 stacking으로 fold 10 macro-AUROC 0.936을 보고했지만, 여러 validation 사용과 입력 Hz 차이가 있어 우리 단일 모델의 보장된 목표값으로 가져오지 않는다 [14].

Calibration/threshold tuning은 예측 확률 해석이나 F1에 유용하다. 단일 클래스 점수에 같은 단조 증가 보정만 하면 순위가 같으므로 AUROC는 개선되지 않는다. Ranking 개선과 threshold 최적화를 구분한다. 전반적인 foundation-model 비교도 과제·입력·적응 방법에 따라 결과가 달라짐을 보여 주므로 모델 이름만으로 후보를 결정하지 않는다 [15].

## 제안하는 실행 순서와 중단 기준

모든 후보를 한 번에 조합하거나 grid 전체를 돌리지 않는다. 초기에는 Colab을 사용했고 현재는 사용자가 승인한 Vast GPU에서 실행한다. 아래는 최초 제안 순서이며 완료 상태는 위 후속 기록을 따른다.

1. **분석부터:** 5-class 오류 지도, mean/class 상보성, 데이터 품질/분포를 점검한다. 기존 예측의 고정 1:1 평균을 진단용으로 평가할 수 있다. 기존 fold 9에 맞춰 가중치를 탐색하지 않는다.
2. **학습법 점검:** A class의 고정 LR 대 decay를 같은 예산으로 비교한다. 이것이 후속 구조 평가의 공통 recipe를 정하는 저비용 실험이다. Mean도 기준표에 계속 둔다. EMA/SAM/loss를 동시에 바꾸지 않는다.
3. **주 구조 실험:** 원 A encoder 대 비슷한 용량의 multi-scale residual beat encoder. 원 0.8초/100 Hz/12유도/attention/5 outputs를 유지한다. Mean pooling에서도 효과가 이어지는지 확인하면 encoder와 attention의 효과를 분리할 수 있다. 다음 한 가지로 anti-alias downsampling 또는 crop consistency를 검증한다.
4. **작은 후보의 결과로 분기:** 깨끗한 입력과 위치 스트레스가 함께 나아지면 해당 구조를 유지하고 mean/attention 혼합을 점검한다. 안정성만 개선되면 robustness 결과로 보고하며 clean-AUROC 향상을 주장하지 않는다. CD/STTC 오류가 긴 구간과 연결되면 문맥/Hz 실험, HYP/동시 진단 편향이 남으면 5-class 조합 weighting/정량 feature를 선택한다.
5. **효과가 없으면 사전학습:** 계속 width/LR 조합을 늘리지 않고, 동일 encoder의 random 대 masked/latent pretraining 또는 출처가 검증된 외부 encoder로 전환한다. 새 대표를 고를 때는 macro-AUROC뿐 아니라 macro-AP·클래스 손실·비용을 함께 본다.

탐색 후보 수와 선택 기준을 사전에 기록한다. 작은 점 차이가 기존 환자 불확실성 수준에 머물면 우열 미확정으로 남긴다. 단일 구조 대비의 실패는 그 방법 전체의 불가능성을 뜻하지 않지만, 명확한 새 실패 원인 없이 미세 튜닝을 반복할 이유도 아니다. 확정 후보의 seed 재현 확인은 나중 단계로 유지한다.

## 확인한 일차 자료와 적용 범위

1. [Strodthoff et al., Deep Learning for ECG Analysis, 2020/2021](https://arxiv.org/pdf/2004.13701): 공식 multi-label benchmark, 표 VI의 100/500 Hz 대조. 고해상도의 일관된 이득 없음. 본 연구와 평가 fold가 다르므로 점수 직접 비교 금지.
2. [Cawley & Talbot, JMLR 2010](https://www.jmlr.org/papers/v11/cawley10a.html): 모델 선택 과정 자체의 과적합과 성능 추정 편향.
3. [Fawaz et al., InceptionTime](https://arxiv.org/abs/1909.04939): 다중 시간 규모 convolution의 일반 시계열 근거. 우리의 beat-level ECG 설계 성능을 입증하는 문헌은 아님.
4. [Zhang, ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html): anti-aliased downsampling으로 CNN의 shift sensitivity를 줄이는 방법. 원 검증은 영상.
5. [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/): 정량 feature, median beats와 자동 fiducial 자료. 자동 진단 statement와 waveform feature를 구분하고 자동 측정의 한계를 유지.
6. [Izmailov et al., UAI 2018](https://proceedings.mlr.press/r16/izmailov18a.html): SWA. EMA와 동일 알고리즘으로 인용하지 않음.
7. [Tarvainen & Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780): weight-averaged teacher와 consistency의 일반 근거. 두 crop의 supervised ECG consistency는 별도 제안.
8. [Yuan et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Yuan_Large-Scale_Robust_Deep_AUC_Maximization_A_New_Surrogate_Loss_and_ICCV_2021_paper.pdf): AUC surrogate 직접 최적화, 원 검증은 의료 영상. 본 연구의 BCE+ranking 제안과 구분.
9. [Ridnik et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html): multi-label 불균형을 위한 ASL, 원 검증은 이미지.
10. [Zhang et al., mixup](https://arxiv.org/abs/1710.09412): 보간 기반 regularization. ECG 파형 변형의 label 보존은 별도 확인 필요.
11. [Foret et al., ICLR 2021](https://openreview.net/pdf?id=6Tm1mposlrM): SAM, ECG 효과를 보장하지 않음.
12. [Na et al., ST-MEM, ICLR 2024](https://openreview.net/pdf?id=WcOohbsF4H): masked spatio-temporal ECG representation. 주 PTB-XL 실험은 multi-label 기록 제외/70-10-20 split이며 본 5-class 공식 fold와 다름.
13. [Weimann & Conrad, ECG-JEPA](https://arxiv.org/html/2410.13867v1): latent prediction pretraining; 초록의 0.945는 all-statements 과제이므로 우리 5-class 수치로 인용하지 않음. Published version: [Computers in Biology and Medicine, 2025](https://doi.org/10.1016/j.compbiomed.2025.110809).
14. [Multi-Label 12-Lead ECG Comparative Evaluation, 2026 preprint](https://arxiv.org/html/2609.12803v1): 공식 fold 5-superclass 및 heterogeneous ensemble. 단일 모델/ensemble, Hz, 평가 fold를 구분.
15. [Lunelli et al., BenchECG/xECG](https://arxiv.org/html/2509.10151v1): 다양한 downstream task와 adaptation 조건을 비교하는 근거. 후속 [2026 논문](https://doi.org/10.1038/s41746-026-03196-y)의 별도 benchmark 종합 점수를 PTB-XL superclass AUROC와 혼동하지 않음.

기존 결과 출처: [A4](../experiments/reference/beat_models/stage4_pooling/RESULTS.md), [B4](../experiments/archive/lead_geometry/stage4_contrast/RESULTS.md), [window/error audit](../experiments/reference/context_windows/FINDINGS.md). 제안의 효과는 아직 측정하지 않았다.
