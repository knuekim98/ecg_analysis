# 독립 방향 평가와 다음 단계

현재 실행: [조합 전 후보 확정](../experiments/active/candidate_finalization/README.md). 신규21개 학습 궤적으로 정밀도·seed·클래스별 손실을 점검하고 정확한 recipe와 후보 역할을 고정한다. BiGRU는 dropout .2/.4만 비교하고 다른 모델·전처리와 결합하지 않는다. 아래의 직전 단계 후속안은 이번 후보 확정 설계로 구체화했다.

2026-12-01 갱신. 원 **100 Hz / 0.8초 beat class-attention + two-view JS1**을 공통 기준으로 유지한다. Residual, EMA, 3-crop, 새 loss 등을 자동으로 누적하지 않는다. 기존 후보의 작은 신호와 손실은 [CANDIDATES](CANDIDATES.md)에서 구분한다. 실험별 README에 가설·대조·primary를 먼저 고정하고 RESULTS에 판단을 기록한다. 별도 자율 연구 일지는 추가하지 않는다.

## 완료한 독립 탐색

- [Checkpoint 선택 3-seed](../experiments/active/checkpoint_selection/REPRO_RESULTS.md): fold7 선택/fold8 비교에서 AUROC selector의 작지만 일관된 방향. BCE 기본 정책 유지.
- [ASL](../experiments/active/asymmetric_loss/RESULTS.md), [same-beat VICReg](../experiments/active/latent_pretraining/RESULTS.md): 현재 recipe의 손실을 확인해 미세 grid 중단.
- [Gaussian .02 mV](../experiments/active/signal_noise/RESULTS.md): 작은 성능 신호, 잡음 특이 하락폭 개선은 없음. 단일 seed 후보로 보존.
- [SAM .05](../experiments/active/sharpness/RESULTS.md): 작은 AUROC/AP 신호, 비용상 후순위. 단독 후보로 보존.
- [주석 감사](../experiments/reference/annotation_audit/RESULTS.md): 낮은 명시 likelihood와 오류의 연관. 사람 미검토 자료의 일괄 제거를 지지하지 않음. 라벨 오류의 인과적 증명은 아님.
- [25/50/100% 환자 수](../experiments/active/data_scaling/RESULTS.md): 100−50% AUROC +.009754 [.006777,.012770]. 독립 정보의 가치는 남아 있으나 외삽이나 외부 데이터 이득을 보장하지 않음.
- [주석 확신도 가중](../experiments/active/annotation_weighting/RESULTS.md): 원BCE 대비 손실, class-mean 대비 primary도 불확실한 음수. 현 가중 recipe 중단.
- [추가 입력 대역](../experiments/active/input_resolution/RESULTS.md): 같은250 Hz에서 high−low AUROC −.000131, 구간0 포함. 대역 grid 중단. 원100 Hz와의 점 차이는 입력 경로·구조가 함께 달라 미확인 후속 신호로 보존.
- [같은100 Hz 가중치 입력 교체](../experiments/reference/input_source/RESULTS.md): 제공100→직접500/100에서 AUROC +.000120/AP +.000389, 구간0 포함. Source 차이만으로250 Hz 점수 신호를 설명하지 않음. 재학습 ablation과 구분.
- [두 판별기](../experiments/active/morphology_experts/RESULTS.md): max−mean AUROC +.000155, 구간0 포함. 낮은비용의 작은 후보이나 positive expert 사용이 편중되어 미세grid는 보류.
- [표현 보간](../experiments/active/representation_mixup/RESULTS.md): 전체 AUROC 이득 미확인과 HYP 손실. 현재recipe를 후순위로 두고 alpha grid 중단.
- [Pooling 축소3-seed](../experiments/active/pooling_shrinkage/REPRO_RESULTS.md): 평균 AUROC +.000005/AP +.000974, 각1/3만 양수. 새두seed 평균음수로 전체개선 신호 재현 실패. MI AP개선/STTC AP손실 보존, 우선도 하향.
- [외부 동결 표현](../experiments/active/external_pretraining/RESULTS.md): ST-MEM pretrained .907877 대 random .780505로 표현 효과는 있으나 A .943000보다 낮음. 외부가중치 출처/입력/라이선스 검증범위를 명시했다.

- [외부 마지막block 적응](../experiments/active/external_adaptation/RESULTS.md): 두 조건 모두 epoch0 선택, 현recipe 추가이득 없음. 계수·해제층 grid 중단.
- [같은정보100→250 Hz](../experiments/active/sampling_grid/RESULTS.md): AUROC +.001592/AP +.005949/worst +.002394. AP 환자구간만 양수, 단일seed의 작은후보로 보존. 3.34배 학습비용과9.4%parameter 증가를 함께 기록.
- [느린 기저선 증강](../experiments/active/baseline_wander/RESULTS.md): AUROC +.001524/AP +.002329/worst +.001129, 구간0 포함. 다섯class AUROC 점 변화 양수, .05mV 합성기저선에서 AUROC +.002041의 양의구간. 오염 하락폭 감소 방향은 미확정이며 낮은추론비용의 재현 후보로 보존.

## 이번 독립 탐색에서 수행한 순서

2026-12-01 17:45 KST 사용자 결정으로 독립 방향성 연구의 범위를 넓혔다. 목표 마감은 오늘 밤12시(2026-12-02 00:00 KST). 앙상블/stacking/후보 조합은 독립 평가 이후로 보류한다.

1. [100 Hz 용량 대조](../experiments/active/encoder_capacity/RESULTS.md), 2 fits: 원폭 대비 AUROC −.002302, worst −.002567. 특정 폭 확대가250 Hz 경로의 신호를 재현하지 못했고 추가 width grid는 중단했다.
2. [전체10초 CNN/BiGRU](../experiments/active/global_architectures/RESULTS.md), 두 LR씩 4 fits: 선택된 seed42 BiGRU .939568 대 CNN .935335. Recurrent 기여의 양의 신호는 있으나 A .943000보다 낮다. A와의 pipeline 비교와 동일 앞단 대조를 구별한다.
3. [STFT power/complex 2D CNN](../experiments/active/global_architectures/RESULTS.md), 두 LR씩 4 fits: 선택 AUROC .894716/.900609로 현재 recipe의 손실. Complex가 power보다 좋아도 전체 CNN 격차를 메우지 못했다. 낮은 오류 상관만으로 앙상블 후보로 승격하지 않는다.
4. [기록별 BN / 선형 추세 제거](../experiments/active/normalization_context/RESULTS.md), 4 fits: record−uniform AUROC −.000023으로 개선 미확인. Detrend−native +.001570의 AUROC 구간은0 포함, AP +.004513/worst +.002161은 양의 환자 구간. MI 개선과 STTC 손실을 함께 보존한다. 두 변경을 결합하지 않았다.
5. [BiGRU 고정3-seed](../experiments/active/recurrent_replication/RESULTS.md), 새4 fits: seed42에서 선택된 LR.001을 고정하고43/44를 추가했다. CNN 대비 AUROC3/3 양수·평균 +.002703, AP2/3 양수·평균 +.004994지만 두 환자·seed 공동 구간은0을 포함한다. A 대비 AUROC −.003794의 공동 구간은 음수다. 확률 평균 대신 seed별 단독 지표/차이를 평균했다.

총18회 신규 학습이다. Seed42 재사용2개는 학습 횟수에서 제외한다. SHA 검증·전체 validation CPU 재추론·환자/label/초기화 확인과 결과 기록까지를 이번 단계의 완료 기준으로 삼았다. 전체 ECG 모델에 적용되지 않는 QRS-offset을 개선으로 계산하지 않는다. 새 fold9/10·ensemble·stacking·후보 조합은 실행하지 않는다.

## 다음 우선순위 — 이번 단계에서는 실행하지 않음

1. **후보를 좁히기:** A+JS 기준을 유지하고 EMA .99, GELU residual, 느린 기저선 증강,250 Hz 입력 경로, 선형 추세 제거의 근거·class tradeoff·비용을 같은 표에서 검토한다. BiGRU는 별도 구조로 보존하되 STFT 두 모델은 현 설정의 후순위로 둔다.
2. **선택을 바꿀 재현만 수행하기:** 추가 검증이 필요하면 추세 제거의 STTC 손실과 AP 신호, 또는 기존 기저선 증강/250 Hz 후보를 고정 설정에서 확인한다. 모든 후보에 일률적인3-seed를 요구하거나 새로운 미세grid를 열지 않는다. Gaussian .02의3-seed는 구현만 준비했고 여전히 미실행이다.
3. **그 다음 제한된 결합 단계:** 사용자가 정한 경계를 해제한 뒤에만 같은 구조의 다른 seed와 이질적 A/BiGRU의 실제 상보성을 비교한다. 단순 평균을 먼저 기준으로 두고, stacking은 patient-disjoint OOF 학습 예측을 확보했을 때만 검토한다. 단독 개선량을 합산해 결합 성능을 예상하지 않는다.

핵심 독립 질문을 충분히 넓혔으므로 지금은 LSTM 층수, CWT/FFT 창, normalization 종류, filter cutoff 등의 추가 grid보다 후보 선정·검증 설계가 우선이다. 새로운 이론·오류 분석의 근거가 생기면 별도 연구를 설계할 수 있다. 모든 가능한 구조의 탐색이 끝났다는 뜻은 아니다.

## 평가 경계와 다음 단계

현재 새 실험은 train1–7 / development8이다. Train-only normalization, 같은 initialization/crop RNG, unweighted validation BCE 선택, float32/AMP·TF32 off를 명시한다. 주 지표 macro-AUROC, 보조 macro-AP·5-class·Fmax·같은 token의 crop robustness·비용을 함께 본다. Fmax는 sample-centric validation-tuned 값이며 micro-F1 또는 독립 threshold 성능이 아니다.

환자 paired 구간은 고정 weights의 표본 불확실성이다. 단일 seed와 반복 사용한 development fold의 선택 편향을 해결하지 않는다. CI가 0을 포함한다고 효과 없음이나 동등성을 주장하지 않는다. 명백한 손실과 작은 유망 신호를 구분한다.

새 fold9/10 평가와 조합은 보류한다. 주요 방향 검토 후 재현·상보성·비용을 정리하여 후보를 추리고, 별도 결정된 단계에서만 조합과 최종 확인으로 넘어간다. [RESEARCH_PLAN](RESEARCH_PLAN.md)의 기존 구상과 [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)을 따른다.
