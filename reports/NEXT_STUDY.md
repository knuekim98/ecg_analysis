# 다음 연구: 독립 방향 탐색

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

## 현재 실행 순서

2026-12-01 17:45 KST 사용자 결정으로 독립 방향성 연구의 범위를 넓혔다. 목표 마감은 오늘 밤12시(2026-12-02 00:00 KST). 앙상블/stacking/후보 조합은 독립 평가 이후로 보류한다.

1. [100 Hz 용량 대조](../experiments/active/encoder_capacity/README.md): 준비된 원폭 대48/88/64channel의235,485parameter 대조를 먼저 실행한다. 250 Hz의235,685개와 가까운 예산으로 용량 설명을 검토하며 width grid가 아니다. 원JS 기준이고 기저선 증강을 추가하지 않는다.
2. 전체10초 ECG의 CNN+pooling 대 CNN+BiGRU를 구현·학습·단독 평가한다. Beat window/QRS 의존을 없애고 순서 모델링의 기여를 같은 CNN 앞단 대조로 분리한다. 사전 지정 소수 LR만 허용하며 새 구조를 한 LR의 실패로 폐기하지 않는다.
3. 같은100 Hz 원신호의 고정STFT를 입력하는 작은2D CNN을 독립 평가한다. Lead는 입력채널, 주파수×시간은2D축이다. 파워표현의 위상/부호 손실을 명시하며 복소표현은 필요시 별도 단독 대조한다. CWT/FFT 설정 대규모grid와 raster ECG 이미지는 이번 범위에서 제외한다.
4. [기록별 BN 기여/기저선 직선 추세](../experiments/active/normalization_context/README.md): train-only beat수/BN 표본 구성을 확인한 뒤 native/uniform-formula/record-weighted/detrend의4개 독립 조건을 실행하기로 결정했다. BN 질문은record−uniform, 기저선 질문은detrend−native이며 둘을결합하지않는다. 기존 유망후보의 추가seed와 조합보다 미탐색 방향 평가를 우선한다.
5. 초기전체ECG8fit의BiGRU−CNN AUROC+.004233의환자구간이양수여서 [고정3-seed확인](../experiments/active/recurrent_replication/README.md)을추가했다. LR.001을고정해새seeds43/44만4fit학습하며seed42는재사용한다. A보다낮은단독성능과이질적계열의가능성을구분하며ensemble을계산하지않는다.
6. 단독 지표·class별 오류·공통 신호스트레스·비용과 불확실성을 정리해 독립 단계의 종료 결정을 남긴다. 전체ECG 모델에 적용되지 않는 QRS-offset을 개선으로 계산하지 않는다. 신규 fold9/10은 사용하지 않는다.

이후 위 독립 실험 결과와 비용을 보고 남은 미탐색 방향을 결정한다. Gaussian .02의 3-seed는 구현만 준비했고 보류했다. 연구 구상의 모든 항목을 의무적으로 실행하거나 현재 결과에 맞춰 큰 grid를 만들지 않는다. 외부 source의 공개 cohort 확인과 개별 환자 중복 검증을 혼동하지 않는다.

## 평가 경계와 다음 단계

현재 새 실험은 train1–7 / development8이다. Train-only normalization, 같은 initialization/crop RNG, unweighted validation BCE 선택, float32/AMP·TF32 off를 명시한다. 주 지표 macro-AUROC, 보조 macro-AP·5-class·Fmax·같은 token의 crop robustness·비용을 함께 본다. Fmax는 sample-centric validation-tuned 값이며 micro-F1 또는 독립 threshold 성능이 아니다.

환자 paired 구간은 고정 weights의 표본 불확실성이다. 단일 seed와 반복 사용한 development fold의 선택 편향을 해결하지 않는다. CI가 0을 포함한다고 효과 없음이나 동등성을 주장하지 않는다. 명백한 손실과 작은 유망 신호를 구분한다.

새 fold9/10 평가와 조합은 보류한다. 주요 방향 검토 후 재현·상보성·비용을 정리하여 후보를 추리고, 별도 결정된 단계에서만 조합과 최종 확인으로 넘어간다. [RESEARCH_PLAN](RESEARCH_PLAN.md)의 기존 구상과 [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)을 따른다.
