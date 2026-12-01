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

## 현재 실행 순서

1. [표현 보간](../experiments/active/representation_mixup/README.md): 학습 완료, CPU 재현/robustness 확인 중. AUROC 개선 미확인과 HYP 손실을 확인한 뒤 현recipe 판단을 기록한다.
2. [Pooling 축소](../experiments/active/pooling_shrinkage/README.md): 원 attention 대 attention/mean .5/.5의 단일 encoder 대조를 실행 중이다. Parameter 수·초기출력·RNG를 맞추고 학습된 weight 집중도도 확인한다. 별도 모델 ensemble이나 기존 후보 조합이 아니다.
3. [외부 동결 표현](../experiments/active/external_pretraining/README.md): 공개 ST-MEM과 같은 구조의 random frozen 대조가 다음이다. 논문상 외부 cohort, 공개encoderSHA·설정을 확인했다. 실제 사전학습 record 목록은 없어 개별 중복 검증과는 구분한다. 동일한 중심9초/선형head에서 pretraining 표현의 기초 가치를 확인하며 기존 A에 결합하지 않는다.

이후 기존 구상의 표현 공간 보간 규제와, 남은 후보의 재현성 확인 중 정보 가치가 큰 쪽을 선택한다. 연구 구상의 모든 항목을 의무적으로 실행하거나 현재 결과에 맞춰 큰 grid를 만들지 않는다. 외부 사전학습은 pretraining cohort와 PTB-XL 평가 환자 중복을 확인할 수 있을 때만 별도 설계한다.

## 평가 경계와 다음 단계

현재 새 실험은 train1–7 / development8이다. Train-only normalization, 같은 initialization/crop RNG, unweighted validation BCE 선택, float32/AMP·TF32 off를 명시한다. 주 지표 macro-AUROC, 보조 macro-AP·5-class·Fmax·같은 token의 crop robustness·비용을 함께 본다. Fmax는 sample-centric validation-tuned 값이며 micro-F1 또는 독립 threshold 성능이 아니다.

환자 paired 구간은 고정 weights의 표본 불확실성이다. 단일 seed와 반복 사용한 development fold의 선택 편향을 해결하지 않는다. CI가 0을 포함한다고 효과 없음이나 동등성을 주장하지 않는다. 명백한 손실과 작은 유망 신호를 구분한다.

새 fold9/10 평가와 조합은 보류한다. 주요 방향 검토 후 재현·상보성·비용을 정리하여 후보를 추리고, 별도 결정된 단계에서만 조합과 최종 확인으로 넘어간다. [RESEARCH_PLAN](RESEARCH_PLAN.md)의 기존 구상과 [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)을 따른다.
