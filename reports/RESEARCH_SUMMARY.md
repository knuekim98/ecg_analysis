# 연구 결과와 보고서 구성

2026-12-02. 공식 8/1/1 분할에서 EMA·BiGRU·grid 평균과 EMA 단독 계열의 fold 10 평가를 완료했다. 두 후보의 macro-AUROC는 0.93146 대 0.92974이며, 환자 단위 차이의 95% 구간은 [+0.00054, +0.00295]다. [1차 보고서](FOLD10_BENCHMARK.md)에 5-class 지표, 비용과 문헌 비교를 정리했다.

2026-12-01 갱신. **조합 전 후보 확정을 완료했다.** 앞선 독립 탐색18회에 이어 이번에는 신규21개 학습 궤적/33개 checkpoint를 감사했다. 원 A를 기준으로 EMA .99, 같은정보250 Hz 경로, CNN–BiGRU dropout .2를 주 후보로 고정하고 Gaussian/선형 추세 제거/GELU/기저선 증강은 예비로 남겼다. [후보 확정 결과](../experiments/active/candidate_finalization/RESULTS.md)와 [정확한 recipe](../experiments/active/candidate_finalization/FROZEN_CANDIDATES.json)를 다음 단계의 기준으로 사용한다.

Fold8/3-seed 평균 AUROC/AP: 원 A .942975/.855512, EMA .944811/.860387,250 Hz .944459/.859542, BiGRU .939181/.846867, detrend .943636/.857710. EMA 차이의 환자·seed 공동구간은 두 지표 모두 양수다. BiGRU dropout .4는 세 seed에서 .2보다 낮아 제외했고, detrend의 STTC 손실은 평균 −.002495로 예비 분류의 이유다. 새 앙상블·후보 조합·fold9/10은 아직 수행하지 않았다. 반복fold8의 탐색적 근거이며 test/SOTA 확인이 아니다. [NEXT_STUDY](NEXT_STUDY.md), [CANDIDATES](CANDIDATES.md)를 따른다.

아래는 앞선 독립 탐색의 이력이다. 단일seed 행을 이번3-seed 확정 결과와 혼동하지 않는다.

| 최근 완료한 질문 | 관찰과 판단 | 상세 |
| --- | --- | --- |
| 전체 ECG CNN–BiGRU | Seed42 .939568 대 같은 앞단 CNN .935335. 고정3-seed 평균 .939181 대 .936478, AUROC3/3 양수. AP2/3 양수이며 기존 A보다 세 seed 모두 낮음. 이질적 단독 후보로 보존 | [초기8fit](../experiments/active/global_architectures/RESULTS.md), [3-seed](../experiments/active/recurrent_replication/RESULTS.md) |
| STFT 2D CNN | Power .894716 / complex .900609. 두 LR 모두 조기 과적합, 전체 CNN보다 뚜렷하게 낮음. Complex 상대 개선과 단독 실패를 구분하고 현재recipe 후순위 | [결과](../experiments/active/global_architectures/RESULTS.md) |
| Record-balanced BN | Uniform 산술 대조 대비 AUROC −.000023/AP −.000222, 작은 변화이며 구간0 포함. 원 A 대조 재현 확인, 현 방식 추가 가치 작음 | [결과](../experiments/active/normalization_context/RESULTS.md) |
| 선형 추세 제거 | AUROC .944570/AP .859150. 원 A 대비 AUROC +.001570 구간0 포함, AP +.004513/worst +.002161의 환자 구간 양수. MI 개선과 STTC 손실이 함께 있는 단일seed 후보 | [결과](../experiments/active/normalization_context/RESULTS.md) |
| 100 Hz 용량 대조 | AUROC −.002302, worst −.002567의 구간 음수. 특정 폭 증가가250 Hz 보간 신호를 재현하지 못함. 순수 격자 효과로 단정하지 않음 | [결과](../experiments/active/encoder_capacity/RESULTS.md) |
| 느린 기저선 증강 | AUROC +.001524/AP +.002329, 구간0포함. 다섯class AUROC양의 점 신호·합성기저선 하락폭 감소방향, 재현 후보 | [결과](../experiments/active/baseline_wander/RESULTS.md) |
| 같은정보100→250 Hz 경로 | AUROC +.001592/AP +.005949/worst +.002394, AP 환자구간만양수. 정보량 증가 없는 작은신호, 용량·비용은 별개 | [결과](../experiments/active/sampling_grid/RESULTS.md) |
| 외부 마지막block 적응 | 두조건 모두 best epoch0, AUROC 약.907877로 적응이득 없음. 현LR/해제층 grid중단 | [결과](../experiments/active/external_adaptation/RESULTS.md) |
| Checkpoint 선택3-seed | 별도fold7 선택/fold8 비교에서 AUROC selector 평균 ΔAUROC +.000748/AP +.001800, 모두3/3 양수이나 공동구간0 포함. BCE 정책 유지 | [결과](../experiments/active/checkpoint_selection/REPRO_RESULTS.md) |
| ASL / latent VICReg | ΔAUROC −.006740/−.004858, 현재recipe 손실. 미세grid 중단 | [ASL](../experiments/active/asymmetric_loss/RESULTS.md), [VICReg](../experiments/active/latent_pretraining/RESULTS.md) |
| 작은 신호 잡음 | ΔAUROC +.000840/AP +.003357, 단일seed 구간0 포함. 잡음 특이 하락폭 감소는 없음 | [결과](../experiments/active/signal_noise/RESULTS.md) |
| SAM .05 | ΔAUROC +.000666/AP +.003838, 구간0 포함. 원1-pass 대비 약2배 시간으로 후순위 후보 | [결과](../experiments/active/sharpness/RESULTS.md) |
| 25/50/100% 환자 수 | 같은 최대update에서 AUROC .921370/.931652/.941406. 100−50 +.009754 [.006777,.012770]. 데이터 이득은 남으나 외삽 금지 | [결과](../experiments/active/data_scaling/RESULTS.md) |
| 주석·중복 감사 | 낮은 명시likelihood와 높은 BCE의 보정 연관. 미검토 자료 제거를 지지하지 않음. Labeled folds1–8의100Hz exact duplicate 0 | [결과](../experiments/reference/annotation_audit/RESULTS.md) |
| 주석 확신도 가중 | 원BCE 대비 AUROC −.002872/AP −.005890, 구간 음수. 낮은확신도 HYP 등의 손실, 현recipe 중단 | [결과](../experiments/active/annotation_weighting/RESULTS.md) |
| 추가 입력 대역 | 같은250 Hz에서 high−low AUROC −.000131/AP −.000362, 구간0 포함. 원100 Hz와의 점 차이를 대역 효과로 해석하지 않음 | [결과](../experiments/active/input_resolution/RESULTS.md) |
| 두 affine 판별기 | Max−mean AUROC +.000155/AP +.000437, 구간0 포함. 양성expert 사용 편중, 낮은비용의 작은 신호로 보존 | [결과](../experiments/active/morphology_experts/RESULTS.md) |
| 표현 공간 mixup | AUROC −.000749/AP +.000499, 구간0 포함. HYP −.006967의 구간 음수, 약1.31배 시간으로 현recipe 보류 | [결과](../experiments/active/representation_mixup/RESULTS.md) |
| 고정 .5 pooling3-seed | 평균 AUROC +.000005/AP +.000974, 공동구간0 포함·각1/3양수. 새두seed평균음수, MI AP개선/STTC AP손실 보존. 우선도 하향 | [반복 결과](../experiments/active/pooling_shrinkage/REPRO_RESULTS.md) |
| 외부 ST-MEM 동결 표현 | Random .780505→pretrained .907877로 표현효과 확인, 현A 대체수준 미달. Head-only/마지막block 적응으로 분기 | [결과](../experiments/active/external_pretraining/RESULTS.md) |

이 표의 새 점수는 내부 development fold8이다. 아래의 기존 fold9 대표 수치와 문헌 test 수치를 직접 순위화하지 않는다. 각 bootstrap은 반복 탐색의 선택 편향을 제거하지 않으며, 단일seed와 재현 확인 결과를 구분한다. [평가 절차](EVALUATION_PROTOCOL.md), [문헌 비교](LITERATURE_COMPARISON.md)를 따른다.

이번 추가 결과만으로 원 A+JS를 교체하지 않는다. BiGRU−CNN의 환자+seed 공동 구간은 AUROC [−.000321,.005915], AP [−.002361,.012344]로0을 포함한다. A 대비 AUROC −.003794의 공동 구간 [−.006335,−.001276]은 음수다. STFT의 낮은 오류 상관에는 더 큰 오류 자체가 섞여 있어 앙상블 이득의 근거로 삼지 않는다. 추세 제거는 평균 점수만 보면 유망하지만 STTC 손실의 재현 여부가 채택 판단에 중요하다. 더 많은 미세grid보다 후보별 근거를 고정하고 후속 재현·결합 평가를 별도 설계할 시점으로 판단한다.

## 현재 근거가 있는 결론

1. **전처리에서 진폭 정보를 유지하는 것이 중요했다.** Record/lead별 z-score 대신 raw mV와 train-only 공통 RMS를 쓰면서 CNN validation AUROC는 0.900880 → 0.917689, Transformer는 0.893081 → 0.916774로 개선됐다. 당시 checkpoint의 기록 범위와 비교 조건은 [전처리 비교](../experiments/reference/preprocessing_audit/train_rms/COMPARISON.md)에 남겼다. 이 한 비교를 모든 ECG 모델에 대한 인과적 결론으로 일반화하지 않는다.
2. **작은 beat CNN과 단순 집계가 유효했다.** Mean-jitter와 class-attention은 global CNN보다 좋은 결과를 얻었다. 두 집계 방식의 차이 +0.000519는 환자 bootstrap 95% 구간 [−0.000778, +0.001884]이므로 class-attention의 확정적 우위로 보고하지 않는다. Transformer/fusion과 uniform-window 대조는 이 결론을 설명하는 필수 ablation으로 함께 보존했다.
3. **후속 실험의 뚜렷한 성과는 crop 위치 변화에 대한 내성이다.** Two-view 학습 묶음에서 ±20/±40 ms 위치 이동의 성능 하락이 크게 줄었다. JS의 추가 효과는 clean AUROC보다 robustness에서 나타났다. JS − two-view control의 최악 offset AUROC 차이는 +0.001232 [0.000549, 0.001783], clean 차이는 −0.000013 [−0.000300, +0.000301]이다. 합성 crop 이동 검사는 실제 QRS 검출 오류율이나 임상 robustness 자체를 측정하지 않는다.
4. **Lead geometry, 학습률 decay, multi-scale, coarse readout, masked 초기화, 대표 파형 보조 경로의 이득은 확인되지 않았다.** Masked 초기화는 matched control 대비 macro-AUROC −0.002330 [−0.004541, −0.000133], AP −0.008946 [−0.015681, −0.001985]였다. 평균·중앙값 파형 보조 경로는 AUROC 차이 +0.000015/−0.000023으로 사실상 비슷했고, 작은 AP 상승도 구간에 0을 포함했다. 세부 설정과 negative control을 보존한다. 선택한 구현이 개선되지 않았다는 결과이며 각 연구 방향 전체가 불가능하다는 뜻은 아니다.
5. **높은 형태 변동을 단순히 제거할 잡음으로 볼 수 없다.** Label 조합·age·sex 보정 후 residual–BCE 연관의 BH q=0.0278이었지만 추가 파형/RR 보정 구간은 0을 포함했다. 큰 residual beat 제거는 고정 JS AUROC 0.932091→0.930718, AP 0.826143→0.821772로 낮췄다. 품질 flag의 독립적 연관, 제거의 이득, 자동 간격 fusion의 근거는 확인되지 않았다.
6. **5개 정량 특징의 보조 MLP는 채택할 만큼 명확한 이득이 없었다.** 영벡터와 실제 특징의 같은 구조·초기 state 대조에서 내부 fold-8 AUROC는 +0.000409 [0.000047,0.000776]였다. 설정을 바꾸지 않은 fold-9 확인에서는 AUROC 0.932093→0.932364, AP 0.826102→0.826836으로 작게 높았지만 두 차이와 최악 offset 차이의 구간 모두 0을 포함했다. 내부 점수를 fold-9 성능과 직접 비교하지 않으며 이번 특징/head를 추가 탐색하지 않는다.
7. **Ranking 보조 손실은 작은 AP 개선 신호가 있지만 채택 근거가 부족하다.** Weight 0.1 고정 3-seed 평균 AUROC는 0.942976→0.943210, AP는 0.855514→0.856178이었다. AP가 세 seed 모두 높았으나 AUROC·robustness는 seed 43에서 낮았고 평균 차이의 구간도 0을 포함했다. 기준 모델은 JS로 유지한다. 이 내부 fold-8 결과를 fold-9 성능과 직접 비교하지 않으며 모든 ranking 방식이 무효라고 결론 내리지 않는다.
8. **EMA의 내부 이득은 반복됐지만 fold-9 원래 위치 성능에서는 확정되지 않았다.** 같은 JS 경로의 내부 fold-8 평균 AUROC는 0.942974→0.944812, AP는 0.855512→0.860391로 세 seed 모두 높았다. 이후 고정 .99의 fold-9 AUROC는 0.932089→0.933316으로 높았지만 차이 구간에 0을 포함했고 AP는 0.826145→0.826186으로 거의 같았다. **Fold-9 최악 offset AUROC +0.001944 [0.000619,0.004089]의 robustness 이득은 남았다.** 내부 decay .9/.99/.999 중 .99가 세 seed 모두 AUROC/AP가 가장 높았지만 .9와 차이의 환자+seed 구간은 0을 포함했다. 느린 .999는 현재 조기 종료 예산에서 뒤처졌다. Weight/BN 동시 평균과 제한된 예산의 결과다. 기존 JS를 유지하고 추가 EMA 계수·epoch 탐색 없이 다른 주제로 전환한다.
9. **일부 superclass 조합의 BCE 개선이 전체 순위 개선으로 이어지지는 않았다.** Train-only bounded weighting에서 HYP 단독 record BCE는 0.522990→0.392138로 줄었지만 NORM/STTC 단독은 높아졌다. Macro-AUROC 차이 −0.001880의 환자 구간은 0을 포함하며, STTC AUROC −0.004722 [−0.009241,−0.000809]와 최악 offset −0.002385 [−0.004969,−0.000106]는 낮았다. HYP AP의 점 개선은 보존하지만 이 가중 설정은 채택하지 않는다. HYP 전체 AUROC에는 서로 다른 STTC strata의 양성·음성 쌍도 포함돼 조건부 지표와 방향이 다를 수 있었다.

10. **Post-pooling GELU의 추가 이득은 확정되지 않았다.** 같은 초기 출력·base weight·후보 파라미터 수를 맞춘 내부 대조에서 GELU−control AUROC는 +0.000492 [−0.000244,+0.001320], GELU−affine은 +0.000284 [−0.000242,+0.000889]였다. Affine/GELU AP는 +0.002984/+0.001956의 양의 구간이지만 다중 비교 보정 없는 단일 seed 신호이며 주로 HYP 점 변화에서 나왔다. 최악 offset 구간은 0을 포함한다. 새 control은 기존 JS의 weight/history/지표를 정확히 재현했고 세 조건 모두 best 18/종료 23 epoch였다. 작은 AP 신호를 보존하면서 head 미세 탐색은 확대하지 않는다.

![저장된 fold-9 결과와 crop 위치 민감도](figures/research_overview.png)

## 본문에 사용할 대표 수치

모두 5-superclass, fold 9의 2,146 ECG / 1,917명, seed 42 결과다. Train은 공식 folds 1–8의 17,084 ECG다. Fmax는 **sample-centric validation-tuned Fmax**이며 micro-F1이 아니다. 최악 이동 AUROC는 같은 token을 유지한 0/±20/±40 ms 중 최솟값이다. 원래 crop과 matched-zero crop은 경계 token 구성 때문에 구별한다.

| 모델 / 설정 | Macro-AUROC | Macro-AP | Fmax | 최악 이동 AUROC |
| --- | ---: | ---: | ---: | ---: |
| CNN, record z-score | 0.900880 | 0.749524 | 0.778062 | — |
| CNN, train RMS | 0.917689 | 0.790220 | 0.789723 | — |
| Transformer, train RMS | 0.916774 | 0.795867 | 0.790196 | — |
| Beat mean + jitter | 0.931182 | 0.820768 | 0.806971 | 0.916984 |
| Beat class-attention + jitter | 0.931701 | 0.821045 | 0.808491 | 0.911224 |
| Two-view control | 0.932104 | 0.825883 | 0.812501 | 0.927667 |
| Two-view + JS | 0.932091 | 0.826143 | 0.812495 | 0.928899 |

수치는 [checkpoint 전체 목록](CHECKPOINTS.md)의 원본 `run.json` / 전처리 `summary.json`에서 확인할 수 있다. 목록의 [CSV](checkpoints.csv)에는 새 상대 경로, 지표 출처와 SHA-256을 함께 기록했다. 대표 그림과 목록은 `python tools/build_research_index.py`로 재생성한다.

## 실험 장부

| 단계 / 질문 | 관찰 및 결정 | 기록 위치 / 보고 용도 |
| --- | --- | --- |
| 초기 CNN / AE-TF | AE gate가 ungated classifier를 개선하지 못함. 초기 과제·지표와 현재 5-class 비교를 구분 | [baseline](../experiments/reference/baselines/README.md). 초기 weight 3개는 `checkpoints/archive/legacy_baselines/`; 직접 순위 비교 제외 |
| 전처리 감사 | 진폭 제거 문제를 수정, raw mV + train RMS 채택 | [전후 비교](../experiments/reference/preprocessing_audit/train_rms/COMPARISON.md). 본문 핵심 |
| 데이터 / QRS 점검 | 500 Hz II/V2/V5 consensus 검출, 100 Hz R−0.30/+0.50초 window, 빈 beat 기록 유지 | [데이터](../experiments/reference/data_audit/RESULTS.md), [token 설계](../experiments/reference/beat_models/DESIGN.md). Methods 및 품질 점검 |
| A1: beat / global / uniform | Mean 0.929071, global 0.917689. Fusion은 beat mean 개선 실패 | [A1 결과](../experiments/reference/beat_models/stage1_beat_vs_global/RESULTS.md). Beat 도입 근거·필수 대조 |
| A2: Transformer / RR | Mean을 대체할 근거 없음 | [A2 결과](../experiments/reference/beat_models/stage2_transformers/RESULTS.md). 보조 ablation |
| A3: jitter | Mean의 위치 이동 민감도를 크게 완화 | [A3 결과](../experiments/reference/beat_models/stage3_jitter/RESULTS.md). 본문 robustness |
| A4: pooling | Class-attention 0.931701, mean-jitter 0.931182. 확정적 우열은 아님 | [A4 결과](../experiments/reference/beat_models/stage4_pooling/RESULTS.md). 본문 모델 비교 |
| B1: 8 lead / 재구성 / gate | 8 lead 0.930714, 재구성 0.931710. 원 class-attention을 개선하지 못함 | [B1 결과](../experiments/archive/lead_geometry/stage1_lead_subsets/RESULTS.md). 부록 |
| B2: lead / plane / Cabrera | Geometry의 일관된 추가 이득 없음 | [B2 결과](../experiments/archive/lead_geometry/stage2_geometry/RESULTS.md). Negative control |
| B3: temporal lead / 긴 학습 | 더 긴 epoch만으로 개선되지 않음; 일부 선택 weight는 B2와 동일 | [B3 결과](../experiments/archive/lead_geometry/stage3_temporal/RESULTS.md). 부록, 중복 파일도 provenance 보존 |
| B4: neighbor / scrambled | Neighbor 0.931214 vs scrambled 0.931972. Neighbor−scrambled CI [−0.002146,+0.000504] | [B4 결과](../experiments/archive/lead_geometry/stage4_contrast/RESULTS.md). Geometry 가설의 negative control |
| 5-class 오류 / 입력 문맥 | HYP·STTC 동반 및 crop 민감도 검토. P/T 일부 누락만으로 오류를 설명하지 못함 | [문맥 감사](../experiments/reference/context_windows/FINDINGS.md), [후속 구상](RESEARCH_PLAN.md). 분석 절 |
| LR constant / cosine | Class cosine 0.931747, mean cosine 0.931270. 작은 차이로 우위 확정 불가 | [LR 결과](../experiments/archive/lr_schedule/RESULTS.md). 보관 |
| Temporal multi-scale | Control 0.931701 → multi 0.927254. 채택하지 않음 | [결과](../experiments/archive/temporal_scale/RESULTS.md). 보관 |
| Two-view / JS | Clean 점수는 유사, 이동 robustness 개선. JS를 다음 실험 기준으로 유지 | [결과](../experiments/reference/crop_consistency/RESULTS.md). 본문 핵심 |
| Coarse temporal readout | AUROC 0.930763 / AP 0.819172, control AP 0.826143. MI 저하, HYP AUROC 상승만으로 채택 불가 | [결과](../experiments/archive/coarse_readout/RESULTS.md). 보관 |
| Masked waveform pretraining | AUROC 0.929759/AP 0.817199로 control 0.932089/0.826145보다 낮음. 채택하지 않음 | [결과](../experiments/active/masked_pretraining/RESULTS.md). 복원 목적과 진단 표현의 차이 |
| 대표 파형 보조 경로 | Control/mean/median AUROC 0.932089/0.932103/0.932066. AP와 robustness의 확정적 이득 없이 학습 시간 약 16–17% 증가. 채택하지 않음 | [결과](../experiments/active/template_morphology/RESULTS.md). Vast 대조 및 negative result |
| JS 품질·정량 형태 분석 | 높은 residual과 오류 연관. 단순 beat 제거는 성능 저하; 파형/RR 추가 보정 후 연관 불확실 | [결과](../experiments/reference/quality_morphology/RESULTS.md). 오류 분석·다음 실험 근거 |
| 정량 특징 보조 MLP | 내부 fold-8 기준 통과 후 동일 설정으로 fold-9 확인. AUROC +0.000271, AP +0.000734이나 구간에 0 포함. 기존 JS 유지 | [결과](../experiments/active/quantitative_features/RESULTS.md). 입력 정보의 추가 가치 대조, 총 4회 Vast 학습 |
| BCE + ranking loss | 내부 fold-8 AUROC +0.000175/AP +0.000282, 두 구간에 0 포함. Robustness 이득도 불확실. Fold-9 진행 기준 미달, JS 유지 | [결과](../experiments/active/ranking_loss/RESULTS.md). 동일 모델의 학습 목적 대조, 2회 Vast 학습 |
| Ranking 0.1 고정 3-seed | 평균 AUROC +0.000234/AP +0.000664, 환자+seed 구간에 0 포함. AP 3/3, AUROC·robustness 2/3 양수. JS 유지, 계수 탐색 보류 | [결과](../experiments/active/ranking_loss/REPRO_RESULTS.md). Seed 42 재사용 + 43/44 추가 4회 학습. 평균은 ensemble 점수가 아님 |
| 같은 경로 online / EMA 0.99 | 내부 fold-8 AUROC +0.001531/AP +0.004820 및 최악 offset +0.002221의 환자 구간 모두 양수. HYP 약점은 남음. 추가 seed 확인 후보 | [결과](../experiments/active/weight_averaging/RESULTS.md). 학습 경로 1개/두 checkpoint, 공유 학습 200.75초. 추론 ensemble 아님 |
| EMA 0.99 고정 3-seed | 평균 AUROC +0.001837/AP +0.004879, 환자+seed 구간 모두 양수. AUROC·AP·최악 offset 3/3 개선. 고정 fold-9 확인 후보 | [결과](../experiments/active/weight_averaging/REPRO_RESULTS.md). Seed 42 재사용 + 43/44 추가 경로 2개, 신규 공유 학습 합계 401.36초 |
| EMA fold-9 / decay 3-seed | Fold-9 AUROC/AP 차이 구간에 0 포함, JS 유지. 내부 .99가 .9/.999보다 AUROC/AP가 높음. 추가 EMA 탐색 정리 | [결과](../experiments/active/weight_averaging/FOLLOWUP_RESULTS.md). 새 공유 경로 4개/14 weights. 기존 3-seed와 같은 seed를 다시 썼으므로 6-seed로 합산하지 않음 |
| 5-class 조합 균형 사전 분석 | Train NORM 단독 6,354건/HYP 단독 351건, HYP 단독 검증 BCE가 높음. 인과적 불균형 효과로 단정하지 않고 bounded-weight BCE 대조를 설계 | [분석·설계](../experiments/active/class_balance/README.md). 추가 subclass 없이 5개 출력 유지 |
| 조합별 bounded BCE 대조 | 내부 AUROC −0.001880/AP +0.000599. HYP 단독 오류 감소와 NORM/STTC 손실이 동반, STTC·최악 offset 구간 음수. 채택하지 않음 | [결과](../experiments/active/class_balance/RESULTS.md). 동일 초기화 두 번 학습/422.61초, 새 control은 기존 JS를 정확히 재현 |
| Post-pooling affine / GELU | 내부 GELU AUROC +0.000492이나 구간에 0 포함. Affine AP +0.002984, GELU +0.001956의 신호. 비선형성·robustness 이득 확정 불가, 기존 head 유지 | [결과](../experiments/active/nonlinear_readout/RESULTS.md). 같은 초기 출력, 후보 용량 일치, 3회/600.12초. 다음은 확장 문맥 정보 대조 |

`reference` 안의 일부 성능이 낮은 모델은 비교 근거이므로 남겼다. `archive`에서도 설명력이 있는 negative control은 보고서에 인용한다. 과거 구상에서 언급한 하위 진단 학습은 채택하지 않았으며 현재 연구 목표는 계속 5 superclass다.

## 보고서 작성 시 남겨 둘 경계

- 원본 캐시 단위, train-only RMS, 환자별 공식 split, QRS 검출 lead와 window, missing/padding 처리, record-level loss를 Methods에 명시한다.
- AUROC/AP와 crop 이동 결과를 함께 보고한다. 주 지표가 조금 높은 한 실행만 골라 확정적 개선이나 SOTA로 부르지 않는다.
- 일반 환자 bootstrap 구간은 고정한 weight의 표본 불확실성이다. Ranking과 EMA 후속에서는 3-seed SD와 환자+seed 구간을 추가했지만, 세 seed만으로 seed 분포를 충분히 추정하거나 누적 선택 편향을 제거할 수 없다. Baseline 전체의 3-seed 확인은 별도로 보류 중이다.
- 문헌의 test 성능과 현재 validation 성능을 직접 순위화하지 않는다. Fold 10은 최종 설정 확정 후의 평가를 위해 남긴다.
- `outputs/`의 record별 예측·상세 그림은 로컬 분석 자료다. 보고서 공유용 지표·그림은 `reports/`에서 선별한다. 모든 지표의 원본은 checkpoint 묶음과 함께 보존한다.
