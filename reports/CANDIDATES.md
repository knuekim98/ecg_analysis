# 개선 후보의 근거와 조합 우선순위

2026-12-01 갱신. 사용자의 연구 방향에 따라 **통계적으로 확정되지 않았다는 이유만으로 효과 없음으로 분류하지 않는다.** 개별 실험의 사전 primary 판정은 보존하고, 종합 모델의 후보 여부는 별도로 관리한다. 구간이 0을 포함하는 것과 동등성 입증은 다르다. 다음 분류는 순위·비용·robustness·seed 일관성을 함께 보는 연구 우선순위이며 새 유의성 검정이 아니다.

**독립 방향의 단독 평가를 기준으로 분류한다.** 전체 ECG CNN–BiGRU와 STFT 2D CNN, 기록별 BN과 추세 제거까지 범위를 넓혔다. 아래 “조합 후보”는 미래 후보의 보존을 뜻하며 즉시 실행하거나 새 대조군에 기본 적용한다는 뜻이 아니다. 이미 완료한 과거 조합 결과는 보존하지만 이번 단계의 새 조합·앙상블·fold9/10 평가는 없다.

## 이번에 확정한 범위

[후보 확정 결과](../experiments/active/candidate_finalization/RESULTS.md): 신규21개 궤적,33개 모델의 FP32/3-seed 감사 완료. **기준 A / 주 후보 EMA .99, 같은정보250 Hz, CNN–BiGRU .2 / 예비 Gaussian .02, 선형 추세 제거, GELU residual, 기저선 .02**로 고정했다. BiGRU .4는 세 seed의 AUROC/AP 손실로 제외했다. 6개 A 변형은 모두 사전 적격 규칙을 통과했으며 주/예비 구분은 비용·효과 크기·class 손실에 따른 사후 자원 배분이다. 예비 후보는 미완료 또는 효과 없음이 아니다.

정확한 설정·출처·SHA·세 seed 모델은 [FROZEN_CANDIDATES.json](../experiments/active/candidate_finalization/FROZEN_CANDIDATES.json)을 사용한다. 이번 통계는 환자·seed 공동구간을 포함하고 과거 TF32 평가와 구분한다. 다음 단계는 [NEXT_STUDY](NEXT_STUDY.md)의 제한된 비교이며 후보를 자동 누적하지 않는다. 아래의 다른 과거 방향은 보고용 근거로 보존하되 첫 조합에서 사용하지 않는다. 고정3-crop은 모델과 분리한 예비 추론 정책이다.

| 구분 | 후보 | 현재 근거 / 다음 사용 |
| --- | --- | --- |
| 기준으로 채택 | 전압 보존 RMS, beat CNN + mean/class-attention, two-view JS | 기존 실험의 성능 또는 crop robustness 근거. A 내부 대조의 기준을 유지. 새 전체 파형 모델은 별도 CNN/BCE 대조로 평가 |
| 작지만 일관적인 선택 후보 | Online AUROC checkpoint 선택 | 별도fold7 선택/fold8 비교3-seed AUROC +.000748/AP +.001800/worst +.000828, 세 지표3/3 양수이나 환자·seed 구간0 포함. Fmax/일부class 손실. BCE 기본정책 유지 |
| 보조 선택 후보 | Online AP checkpoint 선택 | 같은3-seed 평균 AUROC +.001114/AP +.001945/worst +.001295,2개개선/1개동일checkpoint. 공동구간0 포함. Primary AUROC selector와 구분하고 사후 승자 채택하지 않음 |
| 확정 주 후보 | EMA .99 | 이번 FP32 3-seed ΔAUROC +.001837/AP +.004874, 공동구간 [.000901,.002787]/[.002700,.007054] 양수. 반복fold8의 탐색적 근거. 과거 fold9 clean 불확실성은 그대로 보존 |
| 확정 예비 3 | GELU residual 단독 | FP32 3-seed ΔAUROC +.000288/AP +.001240, 모두3/3 양수이나 공동구간0 포함. STTC AUROC3/3 음수와 작은 추가 이득 때문에 첫 조합 보류 |
| 혼합된 신호, 후순위 | Affine residual 단독 | 3-seed 평균 AUROC +.000160/AP +.001424, 세 핵심 점수 방향은각2/3 양수. GELU보다 불일치가 크지만 HYP AP 개선 관찰을 보존 |
| 현재 추가 가치 작음, 조합 후보 보존 | Residual + EMA .99 | 3-seed EMA 위 추가 AUROC affine +.000029/GELU +.000073, AP +.000033/+.000129. 구간은0 포함, 새 두 seed 평균 AP는 둘 다 음수. 다른 표현과의 조합 가능성은 유지하되 같은 head grid는 후순위 |
| Robustness 후보 | 고정 3-crop probability average | Linear EMA clean ΔAUROC −.000038/ΔAP −.000611, 미확정. 중심±20 ms 포함 worst +.000844의 양의 구간. Forward3회 비용과 제한된 이동 범위를 명시하고 clean 개선과 구분 |
| 작은 신호, 단일 seed | Temporal encoder residual | Control 대비 AUROC +.000098/AP +.000958/worst +.000853, 모두 구간0 포함. 같은 parameter 수의 pointwise 대비 AUROC +.000226도 미확정. 조합 후보는 보존하되 폭/kernel grid는 보류 |
| 확정 예비 1 | 기록 단위 Gaussian .02mV | Matched zero 대비3-seed ΔAUROC +.000618/AP +.001295, 모두3/3 양수·공동구간0 포함. 새두seed AP +.000265로 작은 신호. Gaussian 하락폭 감소가 없어 잡음 특이 robustness 주장 안 함 |
| 확정 예비 4 | 느린 기저선 peak.02mV | Matched zero 대비3-seed ΔAUROC +.000527/AP +.000906, 공동구간0 포함. 새두seed ΔAUROC +.000028로 clean 이득 거의0. 합성wander 하락폭 감소 점 신호는 보존하되 실제잡음/QRS로 일반화 안 함 |
| 확정 주 후보, 비용·seed 주의 | 같은정보100→250 Hz 입력 경로 | 3-seed ΔAUROC +.001485/AP +.004029, 각2/3 양수·공동구간0 포함. 평균 .944459의 seed SD .002049, 학습 약2.91배·parameter9.4% 증가. 사전 적격/비용 조건 통과; 한 가지 EMA 조합 대조만 우선 |
| 전체 이득 재현 안 됨, class tradeoff 보존 | 고정 .5 mean/attention pooling | 3-seed AUROC +.000005/AP +.000974, 공동구간0 포함·각1/3 양수. 새두seed평균은두지표음수. MI AP3/3개선/STTC AP3/3손실은남아 있으나 전체개선 후보 우선도 하향. 비율grid·조합 보류 |
| 표현 효과 확인, 대체 후보 미달 | 외부 ST-MEM 동결 probe | 같은 random frozen 대비 AUROC +.127373/AP +.223920의 양의구간. 절대 AUROC .907877/AP .774102로 현A보다낮고 큰85Mencoder. 마지막block 적응도 epoch0선택으로 현recipe 이득없음. 기초표현 효과는 보존 |
| 작은 신호, 비용상 후순위 | SAM .05 + AdamW | AUROC +.000666/AP +.003838/worst +.000362, 모두 구간0 포함. HYP/MI 양의 방향과 STTC tradeoff. 두 gradient pass 및늦은종료로이전1-pass대비약2배시간. 조합·radius grid보류 |
| 현재 추가 가치 작음 | Pointwise encoder residual | Control 대비 AUROC −.000127/AP +.000649/worst +.000100, 구간0 포함. 추가24,576개 parameter에 비해 작은·혼합된 신호 |
| 작은 신호, 후순위 | 두 affine maxout | Max−mean AUROC +.000155/AP +.000437, 원head 대비 +.000162/+.000458, 구간0 포함. 추가645 parameters로 저렴하나 positive expert 사용91–99.9% 편중. 미세grid 보류 |
| 작은 신호, 후순위 | Ranking loss .1, 정량 특징 MLP | Ranking 3-seed AP 방향은 일관적이나 AUROC·robustness 미확정. 정량 특징은 내부 개선 후 fold-9 차이 불확실. 즉시 grid하지 않되 보조 후보로 보존 |
| 현재 구현의 추가 가치 작음 | 평균/중앙값 파형 보조 | AUROC 차이 거의 0, AP/robustness 불확실, 비용 증가. 모든 template 방법이 무효라는 뜻은 아님 |
| 현재 구현에서 손실 확인 | Temporal multi-scale, coarse readout, masked waveform 초기화, 조합 가중 BCE | 특정 class 또는 전체/offset 성능 손실, 이득 대비 비용·tradeoff 불리. 구조/목적을 바꾸는 새 근거 없이 그대로 조합하지 않음 |
| 현재 구현에서 손실 확인 | 실제 1.2초 확장 문맥 | 같은 용량 padded보다 AUROC −.003009, 최악 offset −.002459이고 두 구간 모두 음수. 원래 0.8초보다도 낮음. 길이 grid 보류. Padded−anchor의 작은 양의 신호는 미확정 |
| 현재 구현에서 손실 확인 | Binomial anti-alias | Identity보다 AUROC −.001967/worst −.001949, 두 구간 음수. TF32 정밀도 차이를 분리 검증한 뒤에도 방향 유지. Kernel grid 보류 |
| 현재 구현에서 손실 확인 | ASL γ−4/γ+1/clip.05 | BCE+JS 대비 AUROC −.006740/worst −.005827, 두 구간 음수. HYP/STTC/NORM 손실과1.71배 학습시간. 계수 grid·조합 보류. 모든ASL이 무효라는 뜻은 아님 |
| 현재 구현에서 손실 확인 | Same-beat VICReg 초기화 | AUROC −.004858/AP −.012080/worst −.004816, 세 구간 음수. 사전학습목적은 감소했지만 총1.87배 비용에서 진단이득 없음. 현재recipe grid 보류 |
| 현재 구현에서 손실 확인 | 주석 확신도 가중 .5 | 원BCE 대비 AUROC −.002872/AP −.005890/worst −.002587, 구간 음수. Class-mean 대비 primary −.001425는 구간0 포함하나 HYP도 손실. 가중 grid·조합 중단 |
| Class tradeoff 불리, 후순위 | Post-pooling mixup .4 | AUROC −.000749/AP +.000499/worst +.000060은 구간0 포함. HYP −.006967의 구간 음수, 약1.31배 학습시간. Fmax상승만으로 채택하지 않고 grid·조합 보류 |
| 현재 추가 가치 작음 | 원500 Hz의 추가 대역 | 같은250 Hz encoder의 high−low AUROC −.000131/AP −.000362, 구간0 포함. 대역 grid 중단. 두250 Hz 경로와 기존100 Hz의 차이는 전처리·구조가 얽힌 미확인 후속 신호 |
| 현재폭의 이득없음·robustness 손실 | 원100 Hz parameter-matched 폭확대 | AUROC−.002302/AP−.002119 구간0포함, 다섯class AUROC점음수. Worst−.002567의구간음수. 같은parameter예산의보간250Hz보다낮지만순수격자효과의증명은아님. Widthgrid중단 |
| 확정 이질적 주 후보 | 전체 ECG CNN–BiGRU .2 | Dropout .4는 .2 대비3/3 손실(평균 ΔAUROC −.002118). .2의 단독 평균 AUROC .939181/AP .846867, A 대비 공동구간 음수로 대체 수준 아님. 오류 상보성 비교용으로 유지하되 앙상블 이득 미확인 |
| 현재 구현에서 뚜렷한 손실 | STFT power / complex 2D CNN | BCE로 선택한 단독 AUROC .894716/.900609, 전체 CNN .935335보다 낮고 차이 구간 음수. 복소 표현의 상대 개선은 있으나 두 LR 모두 조기 과적합. 현 FFT/창/폭 grid 중단, 모든 시간–주파수 모델의 실패로 일반화하지 않음 |
| 현재 추가 가치 작음 | Record-balanced BatchNorm | Uniform-moment 대조 대비 AUROC −.000023/AP −.000222, 구간0 포함. Native 대조 재현 확인. Beat 수에 따른 통계 구성 차이를 보정했지만 개선 근거 없음; 동등성 입증과 구분 |
| 확정 예비 2, class tradeoff 주의 | 기록별 선형 추세 제거 | 3-seed ΔAUROC +.000661/AP +.002198, 공동구간0 포함. STTC 평균 −.002495/2seed 손실은 사전 −.003 guard 이내이나 기본 전처리 채택을 지지하지 않음. AP/MI 신호를 보존하고 처음 조합에는 넣지 않음 |

근거: [연구 요약](RESEARCH_SUMMARY.md), [EMA](../experiments/active/weight_averaging/FOLLOWUP_RESULTS.md), [residual](../experiments/active/nonlinear_readout/RESULTS.md). 후보 채택을 위해 항상 AUROC 구간 하한 >0만 요구하는 이진 선별은 사용하지 않는다. 확정 주장에는 강한 근거가 필요하지만, 조합 탐색에는 효과 방향·구간·AP·안정성·비용이 합리적인 유망 후보도 포함한다.

## 과거 실험 예산 원칙과 현재 적용

실험은 한 가설의 matched comparison으로 센다. Arm/seed 수와 실제 학습 횟수는 별도 기록한다. 앞서 제안한10–20회는 독립 탐색 당시의 대략적 예산이며 지금 같은 수의 새 실험을 다시 열지 않는다. 주요 독립 방향과 이번 후보 확인은 마쳤다. 다음은 좁힌 후보의 제한된 결합이며, 사전 설계와 사후 선택을 계속 구별한다.

조합 단계 전환은 실험 횟수만으로 결정하지 않는다. 주요 미탐색 방향을 충분히 검토했는지, 후보의 효과 방향·재현·비용과 오류의 상보성이 어떤지, 최종 확인 예산이 남아 있는지를 함께 정리한 뒤 결정한다. 모든 후보에 통계적 유의성을 일괄 요구하지 않으며, 명백한 손실과 작지만 유망한 신호의 구분은 유지한다.

기존 구조·EMA·residual·robustness 대조와 새로운 선택 정책·입력·loss·규제 실험의 상태는 [최신 계획](NEXT_STUDY.md)과 실험별 결과를 따른다. [환자 수 곡선](../experiments/active/data_scaling/RESULTS.md)은 더 많은 독립 정보의 가치를 보여 주는 병목 진단이며 배포 후보 모델은 아니다. 단독 개선량을 더해 조합 성능을 예상하지 않는다. Test를 본 뒤 recipe를 바꾸는 과정은 최종 평가로 부르지 않는다.
