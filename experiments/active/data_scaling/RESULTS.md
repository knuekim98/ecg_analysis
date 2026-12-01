# 환자 수 대조 결과

2026-12-01. **현재 데이터 범위에서는 환자 다양성을 늘리는 이득이 뚜렷했다.** 50→100%의 AUROC +.009754, AP +.026966은 최근 작은 구조 변경보다 컸다. 더 많은 독립 정보를 활용하는 연구를 계속할 근거지만, 외부 데이터·사전학습·합성 보간의 성공을 미리 보장하지 않는다.

## 같은 최대 업데이트 예산에서의 비교

[설계](README.md): train folds1–7에서 seed2026으로 고정한 중첩 환자 집합, 모델 seed42, 원 class-attention+JS1. 모든 조건은 replacement sampling으로 14,955 record draws/round, 40 rounds=4,680 updates다. 각 subset에서만 RMS를 계산하고 validation8 전체의 최소 BCE checkpoint를 선택했다. Fold8은 2,129 ECG/1,854명이다.

| 환자 비율 | 환자 / ECG | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best round / update |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 25% | 3,242 / 3,748 | .921370 | .806936 | .801577 | .913906 | 5 / 585 |
| 50% | 6,484 / 7,480 | .931652 | .827934 | .810926 | .927207 | 8 / 936 |
| 100% | 12,969 / 14,955 | .941406 | .854901 | .827445 | .938263 | 20 / 2,340 |

Primary 100−50% ΔAUROC **+.009754 [.006777,.012770]**, ΔAP **+.026966 [.019808,.033913]**. 보조 50−25%는 AUROC +.010282 [.007230,.013336], AP +.020999 [.013934,.028058]였다. 100−25%는 AUROC +.020036 [.015807,.024338]이다. 500회 환자 paired bootstrap의 탐색 구간이며 학습 cohort 재추출·seed 불확실성은 포함하지 않는다.

100−50% 클래스 AUROC는 CD +.016009, HYP +.009933, MI +.012657, NORM +.005773, STTC +.004398이었다. 앞 네 클래스의 구간은 양수이고 STTC는 0을 포함했다. STTC 비동반 HYP AUROC도 .879866→.894376→.903731로 증가했다. Secondary class 구간은 다중 비교 보정을 하지 않았다.

![같은 예산의 환자 수 곡선](tables/data_size.png)

## Robustness와 해석

최악 offset의 100−50% 차이는 **+.011057 [.007674,.014528]**다. 다만 matched zero→worst 하락폭 차이는 −.001220 [−.002688,+.000527]로 불확실하다. 100−25%의 하락폭 감소 −.004251 [−.006577,−.001463]는 관찰되지만, 50→100에서도 위치 민감도가 확실히 줄었다고 확대 해석하지 않는다.

작은 subset은 같은 record draws 때문에 환자당 반복 노출이 많고, best round도 더 빨랐다. 25%의 후기 validation BCE 상승은 반복 학습만으로 새 환자 정보를 대신하지 못한 사례다. **같은 최대 update/선택 기회**를 비교한 것이며 선택된 best checkpoint까지의 update 수, beat 수, 노출 횟수가 동일한 것은 아니다.

100% control도 replacement sampler를 사용해 이전 without-replacement control .943000과 경로가 다르다. 과거 control을 primary로 바꾸지 않는다. 각 subset RMS가 .225056/.224955/.233064 mV로 다른 것도 subset-only fitting 정책의 일부다. 데이터 수와 자연스러운 구성 차이·normalization fit의 효과를 완전히 분리한 인과 추정은 아니다.

전체 12,969명 이후의 성능 상한이나 “데이터를 두 배 더 모으면 +.01” 같은 외삽은 하지 않는다. 독립 환자 확보의 가치가 남아 있다는 현재 범위의 진단이다. 평가 fold를 학습에 추가하지 않는다. 후속 입력 대역·주석 가중·표현 규제도 원 기준 위에서 각각 검증한다.

## 보존과 검증

Bundle `checkpoints/active/data_scaling/20261201T051749Z`, source `5a01b20`, exit0. 52파일 SHA 검증. CPU 재추론 최대 확률 차이 **6.15e-7**. 환자/record 집합·label support·subset-only RMS를 재계산했다. NumPy 환경 간 RMS 차이는 최대 **2.78e-17 mV**였고, 다른 fit을 허용하지 않는 1e-12 상대오차 검사 후 저장된 scale로 재추론했다. 학습 결과를 수정하지 않았다.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness 구간](tables/robustness_paired_deltas.csv), [재현 검증](tables/replay.json), [학습 곡선](tables/audit.png). Fold9/10 미사용. 학습 시간은 25/50/100% 각각316.2/342.1/305.4초이며 walltime은 공유 CPU 작업의 영향도 받는다.
